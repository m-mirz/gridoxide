//! The AC optimal power flow of a [`Model`]: the cheapest dispatch of its generators within its
//! limits.
//!
//! - A generator with a cost is dispatched between its limits, and needs those on its active power:
//!   a guess would decide the result. One without a cost keeps its active power, and its reactive
//!   power is free within its limits if it holds a voltage, as in a power flow. A model without any
//!   cost is refused.
//! - A node without voltage limits gets those of [`AcOpfOptions`], and the result says how many.
//! - What feeds in or draws power has to be in one piece with one angle reference. There can be no
//!   external grid, as that has neither a cost nor limits. Loads draw constant power.
//! - A converter moves the active power it does in a power flow. Its reactive power is free within
//!   its limits if it holds a voltage.

use std::collections::HashMap;

use num_complex::Complex;

use super::ac::{
    AcGenerator, AcOpf, AcOpfNetwork, AcOpfOptions, AcOpfResult, AngleLimit, EndLimit,
    RatedQuantity,
};
use super::{OpfError, OptStatus};
use crate::branch_flow::{Terminal, branch_params};
use crate::model::{BalancedNetwork, DcPoint, Flow, Model, ModelError, Table, Voltage};
use crate::topology::UnionFind;
use crate::types::{BusType, Line, Transformer, ZipKind};

#[derive(Debug)]
pub enum ModelOpfError {
    Model(ModelError),
    Opf(OpfError),
}

impl std::fmt::Display for ModelOpfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelOpfError::Model(e) => write!(f, "{e}"),
            ModelOpfError::Opf(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for ModelOpfError {}

impl From<ModelError> for ModelOpfError {
    fn from(e: ModelError) -> Self {
        ModelOpfError::Model(e)
    }
}

impl From<OpfError> for ModelOpfError {
    fn from(e: OpfError) -> Self {
        ModelOpfError::Opf(e)
    }
}

/// An optimal power flow by the ids of the model.
#[derive(Clone, Debug)]
pub struct OptimalPowerFlow {
    /// Where this is not [`OptStatus::Optimal`], nothing below is a solution.
    pub status: OptStatus,
    /// Per hour, in the currency of the costs.
    pub cost: f64,
    pub iterations: usize,
    /// The largest violation of a constraint, per unit.
    pub violation: f64,
    pub voltages: Table<Voltage<f64>>,
    /// The output of each generator in service.
    pub generators: Table<Flow<f64>>,
    /// What each converter in service draws from its AC node.
    pub converters: Table<Flow<f64>>,
    /// What one more MWh or MVArh at the node would cost.
    pub prices: Table<Flow<f64>>,
    /// The power into the line at `from` and at `to`.
    pub lines: Table<[Flow<f64>; 2]>,
    pub transformers: Table<[Flow<f64>; 2]>,
    pub transformers3: Table<[Flow<f64>; 3]>,
    pub notes: Vec<String>,
}

/// Where a generator's output is found.
enum Output {
    Held(Flow<f64>),
    /// With its place in the optimization.
    Found(usize),
}

/// What a branch is in the optimization.
#[derive(Clone, Copy)]
enum Branch {
    Line(usize),
    Transformer(usize),
    /// At this bus, with this admittance: its other end is open at a bus that is left out.
    Shunt(usize, Complex<f64>),
    LeftOut,
}

/// The optimization a model makes, with the way back from its solution. For [`AcOpf`]'s other
/// solvers and starts: [`solve`] is this with its own.
pub struct ModelOpf {
    pub network: AcOpfNetwork,
    pub back: BackToModel,
}

/// What reads a solution of a [`ModelOpf`] by the ids of its model.
pub struct BackToModel {
    /// By bus of the network: the id of its node, the first of several. Empty for a star point.
    pub nodes: Vec<String>,
    /// The angle of the bus the network has at zero, degrees.
    pub reference_angle: f64,
    /// What the network was made to assume.
    pub notes: Vec<String>,
    n_lines: usize,
    base_mva: f64,
    balanced: std::sync::Arc<BalancedNetwork>,
    /// The generators in service.
    outputs: Vec<(String, Output)>,
    /// The converters in service, with their place in the optimization where their reactive power is
    /// found there.
    converters: Vec<(String, DcPoint, Option<usize>)>,
    /// By bus of `balanced`, the optimization's.
    place: Vec<Option<usize>>,
    /// By branch of `balanced`: lines, then transformers.
    branches: Vec<Branch>,
}

pub fn solve(model: &Model, options: AcOpfOptions) -> Result<OptimalPowerFlow, ModelOpfError> {
    let ModelOpf { network, back } = problem(model, &options)?;
    let result = AcOpf::build(network, options)?.solve()?;
    Ok(back.read(model, &result))
}

impl BackToModel {
    /// `result` by the ids of `model`, the one the network was made from, unchanged.
    pub fn read(self, model: &Model, result: &AcOpfResult) -> OptimalPowerFlow {
        let prepared = self;
        let (balanced, n_lines, base) = (&prepared.balanced, prepared.n_lines, prepared.base_mva);

        let mut voltages = Table::default();
        let mut prices = Table::default();
        for ((id, node), bus) in model.nodes.iter().zip(&balanced.topology.bus_of_node) {
            let &Some(bus) = bus else { continue };
            let Some(at) = prepared.place[bus] else {
                continue;
            };
            let kv = balanced.topology.kv[bus];
            let pu = result.magnitudes[at];
            voltages.insert(
                id,
                Voltage {
                    pu: pu * (kv / node.kv),
                    kv: pu * kv,
                    angle: result.angles[at].to_degrees() + prepared.reference_angle,
                },
            );
            prices.insert(
                id,
                Flow {
                    p: result.lmp_p[at],
                    q: result.lmp_q[at],
                },
            );
        }
        let mut generators = Table::default();
        for (id, output) in prepared.outputs {
            let output = match output {
                Output::Held(output) => output,
                Output::Found(k) => Flow {
                    p: result.p_gen[k],
                    q: result.q_gen[k],
                },
            };
            generators.insert(id, output);
        }
        let mut converters = Table::default();
        for (id, point, found) in prepared.converters {
            let flow = Flow {
                p: point.p,
                q: found.map_or(point.q, |k| -result.q_gen[k]),
            };
            converters.insert(id, flow);
        }
        let flow = |end: Option<(usize, Terminal)>| {
            let of = |k: usize, terminal| match terminal {
                Terminal::From => result.flows[k],
                Terminal::To => result.flows_to[k],
            };
            let (p, q) = match end.map(|(flat, terminal)| (prepared.branches[flat], terminal)) {
                None | Some((Branch::LeftOut, _)) => (0.0, 0.0),
                Some((Branch::Line(k), terminal)) => of(k, terminal),
                Some((Branch::Transformer(k), terminal)) => of(n_lines + k, terminal),
                Some((Branch::Shunt(bus, y), _)) => {
                    let s = y.conj() * (result.magnitudes[bus].powi(2) * base);
                    (s.re, s.im)
                }
            };
            Flow { p, q }
        };
        OptimalPowerFlow {
            status: result.status,
            cost: result.objective,
            iterations: result.iterations,
            violation: result.violation,
            voltages,
            generators,
            converters,
            prices,
            lines: by_id(model.lines.ids(), &balanced.line_ends, flow),
            transformers: by_id(model.transformers.ids(), &balanced.transformer_ends, flow),
            transformers3: by_id(model.transformers3.ids(), &balanced.transformer3_ends, flow),
            notes: prepared.notes,
        }
    }
}

fn by_id<const N: usize>(
    ids: &[String],
    ends: &[[Option<(usize, Terminal)>; N]],
    flow: impl Fn(Option<(usize, Terminal)>) -> Flow<f64>,
) -> Table<[Flow<f64>; N]> {
    let mut flows = Table::default();
    for (id, ends) in ids.iter().zip(ends) {
        flows.insert(id, ends.map(&flow));
    }
    flows
}

/// The network [`AcOpf::build`] takes, for `model`.
///
/// A generator's [`AcGenerator::index`] is its place in the model's table; the converters come after
/// them.
pub fn problem(model: &Model, options: &AcOpfOptions) -> Result<ModelOpf, ModelOpfError> {
    let unsupported = |what: String| ModelOpfError::Model(ModelError::Unsupported(what));
    let balanced = model.balanced()?;
    let base = model.base_mva;
    let n = balanced.buses.len();
    let bus_of = |node: &str| {
        let at = model.nodes.position(node).expect("the network was built");
        balanced.topology.bus_of_node[at]
    };
    let node_of = |bus: usize| {
        let at = balanced.topology.bus_of_node.iter();
        let at = at.clone().position(|b| *b == Some(bus));
        at.map_or("a star point", |at| &model.nodes.ids()[at])
    };

    if let Some((id, _)) = model
        .external_grids
        .iter()
        .find(|(_, g)| g.in_service && bus_of(&g.node).is_some())
    {
        return Err(unsupported(format!(
            "external grid \"{id}\" has no cost and no limits, which an optimal power flow needs: \
             put a generator there instead"
        )));
    }

    let (mut p_load, mut q_load) = (vec![0.0; n], vec![0.0; n]);
    for (id, load) in model.loads.iter() {
        let Some(at) = bus_of(&load.node).filter(|_| load.in_service) else {
            continue;
        };
        if load.kind != ZipKind::ConstPower {
            return Err(unsupported(format!(
                "load \"{id}\" follows the voltage, which an optimal power flow here cannot take"
            )));
        }
        p_load[at] += load.p.total() / base;
        q_load[at] += load.q.total() / base;
    }

    let references: Vec<usize> = (0..n)
        .filter(|&i| balanced.buses[i].bus_type == BusType::Slack)
        .collect();
    let reference = match references[..] {
        [one] => one,
        [] => {
            return Err(unsupported(
                "the model has no angle reference: no node where a generator holds the voltage"
                    .into(),
            ));
        }
        _ => {
            return Err(unsupported(format!(
                "the model has {} angle references, and an optimal power flow here holds one",
                references.len()
            )));
        }
    };

    let mut connected = UnionFind::new(n);
    for l in &balanced.lines {
        connected.union(l.from, l.to);
    }
    for t in &balanced.transformers {
        if t.from_status != 0 && t.to_status != 0 {
            connected.union(t.from, t.to);
        }
    }
    let main = connected.find(reference);
    // What is apart can be left out where nothing feeds in or draws power, as the power flow does.
    // Leaving out more would answer for a smaller grid than the model's.
    let kept: Vec<usize> = (0..n).filter(|&i| connected.find(i) == main).collect();
    let mut place = vec![None; n];
    for (k, &i) in kept.iter().enumerate() {
        place[i] = Some(k);
    }
    let at_work = (model
        .loads
        .iter()
        .filter(|(_, l)| l.in_service)
        .map(|(_, l)| &l.node))
    .chain((model.generators.iter().filter(|(_, g)| g.in_service)).map(|(_, g)| &g.node))
    .chain((model.converters.iter().filter(|(_, c)| c.in_service)).map(|(_, c)| &c.node));
    for node in at_work {
        if let Some(bus) = bus_of(node).filter(|&bus| place[bus].is_none()) {
            return Err(unsupported(format!(
                "node \"{}\" has no connection to the angle reference at \"{}\": an optimal power \
                 flow here needs the grid in one piece. Take what is apart out of service",
                node_of(bus),
                node_of(reference)
            )));
        }
    }
    let mut notes = balanced.notes.clone();
    if kept.len() < n {
        notes.push(format!(
            "{} bus(es) without a connection to the angle reference are left out",
            n - kept.len()
        ));
    }

    let mut generators = Vec::new();
    let mut outputs = Vec::new();
    let mut converters = Vec::new();
    let mut without_limits = Vec::new();
    let (mut held, mut unlimited, mut with_cost) = (0, 0, 0);
    for (row, (id, g)) in model.generators.iter().enumerate() {
        let Some(bus) = bus_of(&g.node).filter(|_| g.in_service) else {
            continue;
        };
        with_cost += usize::from(g.cost.is_some());
        let (p_min, p_max) = match (&g.cost, g.p_min, g.p_max) {
            (Some(_), Some(low), Some(high)) => (low, high),
            (Some(_), ..) => {
                without_limits.push(format!("generator \"{id}\""));
                continue;
            }
            (None, low, high) => {
                if g.kind != ZipKind::ConstPower {
                    return Err(unsupported(format!(
                        "generator \"{id}\" has no cost and follows the voltage, which an optimal \
                         power flow here cannot take"
                    )));
                }
                held += usize::from(low.is_none() || low != high);
                let p = g.p.total();
                if g.voltage.is_none() {
                    let q = g.q.total();
                    p_load[bus] -= p / base;
                    q_load[bus] -= q / base;
                    outputs.push((id.to_string(), Output::Held(Flow { p, q })));
                    continue;
                }
                (p, p)
            }
        };
        unlimited += usize::from(g.q_min.is_none() || g.q_max.is_none());
        outputs.push((id.to_string(), Output::Found(generators.len())));
        generators.push(AcGenerator {
            index: row,
            bus,
            p_min: p_min / base,
            p_max: p_max / base,
            q_min: g.q_min.map_or(f64::NEG_INFINITY, |q| q / base),
            q_max: g.q_max.map_or(f64::INFINITY, |q| q / base),
            cost: g.cost.as_ref().map(|c| c.to_per_unit(base)),
        });
    }
    if with_cost == 0 {
        // With every cost zero, any dispatch is the cheapest.
        return Err(ModelError::Missing {
            what: "an optimal power flow needs the generators' costs, which are",
            elements: (outputs.iter())
                .map(|(id, _)| format!("generator \"{id}\""))
                .collect(),
        }
        .into());
    }
    if !without_limits.is_empty() {
        return Err(ModelError::Missing {
            what: "an optimal power flow needs p_min and p_max of the generators with a cost, which \
                   are",
            elements: without_limits,
        }
        .into());
    }
    let of_converters = model.converters.iter().zip(&balanced.dc.converters);
    for (row, ((id, c), point)) in of_converters.enumerate() {
        let (Some(bus), Some(point)) = (bus_of(&c.node), point) else {
            continue;
        };
        converters.push((id.to_string(), *point, None));
        if c.voltage.is_none() || !point.runs {
            p_load[bus] += point.p / base;
            q_load[bus] += point.q / base;
            continue;
        }
        converters.last_mut().expect("just pushed").2 = Some(generators.len());
        // It draws what a generator feeds in.
        generators.push(AcGenerator {
            index: model.generators.len() + row,
            bus,
            p_min: -point.p / base,
            p_max: -point.p / base,
            q_min: c.q_max.map_or(f64::NEG_INFINITY, |q| -q / base),
            q_max: c.q_min.map_or(f64::INFINITY, |q| -q / base),
            cost: None,
        });
    }
    if held > 0 {
        notes.push(format!(
            "{held} generator(s) without a cost keep their active power"
        ));
    }
    if unlimited > 0 {
        notes.push(format!(
            "{unlimited} generator(s) without q_min or q_max have no such limit"
        ));
    }

    // Nodes of one bus share its voltage, so the tightest limit of each holds.
    let (mut v_min, mut v_max) = (vec![None::<f64>; n], vec![None::<f64>; n]);
    for ((_, node), at) in model.nodes.iter().zip(&balanced.topology.bus_of_node) {
        let &Some(at) = at else { continue };
        if let Some(v) = node.v_min.map(|v| v / balanced.topology.kv[at]) {
            v_min[at] = Some(v_min[at].map_or(v, |other| other.max(v)));
        }
        if let Some(v) = node.v_max.map(|v| v / balanced.topology.kv[at]) {
            v_max[at] = Some(v_max[at].map_or(v, |other| other.min(v)));
        }
    }
    let open = (0..balanced.topology.kv.len())
        .filter(|&i| place[i].is_some() && (v_min[i].is_none() || v_max[i].is_none()))
        .count();
    if open > 0 {
        notes.push(format!(
            "{open} bus(es) without voltage limits kept within {} to {} per unit",
            options.default_v_min, options.default_v_max
        ));
    }

    // A star point is no place to hold a voltage.
    for star in balanced.topology.kv.len()..n {
        (v_min[star], v_max[star]) = (Some(0.5), Some(1.5));
    }

    // --- Branches: those with both ends on a bus that is kept. One that reaches an open end at a
    // bus that is not is a shunt at its other one.
    let params = branch_params(&balanced.lines, &balanced.transformers);
    let mut shunts: Vec<(usize, Complex<f64>)> = (balanced.shunts.iter())
        .filter_map(|s| Some((place[s.at]?, s.y)))
        .collect();
    let mut branches = vec![Branch::LeftOut; params.len()];
    let mut lines = Vec::new();
    let mut transformers = Vec::new();
    for (flat, p) in params.iter().enumerate() {
        match (place[p.from], place[p.to]) {
            (Some(from), Some(to)) => match flat.checked_sub(balanced.lines.len()) {
                None => {
                    branches[flat] = Branch::Line(lines.len());
                    let line = balanced.lines[flat].clone();
                    lines.push(Line { from, to, ..line });
                }
                Some(k) => {
                    branches[flat] = Branch::Transformer(transformers.len());
                    let t = balanced.transformers[k].clone();
                    transformers.push(Transformer { from, to, ..t });
                }
            },
            (Some(bus), None) => {
                shunts.push((bus, p.y[0]));
                branches[flat] = Branch::Shunt(bus, p.y[0]);
            }
            (None, Some(bus)) => {
                shunts.push((bus, p.y[3]));
                branches[flat] = Branch::Shunt(bus, p.y[3]);
            }
            (None, None) => {}
        }
    }
    let index = |flat: usize| match branches[flat] {
        Branch::Line(k) => Some(k),
        Branch::Transformer(k) => Some(lines.len() + k),
        Branch::Shunt(..) | Branch::LeftOut => None,
    };

    let mut limits = HashMap::new();
    let mut end_limits = Vec::new();
    let mut rate_ends = |ends: &[Option<(usize, Terminal)>], rating: &[Option<f64>]| {
        for (end, amps) in ends.iter().zip(rating) {
            let (Some((flat, terminal)), Some(amps)) = (*end, *amps) else {
                continue;
            };
            let Some(branch) = index(flat) else { continue };
            let bus = match terminal {
                Terminal::From => params[flat].from,
                Terminal::To => params[flat].to,
            };
            end_limits.push(EndLimit {
                branch,
                terminal,
                rate: 3f64.sqrt() * amps * balanced.topology.kv[bus] / 1e3 / base,
                quantity: RatedQuantity::Current,
            });
        }
    };
    for ((_, l), ends) in model.lines.iter().zip(&balanced.line_ends) {
        rate_ends(ends, &l.rating_a);
    }
    for ((_, t), ends) in model.transformers.iter().zip(&balanced.transformer_ends) {
        rate_ends(ends, &t.rating_a);
    }
    for ((_, t), ends) in (model.transformers3.iter()).zip(&balanced.transformer3_ends) {
        rate_ends(ends, &t.rating_a);
    }
    let mut angle_limits = Vec::new();
    let mut limit = |ends: &[Option<(usize, Terminal)>; 2],
                     rating: Option<f64>,
                     min: Option<f64>,
                     max: Option<f64>| {
        let Some((flat, _)) = ends.iter().flatten().next().copied() else {
            return;
        };
        let Some(branch) = index(flat) else { return };
        if let Some(rating) = rating {
            limits.insert(branch, Some(rating / base));
        }
        if (min.is_none() && max.is_none()) || ends.contains(&None) {
            return;
        }
        let at = |bus: usize| place[bus].expect("a kept branch's bus");
        angle_limits.push(AngleLimit {
            from: at(params[flat].from),
            to: at(params[flat].to),
            min: min.map_or(f64::NEG_INFINITY, f64::to_radians),
            max: max.map_or(f64::INFINITY, f64::to_radians),
        });
    };
    for ((_, l), ends) in model.lines.iter().zip(&balanced.line_ends) {
        limit(ends, l.rating_mva, l.angle_min, l.angle_max);
    }
    for ((_, t), ends) in model.transformers.iter().zip(&balanced.transformer_ends) {
        limit(ends, t.rating_mva, t.angle_min, t.angle_max);
    }

    for g in &mut generators {
        g.bus = place[g.bus].expect("checked above");
    }
    let of_kept = |values: &[f64]| kept.iter().map(|&i| values[i]).collect();
    let voltage = |limits: &[Option<f64>], default: f64| {
        (kept.iter().map(|&i| limits[i].unwrap_or(default))).collect()
    };
    let n_lines = lines.len();
    let mut nodes = vec![String::new(); kept.len()];
    for (id, at) in (model.nodes.ids().iter()).zip(&balanced.topology.bus_of_node) {
        if let Some(at) = at
            .and_then(|bus| place[bus])
            .filter(|&at| nodes[at].is_empty())
        {
            nodes[at] = id.clone();
        }
    }
    Ok(ModelOpf {
        network: AcOpfNetwork {
            n_buses: kept.len(),
            reference: place[reference].expect("it is connected to itself"),
            generators,
            p_load: of_kept(&p_load),
            q_load: of_kept(&q_load),
            v_min: voltage(&v_min, options.default_v_min),
            v_max: voltage(&v_max, options.default_v_max),
            limits,
            end_limits,
            shunts,
            base_mva: base,
            v_start: None,
            angle_limits,
            transformers,
            lines,
        },
        back: BackToModel {
            nodes,
            reference_angle: balanced.buses[reference].voltage_ang.to_degrees(),
            notes,
            n_lines,
            base_mva: base,
            outputs,
            converters,
            place,
            branches,
            balanced,
        },
    })
}
