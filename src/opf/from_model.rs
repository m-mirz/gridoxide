//! The optimal power flow of a [`Model`], AC or DC: the cheapest dispatch of its generators within
//! its limits.
//!
//! - A generator with a cost is dispatched between its limits, and needs those on its active power:
//!   a guess would decide the result. One without a cost keeps its active power, and its reactive
//!   power is free within its limits if it holds a voltage, as in a power flow. A model without any
//!   cost is refused.
//! - A node without voltage limits gets those of [`AcOpfOptions`], and the result says how many.
//! - What feeds in or draws power has to be in one piece with one angle reference;
//!   [`keep_largest_part`] takes the rest out of service. There can be no external grid, as that has
//!   neither a cost nor limits. Loads draw constant power.
//! - A converter moves the active power it does in a power flow. Its reactive power is free within
//!   its limits if it holds a voltage.
//! - The DC problem has every voltage at nominal, so a current limit is the power it carries there,
//!   and the lower limit of a branch's two ends holds. A shunt's conductance is a load.

use std::collections::HashMap;

use num_complex::Complex;

use super::ac::{
    AcGenerator, AcOpf, AcOpfNetwork, AcOpfOptions, AcOpfResult, AngleLimit, EndLimit,
    RatedQuantity,
};
use super::dc::{DcGenerator, DcLoad, DcOpfNetwork, DcOpfResult};
use super::{OpfError, OptStatus};
use crate::model::{BalancedNetwork, DcPoint, Flow, Kind, Model, ModelError, Note, Table, Voltage};
use crate::network::branch_flow::{Terminal, branch_params};
use crate::network::topology::UnionFind;
use crate::network::{BusType, Line, Transformer, ZipKind};
use crate::powerflow::linear::btheta::dc_branches;
use crate::powerflow::linear::{DcApproximation, DcOptions};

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
    pub binding: Vec<Binding>,
    pub notes: Vec<Note>,
}

/// A DC optimal power flow by the ids of the model, powers in MW.
#[derive(Clone, Debug)]
pub struct DcOptimalPowerFlow {
    /// Where this is not [`OptStatus::Optimal`], the tables are empty.
    pub status: OptStatus,
    /// Per hour, in the currency of the costs.
    pub cost: f64,
    /// Degrees.
    pub angles: Table<f64>,
    /// The output of each generator in service.
    pub generators: Table<f64>,
    /// What each converter in service draws from its AC node.
    pub converters: Table<f64>,
    /// What one more MWh at the node would cost.
    pub prices: Table<f64>,
    /// The power into the line at `from`.
    pub lines: Table<f64>,
    pub transformers: Table<f64>,
    /// The power into each winding.
    pub transformers3: Table<[f64; 3]>,
    /// What each load in service goes without.
    pub shed: Table<f64>,
    pub binding: Vec<Binding>,
    pub notes: Vec<Note>,
}

/// A branch at its rating.
#[derive(Clone, Debug)]
pub struct Binding {
    pub id: String,
    /// The active power into it at `from`, MW; of three windings, into the one at its rating.
    pub flow: f64,
    /// What one more MVA of rating would save per hour.
    pub price: f64,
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

/// As [`ModelOpf`], for [`DcOpf`](super::dc::DcOpf).
pub struct ModelDcOpf {
    pub network: DcOpfNetwork,
    pub back: BackToModel,
}

/// What reads a solution of a [`ModelOpf`] or a [`ModelDcOpf`] by the ids of its model.
pub struct BackToModel {
    /// By bus of the network: the id of its node, the first of several. Empty for a star point.
    pub nodes: Vec<String>,
    /// The angle of the bus the network has at zero, degrees.
    pub reference_angle: f64,
    /// What the network was made to assume.
    pub notes: Vec<Note>,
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
    /// By branch of the optimization, the id of what it is of.
    branch_ids: Vec<String>,
    /// The loads in service, each with its bus in the optimization and its power, per unit.
    demand: Vec<(String, usize, f64)>,
    /// By bus of the optimization, what else it draws, per unit.
    p_rest: Vec<f64>,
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
        // Both ends of a branch may be at their rating.
        let mut binding: Vec<Binding> = Vec::new();
        for r in result.ratings.iter().filter(|r| r.loading > 1.0 - 1e-4) {
            let id = &prepared.branch_ids[r.branch];
            match binding.last_mut().filter(|b| b.id == *id) {
                Some(b) => b.price += r.price,
                None => binding.push(Binding {
                    id: id.clone(),
                    flow: result.flows[r.branch].0,
                    price: r.price,
                }),
            }
        }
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
            binding,
            notes: prepared.notes,
        }
    }

    /// As [`read`](Self::read), for a [`ModelDcOpf`].
    pub fn read_dc(self, model: &Model, result: &DcOpfResult) -> DcOptimalPowerFlow {
        let mut read = DcOptimalPowerFlow {
            status: result.status.clone(),
            cost: result.objective,
            angles: Table::default(),
            generators: Table::default(),
            converters: Table::default(),
            prices: Table::default(),
            lines: Table::default(),
            transformers: Table::default(),
            transformers3: Table::default(),
            shed: Table::default(),
            binding: Vec::new(),
            notes: self.notes,
        };
        if result.status != OptStatus::Optimal {
            return read;
        }
        let balanced = &self.balanced;
        for (id, bus) in (model.nodes.ids().iter()).zip(&balanced.topology.bus_of_node) {
            if let Some(at) = bus.and_then(|bus| self.place[bus]) {
                let angle = result.angles[at].to_degrees() + self.reference_angle;
                read.angles.insert(id, angle);
                read.prices.insert(id, result.lmp[at]);
            }
        }
        for (id, output) in self.outputs {
            let p = match output {
                Output::Held(output) => output.p,
                Output::Found(k) => result.dispatch[k],
            };
            read.generators.insert(id, p);
        }
        for (id, point, _) in self.converters {
            read.converters.insert(id, point.p);
        }
        let flow = |end: Option<(usize, Terminal)>| {
            let Some((flat, terminal)) = end else {
                return 0.0;
            };
            let k = match self.branches[flat] {
                Branch::Line(k) => k,
                Branch::Transformer(k) => self.n_lines + k,
                Branch::Shunt(..) | Branch::LeftOut => return 0.0,
            };
            // An open branch at the end of the list has no flow in the result.
            let p = result.flows.get(k).copied().unwrap_or(0.0);
            match terminal {
                Terminal::From => p,
                Terminal::To => -p,
            }
        };
        for (id, ends) in model.lines.ids().iter().zip(&balanced.line_ends) {
            read.lines.insert(id, flow(ends[0]));
        }
        for (id, ends) in (model.transformers.ids().iter()).zip(&balanced.transformer_ends) {
            read.transformers.insert(id, flow(ends[0]));
        }
        for (id, ends) in (model.transformers3.ids().iter()).zip(&balanced.transformer3_ends) {
            read.transformers3.insert(id, ends.map(flow));
        }
        // The loads are first in the optimization. Without shedding there are no entries.
        for (k, (id, ..)) in self.demand.into_iter().enumerate() {
            read.shed
                .insert(id, result.shed.get(k).copied().unwrap_or(0.0));
        }
        read.binding = (result.binding.iter())
            .map(|b| Binding {
                id: self.branch_ids[b.branch].clone(),
                flow: b.flow,
                price: b.price.abs(),
            })
            .collect();
        read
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
    assemble(model, (options.default_v_min, options.default_v_max), false)
}

/// The network [`DcOpf::build`](super::dc::DcOpf::build) takes, for `model`. Its loads are the
/// model's, then what else the buses draw.
pub fn dc_problem(
    model: &Model,
    approximation: DcApproximation,
) -> Result<ModelDcOpf, ModelOpfError> {
    let ModelOpf { network, back } = assemble(model, (0.0, f64::INFINITY), true)?;
    let mut limits = network.limits;
    for end in &network.end_limits {
        let rate = limits.entry(end.branch).or_default();
        *rate = Some(rate.map_or(end.rate, |other: f64| other.min(end.rate)));
    }
    let options = DcOptions {
        approximation,
        ..DcOptions::default()
    };
    let mut rest = back.p_rest.clone();
    for (bus, y) in &network.shunts {
        rest[*bus] += y.re;
    }
    let load = |bus, p, sheddable| DcLoad { bus, p, sheddable };
    let loads = (back.demand.iter().map(|&(_, bus, p)| load(bus, p, true)))
        .chain((rest.iter().enumerate()).map(|(bus, &p)| load(bus, p, false)))
        .filter(|load| load.sheddable || load.p != 0.0)
        .collect();
    Ok(ModelDcOpf {
        network: DcOpfNetwork {
            n_buses: network.n_buses,
            reference: network.reference,
            branches: dc_branches(&network.lines, &network.transformers, options),
            limits,
            generators: (network.generators.into_iter())
                .map(|g| DcGenerator {
                    index: g.index,
                    bus: g.bus,
                    p_min: g.p_min,
                    p_max: g.p_max,
                    cost: g.cost,
                })
                .collect(),
            loads,
            angle_limits: network.angle_limits,
            base_mva: network.base_mva,
        },
        back,
    })
}

/// Which buses are joined by branches.
fn connected(balanced: &BalancedNetwork) -> UnionFind {
    let mut connected = UnionFind::new(balanced.buses.len());
    for l in &balanced.lines {
        connected.union(l.from, l.to);
    }
    for t in &balanced.transformers {
        if t.from_status != 0 && t.to_status != 0 {
            connected.union(t.from, t.to);
        }
    }
    connected
}

/// Takes out of service what feeds in or draws power outside the largest connected part that has a
/// generator, and says what that was. `None` where there is nothing.
pub fn keep_largest_part(model: &mut Model) -> Result<Option<String>, ModelError> {
    #[derive(PartialEq)]
    enum Kind {
        Load,
        Generator,
        Converter,
        ExternalGrid,
    }
    let mut at_work: Vec<(Kind, String, String)> = Vec::new();
    for (id, l) in model.loads.iter().filter(|(_, l)| l.in_service) {
        at_work.push((Kind::Load, id.into(), l.node.clone()));
    }
    for (id, g) in model.generators.iter().filter(|(_, g)| g.in_service) {
        at_work.push((Kind::Generator, id.into(), g.node.clone()));
    }
    for (id, c) in model.converters.iter().filter(|(_, c)| c.in_service) {
        at_work.push((Kind::Converter, id.into(), c.node.clone()));
    }
    for (id, g) in model.external_grids.iter().filter(|(_, g)| g.in_service) {
        at_work.push((Kind::ExternalGrid, id.into(), g.node.clone()));
    }

    let balanced = model.balanced()?;
    let mut connected = connected(&balanced);
    let parts: Vec<usize> = (0..balanced.topology.kv.len())
        .map(|bus| connected.find(bus))
        .collect();
    let part_of = |node: &str| {
        let at = model.nodes.position(node)?;
        balanced.topology.bus_of_node[at].map(|bus| parts[bus])
    };
    let largest = (at_work.iter())
        .filter(|(kind, ..)| *kind == Kind::Generator)
        .filter_map(|(.., node)| part_of(node))
        .max_by_key(|part| {
            let buses = parts.iter().filter(|p| *p == part).count();
            (buses, std::cmp::Reverse(*part))
        });
    let Some(largest) = largest else {
        return Ok(None);
    };
    at_work.retain(|(.., node)| part_of(node).is_some_and(|part| part != largest));
    if at_work.is_empty() {
        return Ok(None);
    }
    let mut load_mw = 0.0;
    let mut generators = 0;
    for (kind, id, _) in &at_work {
        match kind {
            Kind::Load => {
                let load = model.loads.get_mut(id).expect("just listed");
                load.in_service = false;
                load_mw += load.p.total();
            }
            Kind::Generator => {
                model
                    .generators
                    .get_mut(id)
                    .expect("just listed")
                    .in_service = false;
                generators += 1;
            }
            Kind::Converter => {
                model
                    .converters
                    .get_mut(id)
                    .expect("just listed")
                    .in_service = false;
            }
            Kind::ExternalGrid => {
                let grid = model.external_grids.get_mut(id).expect("just listed");
                grid.in_service = false;
            }
        }
    }
    Ok(Some(format!(
        "only the largest connected part is taken: {generators} generator(s) and {load_mw:.1} MW of \
         load are outside it"
    )))
}

/// The AC problem, or with `dc` what [`dc_problem`] makes its own of: then nothing is said of
/// voltages and reactive power, which that has not.
fn assemble(
    model: &Model,
    (default_v_min, default_v_max): (f64, f64),
    dc: bool,
) -> Result<ModelOpf, ModelOpfError> {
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
    let mut p_rest = vec![0.0; n];
    let mut demand = Vec::new();
    for (id, load) in model.loads.iter() {
        let Some(at) = bus_of(&load.node).filter(|_| load.in_service) else {
            continue;
        };
        if load.kind != ZipKind::ConstPower && !dc {
            return Err(unsupported(format!(
                "load \"{id}\" follows the voltage, which an optimal power flow here cannot take"
            )));
        }
        let p = load.p.total() / base;
        demand.push((id.to_string(), at, p));
        p_load[at] += p;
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

    let mut connected = connected(&balanced);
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
        let apart: Vec<String> = (0..n)
            .filter(|&i| place[i].is_none())
            .map(|i| node_of(i).to_string())
            .collect();
        let text = format!(
            "{} bus(es) without a connection to the angle reference are left out",
            n - kept.len()
        );
        notes.push(Note::new(Kind::Disconnected, apart, text));
    }

    let mut generators = Vec::new();
    let mut outputs = Vec::new();
    let mut converters = Vec::new();
    let mut without_limits = Vec::new();
    let (mut held, mut unlimited, mut with_cost) = (Vec::new(), Vec::new(), 0);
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
                if g.kind != ZipKind::ConstPower && !dc {
                    return Err(unsupported(format!(
                        "generator \"{id}\" has no cost and follows the voltage, which an optimal \
                         power flow here cannot take"
                    )));
                }
                if low.is_none() || low != high {
                    held.push(id.to_string());
                }
                let p = g.p.total();
                if g.voltage.is_none() {
                    let q = g.q.total();
                    p_rest[bus] -= p / base;
                    q_load[bus] -= q / base;
                    outputs.push((id.to_string(), Output::Held(Flow { p, q })));
                    continue;
                }
                (p, p)
            }
        };
        if g.q_min.is_none() || g.q_max.is_none() {
            unlimited.push(id.to_string());
        }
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
            p_rest[bus] += point.p / base;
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
    if !held.is_empty() {
        let text = format!(
            "{} generator(s) without a cost keep their active power",
            held.len()
        );
        notes.push(Note::new(Kind::NoCost, held, text));
    }
    if !unlimited.is_empty() && !dc {
        let text = format!(
            "{} generator(s) without q_min or q_max have no such limit",
            unlimited.len()
        );
        notes.push(Note::new(Kind::NoReactiveLimits, unlimited, text));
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
    let open: Vec<String> = (0..balanced.topology.kv.len())
        .filter(|&i| place[i].is_some() && (v_min[i].is_none() || v_max[i].is_none()))
        .map(|i| node_of(i).to_string())
        .collect();
    if !open.is_empty() && !dc {
        let text = format!(
            "{} bus(es) without voltage limits kept within {default_v_min} to {default_v_max} per \
             unit",
            open.len()
        );
        notes.push(Note::new(Kind::DefaultVoltageLimits, open, text));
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
    for (_, bus, _) in &mut demand {
        *bus = place[*bus].expect("checked above");
    }
    for (p, rest) in p_load.iter_mut().zip(&p_rest) {
        *p += rest;
    }
    let mut branch_ids = vec![String::new(); lines.len() + transformers.len()];
    for (flat, (id, _)) in balanced.branch_ids(model).into_iter().enumerate() {
        if let Some(k) = index(flat) {
            branch_ids[k] = id.to_string();
        }
    }
    let of_kept = |values: &[f64]| -> Vec<f64> { kept.iter().map(|&i| values[i]).collect() };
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
            v_min: voltage(&v_min, default_v_min),
            v_max: voltage(&v_max, default_v_max),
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
            branch_ids,
            demand,
            p_rest: of_kept(&p_rest),
            balanced,
        },
    })
}
