//! The AC optimal power flow of a [`Model`]: the cheapest dispatch of its generators within its
//! limits.
//!
//! - Every generator in service is dispatched, and needs a cost and limits on both powers. A model
//!   with one that lacks them is refused: a guess would decide the result.
//! - A node without voltage limits gets those of [`AcOpfOptions`], and the result says how many.
//! - The grid has to be one piece with one angle reference, and no external grid, as that has
//!   neither a cost nor limits. Loads draw constant power.

use std::collections::HashMap;

use super::ac::{AcGenerator, AcOpf, AcOpfNetwork, AcOpfOptions, AngleLimit};
use super::{OpfError, OptStatus};
use crate::branch_flow::Terminal;
use crate::model::{BalancedNetwork, Flow, Model, ModelError, Table, Voltage};
use crate::topology::UnionFind;
use crate::types::{BusType, ZipKind};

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
    /// What one more MWh or MVArh at the node would cost.
    pub prices: Table<Flow<f64>>,
    /// The power into the line at `from` and at `to`.
    pub lines: Table<[Flow<f64>; 2]>,
    pub transformers: Table<[Flow<f64>; 2]>,
    pub transformers3: Table<[Flow<f64>; 3]>,
    pub notes: Vec<String>,
}

/// The optimization's network, with what [`solve`] needs to read its result.
struct Prepared {
    opf: AcOpfNetwork,
    balanced: std::sync::Arc<BalancedNetwork>,
    generators: Vec<String>,
    /// Degrees.
    reference_angle: f64,
    notes: Vec<String>,
}

/// The network [`AcOpf::build`] takes, for `model`.
pub fn network(model: &Model, options: &AcOpfOptions) -> Result<AcOpfNetwork, ModelOpfError> {
    Ok(prepare(model, options)?.opf)
}

pub fn solve(model: &Model, options: AcOpfOptions) -> Result<OptimalPowerFlow, ModelOpfError> {
    let prepared = prepare(model, &options)?;
    let balanced = prepared.balanced;
    let result = AcOpf::build(prepared.opf, options)?.solve()?;

    let mut voltages = Table::default();
    let mut prices = Table::default();
    for ((id, node), at) in model.nodes.iter().zip(&balanced.topology.bus_of_node) {
        let &Some(at) = at else { continue };
        let pu = result.magnitudes[at];
        voltages.insert(
            id,
            Voltage {
                pu: pu * (balanced.topology.kv[at] / node.kv),
                kv: pu * balanced.topology.kv[at],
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
    for (k, id) in prepared.generators.iter().enumerate() {
        let (p, q) = (result.p_gen[k], result.q_gen[k]);
        generators.insert(id, Flow { p, q });
    }
    let flow = |end: Option<(usize, Terminal)>| {
        let (p, q) = match end {
            None => (0.0, 0.0),
            Some((k, Terminal::From)) => result.flows[k],
            Some((k, Terminal::To)) => result.flows_to[k],
        };
        Flow { p, q }
    };
    Ok(OptimalPowerFlow {
        status: result.status,
        cost: result.objective,
        iterations: result.iterations,
        violation: result.violation,
        voltages,
        generators,
        prices,
        lines: by_id(model.lines.ids(), &balanced.line_ends, flow),
        transformers: by_id(model.transformers.ids(), &balanced.transformer_ends, flow),
        transformers3: by_id(model.transformers3.ids(), &balanced.transformer3_ends, flow),
        notes: prepared.notes,
    })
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

fn prepare(model: &Model, options: &AcOpfOptions) -> Result<Prepared, ModelOpfError> {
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

    let mut generators = Vec::new();
    let mut generator_ids = Vec::new();
    let (mut without_cost, mut without_limits) = (Vec::new(), Vec::new());
    for (id, g) in model.generators.iter() {
        let Some(bus) = bus_of(&g.node).filter(|_| g.in_service) else {
            continue;
        };
        if g.cost.is_none() {
            without_cost.push(format!("generator \"{id}\""));
        }
        let (Some(p_min), Some(p_max), Some(q_min), Some(q_max)) =
            (g.p_min, g.p_max, g.q_min, g.q_max)
        else {
            without_limits.push(format!("generator \"{id}\""));
            continue;
        };
        generators.push(AcGenerator {
            index: generators.len(),
            bus,
            p_min: p_min / base,
            p_max: p_max / base,
            q_min: q_min / base,
            q_max: q_max / base,
            cost: g.cost.as_ref().map(|c| c.to_per_unit(base)),
        });
        generator_ids.push(id.to_string());
    }
    for (what, elements) in [
        (
            "an optimal power flow needs the generators' costs, which are",
            without_cost,
        ),
        (
            "an optimal power flow needs the generators' limits (p_min, p_max, q_min, q_max), \
             which are",
            without_limits,
        ),
    ] {
        if !elements.is_empty() {
            return Err(ModelError::Missing { what, elements }.into());
        }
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
    if let Some(apart) = (0..n).find(|&i| connected.find(i) != main) {
        return Err(unsupported(format!(
            "node \"{}\" has no connection to the angle reference at \"{}\": an optimal power flow \
             here needs the grid in one piece. Take what is apart out of service",
            node_of(apart),
            node_of(reference)
        )));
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
    let mut notes = balanced.notes.clone();
    let open = (0..balanced.topology.kv.len())
        .filter(|&i| v_min[i].is_none() || v_max[i].is_none())
        .count();
    if open > 0 {
        notes.push(format!(
            "{open} bus(es) without voltage limits kept within {} to {} per unit",
            options.default_v_min, options.default_v_max
        ));
    }

    let mut limits = HashMap::new();
    let mut angle_limits = Vec::new();
    let mut limit = |ends: &[Option<(usize, Terminal)>; 2],
                     rating: Option<f64>,
                     min: Option<f64>,
                     max: Option<f64>| {
        let Some((flat, _)) = ends.iter().flatten().next().copied() else {
            return;
        };
        if let Some(rating) = rating {
            limits.insert(flat, Some(rating / base));
        }
        if (min.is_none() && max.is_none()) || ends.contains(&None) {
            return;
        }
        let (from, to) = match balanced.lines.get(flat) {
            Some(l) => (l.from, l.to),
            None => {
                let t = &balanced.transformers[flat - balanced.lines.len()];
                (t.from, t.to)
            }
        };
        angle_limits.push(AngleLimit {
            from,
            to,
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

    Ok(Prepared {
        reference_angle: balanced.buses[reference].voltage_ang.to_degrees(),
        generators: generator_ids,
        notes,
        opf: AcOpfNetwork {
            n_buses: n,
            reference,
            lines: balanced.lines.clone(),
            transformers: balanced.transformers.clone(),
            generators,
            p_load,
            q_load,
            v_min: v_min
                .into_iter()
                .map(|v| v.unwrap_or(options.default_v_min))
                .collect(),
            v_max: v_max
                .into_iter()
                .map(|v| v.unwrap_or(options.default_v_max))
                .collect(),
            limits,
            end_limits: Vec::new(),
            shunts: balanced.shunts.iter().map(|s| (s.at, s.y)).collect(),
            base_mva: base,
            v_start: None,
            angle_limits,
        },
        balanced,
    })
}
