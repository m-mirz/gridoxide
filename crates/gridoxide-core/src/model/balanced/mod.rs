//! A model as the network of a balanced analysis: one equivalent phase, in per unit.

mod build;
mod solve;

use std::collections::HashSet;

use num_complex::Complex;

use super::topology::{LegOf, PuLine, Topology};
use super::{
    DcGrid, Ends, Flow, Generator, ImbalanceSharing, Model, ModelError, Note, PowerFlow, Table,
};
use crate::network::branch_flow::Terminal;
use crate::network::half_open_branch_shunt;
use crate::network::{
    Bus, BusType, Line, RegulatingMachine, TapChanger, Transformer, ZipKind, ZipTerm,
};
use crate::network::{ShuntAdm, YBusSparse};
use crate::powerflow::outerloop::{AreaDefinition, SlackDistribution, TapRegulation};
use crate::powerflow::solver::PersistentSolver;
use crate::powerflow::{NetworkView, PowerFlowOptions};

/// What the solvers take, with where each element of the model went.
#[derive(Clone, Debug)]
pub struct BalancedNetwork {
    /// The buses of [`topology`](Self::topology), then a star point per three-winding transformer,
    /// then a fixed voltage per external grid with an impedance.
    pub buses: Vec<Bus>,
    pub lines: Vec<Line>,
    pub transformers: Vec<Transformer>,
    pub shunts: Vec<ShuntAdm>,
    pub topology: Topology,
    /// By place in [`Model::lines`]: where the flow at each end is, as a flat branch index (lines,
    /// then transformers) and the terminal. `None` at an end that is open or out of service.
    pub line_ends: Vec<[Option<(usize, Terminal)>; 2]>,
    /// By place in [`Model::transformers`].
    pub transformer_ends: Vec<[Option<(usize, Terminal)>; 2]>,
    /// By place in [`Model::transformers3`].
    pub transformer3_ends: Vec<[Option<(usize, Terminal)>; 3]>,
    /// By place in [`Model::external_grids`], for one behind an impedance.
    pub(super) grid_branch: Vec<Option<usize>>,
    /// By place in [`Model::switches`], the flat branch index of one that stays a branch.
    pub switch_branch: Vec<Option<usize>>,
    /// The generators and converters that hold a voltage, with the bus they feed in at and the one they hold.
    pub machines: Vec<RegulatingMachine>,
    /// By place in [`transformers`](Self::transformers), for those that are to hold something, or all
    /// ([`operable`](Self::operable)).
    pub changers: Vec<Option<TapChanger>>,
    /// What tap changers are to hold.
    pub regulation: Vec<TapRegulation>,
    /// The DC side, solved.
    pub dc: DcGrid,
    /// By bus, the place in [`Model::areas`] of the one it is in.
    pub area_of_bus: Vec<Option<usize>>,
    /// By area, what its converters draw for DC links to elsewhere, per unit.
    dc_export: Vec<f64>,
    /// By place in [`transformers`](Self::transformers), without the switches at their end.
    pub(super) leg_of: Vec<LegOf>,
    /// What was decided for the model where it left something open.
    pub notes: Vec<Note>,
}

pub(super) fn bus(idx: usize, kv: f64) -> Bus {
    Bus {
        idx,
        bus_type: BusType::PQ,
        voltage_mag: 1.0,
        voltage_ang: 0.0,
        p_spec: 0.0,
        q_spec: 0.0,
        q_min: f64::NEG_INFINITY,
        q_max: f64::INFINITY,
        u_rated: kv * 1e3,
        zip_terms: Vec::new(),
    }
}

/// Adds a power in per unit to what a bus feeds in.
pub(super) fn inject(bus: &mut Bus, s: Complex<f64>, kind: ZipKind) {
    match kind {
        ZipKind::ConstPower => {
            bus.p_spec += s.re;
            bus.q_spec += s.im;
        }
        kind => bus.zip_terms.push(ZipTerm { s_const: s, kind }),
    }
}

/// A line with one end open is the admittance seen from the other, and one whose ends are the same
/// bus is its shunt: the solvers take either as a line from a bus to itself.
fn line(l: &PuLine) -> (Line, [Option<Terminal>; 2]) {
    let alone = |at: usize, y: Complex<f64>| Line {
        from: at,
        to: at,
        r: 0.0,
        x: 0.0,
        b_shunt: y.im,
        g_shunt: y.re,
    };
    let open = || half_open_branch_shunt(1.0 / l.z, l.y);
    match l.ends {
        [true, true] if l.from == l.to => (alone(l.from, l.y), [Some(Terminal::From), None]),
        [true, true] => (
            Line {
                from: l.from,
                to: l.to,
                r: l.z.re,
                x: l.z.im,
                b_shunt: l.y.im,
                g_shunt: l.y.re,
            },
            [Some(Terminal::From), Some(Terminal::To)],
        ),
        [true, false] => (alone(l.from, open()), [Some(Terminal::From), None]),
        [false, _] => (alone(l.to, open()), [None, Some(Terminal::From)]),
    }
}

/// A solved power flow, also as the numbered buses of its [`BalancedNetwork`].
#[derive(Clone, Debug)]
pub struct Solved {
    pub flow: PowerFlow<f64>,
    /// With the voltages found. Where there is no supply they are zero.
    pub buses: Vec<Bus>,
    /// As tap changers left them.
    pub transformers: Vec<Transformer>,
}

impl BalancedNetwork {
    pub fn new(model: &Model) -> Result<Self, ModelError> {
        Self::retaining(model, &HashSet::new())
    }

    /// As [`new`](Self::new), but the switches with these ids do not make their two nodes one bus:
    /// they are branches of a very small reactance, so one has a flow and can be opened or closed
    /// ([`set_switch`](Self::set_switch)).
    ///
    /// One whose nodes are one bus all the same, by way of others that are merged, is no branch:
    /// its position has no influence.
    pub fn retaining(model: &Model, retained: &HashSet<&str>) -> Result<Self, ModelError> {
        let topology = Topology::retaining(model, retained)?;
        Self::build(model, topology, retained, false)
    }

    /// As [`new`](Self::new), with the positions of every tap changer, also of those that hold
    /// nothing.
    pub(super) fn with_all_taps(model: &Model, topology: Topology) -> Result<Self, ModelError> {
        Self::build(model, topology, &HashSet::new(), true)
    }

    /// As [`new`](Self::new), where the buses are known.
    pub(super) fn on(model: &Model, topology: Topology) -> Result<Self, ModelError> {
        Self::build(model, topology, &HashSet::new(), false)
    }

    /// The network for a study that switches: every switch is a branch, as with
    /// [`retaining`](Self::retaining), every tap changer has its positions, and what is open or out of
    /// service of the switches, lines and transformers is there as if it were not, so that it can be
    /// closed.
    ///
    /// With it come the flat indices of the branches that are open in `model`, at one end or at
    /// both. A solve has to take them out.
    pub fn operable(model: &Model) -> Result<(Self, Vec<usize>), ModelError> {
        fn close<T: Clone, const N: usize>(table: &mut Table<T>, ends: fn(&mut T) -> &mut Ends<N>) {
            for id in table.ids().to_vec() {
                *ends(table.get_mut(&id).expect("its own id")) = Ends::default();
            }
        }
        let mut closed = model.clone();
        close(&mut closed.lines, |l| &mut l.in_service);
        close(&mut closed.transformers, |t| &mut t.in_service);
        close(&mut closed.transformers3, |t| &mut t.in_service);
        let switches = model.switches.ids().iter().map(String::as_str).collect();
        let topology = Topology::retaining(&closed, &switches)?;
        let mut network = Self::build(&closed, topology, &switches, true)?;

        let mut open = Vec::new();
        let mut add = |ends: &[Option<(usize, Terminal)>], branch: usize| {
            open.extend(ends.get(branch).and_then(|end| end.map(|(k, _)| k)));
        };
        for ((_, l), ends) in model.lines.iter().zip(&network.line_ends) {
            if l.in_service.0.contains(&false) {
                add(ends, 0);
            }
        }
        for ((_, t), ends) in model.transformers.iter().zip(&network.transformer_ends) {
            if t.in_service.0.contains(&false) {
                add(ends, 0);
            }
        }
        for ((_, t), ends) in model.transformers3.iter().zip(&network.transformer3_ends) {
            for w in (0..3).filter(|&w| !t.in_service.0[w]) {
                add(ends, w);
            }
        }
        for (k, (_, switch)) in model.switches.iter().enumerate() {
            if let Some(branch) = network.switch_branch[k].filter(|_| switch.open) {
                network.set_switch(k, false);
                open.push(branch);
            }
        }
        open.sort_unstable();
        Ok((network, open))
    }

    /// Opens or closes a switch that stays a branch, by its place in [`Model::switches`]. Whether
    /// it is one.
    pub fn set_switch(&mut self, switch: usize, open: bool) -> bool {
        let Some(branch) = self.switch_branch[switch] else {
            return false;
        };
        let branch = &mut self.transformers[branch - self.lines.len()];
        branch.from_status = !open as u8;
        branch.to_status = !open as u8;
        true
    }

    /// What each branch is of, lines and then transformers: the element's id, and of three windings
    /// which one. A line is an external grid's where the impedance of that is one, and a transformer
    /// a switch's where that stays a branch.
    pub fn branch_ids<'a>(&self, model: &'a Model) -> Vec<(&'a str, Option<usize>)> {
        let mut ids = vec![("", None); self.lines.len()];
        for (id, ends) in model.lines.ids().iter().zip(&self.line_ends) {
            for (k, _) in ends.iter().flatten() {
                ids[*k] = (id.as_str(), None);
            }
        }
        for (id, branch) in model.external_grids.ids().iter().zip(&self.grid_branch) {
            if let Some(k) = branch {
                ids[*k] = (id.as_str(), None);
            }
        }
        ids.extend(self.leg_of.iter().map(|leg| match leg {
            LegOf::Two(k) => (model.transformers.ids()[*k].as_str(), None),
            LegOf::Three(k, w) => (model.transformers3.ids()[*k].as_str(), Some(*w)),
        }));
        let switches = model.switches.ids().iter().zip(&self.switch_branch);
        ids.extend(switches.filter_map(|(id, branch)| branch.map(|_| (id.as_str(), None))));
        ids
    }

    /// The name of each branch, as analyses by id take it: [`branch_ids`](Self::branch_ids), and a
    /// leg of a three-winding transformer `"{id} winding {w}"`, `w` from 0.
    pub fn branch_names(&self, model: &Model) -> Vec<String> {
        (self.branch_ids(model).into_iter())
            .map(|(id, leg)| match leg {
                Some(w) => format!("{id} winding {w}"),
                None => id.to_string(),
            })
            .collect()
    }

    /// The id of each bus: its node's, the first of several that switches join. A bus that is no node
    /// is named after what it belongs to: `"t star"` is the star point of the transformer `"t"`, and
    /// `"g source"` the voltage behind the impedance of the external grid `"g"`.
    pub fn bus_ids(&self, model: &Model) -> Vec<String> {
        let mut ids = vec![String::new(); self.buses.len()];
        for (id, at) in model.nodes.ids().iter().zip(&self.topology.bus_of_node) {
            if let Some(at) = at.filter(|&at| ids[at].is_empty()) {
                ids[at] = id.clone();
            }
        }
        for (id, branch) in model.external_grids.ids().iter().zip(&self.grid_branch) {
            if let Some(branch) = branch {
                ids[self.lines[*branch].from] = format!("{id} source");
            }
        }
        for (leg, transformer) in self.leg_of.iter().zip(&self.transformers) {
            if let LegOf::Three(k, _) = leg {
                ids[transformer.from] = format!("{} star", model.transformers3.ids()[*k]);
            }
        }
        ids
    }

    /// Per bus, the reactive power fed in by what does not hold a voltage, per unit.
    pub fn nonregulating_q(&self) -> Vec<f64> {
        let mut q: Vec<f64> = self.buses.iter().map(|b| b.q_spec).collect();
        for machine in &self.machines {
            q[machine.at_bus] -= machine.q_scheduled;
        }
        q
    }

    /// [`Model::slack_distribution`].
    pub(super) fn slack_distribution(
        &self,
        model: &Model,
        sharing: ImbalanceSharing,
    ) -> Result<Option<SlackDistribution>, ModelError> {
        match sharing {
            ImbalanceSharing::Reference => Ok(None),
            ImbalanceSharing::Equal => Ok(Some(SlackDistribution::uniform(&self.buses))),
            ImbalanceSharing::Capability => {
                let mut weights = vec![0.0; self.buses.len()];
                for (id, g) in model.generators.iter() {
                    let at = self.topology.bus(model, "generator", id, &g.node)?;
                    if let Some(at) = at.filter(|_| g.in_service) {
                        weights[at] += capability(g);
                    }
                }
                if weights.iter().all(|w| *w == 0.0) {
                    return Err(ModelError::Missing {
                        what: "sharing the imbalance by capability needs p_max, which is",
                        elements: vec!["every generator in service that participates".into()],
                    });
                }
                Ok(Some(SlackDistribution::from_weights(weights)))
            }
        }
    }

    /// [`Model::area_interchange`].
    pub(super) fn area_definition(&self, model: &Model) -> Result<AreaDefinition, ModelError> {
        let base = model.base_mva;
        if !model.areas.iter().any(|(_, a)| a.export.is_some()) {
            return Err(ModelError::Missing {
                what: "holding areas to a schedule needs what they are to export, which is",
                elements: match model.areas.ids() {
                    [] => vec!["the model, which has no areas".into()],
                    ids => ids.iter().map(|id| format!("area \"{id}\"")).collect(),
                },
            });
        }
        // One without a schedule keeps its generators as they are. With the angle reference in it,
        // they take up what is left to balance.
        let mut moves: Vec<bool> = model
            .areas
            .iter()
            .map(|(_, a)| a.export.is_some())
            .collect();
        for (bus, area) in self.buses.iter().zip(&self.area_of_bus) {
            if let Some(area) = area.filter(|_| bus.bus_type == BusType::Slack) {
                moves[area] = true;
            }
        }
        let mut targets = Vec::with_capacity(moves.len());
        for ((id, area), dc) in model.areas.iter().zip(&self.dc_export) {
            let export = area.export.unwrap_or(0.0);
            if !export.is_finite() {
                return Err(ModelError::Invalid(format!(
                    "area \"{id}\": it is to export {export} MW"
                )));
            }
            targets.push(export / base - dc);
        }
        let mut factors = vec![0.0; self.buses.len()];
        for (id, g) in model.generators.iter() {
            let at = self.topology.bus(model, "generator", id, &g.node)?;
            let Some(at) = at.filter(|_| dispatched(g)) else {
                continue;
            };
            if self.area_of_bus[at].is_some_and(|area| moves[area]) {
                factors[at] += g.p.total();
            }
        }
        Ok(AreaDefinition {
            of_bus: self.area_of_bus.clone(),
            targets,
            factors,
            // Above what the inner solves leave open at their default tolerance.
            tolerance: 1e-5,
            max_outer_iter: 60,
        })
    }

    /// What each generator feeds in beyond its set-point, per unit, after an outer loop moved
    /// the buses' active power by `shift`: by their `weight`, or alike where none has any. What a
    /// bus without one has is left in `shift`.
    fn shared(
        &self,
        model: &Model,
        shift: &mut [f64],
        weight: impl Fn(&Generator) -> f64,
    ) -> Result<Vec<f64>, ModelError> {
        let mut extra = vec![0.0; model.generators.len()];
        let mut at_bus: Vec<Vec<(usize, f64)>> = vec![Vec::new(); shift.len()];
        for (k, (id, g)) in model.generators.iter().enumerate() {
            let at = self.topology.bus(model, "generator", id, &g.node)?;
            if let Some(at) = at.filter(|&at| g.in_service && shift[at] != 0.0) {
                at_bus[at].push((k, weight(g)));
            }
        }
        for (shift, generators) in shift.iter_mut().zip(at_bus) {
            let total: f64 = generators.iter().map(|g| g.1).sum();
            for &(k, p) in &generators {
                extra[k] = *shift
                    * if total > 0.0 {
                        p / total
                    } else {
                        1.0 / generators.len() as f64
                    };
            }
            if !generators.is_empty() {
                *shift = 0.0;
            }
        }
        Ok(extra)
    }

    /// The bus whose voltage the `k`th external grid holds, if it is in service: that of its node, or
    /// the one behind its impedance.
    pub fn external_grid_bus(&self, model: &Model, k: usize) -> Option<usize> {
        let (_, grid) = model.external_grids.iter().nth(k)?;
        match self.grid_branch[k] {
            Some(branch) => Some(self.lines[branch].from),
            None => {
                let at = self.topology.bus_of_node[model.nodes.position(&grid.node)?];
                at.filter(|_| grid.in_service)
            }
        }
    }

    /// What connects the buses, as the solvers take it.
    pub fn view(&self) -> NetworkView<'_> {
        NetworkView {
            lines: &self.lines,
            transformers: &self.transformers,
            shunts: &self.shunts,
            changers: &self.changers,
            regulation: &self.regulation,
            machines: &self.machines,
        }
    }

    /// The admittance matrix.
    pub fn ybus(&self) -> YBusSparse {
        self.view().ybus(self.buses.len())
    }

    /// Solves the power flow. `model` is the one the network was made from, unchanged.
    pub fn solve(&self, model: &Model, options: PowerFlowOptions) -> Result<Solved, ModelError> {
        let mut solver = PersistentSolver::new(options.backend);
        self.solve_on(model, &self.ybus(), &mut solver, options)
    }
}

/// Whether an area may move a generator: one that feeds in a set power.
fn dispatched(g: &Generator) -> bool {
    g.in_service && g.kind == ZipKind::ConstPower && g.p.total() > 0.0
}

/// How much a generator can be asked for, MW.
pub(super) fn capability(g: &Generator) -> f64 {
    let p_max = g
        .p_max
        .filter(|p| g.participates && *p > 0.0 && p.is_finite());
    p_max.unwrap_or(0.0)
}

pub(super) fn ends_of<E, T: Copy, const N: usize>(
    table: &Table<E>,
    ends: &[[Option<(usize, Terminal)>; N]],
    flow: impl Fn(Option<(usize, Terminal)>) -> Flow<T>,
) -> Table<[Flow<T>; N]> {
    Table::per(table, |(at, _)| Some(ends[at].map(&flow)))
}

pub(super) fn check_power(kind: &str, id: &str, s: Complex<f64>) -> Result<(), ModelError> {
    if s.is_finite() {
        Ok(())
    } else {
        Err(ModelError::Invalid(format!(
            "{kind} \"{id}\": its power is not a value"
        )))
    }
}
