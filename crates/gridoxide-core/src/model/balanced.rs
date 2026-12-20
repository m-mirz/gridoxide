//! A model as the network of a balanced analysis: one equivalent phase, in per unit.

use std::collections::{HashMap, HashSet};

use num_complex::Complex;

use super::reuse::ybus_of;
use super::topology::{Branches, LegOf, PuLine, Topology, grid_impedance};
use super::{
    ConverterFlow, DcGrid, Ends, Flow, Generator, ImbalanceSharing, Model, ModelError, PowerFlow,
    Switch, Table, TapControl, TapResult, Voltage,
};
use crate::branch_flow::{Terminal, branch_params, bus_voltages, terminal_flow};
use crate::network::{ShuntAdm, YBusSparse, build_ybus, without_supply};
use crate::network::{effective_injection, half_open_branch_shunt};
use crate::network::{power_injections, stamp_shunts};
use crate::outerloop::{
    AreaDefinition, AreaInterchange, RegulationMode, SlackDistribution, TapRegulation,
};
use crate::solver::{IslandStatus, PersistentSolver, SolveStatus};
use crate::switches::switch_admittance;
use crate::topology::UnionFind;
use crate::types::{
    Bus, BusType, Line, RegulatingMachine, TapChanger, Transformer, ZipKind, ZipTerm,
};
use crate::{
    PowerFlowMethod, PowerFlowOptions, RemoteControlData, TapData, initialize_newton,
    newton_with_loops, run_power_flow_with_remote,
};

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
    leg_of: Vec<LegOf>,
    /// What was decided for the model where it left something open.
    pub notes: Vec<String>,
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
        fn close<T, const N: usize>(table: &mut Table<T>, ends: fn(&mut T) -> &mut Ends<N>) {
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

    fn build(
        model: &Model,
        topology: Topology,
        retained: &HashSet<&str>,
        all_taps: bool,
    ) -> Result<Self, ModelError> {
        if let Some(id) = retained.iter().find(|id| !model.switches.contains(id)) {
            return Err(ModelError::Invalid(format!("there is no switch \"{id}\"")));
        }
        let branches = Branches::new(model, &topology, all_taps)?;
        let base = model.base_mva;
        let mut notes = topology.notes.clone();
        let dc = DcGrid::new(model)?;
        notes.extend(dc.notes.iter().cloned());

        let mut buses: Vec<Bus> = topology
            .kv
            .iter()
            .chain(&branches.stars)
            .enumerate()
            .map(|(i, &kv)| bus(i, kv))
            .collect();

        for (id, load) in model.loads.iter() {
            let at = topology.bus(model, "load", id, &load.node)?;
            let s = Complex::new(load.p.total(), load.q.total()) / base;
            check_power("load", id, s)?;
            if let Some(at) = at.filter(|_| load.in_service) {
                inject(&mut buses[at], -s, load.kind);
            }
        }

        // What holds each bus's voltage: the set-point in per unit, and the limits of the reactive
        // power of those that hold it.
        struct Held {
            voltage: f64,
            q: f64,
            q_min: f64,
            q_max: f64,
            by_generator: bool,
        }
        let mut held: Vec<Option<Held>> = (0..topology.kv.len()).map(|_| None).collect();
        let mut machines = Vec::new();
        let mut fixed_by_grid = HashSet::new();
        for (id, grid) in model.external_grids.iter() {
            if grid.in_service && grid_impedance(id, grid, base)?.is_none() {
                fixed_by_grid.extend(topology.bus(model, "external grid", id, &grid.node)?);
            }
        }
        // By bus, what a generator there that holds the voltage of another one starts with.
        let mut holds_elsewhere: HashMap<usize, f64> = HashMap::new();
        for (id, g) in model.generators.iter() {
            let at = topology.bus(model, "generator", id, &g.node)?;
            let s = Complex::new(g.p.total(), g.q.total()) / base;
            check_power("generator", id, s)?;
            let Some(at) = at.filter(|_| g.in_service) else {
                continue;
            };
            inject(&mut buses[at], s, g.kind);
            let Some(kv) = g.voltage else { continue };
            if !(kv > 0.0 && kv.is_finite()) {
                return Err(ModelError::Invalid(format!(
                    "generator \"{id}\": it holds {kv} kV"
                )));
            }
            if g.kind != ZipKind::ConstPower {
                return Err(ModelError::Invalid(format!(
                    "generator \"{id}\": it holds a voltage, so its power cannot follow it"
                )));
            }
            let holds = g.voltage_node.as_ref().unwrap_or(&g.node);
            let Some(bus) = topology.bus(model, "generator", id, holds)? else {
                notes.push(format!(
                    "generator \"{id}\" holds the voltage of node \"{holds}\", which is out of \
                     service: it feeds in its stated reactive power"
                ));
                continue;
            };
            if bus != at && fixed_by_grid.contains(&at) {
                notes.push(format!(
                    "generator \"{id}\" is to hold the voltage of node \"{holds}\", but an external \
                     grid fixes that of its own: it feeds in its stated reactive power"
                ));
                continue;
            }
            let voltage = kv / topology.kv[bus];
            if bus != at {
                holds_elsewhere.entry(at).or_insert(voltage);
            }
            let (q_min, q_max) = (
                g.q_min.map_or(f64::NEG_INFINITY, |q| q / base),
                g.q_max.map_or(f64::INFINITY, |q| q / base),
            );
            machines.push(RegulatingMachine {
                id: id.to_string(),
                at_bus: at,
                controls_bus: bus,
                target_pu: voltage,
                q_min,
                q_max,
                q_scheduled: s.im,
                key: None,
            });
            let here = held[bus].get_or_insert(Held {
                voltage,
                q: 0.0,
                q_min: 0.0,
                q_max: 0.0,
                by_generator: true,
            });
            if here.voltage != voltage {
                notes.push(format!(
                    "generators hold different voltages at node \"{holds}\"; that of \"{id}\" is taken"
                ));
            }
            here.voltage = voltage;
            if bus == at {
                here.q += s.im;
            }
            here.q_min += q_min;
            here.q_max += q_max;
        }
        for ((id, c), point) in model.converters.iter().zip(&dc.converters) {
            let at = topology.bus(model, "converter", id, &c.node)?;
            let holds = c.voltage_node.as_ref().unwrap_or(&c.node);
            let bus = topology.bus(model, "converter", id, holds)?;
            let (Some(at), Some(point)) = (at, point) else {
                continue;
            };
            let s = -Complex::new(point.p, point.q) / base;
            check_power("converter", id, s)?;
            inject(&mut buses[at], s, ZipKind::ConstPower);
            let Some(kv) = c.voltage.filter(|_| point.runs) else {
                continue;
            };
            if !(kv > 0.0 && kv.is_finite()) {
                return Err(ModelError::Invalid(format!(
                    "converter \"{id}\": it holds {kv} kV"
                )));
            }
            let Some(bus) = bus else {
                notes.push(format!(
                    "converter \"{id}\" holds the voltage of node \"{holds}\", which is out of \
                     service: it draws its stated reactive power"
                ));
                continue;
            };
            // It draws what a generator feeds in.
            let (q_min, q_max) = (
                c.q_max.map_or(f64::NEG_INFINITY, |q| -q / base),
                c.q_min.map_or(f64::INFINITY, |q| -q / base),
            );
            let voltage = kv / topology.kv[bus];
            let here = held[bus].get_or_insert(Held {
                voltage,
                q: 0.0,
                q_min: 0.0,
                q_max: 0.0,
                by_generator: false,
            });
            if here.voltage != voltage {
                notes.push(format!(
                    "converter \"{id}\" is to hold another voltage at node \"{holds}\" than what \
                     holds it already, which is kept"
                ));
            }
            machines.push(RegulatingMachine {
                id: id.to_string(),
                at_bus: at,
                controls_bus: bus,
                target_pu: here.voltage,
                q_min,
                q_max,
                q_scheduled: s.im,
                key: None,
            });
            if bus == at {
                here.q += s.im;
            }
            here.q_min += q_min;
            here.q_max += q_max;
        }
        // A converter moves the power its DC side gives it, so it cannot balance the grid.
        let generates = |bus: usize| {
            held.get(bus)
                .is_some_and(|h| h.as_ref().is_some_and(|h| h.by_generator))
        };
        for (bus, held) in buses.iter_mut().zip(&held) {
            if let Some(held) = held {
                bus.bus_type = BusType::PV;
                bus.voltage_mag = held.voltage;
                bus.q_min = held.q_min;
                bus.q_max = held.q_max;
                // The limits are the machines'; the bus's net injection has the rest in it too.
                bus.limit_net_of(bus.q_spec - held.q);
            }
        }

        // What holds a reference may be at another node of the same busbar, with a closed switch
        // between them that stays a branch.
        let mut across = UnionFind::new(topology.kv.len());
        let closed = |(id, s): &(&str, &Switch)| !s.open && retained.contains(id);
        for (id, switch) in model.switches.iter().filter(closed) {
            let from = topology.bus(model, "switch", id, &switch.from)?;
            let to = topology.bus(model, "switch", id, &switch.to)?;
            if let (Some(from), Some(to)) = (from, to) {
                across.union(from, to);
            }
        }
        let mut unheld = Vec::new();
        for ((id, node), at) in model.nodes.iter().zip(&topology.bus_of_node) {
            let (Some(angle), &Some(at)) = (node.reference, at) else {
                continue;
            };
            let holds = |bus: usize| generates(bus) || holds_elsewhere.contains_key(&bus);
            let busbar = across.find(at);
            let at = match holds(at) {
                true => at,
                false => (0..topology.kv.len())
                    .find(|&bus| holds(bus) && across.find(bus) == busbar)
                    .unwrap_or(at),
            };
            if !generates(at) {
                let Some(voltage) = holds_elsewhere.get(&at) else {
                    unheld.push(id);
                    continue;
                };
                buses[at].voltage_mag = *voltage;
            }
            buses[at].bus_type = BusType::Slack;
            buses[at].voltage_ang = angle.to_radians();
        }

        let (mut lines, mut line_ends) = (Vec::new(), vec![[None; 2]; model.lines.len()]);
        for l in &branches.lines {
            let (solved, ends) = line(l);
            line_ends[l.line] = ends.map(|end| end.map(|end| (lines.len(), end)));
            lines.push(solved);
        }

        let mut grid_branch = vec![None; model.external_grids.len()];
        let mut ideal = vec![false; topology.kv.len()];
        for (k, (id, grid)) in model.external_grids.iter().enumerate() {
            let at = topology.bus(model, "external grid", id, &grid.node)?;
            let z = grid_impedance(id, grid, base)?;
            let Some(at) = at.filter(|_| grid.in_service) else {
                continue;
            };
            let fixed = match z {
                None if std::mem::replace(&mut ideal[at], true) => {
                    return Err(ModelError::Invalid(format!(
                        "external grid \"{id}\": another one holds the voltage of its node"
                    )));
                }
                None => at,
                Some(z) => {
                    let virtual_bus = buses.len();
                    buses.push(bus(virtual_bus, topology.kv[at]));
                    grid_branch[k] = Some(lines.len());
                    lines.push(Line {
                        from: virtual_bus,
                        to: at,
                        r: z.re,
                        x: z.im,
                        b_shunt: 0.0,
                        g_shunt: 0.0,
                    });
                    virtual_bus
                }
            };
            buses[fixed].bus_type = BusType::Slack;
            buses[fixed].voltage_mag = grid.voltage / topology.kv[at];
            buses[fixed].voltage_ang = grid.angle.to_radians();
        }

        if !buses.iter().any(|b| b.bus_type == BusType::Slack)
            && let Some(first) = buses
                .iter()
                .position(|b| b.bus_type == BusType::PV && generates(b.idx))
        {
            buses[first].bus_type = BusType::Slack;
            let of_node = topology.bus_of_node.iter().position(|b| *b == Some(first));
            notes.push(format!(
                "no angle reference holds its voltage; node \"{}\", the first where a generator \
                 does, is taken",
                model.nodes.ids()[of_node.expect("a bus has a node")]
            ));
        }
        // Where a reference has a source of its own, nothing says how that and a machine at another
        // bus share the reactive power it takes to hold it.
        let mut supplied = fixed_by_grid.clone();
        supplied.extend(
            (machines.iter())
                .filter(|m: &&RegulatingMachine| m.at_bus == m.controls_bus)
                .map(|m| m.at_bus),
        );
        machines.retain(|m: &RegulatingMachine| {
            let holds = !supplied.contains(&m.controls_bus)
                || m.at_bus == m.controls_bus
                || buses[m.controls_bus].bus_type != BusType::Slack;
            if !holds {
                let kind = match model.generators.contains(&m.id) {
                    true => "generator",
                    false => "converter",
                };
                notes.push(format!(
                    "{kind} \"{}\" is to hold the voltage of the angle reference from another \
                     bus, but that has a source of its own: it feeds in its stated reactive power",
                    m.id
                ));
            }
            holds
        });
        for id in unheld {
            notes.push(format!(
                "node \"{id}\" is an angle reference, but no generator in service holds its voltage"
            ));
        }

        let mut transformers = Vec::with_capacity(branches.legs.len());
        let mut transformer_ends = vec![[None; 2]; model.transformers.len()];
        let mut transformer3_ends = vec![[None; 3]; model.transformers3.len()];
        let mut changers = Vec::with_capacity(branches.legs.len());
        let mut leg_of = Vec::with_capacity(branches.legs.len());
        for leg in branches.legs {
            leg_of.push(leg.of);
            changers.push(leg.changer);
            let flat = lines.len() + transformers.len();
            match leg.of {
                LegOf::Two(k) => {
                    transformer_ends[k] = [
                        leg.ends[0].then_some((flat, Terminal::From)),
                        leg.ends[1].then_some((flat, Terminal::To)),
                    ]
                }
                LegOf::Three(k, w) => {
                    transformer3_ends[k][w] = leg.ends[1].then_some((flat, Terminal::To))
                }
            }
            transformers.push(Transformer {
                from: leg.from,
                to: leg.to,
                from_status: leg.ends[0] as u8,
                to_status: leg.ends[1] as u8,
                y_series: leg.y_series,
                y_shunt: leg.y_shunt,
                tap: leg.tap,
            });
        }

        let mut switch_branch = vec![None; model.switches.len()];
        for (k, (id, switch)) in model.switches.iter().enumerate() {
            if !retained.contains(id) {
                continue;
            }
            let from = topology.bus(model, "switch", id, &switch.from)?;
            let to = topology.bus(model, "switch", id, &switch.to)?;
            let (Some(from), Some(to)) = (from, to) else {
                continue;
            };
            if from == to {
                continue;
            }
            switch_branch[k] = Some(lines.len() + transformers.len());
            changers.push(None);
            transformers.push(Transformer {
                from,
                to,
                from_status: !switch.open as u8,
                to_status: !switch.open as u8,
                y_series: switch_admittance(),
                y_shunt: Complex::new(0.0, 0.0),
                tap: Complex::new(1.0, 0.0),
            });
        }

        let mut regulation = Vec::new();
        for (transformer, (of, changer)) in leg_of.iter().zip(&changers).enumerate() {
            let (id, tap) = of.changer(model);
            let control = tap.and_then(|t| t.control.as_ref());
            let (Some(_), Some(control)) = (changer, control.filter(|c| c.enabled())) else {
                continue;
            };
            let (controlled_bus, mode, target, deadband) = match control {
                TapControl::Voltage {
                    node,
                    target,
                    deadband,
                    ..
                } => {
                    let Some(bus) = topology.bus(model, "transformer", id, node)? else {
                        notes.push(format!(
                            "transformer \"{id}\" holds the voltage of node \"{node}\", which is \
                             out of service: its tap changer stays at its position"
                        ));
                        continue;
                    };
                    let kv = topology.kv[bus];
                    (bus, RegulationMode::Voltage, target / kv, deadband / kv)
                }
                TapControl::ActivePower {
                    branch,
                    end,
                    target,
                    deadband,
                    ..
                } => {
                    let ends = if let Some(k) = model.lines.position(branch) {
                        line_ends[k].as_slice()
                    } else if let Some(k) = model.transformers.position(branch) {
                        transformer_ends[k].as_slice()
                    } else if let Some(k) = model.transformers3.position(branch) {
                        transformer3_ends[k].as_slice()
                    } else {
                        return Err(ModelError::Invalid(format!(
                            "transformer \"{id}\": there is no line or transformer \"{branch}\", \
                             whose power its tap changer holds"
                        )));
                    };
                    let Some(end) = ends.get(*end) else {
                        return Err(ModelError::Invalid(format!(
                            "transformer \"{id}\": \"{branch}\", whose power its tap changer \
                             holds, has no end {end}, counted from 0"
                        )));
                    };
                    let Some((branch, terminal)) = *end else {
                        notes.push(format!(
                            "transformer \"{id}\" holds the power into \"{branch}\", which is \
                             open there: its tap changer stays at its position"
                        ));
                        continue;
                    };
                    let mode = RegulationMode::ActivePower { branch, terminal };
                    (0, mode, target / base, deadband / base)
                }
            };
            let possible = match mode {
                RegulationMode::Voltage => target > 0.0 && target.is_finite(),
                RegulationMode::ActivePower { .. } => target.is_finite(),
            };
            if !(possible && deadband >= 0.0 && deadband.is_finite()) {
                return Err(ModelError::Invalid(format!(
                    "transformer \"{id}\": the target or the deadband of its tap changer is not a \
                     value it can hold"
                )));
            }
            regulation.push(TapRegulation {
                transformer,
                controlled_bus,
                mode,
                target,
                deadband,
                enabled: true,
                id: id.to_string(),
            });
        }

        let mut shunts = Vec::with_capacity(model.shunts.len());
        for (id, shunt) in model.shunts.iter() {
            let at = topology.bus(model, "shunt", id, &shunt.node)?;
            if let Some(at) = at.filter(|_| shunt.in_service) {
                let kv = topology.kv[at];
                let y = Complex::new(shunt.g, shunt.b) * (kv * kv / base);
                check_power("shunt", id, y)?;
                shunts.push(ShuntAdm { at, y });
            }
        }

        let mut area_of_bus = vec![None; buses.len()];
        for ((id, node), at) in model.nodes.iter().zip(&topology.bus_of_node) {
            let Some(name) = &node.area else { continue };
            let Some(area) = model.areas.position(name) else {
                return Err(ModelError::Invalid(format!(
                    "node \"{id}\": there is no area \"{name}\""
                )));
            };
            let &Some(at) = at else { continue };
            let here: &mut Option<usize> = &mut area_of_bus[at];
            if here.is_some_and(|other| other != area) {
                notes.push(format!(
                    "node \"{id}\" is joined to one of another area, and counts as of that one"
                ));
            }
            here.get_or_insert(area);
        }
        // A star point is where its first winding is, and what is behind an external grid's
        // impedance where the grid is: neither is a way out of an area.
        for (t, leg) in transformers.iter().zip(&leg_of) {
            if matches!(leg, LegOf::Three(..)) && area_of_bus[t.from].is_none() {
                area_of_bus[t.from] = area_of_bus[t.to];
            }
        }
        for &branch in grid_branch.iter().flatten() {
            let line: &Line = &lines[branch];
            area_of_bus[line.from] = area_of_bus[line.to];
        }
        let mut dc_export = vec![0.0; model.areas.len()];
        if !model.areas.is_empty() {
            let mut ends = Vec::new();
            for (k, (id, c)) in model.converters.iter().enumerate() {
                if let (Some(at), Some(point)) = (
                    topology.bus(model, "converter", id, &c.node)?,
                    &dc.converters[k],
                ) {
                    ends.push((dc.links[k], area_of_bus[at], point.p / base));
                }
            }
            for &(link, area, p) in &ends {
                let leaves = ends.iter().any(|e| e.0 == link && e.1 != area);
                if let Some(area) = area.filter(|_| leaves) {
                    dc_export[area] += p;
                }
            }
        }

        Ok(Self {
            buses,
            lines,
            transformers,
            shunts,
            topology,
            line_ends,
            transformer_ends,
            transformer3_ends,
            grid_branch,
            switch_branch,
            machines,
            changers,
            regulation,
            dc,
            area_of_bus,
            dc_export,
            leg_of,
            notes,
        })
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

    /// Solves the power flow. `model` is the one the network was made from, unchanged.
    pub fn solve(&self, model: &Model, options: PowerFlowOptions) -> Result<Solved, ModelError> {
        let mut solver = PersistentSolver::new(options.backend);
        self.solve_on(model, &ybus_of(self), &mut solver, options)
    }

    /// [`solve`](Self::solve) with the network's admittance matrix and a solver that may have
    /// solved it before, or one with the same pattern.
    pub(super) fn solve_on(
        &self,
        model: &Model,
        ybus: &YBusSparse,
        solver: &mut PersistentSolver,
        mut options: PowerFlowOptions,
    ) -> Result<Solved, ModelError> {
        options.control_remote_voltage |= self.machines.iter().any(|m| m.at_bus != m.controls_bus);
        let mut start = self.buses.clone();
        without_supply(&mut start, ybus);
        let taps = TapData {
            changers: &self.changers,
            regulation: &self.regulation,
        };
        let remote = RemoteControlData {
            machines: &self.machines,
        };
        let (lines, transformers, shunts) = (&self.lines, &self.transformers, &self.shunts);
        let report = if options.method != PowerFlowMethod::NewtonRaphson {
            run_power_flow_with_remote(start, lines, transformers, shunts, taps, remote, options)
        } else {
            initialize_newton(
                &mut start,
                lines,
                transformers,
                ybus,
                options.init,
                options.dc,
            );
            let run = |solver: &mut PersistentSolver, start| {
                newton_with_loops(
                    solver,
                    start,
                    lines,
                    transformers,
                    shunts,
                    taps,
                    remote,
                    ybus,
                    options.clone(),
                )
            };
            let reused = solver.is_analyzed();
            let mut report = run(solver, start.clone());
            // A kept factorization has the pivots of other values. Whether there is a solution must
            // not depend on them.
            if reused && !report.settled() {
                solver.reset();
                report = run(solver, start);
            }
            if options.control_taps {
                // The solver has the admittances of the positions found.
                solver.invalidate_admittances();
            }
            report
        };
        let buses = &report.buses;
        let base = model.base_mva;

        let mut supplied = vec![true; buses.len()];
        for island in &report.islands {
            if island.status == IslandStatus::NoReferenceBus {
                for &i in &island.bus_indices {
                    supplied[i] = false;
                }
            }
        }
        let mut voltages = Table::default();
        for ((id, node), at) in model.nodes.iter().zip(&self.topology.bus_of_node) {
            if let Some(at) = at.filter(|&at| supplied[at]) {
                voltages.insert(
                    id,
                    Voltage {
                        pu: buses[at].voltage_mag * (self.topology.kv[at] / node.kv),
                        kv: buses[at].voltage_mag * self.topology.kv[at],
                        angle: buses[at].voltage_ang.to_degrees(),
                    },
                );
            }
        }

        let outer = report.outer.as_ref();
        // Where tap changers moved, the flows are those of the network as they left it.
        let moved = outer.map(|o| &o.transformers).filter(|t| !t.is_empty());
        let transformers = moved.unwrap_or(&self.transformers);
        let restamped = moved.map(|transformers| {
            let mut ybus = build_ybus(self.buses.len(), &self.lines, transformers);
            stamp_shunts(&mut ybus, &self.shunts);
            ybus.finish()
        });
        let ybus = restamped.as_ref().unwrap_or(ybus);
        let mut controllers: Vec<_> = outer.into_iter().flat_map(|o| &o.taps).collect();
        controllers.sort_by_key(|c| c.transformer);
        let taps = (controllers.into_iter())
            .map(|c| {
                let (id, tap) = self.leg_of[c.transformer].changer(model);
                TapResult {
                    transformer: id.to_string(),
                    winding: tap.map_or(0, |t| t.winding),
                    before: c.initial_position,
                    position: c.final_position,
                    outcome: c.outcome,
                }
            })
            .collect();

        let params = branch_params(&self.lines, transformers);
        let v = bus_voltages(buses);
        let flow = |end: Option<(usize, Terminal)>| {
            let (p, q) = end.map_or((0.0, 0.0), |(k, t)| terminal_flow(&params[k], t, &v));
            Flow {
                p: p * base,
                q: q * base,
            }
        };

        // What the solve found the buses to feed in beyond what the model says they do: the output
        // of whatever balances the bus.
        let (p, q) = power_injections(buses, ybus);
        let outer_shift = outer.and_then(|o| match (&o.area, &o.slack) {
            (Some(area), _) => Some(&area.shift),
            (_, slack) => slack.as_ref().map(|s| &s.shift),
        });
        let moved_by = outer_shift.filter(|s| s.len() == buses.len());
        let mut left = moved_by.cloned().unwrap_or(vec![0.0; buses.len()]);
        let by_area = outer.is_some_and(|o| o.area.is_some());
        let extra = self.shared(model, &mut left, |g| match by_area {
            true if dispatched(g) => g.p.total(),
            true => 0.0,
            false => capability(g),
        })?;
        let rest: Vec<Complex<f64>> = self
            .buses
            .iter()
            .enumerate()
            .map(|(i, stated)| {
                let stated = Bus {
                    voltage_mag: buses[i].voltage_mag,
                    ..stated.clone()
                };
                let (p_stated, q_stated) = effective_injection(&stated);
                let shared = moved_by.map_or(0.0, |s| s[i]) - left[i];
                Complex::new(p[i] - p_stated - shared, q[i] - q_stated) * base
            })
            .collect();

        let mut external_grids = Table::default();
        let mut by_grid = vec![false; buses.len()];
        for (k, (id, grid)) in model.external_grids.iter().enumerate() {
            let at = self.topology.bus(model, "external grid", id, &grid.node)?;
            let Some(at) = at.filter(|_| grid.in_service) else {
                continue;
            };
            let feeds = match self.grid_branch[k] {
                Some(branch) => {
                    let into = flow(Some((branch, Terminal::To)));
                    Flow {
                        p: -into.p,
                        q: -into.q,
                    }
                }
                None => {
                    by_grid[at] = true;
                    Flow {
                        p: rest[at].re,
                        q: rest[at].im,
                    }
                }
            };
            external_grids.insert(id, feeds);
        }

        let (generators, converters) =
            self.outputs(model, buses, &supplied, &by_grid, &rest, &extra)?;
        let mut notes = self.notes.clone();
        for ((id, g), extra) in model.generators.iter().zip(&extra) {
            let Some(p) = generators.get(id).map(|f| f.p).filter(|_| *extra != 0.0) else {
                continue;
            };
            // Beyond by more than the tolerance it was found to.
            let beyond =
                |limit: Option<f64>, sign: f64| limit.filter(|limit| sign * (p - limit) > 1e-3);
            if let Some(limit) = beyond(g.p_max, 1.0).or(beyond(g.p_min, -1.0)) {
                notes.push(format!(
                    "generator \"{id}\" feeds in {p:.1} MW to balance the grid, past its limit of \
                     {limit} MW"
                ));
            }
        }
        let mut areas = Table::default();
        let ac_export = AreaInterchange::measure(
            buses,
            &self.lines,
            transformers,
            &self.area_of_bus,
            model.areas.len(),
        );
        for ((id, ac), dc) in model.areas.ids().iter().zip(ac_export).zip(&self.dc_export) {
            areas.insert(id, (ac + dc) * base);
        }
        if let Some(report) = outer.and_then(|o| o.area.as_ref()) {
            for &(area, _) in &report.unbalanced {
                notes.push(match model.areas.ids().get(area) {
                    Some(id) => format!(
                        "area \"{id}\" does not hold its export: no generator in it has an output to \
                         change"
                    ),
                    None => "the angle reference is in no area, and takes up what the areas leave"
                        .to_string(),
                });
            }
            if !report.converged {
                notes.push(format!(
                    "the areas do not reach their exports in {} passes",
                    report.outer_iterations
                ));
            }
            if let Some((id, area)) = report.dependent.and_then(|k| model.areas.iter().nth(k))
                && let Some(scheduled) = area.export
            {
                notes.push(format!(
                    "area \"{id}\" has the angle reference, so its export follows from the others' \
                     and the losses: {:.1} MW, where {scheduled} MW are scheduled",
                    areas.get(id).expect("just inserted")
                ));
            }
        }
        for (id, _) in converters.iter().filter(|(_, c)| c.p != 0.0) {
            if !voltages.contains(&model.converters.get(id).expect("its id").node) {
                notes.push(format!(
                    "converter \"{id}\" is at a node without supply, and its DC side is solved as \
                     if it had one"
                ));
            }
        }

        let transformers = transformers.to_vec();
        let flow = PowerFlow {
            converged: report.stats.status == SolveStatus::Converged,
            iterations: (outer.and_then(|o| o.report.as_ref()))
                .map_or(report.stats.iterations(), |r| r.newton_iterations),
            voltages,
            lines: ends_of(&model.lines, &self.line_ends, flow),
            transformers: ends_of(&model.transformers, &self.transformer_ends, flow),
            transformers3: ends_of(&model.transformers3, &self.transformer3_ends, flow),
            generators,
            external_grids,
            converters,
            dc_voltages: self.dc.voltages(model),
            dc_lines: self.dc.currents(model),
            areas,
            taps,
            notes,
        };
        Ok(Solved {
            flow,
            buses: report.buses,
            transformers,
        })
    }

    /// What each generator in service feeds in, and each converter draws. Those that hold a voltage
    /// share their bus's reactive power by their ranges, and the first generator at the reference
    /// takes up the active power that balances the grid: MATPOWER's rules.
    #[allow(clippy::type_complexity)]
    fn outputs(
        &self,
        model: &Model,
        buses: &[Bus],
        supplied: &[bool],
        by_grid: &[bool],
        rest: &[Complex<f64>],
        extra: &[f64],
    ) -> Result<(Table<Flow<f64>>, Table<ConverterFlow<f64>>), ModelError> {
        let base = model.base_mva;
        let mut output = Table::default();
        let mut converters = self.dc.flows(model, |p| p);
        // Generators come first, so one is the first of a group if the group has any.
        struct Holding {
            id: String,
            converter: bool,
            q: f64,
            low: f64,
            high: f64,
        }
        let mut holding: Vec<Vec<Holding>> = (0..buses.len()).map(|_| Vec::new()).collect();
        for ((id, g), extra) in model.generators.iter().zip(extra) {
            let at = self.topology.bus(model, "generator", id, &g.node)?;
            let Some(at) = at.filter(|&at| g.in_service && supplied[at]) else {
                continue;
            };
            let follows = g.kind.follows(buses[at].voltage_mag);
            let own = Flow {
                p: g.p.total() * follows + extra * base,
                q: g.q.total() * follows,
            };
            if g.voltage.is_some() && !by_grid[at] {
                let (low, high) = (
                    g.q_min.unwrap_or(f64::NEG_INFINITY),
                    g.q_max.unwrap_or(f64::INFINITY),
                );
                holding[at].push(Holding {
                    id: id.to_string(),
                    converter: false,
                    q: own.q,
                    low,
                    high,
                });
            }
            output.insert(id, own);
        }
        for ((id, c), point) in model.converters.iter().zip(&self.dc.converters) {
            let at = self.topology.bus(model, "converter", id, &c.node)?;
            let (Some(at), Some(point)) = (at.filter(|&at| supplied[at]), point) else {
                continue;
            };
            if c.voltage.is_some() && point.runs && !by_grid[at] {
                holding[at].push(Holding {
                    id: id.to_string(),
                    converter: true,
                    q: -point.q,
                    low: c.q_max.map_or(f64::NEG_INFINITY, |q| -q),
                    high: c.q_min.map_or(f64::INFINITY, |q| -q),
                });
            }
        }
        for (at, group) in holding.iter().enumerate() {
            let Some(first) = group.first() else {
                continue;
            };
            if self.buses[at].bus_type == BusType::Slack && !first.converter {
                output.get_mut(&first.id).expect("just inserted").p += rest[at].re;
            }
            let total = group.iter().map(|g| g.q).sum::<f64>() + rest[at].im;
            let lowest: f64 = group.iter().map(|g| g.low).sum();
            let range: f64 = group.iter().map(|g| g.high - g.low).sum();
            let by_range = range.is_finite() && range > 1e-9 * base;
            for g in group {
                let q = if by_range {
                    g.low + (total - lowest) * (g.high - g.low) / range
                } else {
                    total / group.len() as f64
                };
                if g.converter {
                    converters.get_mut(&g.id).expect("it is in service").q = -q;
                } else {
                    output.get_mut(&g.id).expect("just inserted").q = q;
                }
            }
        }
        Ok((output, converters))
    }
}

/// Whether an area may move a generator: one that feeds in a set power.
fn dispatched(g: &Generator) -> bool {
    g.in_service && g.kind == ZipKind::ConstPower && g.p.total() > 0.0
}

/// How much a generator can be asked for, MW.
fn capability(g: &Generator) -> f64 {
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
    let mut flows = Table::default();
    for (id, ends) in table.ids().iter().zip(ends) {
        flows.insert(id, ends.map(&flow));
    }
    flows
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
