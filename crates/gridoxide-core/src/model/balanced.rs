//! A model as the network of a balanced analysis: one equivalent phase, in per unit.

use num_complex::Complex;

use super::topology::{Branches, LegOf, PuLine, Topology, grid_impedance};
use super::{Flow, Model, ModelError, PowerFlow, Table, TapControl, TapResult, Voltage};
use crate::branch_flow::{Terminal, branch_params, bus_voltages, terminal_flow};
use crate::network::{ShuntAdm, YBusSparse, build_ybus, classify, connected_components};
use crate::network::{effective_injection, half_open_branch_shunt, mark_unreferenced_islands};
use crate::network::{power_injections, stamp_shunts};
use crate::outerloop::{RegulationMode, TapRegulation};
use crate::solver::{IslandStatus, SolveStatus};
use crate::types::{
    Bus, BusType, Line, RegulatingMachine, TapChanger, Transformer, ZipKind, ZipTerm,
};
use crate::{PowerFlowOptions, RemoteControlData, TapData, run_power_flow_with_remote};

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
    grid_branch: Vec<Option<usize>>,
    /// The generators that hold a voltage, with the bus they feed in at and the one they hold.
    pub machines: Vec<RegulatingMachine>,
    /// By place in [`transformers`](Self::transformers), for those whose position may be moved.
    pub changers: Vec<Option<TapChanger>>,
    /// What those hold.
    pub regulation: Vec<TapRegulation>,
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

/// Takes the buses no reference supplies out of the solve.
///
/// The solvers do so too, but only after the starting voltages are found, by one linear solve of
/// the whole grid. A single bus without supply makes that singular, and Newton's method then starts
/// from a flat profile, from which a large grid may not converge.
pub(super) fn without_supply(buses: &mut [Bus], ybus: &YBusSparse) {
    let classified = classify(buses, &connected_components(ybus));
    mark_unreferenced_islands(buses, &classified);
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

impl BalancedNetwork {
    pub fn new(model: &Model) -> Result<Self, ModelError> {
        let topology = Topology::new(model)?;
        let branches = Branches::new(model, &topology)?;
        let base = model.base_mva;
        let mut notes = topology.notes.clone();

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
        }
        let mut held: Vec<Option<Held>> = (0..topology.kv.len()).map(|_| None).collect();
        let mut machines = Vec::new();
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
            let voltage = kv / topology.kv[bus];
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

        let mut unheld = Vec::new();
        for ((id, node), at) in model.nodes.iter().zip(&topology.bus_of_node) {
            let (Some(angle), &Some(at)) = (node.reference, at) else {
                continue;
            };
            if held[at].is_some() {
                buses[at].bus_type = BusType::Slack;
                buses[at].voltage_ang = angle.to_radians();
            } else {
                unheld.push(id);
            }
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
            && let Some(first) = buses.iter().position(|b| b.bus_type == BusType::PV)
        {
            buses[first].bus_type = BusType::Slack;
            let of_node = topology.bus_of_node.iter().position(|b| *b == Some(first));
            notes.push(format!(
                "no angle reference holds its voltage; node \"{}\", the first where a generator \
                 does, is taken",
                model.nodes.ids()[of_node.expect("a bus has a node")]
            ));
        }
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

        let mut regulation = Vec::new();
        for (transformer, (of, changer)) in leg_of.iter().zip(&changers).enumerate() {
            let (id, tap) = of.changer(model);
            let (Some(_), Some(control)) = (changer, tap.and_then(|t| t.control.as_ref())) else {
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
            machines,
            changers,
            regulation,
            leg_of,
            notes,
        })
    }

    /// Solves the power flow. `model` is the one the network was made from, unchanged.
    pub(super) fn solve(
        &self,
        model: &Model,
        mut options: PowerFlowOptions,
    ) -> Result<PowerFlow<f64>, ModelError> {
        options.control_remote_voltage |= self.machines.iter().any(|m| m.at_bus != m.controls_bus);
        let mut ybus = build_ybus(self.buses.len(), &self.lines, &self.transformers);
        stamp_shunts(&mut ybus, &self.shunts);
        let ybus = ybus.finish();
        let mut start = self.buses.clone();
        without_supply(&mut start, &ybus);
        let report = run_power_flow_with_remote(
            start,
            &self.lines,
            &self.transformers,
            &self.shunts,
            TapData {
                changers: &self.changers,
                regulation: &self.regulation,
            },
            RemoteControlData {
                machines: &self.machines,
            },
            options,
        );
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
        let ybus = match moved {
            Some(_) => {
                let mut ybus = build_ybus(self.buses.len(), &self.lines, transformers);
                stamp_shunts(&mut ybus, &self.shunts);
                ybus.finish()
            }
            None => ybus,
        };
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
        let (p, q) = power_injections(buses, &ybus);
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
                Complex::new(p[i] - p_stated, q[i] - q_stated) * base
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

        Ok(PowerFlow {
            converged: report.stats.status == SolveStatus::Converged,
            iterations: (outer.and_then(|o| o.report.as_ref()))
                .map_or(report.stats.iterations(), |r| r.newton_iterations),
            voltages,
            lines: ends_of(&model.lines, &self.line_ends, flow),
            transformers: ends_of(&model.transformers, &self.transformer_ends, flow),
            transformers3: ends_of(&model.transformers3, &self.transformer3_ends, flow),
            generators: self.generator_output(model, buses, &supplied, &by_grid, &rest)?,
            external_grids,
            taps,
            notes: self.notes.clone(),
        })
    }

    /// What each generator in service feeds in. Those that hold a voltage share their bus's
    /// reactive power by their ranges, and the first one at the reference takes up the active power
    /// that balances the grid: MATPOWER's rules.
    fn generator_output(
        &self,
        model: &Model,
        buses: &[Bus],
        supplied: &[bool],
        by_grid: &[bool],
        rest: &[Complex<f64>],
    ) -> Result<Table<Flow<f64>>, ModelError> {
        let base = model.base_mva;
        let mut output = Table::default();
        let mut holding: Vec<Vec<(String, f64, f64, f64)>> = vec![Vec::new(); buses.len()];
        for (id, g) in model.generators.iter() {
            let at = self.topology.bus(model, "generator", id, &g.node)?;
            let Some(at) = at.filter(|&at| g.in_service && supplied[at]) else {
                continue;
            };
            let v = buses[at].voltage_mag;
            let follows = match g.kind {
                ZipKind::ConstPower => 1.0,
                ZipKind::ConstCurrent => v,
                ZipKind::ConstImpedance => v * v,
            };
            let own = Flow {
                p: g.p.total() * follows,
                q: g.q.total() * follows,
            };
            if g.voltage.is_some() && !by_grid[at] {
                let (low, high) = (
                    g.q_min.unwrap_or(f64::NEG_INFINITY),
                    g.q_max.unwrap_or(f64::INFINITY),
                );
                holding[at].push((id.to_string(), own.q, low, high));
            }
            output.insert(id, own);
        }
        for (at, group) in holding.iter().enumerate() {
            let Some((first, ..)) = group.first() else {
                continue;
            };
            if self.buses[at].bus_type == BusType::Slack {
                output.get_mut(first).expect("just inserted").p += rest[at].re;
            }
            let total = group.iter().map(|g| g.1).sum::<f64>() + rest[at].im;
            let lowest: f64 = group.iter().map(|g| g.2).sum();
            let range: f64 = group.iter().map(|g| g.3 - g.2).sum();
            let by_range = range.is_finite() && range > 1e-9 * base;
            for (id, _, low, high) in group {
                output.get_mut(id).expect("just inserted").q = if by_range {
                    low + (total - lowest) * (high - low) / range
                } else {
                    total / group.len() as f64
                };
            }
        }
        Ok(output)
    }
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
