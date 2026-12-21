//! A model as the network of phases a, b and c: three buses per bus, in per unit of a third of the
//! base.

use std::f64::consts::PI;

use num_complex::Complex;

use super::balanced::{bus, check_power, ends_of, inject};
use super::topology::{Branches, LegOf, Topology, grid_impedance};
use super::{DcGrid, Flow, Model, ModelError, PowerFlow, Table, Voltage};
use crate::network::branch_flow::{Terminal, bus_voltages};
use crate::network::{Bus, BusType, Transformer3PhSeq, ZipKind};
use crate::network::{
    ShuntAdm3Ph, TransformerEarth, YBus, YBusSparse, branch_calc_param, linear_initial_guess,
    stamp_shunts_3ph, stamp_transformers_3ph, transformer_seq_params, transformer3ph_blocks,
    without_supply,
};
use crate::powerflow::PowerFlowOptions;
use crate::powerflow::solver::{IslandStatus, PersistentSolver, SolveStatus};

const PHASE_ANGLE: [f64; 3] = [0.0, -2.0 * PI / 3.0, 2.0 * PI / 3.0];

/// What the solver takes, with where each element of the model went.
pub struct UnbalancedNetwork {
    /// Three per bus of [`BalancedNetwork`](super::BalancedNetwork), in the same order.
    pub buses: Vec<Bus>,
    /// Lines, the impedances of external grids, and transformers, by their sequence parameters.
    pub branches: Vec<Transformer3PhSeq>,
    pub shunts: Vec<ShuntAdm3Ph>,
    pub topology: Topology,
    pub(super) line_ends: Vec<[Option<(usize, Terminal)>; 2]>,
    pub(super) transformer_ends: Vec<[Option<(usize, Terminal)>; 2]>,
    pub(super) transformer3_ends: Vec<[Option<(usize, Terminal)>; 3]>,
    pub(super) grid_branch: Vec<Option<usize>>,
    dc: DcGrid,
}

/// One bus's three phases, at no load.
fn three(buses: &mut Vec<Bus>, kv: f64) -> usize {
    let at = buses.len() / 3;
    for angle in PHASE_ANGLE {
        let mut phase = bus(buses.len(), kv);
        phase.voltage_ang = angle;
        buses.push(phase);
    }
    at
}

/// A power by phase, in per unit of a phase's base.
fn by_phase(p: super::Power, q: super::Power, base: f64) -> [Complex<f64>; 3] {
    let (p, q) = (p.phases(), q.phases());
    [0, 1, 2].map(|k| Complex::new(p[k], q[k]) * 3.0 / base)
}

/// Lines, transformers and shunts, by their sequences in per unit, with where each went.
pub(super) struct Passive {
    pub branches: Vec<Transformer3PhSeq>,
    pub shunts: Vec<ShuntAdm3Ph>,
    /// The place of each of `shunts` in [`Model::shunts`].
    pub shunt_of: Vec<usize>,
    pub line_ends: Vec<[Option<(usize, Terminal)>; 2]>,
    pub transformer_ends: Vec<[Option<(usize, Terminal)>; 2]>,
    pub transformer3_ends: Vec<[Option<(usize, Terminal)>; 3]>,
}

impl Passive {
    pub fn new(
        model: &Model,
        topology: &Topology,
        from_model: &Branches,
    ) -> Result<Self, ModelError> {
        let mut missing = Vec::new();
        let mut branches = Vec::new();
        let mut line_ends = vec![[None; 2]; model.lines.len()];
        for l in &from_model.lines {
            let Some((z0, y0)) = l.zero else {
                missing.push(format!("line \"{}\"", model.lines.ids()[l.line]));
                continue;
            };
            line_ends[l.line] = [
                l.ends[0].then_some((branches.len(), Terminal::From)),
                l.ends[1].then_some((branches.len(), Terminal::To)),
            ];
            let one = Complex::new(1.0, 0.0);
            let [from, to] = l.ends.map(u8::from);
            let y1 = branch_calc_param(one / l.z, l.y, one, from, to);
            branches.push(Transformer3PhSeq {
                from: l.from,
                to: l.to,
                y0: branch_calc_param(one / z0, y0, one, from, to),
                y1,
                y2: y1,
            });
        }

        let mut transformer_ends = vec![[None; 2]; model.transformers.len()];
        let mut transformer3_ends = vec![[None; 3]; model.transformers3.len()];
        for leg in &from_model.legs {
            let flat = branches.len();
            let Some(windings) = leg.windings else {
                let of = match leg.of {
                    LegOf::Two(k) => format!("transformer \"{}\"", model.transformers.ids()[k]),
                    LegOf::Three(k, 0) => format!(
                        "three-winding transformer \"{}\"",
                        model.transformers3.ids()[k]
                    ),
                    LegOf::Three(..) => continue,
                };
                missing.push(of);
                continue;
            };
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
            // `sn` and `uk` only size the weak tie to ground that a side without a zero-sequence
            // path gets: their quotient is the series admittance.
            let (y0, y1, y2) = transformer_seq_params(
                leg.y_series,
                leg.y_shunt,
                leg.tap * leg.turn,
                leg.ends[0] as u8,
                leg.ends[1] as u8,
                windings[0].code(),
                windings[1].code(),
                1.0,
                1.0 / leg.y_series.norm(),
                1.0,
                leg.clock,
                TransformerEarth {
                    z0: leg.z0,
                    neutral: leg.neutral,
                },
            );
            branches.push(Transformer3PhSeq {
                from: leg.from,
                to: leg.to,
                y0,
                y1,
                y2,
            });
        }

        let mut shunts = Vec::with_capacity(model.shunts.len());
        let mut shunt_of = Vec::with_capacity(model.shunts.len());
        for (k, (id, shunt)) in model.shunts.iter().enumerate() {
            let at = topology.bus(model, "shunt", id, &shunt.node)?;
            let Some(at) = at.filter(|_| shunt.in_service) else {
                continue;
            };
            let Some([g0, b0]) = shunt.zero else {
                missing.push(format!("shunt \"{id}\""));
                continue;
            };
            let base = topology.kv[at] * topology.kv[at] / model.base_mva;
            let (y1, y0) = (
                Complex::new(shunt.g, shunt.b) * base,
                Complex::new(g0, b0) * base,
            );
            check_power("shunt", id, y1 + y0)?;
            shunts.push(ShuntAdm3Ph { at, y1, y0 });
            shunt_of.push(k);
        }
        if !missing.is_empty() {
            return Err(ModelError::Missing {
                what: "a three-phase analysis needs the zero sequence (of a transformer, how its \
                       windings are connected), which is",
                elements: missing,
            });
        }
        Ok(Self {
            branches,
            shunts,
            shunt_of,
            line_ends,
            transformer_ends,
            transformer3_ends,
        })
    }
}

impl UnbalancedNetwork {
    pub fn new(model: &Model) -> Result<Self, ModelError> {
        Self::build(model, true)
    }

    /// For an estimate, where what holds a voltage does not matter: that voltage is estimated too.
    pub(super) fn for_estimation(model: &Model) -> Result<Self, ModelError> {
        Self::build(model, false)
    }

    /// `solved` is whether a power flow is to be solved on it.
    fn build(model: &Model, solved: bool) -> Result<Self, ModelError> {
        let topology = Topology::new(model)?;
        let from_model = Branches::new(model, &topology, false)?;
        let base = model.base_mva;

        let mut buses = Vec::new();
        for &kv in topology.kv.iter().chain(&from_model.stars) {
            three(&mut buses, kv);
        }
        for (id, load) in model.loads.iter() {
            let at = topology.bus(model, "load", id, &load.node)?;
            for (k, s) in by_phase(load.p, load.q, base).into_iter().enumerate() {
                check_power("load", id, s)?;
                if let Some(at) = at.filter(|_| load.in_service) {
                    inject(&mut buses[3 * at + k], -s, load.kind);
                }
            }
        }
        for (id, g) in model.generators.iter() {
            let at = topology.bus(model, "generator", id, &g.node)?;
            let Some(at) = at.filter(|_| g.in_service) else {
                continue;
            };
            if solved && g.voltage.is_some() {
                return Err(ModelError::Unsupported(format!(
                    "generator \"{id}\" holds a voltage, which a three-phase power flow has no \
                     rule for: which of the phases, and how its reactive power divides. Set its \
                     voltage to none for a fixed output, or put an external grid there"
                )));
            }
            for (k, s) in by_phase(g.p, g.q, base).into_iter().enumerate() {
                check_power("generator", id, s)?;
                inject(&mut buses[3 * at + k], s, g.kind);
            }
        }

        let dc = DcGrid::new(model)?;
        for ((id, c), point) in model.converters.iter().zip(&dc.converters) {
            let at = topology.bus(model, "converter", id, &c.node)?;
            let (Some(at), Some(point)) = (at, point) else {
                continue;
            };
            if solved && c.voltage.is_some() && point.runs {
                return Err(ModelError::Unsupported(format!(
                    "converter \"{id}\" holds a voltage, which a three-phase power flow has no rule \
                     for. Set its voltage to none for a fixed reactive power"
                )));
            }
            for (k, s) in by_phase(point.p.into(), point.q.into(), base)
                .into_iter()
                .enumerate()
            {
                check_power("converter", id, s)?;
                inject(&mut buses[3 * at + k], -s, ZipKind::ConstPower);
            }
        }

        let Passive {
            mut branches,
            shunts,
            shunt_of: _,
            line_ends,
            transformer_ends,
            transformer3_ends,
        } = Passive::new(model, &topology, &from_model)?;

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
                    if grid.z0_over_z1 <= 0.0 {
                        return Err(ModelError::Invalid(format!(
                            "external grid \"{id}\": its z0_over_z1 is {}",
                            grid.z0_over_z1
                        )));
                    }
                    let behind = three(&mut buses, topology.kv[at]);
                    let one = Complex::new(1.0, 0.0);
                    let none = Complex::new(0.0, 0.0);
                    let y1 = branch_calc_param(one / z, none, one, 1, 1);
                    grid_branch[k] = Some(branches.len());
                    branches.push(Transformer3PhSeq {
                        from: behind,
                        to: at,
                        y0: y1.map(|y| y / grid.z0_over_z1),
                        y1,
                        y2: y1,
                    });
                    behind
                }
            };
            for (k, angle) in PHASE_ANGLE.into_iter().enumerate() {
                let phase = &mut buses[3 * fixed + k];
                phase.bus_type = BusType::Slack;
                phase.voltage_mag = grid.voltage / topology.kv[at];
                phase.voltage_ang = grid.angle.to_radians() + angle;
            }
        }

        Ok(Self {
            buses,
            branches,
            shunts,
            topology,
            line_ends,
            transformer_ends,
            transformer3_ends,
            grid_branch,
            dc,
        })
    }

    /// The admittance matrix over the phases.
    pub fn ybus(&self) -> YBusSparse {
        let mut ybus = YBus::new(self.buses.len());
        stamp_transformers_3ph(&mut ybus, &self.branches);
        stamp_shunts_3ph(&mut ybus, &self.shunts);
        ybus.finish()
    }

    /// Solves the power flow. `model` is the one the network was made from, unchanged.
    pub(super) fn solve(&self, model: &Model) -> Result<PowerFlow<[f64; 3]>, ModelError> {
        let ybus = self.ybus();
        let mut buses = self.buses.clone();
        without_supply(&mut buses, &ybus);
        linear_initial_guess(&mut buses, &ybus);
        let options = PowerFlowOptions::default();
        let (islands, stats) = PersistentSolver::new(options.backend).solve_with_stats(
            &mut buses,
            &ybus,
            options.tol,
            options.max_iter,
        );
        let base = model.base_mva / 3.0;

        let mut supplied = vec![true; buses.len()];
        for island in &islands {
            if island.status == IslandStatus::NoReferenceBus {
                for &i in &island.bus_indices {
                    supplied[i] = false;
                }
            }
        }
        let mut voltages = Table::default();
        for ((id, node), at) in model.nodes.iter().zip(&self.topology.bus_of_node) {
            if let Some(at) = at.filter(|&at| supplied[3 * at]) {
                let kv = self.topology.kv[at];
                let phases = &buses[3 * at..3 * at + 3];
                let of = |f: &dyn Fn(&Bus) -> f64| [0, 1, 2].map(|k| f(&phases[k]));
                voltages.insert(
                    id,
                    Voltage {
                        pu: of(&|b| b.voltage_mag * (kv / node.kv)),
                        kv: of(&|b| b.voltage_mag * kv),
                        // Within ±180: a phase's angle is the solver's plus a third of a turn.
                        angle: of(&|b| {
                            let turn = b.voltage_ang.to_degrees();
                            turn - 360.0 * (turn / 360.0).round()
                        }),
                    },
                );
            }
        }

        let v = bus_voltages(&buses);
        let blocks: Vec<_> = self.branches.iter().map(transformer3ph_blocks).collect();
        let flow = |end: Option<(usize, Terminal)>| {
            let Some((k, terminal)) = end else {
                return Flow::default();
            };
            let (branch, [ff, ft, tf, tt]) = (&self.branches[k], &blocks[k]);
            let (near, far, own, mutual) = match terminal {
                Terminal::From => (branch.from, branch.to, ff, ft),
                Terminal::To => (branch.to, branch.from, tt, tf),
            };
            let s = [0, 1, 2].map(|p| {
                let i: Complex<f64> = (0..3)
                    .map(|q| own[p][q] * v[3 * near + q] + mutual[p][q] * v[3 * far + q])
                    .sum();
                v[3 * near + p] * i.conj() * base
            });
            Flow {
                p: s.map(|s| s.re),
                q: s.map(|s| s.im),
            }
        };

        let mut generators = Table::default();
        for (id, g) in model.generators.iter() {
            let at = self.topology.bus(model, "generator", id, &g.node)?;
            let Some(at) = at.filter(|&at| g.in_service && supplied[3 * at]) else {
                continue;
            };
            let follows = [0, 1, 2].map(|k| g.kind.follows(buses[3 * at + k].voltage_mag));
            let (p, q) = (g.p.phases(), g.q.phases());
            generators.insert(
                id,
                Flow {
                    p: [0, 1, 2].map(|k| p[k] * follows[k]),
                    q: [0, 1, 2].map(|k| q[k] * follows[k]),
                },
            );
        }

        let mut external_grids = Table::default();
        let (p, q) = crate::network::power_injections(&buses, &ybus);
        for (k, (id, grid)) in model.external_grids.iter().enumerate() {
            let at = self.topology.bus(model, "external grid", id, &grid.node)?;
            let Some(at) = at.filter(|_| grid.in_service) else {
                continue;
            };
            let feeds = match self.grid_branch[k] {
                Some(branch) => {
                    let into = flow(Some((branch, Terminal::To)));
                    Flow {
                        p: into.p.map(|p| -p),
                        q: into.q.map(|q| -q),
                    }
                }
                None => {
                    let rest = [0, 1, 2].map(|k| {
                        let i = 3 * at + k;
                        let stated = Bus {
                            voltage_mag: buses[i].voltage_mag,
                            ..self.buses[i].clone()
                        };
                        let (p_stated, q_stated) = crate::network::effective_injection(&stated);
                        ((p[i] - p_stated) * base, (q[i] - q_stated) * base)
                    });
                    Flow {
                        p: rest.map(|r| r.0),
                        q: rest.map(|r| r.1),
                    }
                }
            };
            external_grids.insert(id, feeds);
        }

        Ok(PowerFlow {
            converged: stats.status == SolveStatus::Converged,
            iterations: stats.iterations(),
            voltages,
            lines: ends_of(&model.lines, &self.line_ends, flow),
            transformers: ends_of(&model.transformers, &self.transformer_ends, flow),
            transformers3: ends_of(&model.transformers3, &self.transformer3_ends, flow),
            generators,
            external_grids,
            converters: self.dc.flows(model, |total| [total / 3.0; 3]),
            dc_voltages: self.dc.voltages(model),
            dc_lines: self.dc.currents(model),
            areas: Table::default(),
            taps: Vec::new(),
            remote: Vec::new(),
            islands: Vec::new(),
            q_limited: Vec::new(),
            notes: [&*self.topology.notes, &*self.dc.notes].concat(),
        })
    }
}
