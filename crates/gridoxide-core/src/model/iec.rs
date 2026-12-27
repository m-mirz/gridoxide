//! A model as the network IEC 60909's own method solves ([`crate::shortcircuit::iec`]).
//!
//! Nothing of the operating point is read but which equipment is in service: no loads, no line
//! charging, no shunts, transformers at their rated ratio whatever their tap position. That is what
//! IEC 60909 asks.
//!
//! The standard's correction factors are applied here, since they belong to the elements: `K_T` to
//! network transformers (per winding pair for three windings), `K_G` to generators connected
//! directly, and `K_S` or `K_SO` (with or without on-load tap changer) to a generator and its unit
//! transformer together. They are always computed with `c_max`, as the standard has it.
//!
//! For the smallest current this also takes the networks' minimum, leaves motors out and takes line
//! resistances at their `end_temperature`.

use std::collections::HashMap;

use num_complex::Complex;

use super::short_circuit::{ends_of, failed, voltages};
use super::topology::{Topology, complex, invalid};
use super::{
    Fault, FaultCurrent, Generator, Infeed, Model, ModelError, ShortCircuit, Table, Transformer,
    Transformer3, Winding,
};
use crate::network::branch_flow::Terminal;
use crate::network::topology::clamp_branch_impedance;
use crate::shortcircuit::{
    DecayingSource, EQUIVALENT_FREQUENCY_RATIO, FaultPhase, FaultType, IecFault, IecShortCircuit,
    SeqBranch, SeqNetwork, SeqShunt, SequenceValue, VoltageScaling, breaking_current, c_factor,
    peak_current,
};

type C = Complex<f64>;
const ZERO: C = Complex::new(0.0, 0.0);
const ONE: C = Complex::new(1.0, 0.0);
/// `c_max` for the correction factors, which the standard always computes with it.
const C_MAX: f64 = 1.1;

/// A correction factor applied to one element.
#[derive(Clone, Debug, PartialEq)]
pub struct Correction {
    /// The transformer or the generator.
    pub id: String,
    /// `K_T`, `K_T,12` (a winding pair of a three-winding transformer, counted from 1), `K_G`, `K_S`
    /// or `K_SO`.
    pub factor: String,
    pub value: f64,
}

/// Something decided for one element.
#[derive(Clone, Debug, PartialEq)]
pub struct Decision {
    /// The kind of element, as `line`.
    pub kind: &'static str,
    pub id: String,
    pub what: String,
}

/// Where the current at one end of an element is in the result.
#[derive(Clone, Copy)]
struct End {
    branch: usize,
    terminal: Terminal,
    /// The winding's own path to earth, beside the branch.
    earth: Option<usize>,
}

/// A model for IEC 60909 faults at any of its nodes, for the largest or the smallest currents.
pub struct IecNetwork {
    scaling: VoltageScaling,
    topology: Topology,
    network: SeqNetwork,
    /// The same at the equivalent frequency of the standard's method C for the peak current: every
    /// reactance scaled, and machines with their fictitious resistance.
    at_equivalent_frequency: SeqNetwork,
    decaying: Vec<DecayingSource>,
    line_ends: Vec<[Option<End>; 2]>,
    transformer_ends: Vec<[Option<End>; 2]>,
    transformer3_ends: Vec<[Option<End>; 3]>,
    generators: Vec<Option<usize>>,
    loads: Vec<Option<usize>>,
    external_grids: Vec<Option<usize>>,
    /// The standard's correction factors.
    pub corrections: Vec<Correction>,
    /// Data the model does not have, and what was taken instead.
    pub assumed: Vec<Decision>,
    /// What may feed a fault but does not here, for want of data.
    pub left_out: Vec<Decision>,
}

impl IecNetwork {
    pub fn new(model: &Model, scaling: VoltageScaling) -> Result<Self, ModelError> {
        if !(model.base_mva > 0.0 && model.base_mva.is_finite()) {
            return Err(ModelError::Invalid(format!(
                "the model's base is {} MVA",
                model.base_mva
            )));
        }
        let topology = Topology::new(model)?;
        let Builder {
            net: network,
            decaying,
            line_ends,
            transformer_ends,
            transformer3_ends,
            generators,
            loads,
            external_grids,
            corrections,
            assumed,
            left_out,
            ..
        } = Builder::build(model, &topology, scaling, false)?;
        let at_equivalent_frequency = Builder::build(model, &topology, scaling, true)?.net;
        Ok(Self {
            scaling,
            topology,
            network,
            at_equivalent_frequency,
            decaying,
            line_ends,
            transformer_ends,
            transformer3_ends,
            generators,
            loads,
            external_grids,
            corrections,
            assumed,
            left_out,
        })
    }

    /// Each fault by itself. `model` is the one the network was made from, unchanged.
    /// `breaking_delay` is [`ShortCircuitOptions::breaking_delay`](super::ShortCircuitOptions).
    pub fn solve(
        &self,
        model: &Model,
        faults: &[Fault],
        breaking_delay: f64,
    ) -> Result<Vec<ShortCircuit>, ModelError> {
        let solver = IecShortCircuit::new(&self.network).map_err(failed)?;
        let fast = IecShortCircuit::new(&self.at_equivalent_frequency).map_err(failed)?;
        faults
            .iter()
            .map(|fault| self.one(model, fault, breaking_delay, &solver, &fast))
            .collect()
    }

    fn one(
        &self,
        model: &Model,
        fault: &Fault,
        breaking_delay: f64,
        solver: &IecShortCircuit,
        fast: &IecShortCircuit,
    ) -> Result<ShortCircuit, ModelError> {
        let net = &self.network;
        let node = fault.bus(&self.topology, model)?;
        // The calculation has its faults on phase a, or between b and c. One on other phases is the
        // same with the phases renamed.
        let later = match fault.phase()? {
            FaultPhase::Abc | FaultPhase::A | FaultPhase::Bc => 0,
            FaultPhase::B | FaultPhase::Ac => 1,
            FaultPhase::C | FaultPhase::Ab => 2,
        };
        let back = Complex::from_polar(1.0, -f64::from(later as u8) * std::f64::consts::TAU / 3.0);
        let phases = |v: SequenceValue| {
            let of_a = v.to_phase();
            [0, 1, 2].map(|p| of_a[(p + 3 - later) % 3] * back)
        };
        let r = solver.fault(
            &IecFault {
                node,
                fault_type: fault.kind,
                z_fault: Complex::new(fault.r, fault.x) / net.base_impedance(node),
            },
            self.scaling,
        );

        let mut current = FaultCurrent::new(fault, phases(r.current), self.topology.kv[node]);
        current.impedance = r.z;
        let z1 = fast.thevenin_pu(node)[1].map(|z| {
            // The fault's own impedance is in the path of the current as well.
            let own = Complex::new(fault.r, fault.x * EQUIVALENT_FREQUENCY_RATIO);
            let parts = if fault.kind == FaultType::TwoPhase {
                2.0
            } else {
                1.0
            };
            z + own / net.base_impedance(node) / parts
        });
        current.peak = peak_current(r.ik, fault.kind, z1);
        current.breaking = Some(breaking_current(net, &r, &self.decaying, breaking_delay));

        let at = |end: End| {
            let into = r.branch_currents[end.branch][match end.terminal {
                Terminal::From => 0,
                Terminal::To => 1,
            }];
            let mut i = phases(into);
            if let Some(earth) = end.earth {
                let fed = phases(r.shunt_currents[earth]);
                i = [0, 1, 2].map(|p| i[p] - fed[p]);
            }
            i
        };
        fn fed<T>(
            table: &Table<T>,
            shunt_of: &[Option<usize>],
            current: impl Fn(usize) -> [C; 3],
        ) -> Table<[C; 3]> {
            let mut out = Table::default();
            for (id, shunt) in table.ids().iter().zip(shunt_of) {
                if let Some(shunt) = shunt {
                    out.insert(id.as_str(), current(*shunt));
                }
            }
            out
        }
        let shunt = |k: usize| phases(r.shunt_currents[k]);
        Ok(ShortCircuit {
            faults: vec![current],
            voltages: voltages(model, &self.topology, |bus| {
                solver.is_fed(bus).then(|| phases(r.voltages[bus]))
            }),
            lines: ends_of(&model.lines, &self.line_ends, at),
            transformers: ends_of(&model.transformers, &self.transformer_ends, at),
            transformers3: ends_of(&model.transformers3, &self.transformer3_ends, at),
            generators: fed(&model.generators, &self.generators, shunt),
            loads: fed(&model.loads, &self.loads, shunt),
            external_grids: fed(&model.external_grids, &self.external_grids, shunt),
            shunts: Table::default(),
            corrections: self.corrections.clone(),
            assumed: self.assumed.clone(),
            left_out: self.left_out.clone(),
        })
    }

    /// The initial short-circuit current of a bolted fault at each node in service, A.
    pub fn currents(&self, model: &Model, kind: FaultType) -> Result<Table<f64>, ModelError> {
        let solver = IecShortCircuit::new(&self.network).map_err(failed)?;
        let at = solver.sweep(kind, self.scaling);
        let mut out = Table::default();
        for (id, bus) in model.nodes.ids().iter().zip(&self.topology.bus_of_node) {
            if let Some(bus) = bus {
                out.insert(id.as_str(), at[*bus]);
            }
        }
        Ok(out)
    }
}

/// A series impedance as a branch matrix `[ff, ft, tf, tt]`, with an ideal transformer of complex
/// ratio `n` on the `from` side: `V_from = n·V'`, the impedance between `V'` and `V_to`.
fn series(z: C, n: C) -> [C; 4] {
    if z == ZERO {
        return [ZERO; 4];
    }
    let y = z.inv();
    [y / n.norm_sqr(), -y / n.conj(), -y / n, y]
}

/// Zero where nothing conducts.
fn admittance(z: C) -> C {
    if z == ZERO { ZERO } else { z.inv() }
}

fn earthed(winding: Winding) -> bool {
    matches!(winding, Winding::WyeGrounded | Winding::ZigzagGrounded)
}

fn k_t(x_t: f64) -> f64 {
    0.95 * C_MAX / (1.0 + 0.6 * x_t)
}

/// `sin φ` from a power factor.
fn sin_phi(cos: f64) -> f64 {
    (1.0 - cos * cos).max(0.0).sqrt()
}

struct Builder<'a> {
    model: &'a Model,
    topology: &'a Topology,
    scaling: VoltageScaling,
    /// Whether this is the network at the equivalent frequency.
    fast: bool,
    net: SeqNetwork,
    line_ends: Vec<[Option<End>; 2]>,
    transformer_ends: Vec<[Option<End>; 2]>,
    transformer3_ends: Vec<[Option<End>; 3]>,
    generators: Vec<Option<usize>>,
    loads: Vec<Option<usize>>,
    external_grids: Vec<Option<usize>>,
    decaying: Vec<DecayingSource>,
    corrections: Vec<Correction>,
    assumed: Vec<Decision>,
    left_out: Vec<Decision>,
}

impl<'a> Builder<'a> {
    fn build(
        model: &'a Model,
        topology: &'a Topology,
        scaling: VoltageScaling,
        fast: bool,
    ) -> Result<Self, ModelError> {
        let mut b = Self {
            model,
            topology,
            scaling,
            fast,
            net: SeqNetwork {
                u_nom: topology.kv.iter().map(|kv| kv * 1e3).collect(),
                s_base_va: model.base_mva * 1e6,
                branches: Vec::new(),
                shunts: Vec::new(),
            },
            line_ends: vec![[None; 2]; model.lines.len()],
            transformer_ends: vec![[None; 2]; model.transformers.len()],
            transformer3_ends: vec![[None; 3]; model.transformers3.len()],
            generators: vec![None; model.generators.len()],
            loads: vec![None; model.loads.len()],
            external_grids: vec![None; model.external_grids.len()],
            decaying: Vec::new(),
            corrections: Vec::new(),
            assumed: Vec::new(),
            left_out: Vec::new(),
        };
        b.lines()?;
        let unit_factors = b.transformers()?;
        b.transformers3()?;
        b.infeeds(&unit_factors)?;
        Ok(b)
    }

    fn zb(&self, node: usize) -> f64 {
        self.net.base_impedance(node)
    }

    fn assume(&mut self, kind: &'static str, id: &str, what: impl Into<String>) {
        self.assumed.push(Decision {
            kind,
            id: id.to_string(),
            what: what.into(),
        });
    }

    fn leave_out(&mut self, kind: &'static str, id: &str, what: impl Into<String>) {
        self.left_out.push(Decision {
            kind,
            id: id.to_string(),
            what: what.into(),
        });
    }

    fn correct(&mut self, id: &str, factor: impl Into<String>, value: f64) {
        self.corrections.push(Correction {
            id: id.to_string(),
            factor: factor.into(),
            value,
        });
    }

    /// An admittance as it is at the equivalent frequency, if that is the network being built: its
    /// impedance's reactance scaled.
    fn at_frequency(&self, y: C) -> C {
        if !self.fast || y == ZERO {
            return y;
        }
        let z = y.inv();
        Complex::new(z.re, z.im * EQUIVALENT_FREQUENCY_RATIO).inv()
    }

    fn branch(
        &mut self,
        kind: &str,
        id: &str,
        from: usize,
        to: usize,
        mut y: [[C; 4]; 3],
    ) -> Result<usize, ModelError> {
        // Every branch is a series admittance behind an ideal ratio, the admittance itself at `tt`
        // and the ratio in the others.
        for y in &mut y {
            if y[3] != ZERO {
                let f = self.at_frequency(y[3]) / y[3];
                y.iter_mut().for_each(|v| *v *= f);
            }
        }
        if !y.iter().flatten().all(|v| v.is_finite()) {
            return Err(invalid(kind, id, "its impedance is not a value"));
        }
        self.net.branches.push(SeqBranch { from, to, y });
        Ok(self.net.branches.len() - 1)
    }

    fn shunt(&mut self, kind: &str, id: &str, node: usize, y: [C; 3]) -> Result<usize, ModelError> {
        let y = y.map(|y| self.at_frequency(y));
        if !y.iter().all(|v| v.is_finite()) {
            return Err(invalid(kind, id, "its impedance is not a value"));
        }
        self.net.shunts.push(SeqShunt { node, y });
        Ok(self.net.shunts.len() - 1)
    }

    fn lines(&mut self) -> Result<(), ModelError> {
        let hot = self.scaling == VoltageScaling::Minimum;
        for (k, (id, line)) in self.model.lines.iter().enumerate() {
            let from = self.topology.bus(self.model, "line", id, &line.from)?;
            let to = self.topology.bus(self.model, "line", id, &line.to)?;
            // Without its charging, a line open at one end carries nothing.
            let (Some(from), Some(to), [true, true]) = (from, to, line.in_service.0) else {
                continue;
            };
            let zb = self.zb(from);
            let mut z1 = Complex::new(line.r, line.x);
            let mut z0 = match line.zero {
                Some(zero) => Complex::new(zero.r, zero.x),
                None => {
                    self.assume("line", id, "no zero sequence: three times the positive one");
                    3.0 * z1
                }
            };
            if let Some(t) = line.end_temperature.filter(|_| hot) {
                let warmer = 1.0 + 0.004 * (t - 20.0);
                z1.re *= warmer;
                z0.re *= warmer;
            }
            let [y0, y1] = [z0, z1].map(|z| {
                let (r, x) = clamp_branch_impedance(z.re / zb, z.im / zb);
                series(Complex::new(r, x), ONE)
            });
            let branch = self.branch("line", id, from, to, [y0, y1, y1])?;
            self.line_ends[k] = [Terminal::From, Terminal::To].map(|terminal| {
                Some(End {
                    branch,
                    terminal,
                    earth: None,
                })
            });
        }
        Ok(())
    }

    /// Every two-winding transformer, and the correction factors of power station units by their
    /// generator's place, for [`Self::infeeds`].
    fn transformers(&mut self) -> Result<HashMap<usize, f64>, ModelError> {
        let model = self.model;
        let mut machines_at: HashMap<usize, Vec<usize>> = HashMap::new();
        for (k, (id, g)) in model.generators.iter().enumerate() {
            let at = self.topology.bus(model, "generator", id, &g.node)?;
            if let (Some(at), true, Some(Infeed::SynchronousMachine { .. })) =
                (at, g.in_service, &g.infeed)
            {
                machines_at.entry(at).or_default().push(k);
            }
        }
        let generators: Vec<(&str, &Generator)> = model.generators.iter().collect();
        let rated = |k: usize| match &generators[k].1.infeed {
            Some(Infeed::SynchronousMachine { rated_mva, .. }) => *rated_mva,
            _ => 0.0,
        };

        let mut unit_factors = HashMap::new();
        for (k, (id, t)) in model.transformers.iter().enumerate() {
            let from = self.topology.bus(model, "transformer", id, &t.from)?;
            let to = self.topology.bus(model, "transformer", id, &t.to)?;
            check_ratings("transformer", id, &t.rated_kv)?;
            let (Some(from), Some(to), [true, true]) = (from, to, t.in_service.0) else {
                continue;
            };
            let mut factor = None;
            if t.generator_unit {
                let low = if t.rated_kv[0] < t.rated_kv[1] {
                    from
                } else {
                    to
                };
                let machine = machines_at.get(&low).and_then(|of| {
                    of.iter().copied().max_by(|&a, &b| {
                        rated(a)
                            .total_cmp(&rated(b))
                            .then(generators[b].0.cmp(generators[a].0))
                    })
                });
                match machine.zip(t.rated_mva) {
                    Some((g, rated_mva)) => {
                        let (id_g, machine) = generators[g];
                        let high = from + to - low;
                        let (name, value) =
                            self.unit_factor(t, rated_mva, id_g, machine, [high, low]);
                        self.correct(id, name, value);
                        self.correct(id_g, name, value);
                        unit_factors.insert(g, value);
                        factor = Some(value);
                    }
                    None => self.assume(
                        "transformer",
                        id,
                        "part of a generator unit, but without a rated power, or without a machine \
                         with short-circuit data at its lower voltage: corrected as a network \
                         transformer",
                    ),
                }
            }
            let factor = factor.unwrap_or_else(|| match t.rated_mva {
                Some(rated_mva) => {
                    let value = k_t(t.x / (t.rated_kv[1] * t.rated_kv[1] / rated_mva));
                    self.correct(id, "K_T", value);
                    value
                }
                None => {
                    self.assume("transformer", id, "no rated power: not corrected");
                    1.0
                }
            });
            self.transformer_ends[k] = self.two_windings(id, t, factor, from, to)?;
        }
        Ok(unit_factors)
    }

    /// `K_S` or `K_SO` of a generator and its transformer between the buses `high` and `low`.
    fn unit_factor(
        &mut self,
        t: &Transformer,
        rated_mva: f64,
        id: &str,
        machine: &Generator,
        [high, low]: [usize; 2],
    ) -> (&'static str, f64) {
        let Some(Infeed::SynchronousMachine {
            x,
            rated_kv,
            power_factor,
            voltage_range,
            ..
        }) = &machine.infeed
        else {
            unreachable!("only synchronous machines are looked for");
        };
        let u_nq = self.topology.kv[high];
        let u_rg = rated_kv.unwrap_or(self.topology.kv[low]);
        let sin = self.sin_phi(id, *power_factor);
        let (u_high, u_low) = (
            t.rated_kv[0].max(t.rated_kv[1]),
            t.rated_kv[0].min(t.rated_kv[1]),
        );
        if t.tap.as_ref().is_some_and(|tap| tap.on_load) {
            let x_t = t.x / (t.rated_kv[1] * t.rated_kv[1] / rated_mva);
            let value = (u_nq / u_rg).powi(2) * (u_low / u_high).powi(2) * C_MAX
                / (1.0 + (x - x_t).abs() * sin);
            ("K_S", value)
        } else {
            let value = u_nq / (u_rg * (1.0 + voltage_range / 100.0)) * (u_low / u_high) * C_MAX
                / (1.0 + x * sin);
            ("K_SO", value)
        }
    }

    fn sin_phi(&mut self, id: &str, power_factor: Option<f64>) -> f64 {
        sin_phi(power_factor.unwrap_or_else(|| {
            self.assume("generator", id, "no power factor: 0.85");
            0.85
        }))
    }

    fn two_windings(
        &mut self,
        id: &str,
        t: &Transformer,
        factor: f64,
        from: usize,
        to: usize,
    ) -> Result<[Option<End>; 2], ModelError> {
        const KIND: &str = "transformer";
        let z = Complex::new(t.r, t.x);
        let z0 = t.zero.map_or_else(
            || {
                self.assume(KIND, id, "no zero sequence: as the positive one");
                z
            },
            complex,
        );
        let (zb_from, zb) = (self.zb(from), self.zb(to));
        let ratio =
            (t.rated_kv[0] / self.topology.kv[from]) / (t.rated_kv[1] / self.topology.kv[to]);
        let shift = (t.shift + 30.0 * f64::from(t.clock)).to_radians();
        let per_unit = |z: C| {
            let (r, x) = clamp_branch_impedance(z.re / zb, z.im / zb);
            Complex::new(r, x)
        };
        let y1 = series(per_unit(factor * z), Complex::from_polar(ratio, shift));
        let y2 = series(per_unit(factor * z), Complex::from_polar(ratio, -shift));

        // The zero sequence passes only between two earthed windings; an earthed winding opposite a
        // delta has a path to earth through it.
        let [neutral_from, neutral_to] = t.neutral.map(|z| 3.0 * complex(z));
        let as_from = (t.rated_kv[0] / t.rated_kv[1]).powi(2);
        let mut y0 = [ZERO; 4];
        let mut earth = [None; 2];
        match t.windings {
            None => self.assume(
                KIND,
                id,
                "not known how its windings are connected: open in the zero sequence",
            ),
            Some([a, b]) if earthed(a) && earthed(b) => {
                let z = factor * z0 + neutral_to + neutral_from / as_from;
                y0 = series(per_unit(z), Complex::new(ratio, 0.0));
            }
            Some([a, Winding::Delta]) if earthed(a) => {
                let z = factor * z0 * as_from + neutral_from;
                earth[0] =
                    Some(self.shunt(KIND, id, from, [zb_from * admittance(z), ZERO, ZERO])?);
            }
            Some([Winding::Delta, b]) if earthed(b) => {
                let z = factor * z0 + neutral_to;
                earth[1] = Some(self.shunt(KIND, id, to, [zb * admittance(z), ZERO, ZERO])?);
            }
            Some(_) => {}
        }
        let branch = self.branch(KIND, id, from, to, [y0, y1, y2])?;
        Ok(
            [(Terminal::From, earth[0]), (Terminal::To, earth[1])].map(|(terminal, earth)| {
                Some(End {
                    branch,
                    terminal,
                    earth,
                })
            }),
        )
    }

    fn transformers3(&mut self) -> Result<(), ModelError> {
        const KIND: &str = "three-winding transformer";
        for (k, (id, t)) in self.model.transformers3.iter().enumerate() {
            let mut at = [None; 3];
            for (w, (bus, node)) in at.iter_mut().zip(&t.nodes).enumerate() {
                *bus = self.topology.bus(self.model, KIND, id, node)?;
                *bus = bus.filter(|_| t.in_service.0[w]);
            }
            check_ratings(KIND, id, &t.rated_kv)?;
            if at.iter().flatten().count() >= 2 {
                self.transformer3_ends[k] = self.three_windings(KIND, id, t, at)?;
            }
        }
        Ok(())
    }

    /// Three windings: a star of three legs. The correction factors are per winding pair (IEC
    /// 60909-0, 6.3.3), so the legs are turned into pair impedances, corrected, and turned back.
    fn three_windings(
        &mut self,
        kind: &'static str,
        id: &str,
        t: &Transformer3,
        at: [Option<usize>; 3],
    ) -> Result<[Option<End>; 3], ModelError> {
        let u1 = t.rated_kv[0];
        let on_first = |w: usize, z: C| z * (u1 / t.rated_kv[w]).powi(2);
        let z = [0, 1, 2].map(|w| on_first(w, Complex::new(t.r[w], t.x[w])));
        let z0 = match t.zero {
            Some(zero) => [0, 1, 2].map(|w| on_first(w, complex(zero[w]))),
            None => {
                self.assume(kind, id, "no zero sequence: as the positive one");
                z
            }
        };

        const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
        let mut factors = [1.0; 3];
        for (factor, (a, b)) in factors.iter_mut().zip(PAIRS) {
            let rated_mva = match (t.rated_mva[a], t.rated_mva[b]) {
                (Some(a), Some(b)) => a.min(b),
                (a, b) => match a.or(b) {
                    Some(s) => s,
                    None => {
                        self.assume(kind, id, "no rated power: not corrected");
                        continue;
                    }
                },
            };
            *factor = k_t((z[a] + z[b]).im / (u1 * u1 / rated_mva));
            self.correct(id, format!("K_T,{}{}", a + 1, b + 1), *factor);
        }
        let corrected = |z: [C; 3]| {
            let [ab, ac, bc] = [0, 1, 2].map(|p| factors[p] * (z[PAIRS[p].0] + z[PAIRS[p].1]));
            [
                (ab + ac - bc) / 2.0,
                (ab + bc - ac) / 2.0,
                (ac + bc - ab) / 2.0,
            ]
        };
        let star = self.net.u_nom.len();
        self.net.u_nom.push(u1 * 1e3);
        let zb = self.zb(star);
        // A leg without an impedance is short, not open: through a delta it earths the star point.
        let least = |z: C| {
            let (r, x) = clamp_branch_impedance(z.re / zb, z.im / zb);
            zb * Complex::new(r, x)
        };
        let (z, z0) = (corrected(z), corrected(z0).map(least));
        if t.windings.is_none() {
            self.assume(
                kind,
                id,
                "not known how its windings are connected: open in the zero sequence",
            );
        }

        let mut ends = [None; 3];
        for w in 0..3 {
            let winding = t.windings.map(|of| of[w]);
            if winding == Some(Winding::Delta) {
                self.shunt(kind, id, star, [zb * admittance(z0[w]), ZERO, ZERO])?;
            }
            let Some(bus) = at[w] else {
                continue;
            };
            let ratio = t.rated_kv[w] / self.topology.kv[bus];
            let mut y0 = [ZERO; 4];
            if winding.is_some_and(earthed) {
                let neutral = 3.0 * on_first(w, complex(t.neutral[w]));
                y0 = series((z0[w] + neutral) / zb, Complex::new(ratio, 0.0));
            }
            // The star point turns with the first winding, which leads the others.
            let lag = match w {
                0 => 0.0,
                _ => (t.shift[w - 1] + 30.0 * f64::from(t.clock[w - 1])).to_radians(),
            };
            let (r, x) = clamp_branch_impedance(z[w].re / zb, z[w].im / zb);
            let leg = Complex::new(r, x);
            let y1 = series(leg, Complex::from_polar(ratio, -lag));
            let y2 = series(leg, Complex::from_polar(ratio, lag));
            ends[w] = Some(End {
                branch: self.branch(kind, id, bus, star, [y0, y1, y2])?,
                terminal: Terminal::From,
                earth: None,
            });
        }
        Ok(ends)
    }

    fn infeeds(&mut self, unit_factors: &HashMap<usize, f64>) -> Result<(), ModelError> {
        let model = self.model;
        for (k, (id, g)) in model.generators.iter().enumerate() {
            let at = self.topology.bus(model, "generator", id, &g.node)?;
            let Some(at) = at.filter(|_| g.in_service) else {
                continue;
            };
            match &g.infeed {
                Some(infeed) => {
                    let factor = unit_factors.get(&k).copied();
                    self.generators[k] = self.infeed("generator", id, at, infeed, factor)?;
                }
                None => self.leave_out("generator", id, "no short-circuit data"),
            }
        }
        for (k, (id, load)) in model.loads.iter().enumerate() {
            let at = self.topology.bus(model, "load", id, &load.node)?;
            if let (Some(at), true, Some(infeed)) = (at, load.in_service, &load.infeed) {
                self.loads[k] = self.infeed("load", id, at, infeed, None)?;
            }
        }
        for (k, (id, grid)) in model.external_grids.iter().enumerate() {
            let at = self.topology.bus(model, "external grid", id, &grid.node)?;
            let Some(at) = at.filter(|_| grid.in_service) else {
                continue;
            };
            let Some(mva) = grid.short_circuit_mva else {
                self.leave_out("external grid", id, "no short-circuit power");
                continue;
            };
            let level = super::InfeedLevel {
                current: mva * 1e3 / (3f64.sqrt() * self.topology.kv[at]),
                r_over_x: Some(grid.r_over_x),
                z0_over_z1: Some(grid.z0_over_z1),
                r0_over_x0: Some(grid.r_over_x),
            };
            let infeed = Infeed::Network {
                max: Some(level),
                min: None,
                voltage_factor: None,
            };
            self.external_grids[k] = self.infeed("external grid", id, at, &infeed, None)?;
        }
        for (id, c) in model.converters.iter() {
            let at = self.topology.bus(model, "converter", id, &c.node)?;
            if at.is_some() && c.in_service {
                // It feeds a current of its own making, which an equivalent voltage source at the
                // fault has no place for.
                self.leave_out("converter", id, "a current source, which is not modelled");
            }
        }
        Ok(())
    }

    /// Adds what feeds in at `bus`, with the factor of its power station unit if it is in one.
    fn infeed(
        &mut self,
        kind: &'static str,
        id: &str,
        bus: usize,
        infeed: &Infeed,
        unit_factor: Option<f64>,
    ) -> Result<Option<usize>, ModelError> {
        let un = self.topology.kv[bus];
        let zb = self.zb(bus);
        let positive = |what: &str, v: f64| {
            (v > 0.0 && v.is_finite())
                .then_some(v)
                .ok_or_else(|| invalid(kind, id, format_args!("its {what} is {v}")))
        };
        match infeed {
            Infeed::SynchronousMachine {
                rated_mva,
                x,
                r,
                rated_kv,
                power_factor,
                voltage_range: _,
                negative,
                zero,
                neutral,
            } => {
                let rated_mva = positive("rated power", *rated_mva)?;
                let xd = positive("subtransient reactance", *x)?;
                let u_rg = positive("rated voltage", rated_kv.unwrap_or(un))?;
                let z_base = u_rg * u_rg / rated_mva;
                let x = xd * z_base;
                // The fictitious resistances of IEC 60909-0, 6.6.1: for the peak current always,
                // otherwise only for want of the real one.
                let share = if u_rg <= 1.0 {
                    0.15
                } else if rated_mva >= 100.0 {
                    0.05
                } else {
                    0.07
                };
                let r = match r {
                    Some(r) if !self.fast => *r,
                    given => {
                        if given.is_none() {
                            self.assume(
                                kind,
                                id,
                                format!("no resistance: {share} of its reactance"),
                            );
                        }
                        share * x
                    }
                };
                let factor = unit_factor.unwrap_or_else(|| {
                    let value = un / u_rg * C_MAX / (1.0 + xd * self.sin_phi(id, *power_factor));
                    self.correct(id, "K_G", value);
                    value
                });
                let z1 = factor * Complex::new(r, x);
                let z2 = negative.map_or(z1, |z| factor * complex(z) * z_base);
                let y0 = zero.map_or(ZERO, |z| {
                    admittance(factor * complex(z) * z_base + 3.0 * complex(*neutral))
                });
                let shunt = self.shunt(kind, id, bus, [zb * y0, zb / z1, zb / z2])?;
                self.decaying.push(DecayingSource {
                    shunt,
                    rated_current: rated_mva * 1e3 / (3f64.sqrt() * u_rg),
                    reactance: factor * x,
                    motor_mw_per_pole_pair: None,
                });
                Ok(Some(shunt))
            }
            Infeed::AsynchronousMachine {
                rated_mva,
                rated_kv,
                locked_rotor_current,
                r_over_x,
                rated_mw,
                pole_pairs,
            } => {
                if self.scaling == VoltageScaling::Minimum {
                    return Ok(None);
                }
                let rated_mva = positive("rated power", *rated_mva)?;
                let u_r = positive("rated voltage", rated_kv.unwrap_or(un))?;
                let locked = locked_rotor_current.unwrap_or_else(|| {
                    self.assume(kind, id, "no locked-rotor current: 5 times the rated one");
                    5.0
                });
                let locked = positive("locked-rotor current", locked)?;
                let rx = r_over_x.unwrap_or_else(|| {
                    // IEC 60909-0, 6.8.1.
                    let rx = if u_r <= 1.0 {
                        0.42
                    } else if rated_mw.unwrap_or(rated_mva) / pole_pairs.unwrap_or(1.0).max(1.0)
                        >= 1.0
                    {
                        0.10
                    } else {
                        0.15
                    };
                    self.assume(kind, id, format!("no resistance over reactance: {rx}"));
                    rx
                });
                let x = u_r * u_r / (locked * rated_mva) / (1.0 + rx * rx).sqrt();
                let y = zb / Complex::new(rx * x, x);
                let shunt = self.shunt(kind, id, bus, [ZERO, y, y])?;
                self.decaying.push(DecayingSource {
                    shunt,
                    rated_current: rated_mva * 1e3 / (3f64.sqrt() * u_r),
                    reactance: x,
                    // Without them, no decay beyond a synchronous machine's.
                    motor_mw_per_pole_pair: Some(
                        rated_mw
                            .zip(pole_pairs.filter(|p| *p > 0.0))
                            .map_or(f64::INFINITY, |(mw, pairs)| mw / pairs),
                    ),
                });
                Ok(Some(shunt))
            }
            Infeed::Network {
                max,
                min,
                voltage_factor,
            } => {
                let smallest = self.scaling == VoltageScaling::Minimum;
                let (level, c) = match (smallest.then_some(*min).flatten(), max) {
                    (Some(min), _) => (min, c_factor(un * 1e3, VoltageScaling::Minimum)),
                    (None, Some(max)) => {
                        if smallest {
                            self.assume(kind, id, "no smallest short-circuit current: the largest");
                        }
                        (*max, voltage_factor.unwrap_or(C_MAX))
                    }
                    (None, None) => {
                        self.leave_out(kind, id, "no largest short-circuit current");
                        return Ok(None);
                    }
                };
                let current = positive("short-circuit current", level.current)?;
                let z = c * un * 1e3 / (3f64.sqrt() * current);
                let rx = level.r_over_x.unwrap_or_else(|| {
                    self.assume(kind, id, "no resistance over reactance: 0.1");
                    0.1
                });
                let of = |z: f64, rx: f64| Complex::new(rx, 1.0) * z / (1.0 + rx * rx).sqrt();
                let z1 = of(z, rx);
                let y0 = match level.z0_over_z1 {
                    Some(ratio) => admittance(of(ratio * z, level.r0_over_x0.unwrap_or(0.0))),
                    None => {
                        self.assume(kind, id, "no zero sequence: no path to earth");
                        ZERO
                    }
                };
                Ok(Some(self.shunt(
                    kind,
                    id,
                    bus,
                    [zb * y0, zb / z1, zb / z1],
                )?))
            }
            Infeed::Impedance {
                positive,
                negative,
                zero,
            } => {
                let z1 = complex(*positive);
                let z2 = negative.map_or(z1, complex);
                let y0 = zero.map_or(ZERO, |z| admittance(complex(z)));
                Ok(Some(self.shunt(
                    kind,
                    id,
                    bus,
                    [zb * y0, zb / z1, zb / z2],
                )?))
            }
        }
    }
}

fn check_ratings(kind: &str, id: &str, rated_kv: &[f64]) -> Result<(), ModelError> {
    match rated_kv.iter().find(|kv| !(**kv > 0.0 && kv.is_finite())) {
        Some(kv) => Err(invalid(
            kind,
            id,
            format_args!("a winding is rated {kv} kV"),
        )),
        None => Ok(()),
    }
}
