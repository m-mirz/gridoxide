//! IEC 60909's own method: an equivalent voltage source at the fault, solved
//! in the sequence domain.
//!
//! [`short_circuit`](super::short_circuit) drives every source with its own
//! EMF, which is how power-grid-model defines a short-circuit calculation.
//! IEC 60909 does not. It puts one voltage source, `c·Un/√3`, at the fault and
//! sets every other source to zero; the operating point is gone and only the
//! impedances are left. The two agree on a network whose transformers have
//! nominal ratios. They do not when a transformer's rated ratio differs from
//! the ratio of its buses' nominal voltages, which is the usual case (a
//! 400/120 kV transformer between 380 and 110 kV buses), and the standard's
//! correction factors (`K_T`, `K_G`, `K_S`, `K_SO`) are calibrated for its own
//! method. This module is that method.
//!
//! The network is three uncoupled sequence networks — zero, positive and
//! negative — each factored once. A fault at a node needs the node's column
//! of each inverse: its diagonal entry is the Thevenin impedance the fault
//! sees, and the rest give the change in voltage everywhere, hence the current
//! in every branch.
//!
//! Loads, line capacitances and other shunts are not in the network: IEC
//! 60909 leaves them out (in a solidly or low-impedance earthed network,
//! which is what this assumes), and the builder is expected to leave them out
//! too. What grounds a sequence network is its [`SeqShunt`]s: sources, and the
//! zero-sequence paths of earthed windings. A part of a sequence network
//! without one is open in that sequence, and a fault there drives no current
//! in it: a single-phase fault where nothing is earthed draws none.

use gridoxide_sparse::sparse::ComplexLu;
use num_complex::Complex;

use super::fortescue::SequenceValue;
use super::{FaultType, ShortCircuitError, VoltageScaling, c_factor};

type C = Complex<f64>;
const ZERO: C = Complex::new(0.0, 0.0);

/// Index of the zero sequence in the per-sequence arrays of this module.
pub const ZERO_SEQ: usize = 0;
/// Index of the positive sequence.
pub const POSITIVE_SEQ: usize = 1;
/// Index of the negative sequence.
pub const NEGATIVE_SEQ: usize = 2;

/// A two-terminal element, as its admittance matrix in each sequence.
///
/// `y[s]` is `[ff, ft, tf, tt]`, per unit on the end nodes' own bases. A
/// transformer's ratio and phase shift are in it, so `ft` and `tf` differ and
/// the negative sequence is not the positive one. An element that conducts
/// nothing in a sequence has all four zero there.
#[derive(Clone, Copy, Debug)]
pub struct SeqBranch {
    pub from: usize,
    pub to: usize,
    pub y: [[C; 4]; 3],
}

/// An admittance from a node to ground, in each sequence, per unit on the
/// node's base: a source's internal admittance, or an earthed winding's path
/// to ground.
#[derive(Clone, Copy, Debug)]
pub struct SeqShunt {
    pub node: usize,
    pub y: [C; 3],
}

/// The network IEC 60909 solves: three sequence networks over the same nodes.
#[derive(Clone, Debug, Default)]
pub struct SeqNetwork {
    /// Per node, its nominal line-to-line voltage in volts: the per-unit base,
    /// and the `Un` of the equivalent voltage source `c·Un/√3`.
    pub u_nom: Vec<f64>,
    /// The three-phase base power, in VA.
    pub s_base_va: f64,
    pub branches: Vec<SeqBranch>,
    pub shunts: Vec<SeqShunt>,
}

impl SeqNetwork {
    pub fn n_nodes(&self) -> usize {
        self.u_nom.len()
    }

    /// The base current at `node`, in amperes.
    pub fn base_current(&self, node: usize) -> f64 {
        self.s_base_va / (3f64.sqrt() * self.u_nom[node])
    }

    /// The base impedance at `node`, in ohms.
    pub fn base_impedance(&self, node: usize) -> f64 {
        self.u_nom[node] * self.u_nom[node] / self.s_base_va
    }
}

/// One fault, IEC style: no phase to choose. A single-phase fault is on phase
/// a, a two-phase one between b and c.
#[derive(Clone, Copy, Debug)]
pub struct IecFault {
    pub node: usize,
    pub fault_type: FaultType,
    /// The fault impedance, per unit on the node's base; zero for a bolted
    /// fault. To ground for the earth faults, between the phases for a
    /// two-phase one.
    pub z_fault: C,
}

/// What a fault draws, and where it comes from.
#[derive(Clone, Debug)]
pub struct IecFaultResult {
    pub node: usize,
    pub fault_type: FaultType,
    /// The voltage factor the equivalent source used.
    pub c: f64,
    /// The Thevenin impedance at the node in each sequence, in ohms; `None`
    /// where that sequence has no path to ground from it.
    pub z: [Option<C>; 3],
    /// The current into the fault, in amperes, by sequence.
    pub current: SequenceValue,
    /// `I_k''`: the largest of the phase currents into the fault, in amperes.
    pub ik: f64,
    /// `√3·Un·I_k''`, in VA. The standard defines it for the three-phase
    /// fault; for the others it is the same product.
    pub sk: f64,
    /// The current to earth, `3·I0`, in amperes.
    pub earth_current: f64,
    /// Per branch, the current into it at its `from` and `to` ends, in
    /// amperes, by sequence. Only the fault's own part: IEC 60909 has no
    /// operating point to add it to.
    pub branch_currents: Vec<[SequenceValue; 2]>,
    /// Per shunt, the current it feeds into its node, in amperes, by sequence:
    /// what each source contributes.
    pub shunt_currents: Vec<SequenceValue>,
    /// Per node, its voltage during the fault, p.u. of its `Un/√3`, by
    /// sequence: `c` in the positive sequence before the fault, as the
    /// equivalent voltage source has it at every node, less what the fault
    /// draws. A node the fault draws nothing from keeps `c`.
    pub voltages: Vec<SequenceValue>,
}

impl IecFaultResult {
    /// The phase currents into the fault, in amperes.
    pub fn phase_currents(&self) -> [f64; 3] {
        self.current.to_phase().map(|i| i.norm())
    }
}

/// One sequence network, factored.
struct Factored {
    /// `None` when no node of this sequence has a path to ground.
    lu: Option<ComplexLu>,
    /// Per node, whether it is in a part of the network with a path to
    /// ground. The others are left out of the matrix.
    grounded: Vec<bool>,
}

/// A [`SeqNetwork`] factored for faults at any of its nodes.
pub struct IecShortCircuit<'a> {
    net: &'a SeqNetwork,
    seq: [Factored; 3],
}

impl<'a> IecShortCircuit<'a> {
    /// Factors the three sequence networks.
    pub fn new(net: &'a SeqNetwork) -> Result<Self, ShortCircuitError> {
        let seq = [
            factor(net, ZERO_SEQ)?,
            factor(net, POSITIVE_SEQ)?,
            factor(net, NEGATIVE_SEQ)?,
        ];
        Ok(Self { net, seq })
    }

    /// The node's column of the inverse of sequence `s`, per unit; `None`
    /// when the node has no path to ground in it.
    fn column(&self, s: usize, node: usize) -> Option<Vec<C>> {
        let f = &self.seq[s];
        if !f.grounded[node] {
            return None;
        }
        let mut e = vec![ZERO; self.net.n_nodes()];
        e[node] = Complex::new(1.0, 0.0);
        f.lu.as_ref()?.solve(&e)
    }

    /// The Thevenin impedance at `node` in each sequence, per unit.
    pub fn thevenin_pu(&self, node: usize) -> [Option<C>; 3] {
        [0, 1, 2].map(|s| self.column(s, node).map(|z| z[node]))
    }

    /// Whether something feeds a three-phase fault at `node`.
    pub fn is_fed(&self, node: usize) -> bool {
        self.seq[POSITIVE_SEQ].grounded[node]
    }

    /// The diagonal of the inverse of sequence `s`: the Thevenin impedance
    /// at every node, per unit.
    fn diagonal(&self, s: usize) -> Vec<Option<C>> {
        let f = &self.seq[s];
        let mut out = vec![None; self.net.n_nodes()];
        let Some(lu) = &f.lu else {
            return out;
        };
        let nodes: Vec<usize> = (0..out.len()).filter(|&i| f.grounded[i]).collect();
        for (&i, z) in nodes.iter().zip(lu.inverse_diagonal(&nodes)) {
            out[i] = z;
        }
        out
    }

    /// `I_k''` in amperes for a bolted fault of `fault_type` at every node,
    /// in node order. Only the Thevenin impedances are solved for, a block of
    /// nodes at a time; what [`fault`](Self::fault) gives beyond `I_k''`, the
    /// contributions, is not.
    pub fn sweep(&self, fault_type: FaultType, scaling: VoltageScaling) -> Vec<f64> {
        let net = self.net;
        let positive = self.diagonal(POSITIVE_SEQ);
        let (zero, negative) = match fault_type {
            FaultType::ThreePhase => (vec![None; net.n_nodes()], positive.clone()),
            FaultType::TwoPhase => (vec![None; net.n_nodes()], self.diagonal(NEGATIVE_SEQ)),
            _ => (self.diagonal(ZERO_SEQ), self.diagonal(NEGATIVE_SEQ)),
        };
        (0..net.n_nodes())
            .map(|k| {
                let c = c_factor(net.u_nom[k], scaling);
                let i = fault_currents(fault_type, c, [zero[k], positive[k], negative[k]], ZERO);
                let phases = SequenceValue {
                    zero: i[ZERO_SEQ],
                    positive: i[POSITIVE_SEQ],
                    negative: i[NEGATIVE_SEQ],
                }
                .to_phase();
                phases.iter().map(|i| i.norm()).fold(0.0, f64::max) * net.base_current(k)
            })
            .collect()
    }

    /// One fault, with the voltage factor of `scaling`.
    pub fn fault(&self, fault: &IecFault, scaling: VoltageScaling) -> IecFaultResult {
        let net = self.net;
        let k = fault.node;
        let c = c_factor(net.u_nom[k], scaling);
        let cols: [Option<Vec<C>>; 3] = [0, 1, 2].map(|s| self.column(s, k));
        let z: [Option<C>; 3] = [0, 1, 2].map(|s| cols[s].as_ref().map(|col| col[k]));
        let i_pu = fault_currents(fault.fault_type, c, z, fault.z_fault);

        // The change in voltage the fault causes, everywhere: the fault draws
        // `i` out of node `k`.
        let n = net.n_nodes();
        let dv: [Vec<C>; 3] = [0, 1, 2].map(|s| match &cols[s] {
            Some(col) if i_pu[s] != ZERO => col.iter().map(|zk| -zk * i_pu[s]).collect(),
            _ => vec![ZERO; n],
        });

        let seq_amps = |v: [C; 3], base: f64| SequenceValue {
            zero: v[ZERO_SEQ] * base,
            positive: v[POSITIVE_SEQ] * base,
            negative: v[NEGATIVE_SEQ] * base,
        };
        let branch_currents = net
            .branches
            .iter()
            .map(|b| {
                let at_from =
                    [0, 1, 2].map(|s| b.y[s][0] * dv[s][b.from] + b.y[s][1] * dv[s][b.to]);
                let at_to = [0, 1, 2].map(|s| b.y[s][2] * dv[s][b.from] + b.y[s][3] * dv[s][b.to]);
                [
                    seq_amps(at_from, net.base_current(b.from)),
                    seq_amps(at_to, net.base_current(b.to)),
                ]
            })
            .collect();
        let shunt_currents = net
            .shunts
            .iter()
            .map(|sh| {
                let fed = [0, 1, 2].map(|s| -sh.y[s] * dv[s][sh.node]);
                seq_amps(fed, net.base_current(sh.node))
            })
            .collect();

        let voltages = (0..n)
            .map(|i| SequenceValue {
                zero: dv[ZERO_SEQ][i],
                positive: dv[POSITIVE_SEQ][i] + c,
                negative: dv[NEGATIVE_SEQ][i],
            })
            .collect();

        let base_i = net.base_current(k);
        let base_z = net.base_impedance(k);
        let current = seq_amps(i_pu, base_i);
        let ik = current
            .to_phase()
            .iter()
            .map(|i| i.norm())
            .fold(0.0, f64::max);
        IecFaultResult {
            node: k,
            fault_type: fault.fault_type,
            c,
            z: z.map(|z| z.map(|z| z * base_z)),
            current,
            ik,
            sk: 3f64.sqrt() * net.u_nom[k] * ik,
            earth_current: 3.0 * current.zero.norm(),
            branch_currents,
            shunt_currents,
            voltages,
        }
    }
}

/// `f_c/f` of IEC 60909-0's method C for the peak current: the network is
/// solved at 20 Hz in a 50 Hz system, 24 Hz in a 60 Hz one.
pub const EQUIVALENT_FREQUENCY_RATIO: f64 = 0.4;

/// IEC 60909-0's factor κ for the peak current, from the `R/X` ratio of the
/// short-circuit impedance.
pub fn kappa(r_over_x: f64) -> f64 {
    1.02 + 0.98 * (-3.0 * r_over_x).exp()
}

/// The peak short-circuit current `i_p = κ·√2·I_k''`, in amperes, by IEC
/// 60909-0's method C, for a three-phase or two-phase fault.
///
/// `z1_fc` is the positive-sequence Thevenin impedance at the faulted node of
/// the network built at the equivalent frequency `f_c` (reactances scaled by
/// [`EQUIVALENT_FREQUENCY_RATIO`], generators with their fictitious
/// resistance), from [`IecShortCircuit::thevenin_pu`] of that network. `R/X`
/// is that impedance's, times `f_c/f`. A two-phase fault has the κ of the
/// three-phase one.
///
/// `None` for the earth faults: what IEC 60909-4 gives for them fits neither
/// the three-phase κ nor one from the impedances the fault connects, so this
/// does not guess.
pub fn peak_current(ik: f64, fault_type: FaultType, z1_fc: Option<C>) -> Option<f64> {
    if !matches!(fault_type, FaultType::ThreePhase | FaultType::TwoPhase) {
        return None;
    }
    Some(match z1_fc.filter(|z| z.im > 0.0) {
        Some(z) => kappa(z.re / z.im * EQUIVALENT_FREQUENCY_RATIO) * 2f64.sqrt() * ik,
        None => 0.0,
    })
}

/// A machine whose contribution decays before a breaker opens, for the
/// breaking current.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecayingSource {
    /// Its index in [`SeqNetwork::shunts`].
    pub shunt: usize,
    /// Its rated current, in amperes.
    pub rated_current: f64,
    /// Its corrected subtransient reactance `X''_dK`, or a motor's `X_M`, in
    /// ohms.
    pub reactance: f64,
    /// For an asynchronous machine, its rated active power per pair of poles
    /// in MW, which its factor `q` depends on; `None` for a synchronous one.
    pub motor_mw_per_pole_pair: Option<f64>,
}

/// The symmetrical breaking current `I_b` of a three-phase fault, in amperes,
/// by IEC 60909-0's method for meshed networks: `I_k''` less what each
/// machine's contribution decays by in `t_min` seconds, the minimum time
/// delay of the breaker,
///
/// `I_b = I_k'' − Σ (ΔU''_i / (c·U_n/√3))·(1 − μ_i·q_i)·I''_ki`
///
/// with `ΔU''_i = X''_i·I''_ki` the voltage drop at the machine's terminals,
/// `μ` from `I''_ki/I_ri`, and `q` (1 for a synchronous machine) from a
/// motor's power per pole pair. Each machine's contribution is from
/// [`IecFaultResult::shunt_currents`]. A machine that feeds no more than twice
/// its rated current does not decay, `μ = 1`, and a motor's `q` then does not
/// apply either: that is how IEC 60909-4's example computes it.
///
/// For the other fault types the standard takes `I_b = I_k''`.
pub fn breaking_current(
    net: &SeqNetwork,
    result: &IecFaultResult,
    sources: &[DecayingSource],
    t_min: f64,
) -> f64 {
    if result.fault_type != FaultType::ThreePhase {
        return result.ik;
    }
    let mut ib = result.ik;
    for s in sources {
        let node = net.shunts[s.shunt].node;
        let i = result.shunt_currents[s.shunt].positive.norm();
        if i == 0.0 || s.rated_current <= 0.0 {
            continue;
        }
        let drop = s.reactance * i / (result.c * net.u_nom[node] / 3f64.sqrt());
        let ratio = i / s.rated_current;
        let decay = match s.motor_mw_per_pole_pair {
            Some(m) if ratio > 2.0 => mu(ratio, t_min) * q(m, t_min),
            _ => mu(ratio, t_min),
        };
        let at_fault = i / net.base_current(node) * net.base_current(result.node);
        ib -= drop * (1.0 - decay) * at_fault;
    }
    ib
}

/// The minimum time delays IEC 60909-0 tabulates `μ` and `q` for, in
/// seconds. Between two, linear interpolation; outside, the nearest.
const DELAYS: [f64; 4] = [0.02, 0.05, 0.10, 0.25];

fn by_delay(t_min: f64, at: impl Fn(usize) -> f64) -> f64 {
    if t_min <= DELAYS[0] {
        return at(0);
    }
    for k in 1..DELAYS.len() {
        if t_min <= DELAYS[k] {
            let w = (t_min - DELAYS[k - 1]) / (DELAYS[k] - DELAYS[k - 1]);
            return at(k - 1) * (1.0 - w) + at(k) * w;
        }
    }
    at(DELAYS.len() - 1)
}

/// `μ` of IEC 60909-0, equation (70), from a machine's `I''_k/I_r`.
fn mu(ratio: f64, t_min: f64) -> f64 {
    if ratio <= 2.0 {
        return 1.0;
    }
    const AB: [(f64, f64, f64); 4] = [
        (0.84, 0.26, 0.26),
        (0.71, 0.51, 0.30),
        (0.62, 0.72, 0.32),
        (0.56, 0.94, 0.38),
    ];
    by_delay(t_min, |k| {
        let (a, b, c) = AB[k];
        (a + b * (-c * ratio).exp()).min(1.0)
    })
}

/// `q` of IEC 60909-0, equation (73), from a motor's power per pole pair in
/// MW.
fn q(m: f64, t_min: f64) -> f64 {
    const AB: [(f64, f64); 4] = [(1.03, 0.12), (0.79, 0.12), (0.57, 0.12), (0.26, 0.10)];
    by_delay(t_min, |k| {
        let (a, b) = AB[k];
        (a + b * m.ln()).min(1.0)
    })
}

/// The sequence currents into a fault, per unit, `[I0, I1, I2]`, from the
/// equivalent source `c` behind the Thevenin impedances `z`.
fn fault_currents(fault_type: FaultType, c: f64, z: [Option<C>; 3], zf: C) -> [C; 3] {
    let c = Complex::new(c, 0.0);
    let [z0, z1, z2] = z;
    let (Some(z1), Some(z2)) = (z1, z2) else {
        return [ZERO; 3];
    };
    match (fault_type, z0) {
        (FaultType::ThreePhase, _) => [ZERO, c / (z1 + zf), ZERO],
        (FaultType::SinglePhaseToGround, Some(z0)) => {
            let i = c / (z1 + z2 + z0 + 3.0 * zf);
            [i, i, i]
        }
        (FaultType::SinglePhaseToGround, None) => [ZERO; 3],
        (FaultType::TwoPhase, _) | (FaultType::TwoPhaseToGround, None) => {
            let i = c / (z1 + z2 + zf);
            [ZERO, i, -i]
        }
        (FaultType::TwoPhaseToGround, Some(z0)) => {
            let z0e = z0 + 3.0 * zf;
            let i1 = c / (z1 + z2 * z0e / (z2 + z0e));
            [-i1 * z2 / (z2 + z0e), i1, -i1 * z0e / (z2 + z0e)]
        }
    }
}

/// Factors sequence `s`, leaving out every node whose part of the network has
/// no shunt in it: such a part has no path to ground, its matrix is singular,
/// and no fault current flows in it.
fn factor(net: &SeqNetwork, s: usize) -> Result<Factored, ShortCircuitError> {
    let n = net.n_nodes();
    let mut parent: Vec<usize> = (0..n).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    for b in &net.branches {
        if b.y[s][1] != ZERO || b.y[s][2] != ZERO {
            let (a, c) = (root(&mut parent, b.from), root(&mut parent, b.to));
            parent[a] = c;
        }
    }
    let mut has_ground = vec![false; n];
    for sh in net.shunts.iter().filter(|sh| sh.y[s] != ZERO) {
        let r = root(&mut parent, sh.node);
        has_ground[r] = true;
    }
    let grounded: Vec<bool> = (0..n).map(|i| has_ground[root(&mut parent, i)]).collect();

    let mut entries = Vec::with_capacity(4 * net.branches.len() + n);
    for b in &net.branches {
        let [ff, ft, tf, tt] = b.y[s];
        if grounded[b.from] {
            entries.push((b.from, b.from, ff));
        }
        if grounded[b.to] {
            entries.push((b.to, b.to, tt));
        }
        if grounded[b.from] && grounded[b.to] {
            entries.extend([(b.from, b.to, ft), (b.to, b.from, tf)]);
        }
    }
    for sh in net.shunts.iter().filter(|sh| grounded[sh.node]) {
        entries.push((sh.node, sh.node, sh.y[s]));
    }
    for (i, _) in grounded.iter().enumerate().filter(|(_, g)| !**g) {
        entries.push((i, i, Complex::new(1.0, 0.0)));
    }
    let lu = if grounded.iter().any(|g| *g) {
        Some(ComplexLu::new(n, &entries).ok_or(ShortCircuitError::Singular)?)
    } else {
        None
    };
    Ok(Factored { lu, grounded })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(from: usize, to: usize, z1: C, z0: C) -> SeqBranch {
        let y = |z: C| {
            let y = z.inv();
            [y, -y, -y, y]
        };
        SeqBranch {
            from,
            to,
            y: [y(z0), y(z1), y(z1)],
        }
    }

    /// A source behind a line: the textbook formulas, by hand.
    #[test]
    fn a_radial_feeder_gives_the_textbook_currents() {
        let zs = Complex::new(0.01, 0.1);
        let zs0 = Complex::new(0.03, 0.3);
        let zl = Complex::new(0.02, 0.05);
        let zl0 = Complex::new(0.06, 0.15);
        let net = SeqNetwork {
            u_nom: vec![110e3, 110e3],
            s_base_va: 100e6,
            branches: vec![line(0, 1, zl, zl0)],
            shunts: vec![SeqShunt {
                node: 0,
                y: [zs0.inv(), zs.inv(), zs.inv()],
            }],
        };
        let sc = IecShortCircuit::new(&net).unwrap();
        let ib = net.base_current(1);
        let (z1, z0) = (zs + zl, zs0 + zl0);

        let r = sc.fault(
            &IecFault {
                node: 1,
                fault_type: FaultType::ThreePhase,
                z_fault: ZERO,
            },
            VoltageScaling::Maximum,
        );
        assert!((r.ik - 1.1 / z1.norm() * ib).abs() < 1e-9 * r.ik);
        // All of it comes through the line and out of the source.
        assert!((r.branch_currents[0][1].positive.norm() - r.ik).abs() < 1e-9 * r.ik);
        assert!((r.shunt_currents[0].positive.norm() - r.ik).abs() < 1e-9 * r.ik);
        // Nothing left at the fault; at the source, its share of c by the
        // impedances.
        assert!(r.voltages[1].positive.norm() < 1e-9);
        let at_source = 1.1 * zl / z1;
        assert!((r.voltages[0].positive - at_source).norm() < 1e-9);

        let r = sc.fault(
            &IecFault {
                node: 1,
                fault_type: FaultType::SinglePhaseToGround,
                z_fault: ZERO,
            },
            VoltageScaling::Maximum,
        );
        let expected = 3.0 * 1.1 / (2.0 * z1 + z0).norm() * ib;
        assert!((r.ik - expected).abs() < 1e-9 * expected);
        assert!((r.earth_current - expected).abs() < 1e-9 * expected);
        let [_, ib_, ic] = r.phase_currents();
        assert!(ib_ < 1e-9 * expected && ic < 1e-9 * expected);
        // The faulted phase is at earth there, the others are not.
        let [ua, ub, uc] = r.voltages[1].to_phase().map(|u| u.norm());
        assert!(ua < 1e-9 && ub > 1.0 && uc > 1.0);

        let r = sc.fault(
            &IecFault {
                node: 1,
                fault_type: FaultType::TwoPhase,
                z_fault: ZERO,
            },
            VoltageScaling::Maximum,
        );
        let expected = 3f64.sqrt() * 1.1 / (2.0 * z1).norm() * ib;
        assert!((r.ik - expected).abs() < 1e-9 * expected);
        assert_eq!(r.earth_current, 0.0);
    }

    #[test]
    fn kappa_runs_from_two_to_one_point_oh_two() {
        assert!((kappa(0.0) - 2.0).abs() < 1e-12);
        assert!((kappa(1e9) - 1.02).abs() < 1e-12);
        // IEC 60909-0's figure: R/X = 0.1 gives about 1.75.
        assert!((kappa(0.1) - 1.746).abs() < 1e-3);
    }

    #[test]
    fn mu_and_q_follow_the_tables_and_interpolate_between_them() {
        assert_eq!(mu(2.0, 0.1), 1.0);
        let at = |t| mu(5.0, t);
        assert!((at(0.1) - (0.62 + 0.72 * (-0.32f64 * 5.0).exp())).abs() < 1e-12);
        assert!((at(0.075) - (at(0.05) + at(0.1)) / 2.0).abs() < 1e-12);
        assert_eq!(at(0.01), at(0.02));
        assert_eq!(at(1.0), at(0.25));
        assert!((q(1.0, 0.1) - 0.57).abs() < 1e-12);
        assert_eq!(q(1e6, 0.1), 1.0);
    }

    /// Nothing earthed: a single-phase fault draws nothing, a three-phase one
    /// is unaffected.
    #[test]
    fn an_unearthed_network_draws_no_earth_fault_current() {
        let z = Complex::new(0.0, 0.1);
        let net = SeqNetwork {
            u_nom: vec![20e3, 20e3],
            s_base_va: 100e6,
            branches: vec![line(0, 1, z, 3.0 * z)],
            shunts: vec![SeqShunt {
                node: 0,
                y: [ZERO, z.inv(), z.inv()],
            }],
        };
        let sc = IecShortCircuit::new(&net).unwrap();
        let fault = |fault_type| IecFault {
            node: 1,
            fault_type,
            z_fault: ZERO,
        };
        let one = sc.fault(
            &fault(FaultType::SinglePhaseToGround),
            VoltageScaling::Maximum,
        );
        assert_eq!(one.ik, 0.0);
        assert!(one.z[ZERO_SEQ].is_none());
        let three = sc.fault(&fault(FaultType::ThreePhase), VoltageScaling::Maximum);
        assert!(three.ik > 0.0);
        // Without earth, two-phase-to-ground is two-phase.
        let two = sc.fault(&fault(FaultType::TwoPhase), VoltageScaling::Maximum);
        let two_g = sc.fault(&fault(FaultType::TwoPhaseToGround), VoltageScaling::Maximum);
        assert!((two.ik - two_g.ik).abs() < 1e-9 * two.ik);
    }
}
