//! What the buses feed in, and the start of a solve from it: injections, sources behind an
//! impedance, and the linear initial guess.

use num_complex::Complex;

use super::{Bus, BusType, YBusSparse, ZipKind};
use gridoxide_sparse::sparse;

/// Computes per-unit source impedance (r, x) from short-circuit power and R/X
/// ratio. Matches PGM's `Source::math_param` (`z_abs = base_power_3p / sk`,
/// with no dependence on `u_ref` — the source's reference voltage only sets
/// the fixed voltage at the virtual slack bus, not the branch impedance).
pub fn source_impedance_pu(sk: f64, rx_ratio: f64, s_base_va: f64) -> (f64, f64) {
    let z_s_pu = s_base_va / sk;
    let x_s = z_s_pu / (rx_ratio * rx_ratio + 1.0_f64).sqrt();
    (rx_ratio * x_s, x_s)
}

/// Computes per-unit positive- and zero-sequence source impedance
/// `(r1, x1, r0, x0)`, where `z01_ratio = z0 / z1` (PGM convention), so the
/// zero-sequence impedance is `z1 * z01_ratio`.
pub fn source_impedance_pu_seq(
    sk: f64,
    rx_ratio: f64,
    z01_ratio: f64,
    s_base_va: f64,
) -> (f64, f64, f64, f64) {
    let (r1, x1) = source_impedance_pu(sk, rx_ratio, s_base_va);
    let (r0, x0) = (r1 * z01_ratio, x1 * z01_ratio);
    (r1, x1, r0, x0)
}

/// Computes the effective (P, Q) injection at a bus at its current voltage
/// magnitude: `p_spec`/`q_spec` (constant-power) plus any ZIP terms evaluated
/// at `bus.voltage_mag`. For a bus with no ZIP terms this is exactly
/// `(bus.p_spec, bus.q_spec)`.
pub fn effective_injection(bus: &Bus) -> (f64, f64) {
    let mut s = Complex::new(bus.p_spec, bus.q_spec);
    let vmag = bus.voltage_mag;
    for zt in &bus.zip_terms {
        s += match zt.kind {
            ZipKind::ConstPower => zt.s_const,
            ZipKind::ConstImpedance => zt.s_const * vmag * vmag,
            ZipKind::ConstCurrent => zt.s_const * vmag,
        };
    }
    (s.re, s.im)
}

/// Solves one reduced constant-admittance system over `unknown_idx`, writing
/// `voltage_mag`/`voltage_ang` back for those buses only.
///
/// Every bus not in `unknown_idx` is treated as a fixed voltage source at its
/// present `voltage_mag`/`voltage_ang` and moves to the right-hand side.
/// Returns `false` if the reduced system is singular, in which case no bus is
/// modified — leaving the caller's starting values intact is what makes this
/// safe to use as a warm start.
///
/// Walks each unknown bus's actual admittance neighbours from the sparse
/// Y-bus's row structure rather than the full unknown×unknown cross product,
/// so the assembly cost is proportional to the number of branches, not to the
/// square of the number of buses.
pub fn solve_constant_admittance(
    buses: &mut [Bus],
    ybus: &YBusSparse,
    unknown_idx: &[usize],
) -> bool {
    let m = unknown_idx.len();
    if m == 0 {
        return true;
    }

    let mut reduced_pos: Vec<Option<usize>> = vec![None; buses.len()];
    for (r, &i) in unknown_idx.iter().enumerate() {
        reduced_pos[i] = Some(r);
    }

    let mut triplets: Vec<(usize, usize, Complex<f64>)> = Vec::new();
    let mut rhs = vec![Complex::new(0.0, 0.0); m];
    for (r, &i) in unknown_idx.iter().enumerate() {
        let (p, q) = effective_injection(&buses[i]);
        let y_load = -Complex::new(p, q).conj();
        let mut diag_seen = false;
        for &(j, y_ij) in ybus.row(i) {
            let y_ij = if j == i {
                diag_seen = true;
                y_ij + y_load
            } else {
                y_ij
            };
            match reduced_pos[j] {
                Some(c) => triplets.push((r, c, y_ij)),
                None => {
                    let u_j = Complex::from_polar(buses[j].voltage_mag, buses[j].voltage_ang);
                    rhs[r] -= y_ij * u_j;
                }
            }
        }
        if !diag_seen {
            triplets.push((r, r, y_load));
        }
    }

    match sparse::solve_complex(m, &triplets, &rhs) {
        Some(sol) => {
            for (r, &i) in unknown_idx.iter().enumerate() {
                buses[i].voltage_mag = sol[r].norm();
                buses[i].voltage_ang = sol[r].arg();
            }
            true
        }
        None => false,
    }
}

/// Computes a smarter-than-flat-start initial voltage guess for Newton-Raphson
/// by solving one linearized constant-admittance system, mirroring PGM's
/// `NewtonRaphsonPFSolver::initialize_derived_solver`. Each energized (`PQ`)
/// bus's injection is approximated as a constant admittance `y = -conj(S)`
/// evaluated at the flat-start `|V|=1` assumption and added to the Y-bus
/// diagonal; `Slack` buses (both real sources and de-energized nodes, which
/// gridoxide models as fixed `Slack` buses at V=0) keep their already-set
/// voltage. The resulting linear system `Y'_nn·U_n = -Y'_ns·U_s` is solved for
/// the unknown `PQ` bus voltages via LU decomposition, and `voltage_mag`/
/// `voltage_ang` are overwritten with the result. If the reduced system is
/// singular, buses are left at their prior (flat-start) values. PGM applies no
/// step damping or voltage clamping beyond this — a better initial guess is
/// its only robustness mechanism, needed on networks combining weak sources
/// with large transformer phase shifts where plain flat-start NR diverges.
///
/// [`linear::impedance`](crate::powerflow::linear::impedance) offers the same
/// linearization, built on the same [`solve_constant_admittance`], as a
/// standalone power-flow method
/// ([`linear::linear_power_flow`](crate::powerflow::linear::linear_power_flow)). This
/// entry point stays deliberately island-unaware: it runs *before* the
/// solver's own `classify`/`mark_unreferenced_islands` pass, so it must not
/// mutate bus types, and a singular result here is simply a warm start that
/// did not happen rather than a failure to report.
pub fn linear_initial_guess(buses: &mut [Bus], ybus: &YBusSparse) {
    let n = buses.len();
    let unknown_idx: Vec<usize> = (0..n)
        .filter(|&i| matches!(buses[i].bus_type, BusType::PQ))
        .collect();
    solve_constant_admittance(buses, ybus, &unknown_idx);
}

/// Every bus's voltage magnitude and the sine and cosine of its angle, taken
/// once per Newton iteration and read by both the power injections and the
/// Jacobian fill — which used to evaluate the same sines and cosines each.
#[derive(Clone, Debug, Default)]
pub struct BusVoltages {
    pub vm: Vec<f64>,
    pub sin: Vec<f64>,
    pub cos: Vec<f64>,
}

impl BusVoltages {
    pub fn of(buses: &[Bus]) -> Self {
        let mut v = Self::default();
        v.update(buses);
        v
    }

    /// Refills from `buses`, reusing the allocations.
    pub fn update(&mut self, buses: &[Bus]) {
        self.vm.clear();
        self.sin.clear();
        self.cos.clear();
        for b in buses {
            let (s, c) = b.voltage_ang.sin_cos();
            self.vm.push(b.voltage_mag);
            self.sin.push(s);
            self.cos.push(c);
        }
    }
}

pub fn power_injections(buses: &[Bus], ybus: &YBusSparse) -> (Vec<f64>, Vec<f64>) {
    power_injections_from(&BusVoltages::of(buses), ybus)
}

/// [`power_injections`] from voltages already taken.
pub fn power_injections_from(v: &BusVoltages, ybus: &YBusSparse) -> (Vec<f64>, Vec<f64>) {
    // Calculates the complex power injection into each bus.
    // S = V .* conj(I) where I = Ybus * V
    // S_k = V_k * I_k^*
    let n = v.vm.len();
    let mut p = vec![0.0; n];
    let mut q = vec![0.0; n];

    let v: Vec<Complex<f64>> = (0..n)
        .map(|k| Complex::new(v.vm[k] * v.cos[k], v.vm[k] * v.sin[k]))
        .collect();
    let i = ybus.mul_vec(&v);

    for k in 0..n {
        let s = v[k] * i[k].conj();
        p[k] = s.re;
        q[k] = s.im;
    }

    (p, q)
}
