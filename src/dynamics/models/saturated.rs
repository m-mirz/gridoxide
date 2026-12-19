//! Synchronous machines whose iron saturates.
//!
//! # Why this is a model of its own
//!
//! [`GenRound`] and [`GenSalient`] are
//! written in transient and subtransient EMFs. Those are combinations of
//! winding fluxes with coefficients made of the magnetizing reactances, and
//! saturation is precisely the magnetizing reactances moving. So this machine
//! keeps the fluxes themselves, in the equivalent circuit the standard
//! parameters describe:
//!
//! ```text
//! d axis: x_l, X_md, field (X_f, R_f), damper (X_1d, R_1d)
//! q axis: x_l, X_mq, and one damper per open-circuit time constant
//! ```
//!
//! **With no saturation it is the same machine**, not a similar one: the
//! circuit's elements are the classical conversion the EMF form is derived
//! from. `tests/dynamics_saturation_test.rs` holds the two to each other.
//!
//! # The characteristic
//!
//! Dynawo's, which is stated in its `BaseGeneratorSynchronous`. With `ψ` the
//! air-gap flux, `(ψ_ad, ψ_aq)` its components and `c² = ψ_ad²/ψ²`:
//!
//! ```text
//! m_d = X_md/(1 + md·ψ^nd)              m_q = X_mq/(1 + mq·ψ^nq)
//! m   = m_d·c² + m_q·(1 − c²)
//! X_md,sat = m + (X_md − X_mq)(1 − c²)  X_mq,sat = m − (X_md − X_mq)·c²
//! ```
//!
//! # The flux is found, not computed
//!
//! The air-gap flux sets the reactances that set it, so every evaluation solves
//! two equations, one current balance per axis, for `(ψ_ad, ψ_aq)`:
//!
//! ```text
//! ψ_ad/X_md,sat + i_d = (ψ_f − ψ_ad)/X_f + (ψ_1d − ψ_ad)/X_1d
//! ψ_aq/X_mq,sat + i_q = Σ (ψ_kq − ψ_aq)/X_kq
//! ```
//!
//! with `i_d`, `i_q` from the stator equations, linear in the flux. The
//! derivatives follow from the same two equations by the implicit function
//! theorem, so the step's Newton solve still sees exact ones.

use num_complex::Complex;
use serde::{Deserialize, Serialize};

use super::InitError;
use super::machine::{
    GenRound, GenRoundParams, GenSalient, GenSalientParams, GenTransient, Machine, MachineInit,
    MachineJacobian,
};

/// A saturation characteristic as Dynawo states it: each axis's magnetizing
/// reactance falls by `1 + m·ψ^n` at an air-gap flux of `ψ` per unit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Saturation {
    pub md: f64,
    pub mq: f64,
    pub nd: f64,
    pub nq: f64,
}

/// A round-rotor machine with saturation, on the machine's own MVA rating.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenRoundSaturatedParams {
    #[serde(flatten)]
    pub machine: GenRoundParams,
    #[serde(flatten)]
    pub saturation: Saturation,
}

/// A salient-pole machine with saturation, on the machine's own MVA rating.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenSalientSaturatedParams {
    #[serde(flatten)]
    pub machine: GenSalientParams,
    #[serde(flatten)]
    pub saturation: Saturation,
}

#[derive(Clone, Copy, Debug)]
enum Params {
    Round(GenRoundSaturatedParams),
    Salient(GenSalientSaturatedParams),
}

/// One rotor circuit: its leakage reactance, and its resistance times `Ω_b`, so
/// that `ψ̇ = −r·i`.
#[derive(Clone, Copy, Debug)]
struct Winding {
    x: f64,
    r: f64,
}

/// A fifth- or sixth-order machine with saturation. See the module doc.
///
/// States: `δ`, `ω`, the field's flux `ψ_f`, the `d`-axis damper's `ψ_1d`, and
/// the `q`-axis dampers' `ψ_1q` and, for a round rotor, `ψ_2q`.
#[derive(Clone, Debug)]
pub struct GenSaturated {
    /// What this machine was built from, so a perturbed copy can be built the
    /// same way; see [`Machine::with_parameter`].
    params: Params,
    s_base: f64,
    f_nom: f64,
    h: f64,
    d: f64,
    ra: f64,
    xl: f64,
    xmd: f64,
    xmq: f64,
    saturation: Saturation,
    /// The field, the `d`-axis damper, then the `q`-axis dampers.
    windings: Vec<Winding>,
    omega_base: f64,
    y: Complex<f64>,
    speed_voltages: bool,
}

const ROUND_STATES: [&str; 6] = ["delta", "omega", "psif", "psi1d", "psi1q", "psi2q"];
const SALIENT_STATES: [&str; 5] = ["delta", "omega", "psif", "psi1d", "psi1q"];

/// The most states this machine has, plus the two voltage components.
const COLUMNS: usize = 8;

/// Below this flux, per unit, the iron is linear and the direction of the flux
/// means nothing.
const NO_FLUX: f64 = 1e-12;

/// The first winding behind a magnetizing reactance `xm`, from the reactance
/// `x` the axis shows with it, and its open-circuit time constant.
fn first_winding(xl: f64, xm: f64, x: f64, t0: f64) -> Winding {
    // x − x_l = X_m ∥ X_1, and T_0 = (X_m + X_1)/(Ω_b·R_1).
    let leak = x - xl;
    let x1 = xm * leak / (xm - leak);
    Winding {
        x: x1,
        r: (xm + x1) / t0,
    }
}

/// What the air-gap flux settles to, and the currents there.
struct AirGap {
    /// `ψ_ad` and `ψ_aq`.
    a: f64,
    b: f64,
    i_d: f64,
    i_q: f64,
    /// `∂/∂(ψ_ad, ψ_aq)` of the two current balances.
    g: [f64; 4],
}

/// The stator's currents as functions of the air-gap flux, the terminal voltage
/// and the speed: their partial derivatives.
struct StatorSlopes {
    by_a: (f64, f64),
    by_b: (f64, f64),
    by_vd: (f64, f64),
    by_vq: (f64, f64),
}

impl GenSaturated {
    pub fn round(p: GenRoundSaturatedParams, s_base: f64, f_nom: f64) -> Result<Self, InitError> {
        // Its constructor is what knows a valid parameter set.
        GenRound::new(p.machine, s_base, f_nom)?;
        let m = p.machine;
        let (xmd, xmq) = (m.xd - m.xl, m.xq - m.xl);
        let field = first_winding(m.xl, xmd, m.xdp, m.td0p);
        let damper = first_winding(m.xl, m.xdp - m.xl, m.xdpp, m.td0pp);
        let q1 = first_winding(m.xl, xmq, m.xqp, m.tq0p);
        let q2 = first_winding(m.xl, m.xqp - m.xl, m.xqpp, m.tq0pp);
        Self::new(
            Params::Round(p),
            [m.h, m.d, m.ra, m.xl, xmd, xmq, m.mbase],
            0.5 * (m.xdpp + m.xqpp),
            p.saturation,
            vec![field, damper, q1, q2],
            s_base,
            f_nom,
        )
    }

    pub fn salient(
        p: GenSalientSaturatedParams,
        s_base: f64,
        f_nom: f64,
    ) -> Result<Self, InitError> {
        GenSalient::new(p.machine, s_base, f_nom)?;
        let m = p.machine;
        // The unsaturated model never uses this order on the q axis; a winding
        // needs it.
        if m.xqpp <= m.xl {
            return Err(InitError::NonPositiveParameter {
                name: "xqpp - xl",
                value: m.xqpp - m.xl,
            });
        }
        let (xmd, xmq) = (m.xd - m.xl, m.xq - m.xl);
        let field = first_winding(m.xl, xmd, m.xdp, m.td0p);
        let damper = first_winding(m.xl, m.xdp - m.xl, m.xdpp, m.td0pp);
        let q1 = first_winding(m.xl, xmq, m.xqpp, m.tq0pp);
        Self::new(
            Params::Salient(p),
            [m.h, m.d, m.ra, m.xl, xmd, xmq, m.mbase],
            0.5 * (m.xdpp + m.xqpp),
            p.saturation,
            vec![field, damper, q1],
            s_base,
            f_nom,
        )
    }

    fn new(
        params: Params,
        [h, d, ra, xl, xmd, xmq, mbase]: [f64; 7],
        x_norton: f64,
        saturation: Saturation,
        windings: Vec<Winding>,
        s_base: f64,
        f_nom: f64,
    ) -> Result<Self, InitError> {
        // The stator equations are solved for the currents at a given flux,
        // which the leakage reactance is what allows.
        if xl <= 0.0 {
            return Err(InitError::NonPositiveParameter {
                name: "xl",
                value: xl,
            });
        }
        for (name, value) in [
            ("md", saturation.md),
            ("mq", saturation.mq),
            ("nd", saturation.nd),
            ("nq", saturation.nq),
        ] {
            if value < 0.0 {
                return Err(InitError::NonPositiveParameter { name, value });
            }
        }
        let k = mbase / s_base;
        Ok(Self {
            params,
            s_base,
            f_nom,
            h: h * k,
            d: d * k,
            ra: ra / k,
            xl: xl / k,
            xmd: xmd / k,
            xmq: xmq / k,
            saturation,
            windings: windings
                .into_iter()
                .map(|w| Winding {
                    x: w.x / k,
                    r: w.r / k,
                })
                .collect(),
            omega_base: std::f64::consts::TAU * f_nom,
            y: Complex::new(1.0, 0.0) / Complex::new(ra / k, x_norton / k),
            speed_voltages: false,
        })
    }

    /// Carry the rotor speed on the speed-voltage terms, and write the swing
    /// equation in torque. See [`machine`](super::machine)'s module doc.
    pub fn with_speed_voltages(mut self, on: bool) -> Self {
        self.speed_voltages = on;
        self
    }

    /// The speed factor on the flux-derived terms, and its derivative.
    fn speed(&self, omega: f64) -> (f64, f64) {
        if self.speed_voltages {
            (omega, 1.0)
        } else {
            (1.0, 0.0)
        }
    }

    fn mechanical(&self, p_m: f64, omega: f64) -> (f64, f64) {
        if self.speed_voltages {
            (p_m / omega, -p_m / (omega * omega))
        } else {
            (p_m, 0.0)
        }
    }

    /// The saturated magnetizing reactances at an air-gap flux of `(a, b)`.
    fn magnetizing(&self, a: f64, b: f64) -> (f64, f64) {
        let flux = a.hypot(b);
        if flux < NO_FLUX {
            return (self.xmd, self.xmq);
        }
        let s = &self.saturation;
        let md = self.xmd / (1.0 + s.md * flux.powf(s.nd));
        let mq = self.xmq / (1.0 + s.mq * flux.powf(s.nq));
        let cos2 = (a / flux).powi(2);
        let sin2 = (b / flux).powi(2);
        let m = md * cos2 + mq * sin2;
        let saliency = self.xmd - self.xmq;
        (m + saliency * sin2, m - saliency * cos2)
    }

    /// The two magnetizing currents `ψ_ad/X_md,sat` and `ψ_aq/X_mq,sat`, and
    /// their derivatives by `(a, b)`, row-major.
    fn magnetizing_current(&self, a: f64, b: f64) -> ([f64; 2], [f64; 4]) {
        let flux = a.hypot(b);
        if flux < NO_FLUX {
            return (
                [a / self.xmd, b / self.xmq],
                [1.0 / self.xmd, 0.0, 0.0, 1.0 / self.xmq],
            );
        }
        let (xd, xq) = self.magnetizing(a, b);
        let s = &self.saturation;
        // Each axis's reactance, and its slope by the flux.
        let slope = |x: f64, m: f64, n: f64| {
            let fall = 1.0 + m * flux.powf(n);
            (x / fall, -x * m * n * flux.powf(n - 1.0) / (fall * fall))
        };
        let (md, dmd) = slope(self.xmd, s.md, s.nd);
        let (mq, dmq) = slope(self.xmq, s.mq, s.nq);
        let (u, w) = (a / flux, b / flux);
        let (cos2, sin2) = (u * u, w * w);
        let saliency = self.xmd - self.xmq;
        // By each of a and b: the flux's slope, and cos²'s, sin² being 1 − cos².
        let by = |dflux: f64, dcos2: f64| {
            let dm = (dmd * cos2 + dmq * sin2) * dflux + (md - mq) * dcos2;
            (dm - saliency * dcos2, dm - saliency * dcos2)
        };
        let (dxd_da, dxq_da) = by(u, 2.0 * u * w * w / flux);
        let (dxd_db, dxq_db) = by(w, -2.0 * u * u * w / flux);
        (
            [a / xd, b / xq],
            [
                1.0 / xd - a * dxd_da / (xd * xd),
                -a * dxd_db / (xd * xd),
                -b * dxq_da / (xq * xq),
                1.0 / xq - b * dxq_db / (xq * xq),
            ],
        )
    }

    fn det(&self, w: f64) -> f64 {
        self.ra * self.ra + w * w * self.xl * self.xl
    }

    /// The stator equations, `v_d = −r_a·i_d + w·x_l·i_q − w·ψ_aq` and
    /// `v_q = −r_a·i_q − w·x_l·i_d + w·ψ_ad`, solved for the currents.
    fn currents(&self, a: f64, b: f64, v_d: f64, v_q: f64, w: f64) -> (f64, f64) {
        let (p, q) = (-w * b - v_d, w * a - v_q);
        let det = self.det(w);
        (
            (self.ra * p + w * self.xl * q) / det,
            (-w * self.xl * p + self.ra * q) / det,
        )
    }

    fn slopes(&self, w: f64) -> StatorSlopes {
        let det = self.det(w);
        let (r, x) = (self.ra / det, w * self.xl / det);
        StatorSlopes {
            by_a: (w * x, w * r),
            by_b: (-w * r, w * x),
            by_vd: (-r, x),
            by_vq: (-x, -r),
        }
    }

    /// The air-gap flux at rotor fluxes `psi`, found by Newton's method from
    /// the flux the unsaturated machine would have.
    fn air_gap(&self, psi: &[f64], v_d: f64, v_q: f64, w: f64) -> AirGap {
        let slopes = self.slopes(w);
        let pull = |axis: &[Winding], psi: &[f64]| {
            axis.iter().zip(psi).fold((0.0, 0.0), |(i, y), (c, psi)| {
                (i + psi / c.x, y + 1.0 / c.x)
            })
        };
        let (from_d, y_d) = pull(&self.windings[..2], &psi[..2]);
        let (from_q, y_q) = pull(&self.windings[2..], &psi[2..]);
        let (i_d0, i_q0) = self.currents(0.0, 0.0, v_d, v_q, w);

        // Both balances, linear but for the magnetizing currents.
        let balance = |a: f64, b: f64, m: [f64; 2]| {
            let i_d = i_d0 + slopes.by_a.0 * a + slopes.by_b.0 * b;
            let i_q = i_q0 + slopes.by_a.1 * a + slopes.by_b.1 * b;
            [m[0] + i_d + y_d * a - from_d, m[1] + i_q + y_q * b - from_q]
        };
        let slope = |dm: [f64; 4]| {
            [
                dm[0] + slopes.by_a.0 + y_d,
                dm[1] + slopes.by_b.0,
                dm[2] + slopes.by_a.1,
                dm[3] + slopes.by_b.1 + y_q,
            ]
        };
        let solve = |g: [f64; 4], f: [f64; 2]| {
            let det = g[0] * g[3] - g[1] * g[2];
            (
                (g[3] * f[0] - g[1] * f[1]) / det,
                (g[0] * f[1] - g[2] * f[0]) / det,
            )
        };

        let linear = slope([1.0 / self.xmd, 0.0, 0.0, 1.0 / self.xmq]);
        let (a, b) = solve(linear, balance(0.0, 0.0, [0.0, 0.0]));
        let (mut a, mut b) = (-a, -b);
        let saturates = self.saturation.md > 0.0 || self.saturation.mq > 0.0;
        for _ in 0..if saturates { 50 } else { 0 } {
            let (m, dm) = self.magnetizing_current(a, b);
            let (da, db) = solve(slope(dm), balance(a, b, m));
            (a, b) = (a - da, b - db);
            if da.abs().max(db.abs()) <= 1e-15 * (1.0 + a.abs().max(b.abs())) {
                break;
            }
        }
        let (i_d, i_q) = self.currents(a, b, v_d, v_q, w);
        AirGap {
            a,
            b,
            i_d,
            i_q,
            g: slope(self.magnetizing_current(a, b).1),
        }
    }
}

impl Machine for GenSaturated {
    fn tunable(&self) -> &'static [&'static str] {
        &["h", "d"]
    }

    fn parameter(&self, name: &str) -> Option<f64> {
        let (h, d) = match self.params {
            Params::Round(p) => (p.machine.h, p.machine.d),
            Params::Salient(p) => (p.machine.h, p.machine.d),
        };
        match name {
            "h" => Some(h),
            "d" => Some(d),
            _ => None,
        }
    }

    fn with_parameter(&self, name: &str, value: f64) -> Option<Box<dyn Machine>> {
        let set = |h: &mut f64, d: &mut f64| match name {
            "h" => {
                *h = value;
                Some(())
            }
            "d" => {
                *d = value;
                Some(())
            }
            _ => None,
        };
        let rebuilt = match self.params {
            Params::Round(mut p) => {
                set(&mut p.machine.h, &mut p.machine.d)?;
                Self::round(p, self.s_base, self.f_nom)
            }
            Params::Salient(mut p) => {
                set(&mut p.machine.h, &mut p.machine.d)?;
                Self::salient(p, self.s_base, self.f_nom)
            }
        };
        Some(Box::new(
            rebuilt.ok()?.with_speed_voltages(self.speed_voltages),
        ))
    }

    fn inertia(&self) -> f64 {
        self.h
    }

    fn n_states(&self) -> usize {
        2 + self.windings.len()
    }

    fn state_names(&self) -> &[&'static str] {
        match self.params {
            Params::Round(_) => &ROUND_STATES,
            Params::Salient(_) => &SALIENT_STATES,
        }
    }

    fn omega_index(&self) -> usize {
        1
    }

    fn norton_admittance(&self) -> Complex<f64> {
        self.y
    }

    fn derivatives(&self, x: &[f64], v: Complex<f64>, e_fd: f64, p_m: f64, out: &mut [f64]) {
        let (delta, omega, psi) = (x[0], x[1], &x[2..]);
        let (w, _) = self.speed(omega);
        let (v_d, v_q) = GenTransient::to_dq(delta, v);
        let g = self.air_gap(psi, v_d, v_q, w);
        let (mech, _) = self.mechanical(p_m, omega);
        // The leakage's share of the torque cancels: c_e = ψ_d·i_q − ψ_q·i_d.
        let c_e = g.a * g.i_q - g.b * g.i_d;

        out[0] = self.omega_base * (omega - 1.0);
        out[1] = (mech - c_e - self.d * (omega - 1.0)) / (2.0 * self.h);
        for (k, (c, psi)) in self.windings.iter().zip(psi).enumerate() {
            let gap = if k < 2 { g.a } else { g.b };
            out[2 + k] = -c.r * (psi - gap) / c.x;
        }
        // One per unit of field voltage is what holds one per unit of flux with
        // no load and no saturation.
        out[2] += self.windings[0].r * e_fd / self.xmd;
    }

    fn injection(&self, x: &[f64], v: Complex<f64>) -> Complex<f64> {
        let (w, _) = self.speed(x[1]);
        let (v_d, v_q) = GenTransient::to_dq(x[0], v);
        let g = self.air_gap(&x[2..], v_d, v_q, w);
        GenTransient::from_dq(x[0], g.i_d, g.i_q) + self.y * v
    }

    fn jacobian(
        &self,
        x: &[f64],
        v: Complex<f64>,
        _e_fd: f64,
        p_m: f64,
        out: &mut MachineJacobian,
    ) {
        let n = self.n_states();
        let (delta, omega, psi) = (x[0], x[1], &x[2..]);
        let (w, dw) = self.speed(omega);
        let (_, dmech) = self.mechanical(p_m, omega);
        let (sd, cd) = delta.sin_cos();
        let (v_d, v_q) = GenTransient::to_dq(delta, v);
        let gap = self.air_gap(psi, v_d, v_q, w);
        let (a, b, i_d, i_q) = (gap.a, gap.b, gap.i_d, gap.i_q);
        let s = self.slopes(w);
        let two_h = 2.0 * self.h;

        // Columns: the states, then v_re and v_im. First the currents' slopes
        // with the flux held, and what each column pulls from the windings.
        let mut di_d = [0.0; COLUMNS];
        let mut di_q = [0.0; COLUMNS];
        for (k, dv_d, dv_q) in [(0, v_q, -v_d), (n, sd, cd), (n + 1, -cd, sd)] {
            di_d[k] = s.by_vd.0 * dv_d + s.by_vq.0 * dv_q;
            di_q[k] = s.by_vd.1 * dv_d + s.by_vq.1 * dv_q;
        }
        // The speed is in the coefficients and in the determinant.
        let (det, xl, ra) = (self.det(w), self.xl, self.ra);
        let ddet = 2.0 * w * xl * xl;
        di_d[1] = dw * (-ra * b + 2.0 * w * xl * a - xl * v_q - i_d * ddet) / det;
        di_q[1] = dw * (2.0 * w * xl * b + xl * v_d + ra * a - i_q * ddet) / det;

        // The flux moves so that both balances still hold.
        let mut da = [0.0; COLUMNS];
        let mut db = [0.0; COLUMNS];
        let g = gap.g;
        let det_g = g[0] * g[3] - g[1] * g[2];
        for k in 0..n + 2 {
            let (mut f_d, mut f_q) = (-di_d[k], -di_q[k]);
            if (2..n).contains(&k) {
                let pull = 1.0 / self.windings[k - 2].x;
                if k < 4 { f_d += pull } else { f_q += pull }
            }
            da[k] = (g[3] * f_d - g[1] * f_q) / det_g;
            db[k] = (g[0] * f_q - g[2] * f_d) / det_g;
            di_d[k] += s.by_a.0 * da[k] + s.by_b.0 * db[k];
            di_q[k] += s.by_a.1 * da[k] + s.by_b.1 * db[k];
        }

        let dce = |k: usize| da[k] * i_q + a * di_q[k] - db[k] * i_d - b * di_d[k];
        out.dfdx[1] = self.omega_base;
        for k in 0..n {
            out.dfdx[n + k] = -dce(k) / two_h;
        }
        out.dfdx[n + 1] += (dmech - self.d) / two_h;
        for (j, c) in self.windings.iter().enumerate() {
            let row = 2 + j;
            let by = if j < 2 { &da } else { &db };
            for k in 0..n {
                out.dfdx[row * n + k] = c.r * by[k] / c.x;
            }
            out.dfdx[row * n + row] -= c.r / c.x;
            for col in 0..2 {
                out.dfdv[2 * row + col] = c.r * by[n + col] / c.x;
            }
        }
        for col in 0..2 {
            out.dfdv[2 + col] = -dce(n + col) / two_h;
        }
        out.dfde[2] = self.windings[0].r / self.xmd;
        out.dfdp[1] = if self.speed_voltages {
            1.0 / (omega * two_h)
        } else {
            1.0 / two_h
        };

        for k in 0..n {
            let mut d = GenTransient::from_dq(delta, di_d[k], di_q[k]);
            if k == 0 {
                // The rotation turns the currents as well.
                d += Complex::new(i_d * cd - i_q * sd, i_d * sd + i_q * cd);
            }
            out.didx[k] = d.re;
            out.didx[n + k] = d.im;
        }
        let d_re = GenTransient::from_dq(delta, di_d[n], di_q[n]) + self.y;
        let d_im = GenTransient::from_dq(delta, di_d[n + 1], di_q[n + 1])
            + self.y * Complex::new(0.0, 1.0);
        out.didv = [d_re.re, d_im.re, d_re.im, d_im.im];
    }

    fn initialize(&mut self, v: Complex<f64>, s: Complex<f64>) -> Result<MachineInit, InitError> {
        if v.norm() == 0.0 {
            return Err(InitError::ZeroTerminalVoltage);
        }
        let i = (s / v).conj();
        // The rotor's angle locates the q axis through the saturated reactance,
        // which depends on how the air-gap flux lies between the axes, so on
        // the angle. Its magnitude does not, and the rest is a quick iteration.
        let (mut xmd, mut xmq) = (self.xmd, self.xmq);
        for _ in 0..200 {
            let delta = (v + Complex::new(self.ra, self.xl + xmq) * i).arg();
            let (v_d, v_q) = GenTransient::to_dq(delta, v);
            let (i_d, i_q) = GenTransient::to_dq(delta, i);
            let a = v_q + self.ra * i_q + self.xl * i_d;
            let b = -v_d - self.ra * i_d + self.xl * i_q;
            let next = self.magnetizing(a, b);
            let moved = (next.0 - xmd).abs().max((next.1 - xmq).abs());
            (xmd, xmq) = next;
            if moved <= 1e-15 * self.xmd {
                break;
            }
        }
        let delta = (v + Complex::new(self.ra, self.xl + xmq) * i).arg();
        let (_, v_q) = GenTransient::to_dq(delta, v);
        let (i_d, i_q) = GenTransient::to_dq(delta, i);
        let a = v_q + self.ra * i_q + self.xl * i_d;
        let b = -xmq * i_q;
        // At rest only the field carries current, and it magnetizes the rotor
        // against the armature.
        let i_f = a / xmd + i_d;
        let mut states = vec![delta, 1.0, a + self.windings[0].x * i_f, a];
        states.resize(self.n_states(), b);
        Ok(MachineInit {
            states,
            e_fd: self.xmd * i_f,
            p_m: a * i_q - b * i_d,
        })
    }
}
