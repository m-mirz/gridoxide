//! Transformer admittances: taps, vector groups, earthing and three-winding star points.

use num_complex::Complex;

use super::{Transformer3PhSeq, branch_calc_param};

/// The four 3×3 phase-domain blocks of a three-phase branch, `[Yff, Yft, Ytf,
/// Ytt]`, the order of [`branch_calc_param`]'s four scalars.
///
/// Unlike a line's, a transformer's positive and negative sequences differ once
/// its clock phase shift is in, so this needs the full Fortescue product rather
/// than the closed form a passive branch admits.
pub fn transformer3ph_blocks(t: &Transformer3PhSeq) -> [[[Complex<f64>; 3]; 3]; 4] {
    [0, 1, 2, 3].map(|i| fortescue_to_phase(t.y0[i], t.y1[i], t.y2[i]))
}

/// Computes the complex off-nominal tap ratio `k · exp(j·clock·π/6)` from a
/// numerator/denominator voltage pair. `u_num`/`u_denom` are the (possibly
/// tap-adjusted) nameplate voltages on the two sides; the magnitude ratio
/// `u_num/u_denom` gives `k`. Used both by `transformer_tap` (2-winding) and
/// the three-winding/asymmetric-transformer paths.
pub fn tap_ratio_from_voltages(u_num: f64, u_denom: f64, clock: i32) -> Complex<f64> {
    Complex::from_polar(u_num / u_denom, clock as f64 * std::f64::consts::PI / 6.0)
}

/// Converts sequence-domain admittances `(y0, y1, y2)` to the 3×3 phase-domain
/// tensor via the Fortescue transform `Yabc = A · diag(y0,y1,y2) · A⁻¹`, where
/// `A = [[1,1,1],[1,a²,a],[1,a,a²]]`, `a = exp(j·2π/3)`. Degenerates to
/// `seq_to_phase_shunt`'s `(2y1+y0)/3` / `(y0−y1)/3` formula when `y1 == y2`.
fn fortescue_to_phase(
    y0: Complex<f64>,
    y1: Complex<f64>,
    y2: Complex<f64>,
) -> [[Complex<f64>; 3]; 3] {
    let one = Complex::new(1.0, 0.0);
    let a = Complex::from_polar(1.0, 2.0 * std::f64::consts::PI / 3.0);
    let a2 = a * a;
    let big_a = [[one, one, one], [one, a2, a], [one, a, a2]];
    let a_inv = [[one, one, one], [one, a, a2], [one, a2, a]];
    let y_seq = [y0, y1, y2];
    let mut out = [[Complex::new(0.0, 0.0); 3]; 3];
    for p in 0..3 {
        for q in 0..3 {
            let mut sum = Complex::new(0.0, 0.0);
            for k in 0..3 {
                sum += big_a[p][k] * y_seq[k] * a_inv[k][q] / 3.0;
            }
            out[p][q] = sum;
        }
    }
    out
}

/// PGM's `WindingType` codes, as they appear on `PgmTransformer`'s
/// `winding_from`/`winding_to` (`common/enum.hpp`).
pub const WYE: u8 = 0;

pub const WYE_N: u8 = 1;

pub const DELTA: u8 = 2;

pub const ZIGZAG: u8 = 3;

pub const ZIGZAG_N: u8 = 4;

/// Whether a winding offers the zero sequence a path of its own, given what
/// sits on the other side — PGM's `zero_seq_available` lambda
/// (`component/transformer.hpp`). A wye_n winding needs the other side to be
/// wye_n or delta to have somewhere for zero-sequence current to go; a
/// zigzag_n winding always does; nothing else ever does.
///
/// The sides where this is false are exactly the ones that pick up the
/// artificial low-susceptance term, which exists to keep such a side from
/// floating free of ground in the zero-sequence network (an all-zero row is
/// a singular matrix, not a physical answer).
fn zero_seq_available(this_side: u8, other_side: u8) -> bool {
    match this_side {
        WYE_N => other_side == WYE_N || other_side == DELTA,
        ZIGZAG_N => true,
        _ => false,
    }
}

/// What a transformer's zero sequence meets beyond its positive-sequence values, per unit.
#[derive(Clone, Copy, Debug, Default)]
pub struct TransformerEarth {
    /// Its series impedance. `None`: the positive sequence's, a tenth of it at a zigzag winding.
    pub z0: Option<Complex<f64>>,
    /// Between each grounded winding's neutral and earth, on the base of that side.
    pub neutral: [Complex<f64>; 2],
}

/// Computes sequence-domain `(y0, y1, y2)` branch admittance parameters
/// (each `[yff, yft, ytf, ytt]`) for a two-winding transformer, needed for
/// asymmetric (3-phase) power flow and for short-circuit calculation.
///
/// Positive/negative sequence reuse `branch_calc_param` with the tap rotated
/// by ±clock (mirrors PGM's `asym_calc_param`).
///
/// Zero sequence follows PGM's own general algorithm
/// (`component/transformer.hpp`, the `sc_calc_param`/`calc_param_asym` zero-
/// sequence block) rather than enumerating winding pairs. Four cases, in
/// PGM's own order — the first three are mutually exclusive, the zigzag pair
/// is additive on top:
///
/// - **YNyn** — the full two-port zero-sequence branch, `z0_series =
///   1/y_series + 3·(z_grounding_to + z_grounding_from/k²)`, with the tap's
///   phase picking up a 180° flip for clock ∈ {2, 6, 10} (reverse-connected
///   variants).
/// - **YN\*** (from side wye_n, in service) — a ground path via the
///   magnetizing branch, plus a path via the series impedance when the *other*
///   side is delta; a one-port term on `yff`, scaled by `1/k²`.
/// - **\*yn** (to side wye_n, in service) — the mirror, a one-port term on
///   `ytt`. Dyn is this case, and was the only form of it gridoxide
///   previously implemented.
/// - **ZN\*/\*zn** — a zigzag_n winding's zero-sequence impedance is taken as
///   10% of its positive-sequence value.
///
/// Then every side without a zero-sequence path of its own
/// (`zero_seq_available`, private) and in service picks up
/// `−j·1e-8·sn/s_base/uk`.
///
/// # Two modelling substitutions
///
/// gridoxide has no `i0_zero_sequence`/`p0_zero_sequence` fields on
/// `PgmTransformer`, so the zero-sequence magnetizing admittance is taken as
/// the positive-sequence one, `y0_shunt = y_shunt`. That is not an
/// approximation this crate invents: it is exactly what PGM computes when
/// those two fields are left unset, since it defaults `i0_zero_sequence` to
/// `i0` and `p0_zero_sequence` to `p0` in that case.
///
/// Likewise there are no grounding-impedance fields there. What `earth` says
/// is for data that has them: its default is PGM's, solidly grounded neutrals
/// and a zero-sequence series impedance like the positive one.
pub fn transformer_seq_params(
    y_series: Complex<f64>,
    y_shunt: Complex<f64>,
    tap: Complex<f64>,
    from_status: u8,
    to_status: u8,
    winding_from: u8,
    winding_to: u8,
    sn: f64,
    uk: f64,
    s_base_va: f64,
    clock: i32,
    earth: TransformerEarth,
) -> ([Complex<f64>; 4], [Complex<f64>; 4], [Complex<f64>; 4]) {
    let zero = Complex::new(0.0, 0.0);
    let y1 = branch_calc_param(y_series, y_shunt, tap, from_status, to_status);
    let y2 = branch_calc_param(y_series, y_shunt, tap.conj(), from_status, to_status);

    let k = tap.norm();
    // See the doc comment: PGM's own default when the zero-sequence
    // magnetizing fields are unset, which is the only case gridoxide models.
    let y0_shunt = y_shunt;

    let y0_own = earth.z0.map_or(y_series, |z| 1.0 / z);
    // The neutral's impedance carries three times the zero-sequence current.
    let (earth_from, earth_to) = (3.0 * earth.neutral[0] / (k * k), 3.0 * earth.neutral[1]);
    let behind = |y: Complex<f64>, z: Complex<f64>| if z == zero { y } else { y / (1.0 + y * z) };

    let mut y0 = [zero; 4];
    if winding_from == WYE_N && winding_to == WYE_N {
        let phase_shift_0 = if matches!(clock, 2 | 6 | 10) {
            std::f64::consts::PI
        } else {
            0.0
        };
        let tap0 = Complex::from_polar(k, phase_shift_0);
        let y = behind(y0_own, earth_from + earth_to);
        y0 = branch_calc_param(y, y0_shunt, tap0, from_status, to_status);
    } else if winding_from == WYE_N && from_status == 1 {
        // YN*: ground path via the magnetizing branch, plus one via zk when
        // the other side is delta.
        let mut y = y0_shunt;
        if winding_to == DELTA {
            y += y0_own;
        }
        // Guarded exactly as PGM guards it: with no magnetizing branch and no
        // delta on the far side there is no zero-sequence path at all, and
        // `1/y` would be a division by zero rather than the zero it means.
        if y != zero {
            y0[0] = behind(y, earth_from) / (k * k);
        }
    } else if winding_to == WYE_N && to_status == 1 {
        // *yn — the mirror of the above. Dyn lands here.
        let mut y = y0_shunt;
        if winding_from == DELTA {
            y += y0_own;
        }
        if y != zero {
            y0[3] = behind(y, earth_to);
        }
    }

    // Zigzag windings are additive on top of the above, not an alternative to
    // it — PGM writes these as separate `if`s, not `else if`s. A zigzag_n
    // winding's zero-sequence series impedance is approximated as 10% of its
    // positive-sequence value, so its admittance is 10x.
    let zigzag = earth.z0.map_or(y_series * 10.0, |z| 1.0 / z);
    if winding_from == ZIGZAG_N && from_status == 1 {
        y0[0] = behind(zigzag, earth_from) / (k * k);
    }
    if winding_to == ZIGZAG_N && to_status == 1 {
        y0[3] = behind(zigzag, earth_to);
    }

    let low_susceptance = -1e-8 * sn / s_base_va / uk;
    if !zero_seq_available(winding_from, winding_to) && from_status == 1 {
        y0[0] += Complex::new(0.0, low_susceptance);
    }
    if !zero_seq_available(winding_to, winding_from) && to_status == 1 {
        y0[3] += Complex::new(0.0, low_susceptance);
    }

    (y0, y1, y2)
}

/// Computes the complex off-nominal tap ratio k·exp(j·clock·π/6) from transformer nameplate data.
///
/// `tap_pos` is clamped to `[min(tap_min, tap_max), max(tap_min, tap_max)]` before use, mirroring
/// PGM's own `Transformer::tap_limit` — real-world converted data (e.g. pandapower's MATPOWER-derived
/// test cases) can carry a `tap_pos` outside that range for transformers with no adjustable tap
/// changer (`tap_min == tap_max`), and PGM's reference implementation silently clamps rather than
/// applying the out-of-range offset.
pub fn transformer_tap(
    u1: f64,
    u2: f64,
    tap_side: u8,
    tap_pos: i32,
    tap_min: i32,
    tap_max: i32,
    tap_nom: i32,
    tap_size: f64,
    clock: i32,
    u1_rated: f64,
    u2_rated: f64,
) -> Complex<f64> {
    let tap_pos = tap_pos.clamp(tap_min.min(tap_max), tap_min.max(tap_max));
    let delta = (tap_pos - tap_nom) as f64 * tap_size;
    let (u1_tapped, u2_tapped) = if tap_side == 0 {
        (u1 + delta, u2)
    } else {
        (u1, u2 + delta)
    };
    // `k = (u1/u2) / (u1_rated/u2_rated)`, matching power-grid-model's
    // `transformer.hpp:194` exactly. Both halves matter:
    //
    // - the *nameplate* ratio `u1/u2` is what the windings actually do, tap
    //   included;
    // - the *node* ratings are the per-unit bases the Y-bus is expressed in.
    //
    // Their quotient is the off-nominal ratio. Taking only `(u1 + delta)/u1` —
    // as this did until the `vision-validation-network` fixture exposed it —
    // cancels the nameplate against itself and drops the node bases entirely,
    // so a transformer whose nameplate ratio differs from its nodes' rating
    // ratio is modelled as though it did not. That is ordinary data, not an
    // edge case: 20 of that fixture's 22 transformers are 10750/420 units on a
    // 10500 V node, a 2.4% ratio silently lost.
    tap_ratio_from_voltages(u1_tapped * u2_rated, u2_tapped * u1_rated, clock)
}

/// Computes per-unit series and shunt admittances from transformer nameplate data.
/// Both are referenced to the to-side (u2) voltage base.
/// Like `transformer_admittances`, but with separately specified nameplate
/// ("to"-field, used for absolute impedance/shunt magnitude scaling) and rated
/// ("to"-base, used for the per-unit base) to-side voltages — needed when the
/// two differ, as for a three-winding transformer's internal star leg, whose
/// nameplate voltage tracks the tapped side while its per-unit base stays
/// pinned to the physical node's rated voltage. `uk`/`pk` may be negative (as
/// PGM's three-winding delta→wye conversion can produce); the sign of `uk` is
/// carried onto the series reactance, matching PGM's `transformer_params()`.
pub fn transformer_admittances_ex(
    u_field: f64,
    u_base: f64,
    sn: f64,
    uk: f64,
    pk: f64,
    i0: f64,
    p0: f64,
    s_base_va: f64,
) -> (Complex<f64>, Complex<f64>) {
    let base_y_to = s_base_va / (u_base * u_base);
    let uk_sign = if uk >= 0.0 { 1.0 } else { -1.0 };
    let z_abs = uk.abs() * u_field * u_field / sn;
    let r_ohm = pk * u_field * u_field / (sn * sn);
    let x_sq = z_abs * z_abs - r_ohm * r_ohm;
    let x_ohm = uk_sign * if x_sq > 0.0 { x_sq.sqrt() } else { 0.0 };
    let y_series = Complex::new(1.0, 0.0) / Complex::new(r_ohm, x_ohm) / base_y_to;
    let g_fe = p0 / (u_field * u_field);
    let y_sh_abs = i0 * sn / (u_field * u_field);
    let b_sq = y_sh_abs * y_sh_abs - g_fe * g_fe;
    let b_m = if b_sq > 0.0 { -b_sq.sqrt() } else { 0.0 };
    let y_shunt = Complex::new(g_fe, b_m) / base_y_to;
    (y_series, y_shunt)
}

pub fn transformer_admittances(
    u2: f64,
    sn: f64,
    uk: f64,
    pk: f64,
    i0: f64,
    p0: f64,
    s_base_va: f64,
) -> (Complex<f64>, Complex<f64>) {
    transformer_admittances_ex(u2, u2, sn, uk, pk, i0, p0, s_base_va)
}

/// Computes the three-winding transformer's delta→wye (star-equivalent)
/// short-circuit voltage and loss parameters `(uk_T1, uk_T2, uk_T3)` and
/// `(pk_T1, pk_T2, pk_T3)`, referenced to side 1's power base. Mirrors PGM's
/// `ThreeWindingTransformer::calculate_uk`/`calculate_pk` (tap-dependent
/// `uk_min`/`uk_max` adjustment is not implemented — this three-winding
/// support only covers fixtures with no such tap-dependent impedance range).
pub fn three_winding_star_params(
    sn_1: f64,
    sn_2: f64,
    sn_3: f64,
    uk_12: f64,
    uk_13: f64,
    uk_23: f64,
    pk_12: f64,
    pk_13: f64,
    pk_23: f64,
) -> ((f64, f64, f64), (f64, f64, f64)) {
    let uk_12r = uk_12 * sn_1 / sn_1.min(sn_2);
    let uk_13r = uk_13 * sn_1 / sn_1.min(sn_3);
    let uk_23r = uk_23 * sn_1 / sn_2.min(sn_3);
    let uk_t1p = 0.5 * (uk_12r + uk_13r - uk_23r);
    let uk_t2p = 0.5 * (uk_12r + uk_23r - uk_13r);
    let uk_t3p = 0.5 * (uk_13r + uk_23r - uk_12r);
    let uk = (uk_t1p, uk_t2p * (sn_2 / sn_1), uk_t3p * (sn_3 / sn_1));

    let pk_12r = pk_12 * (sn_1 / sn_1.min(sn_2)).powi(2);
    let pk_13r = pk_13 * (sn_1 / sn_1.min(sn_3)).powi(2);
    let pk_23r = pk_23 * (sn_1 / sn_2.min(sn_3)).powi(2);
    let pk_t1p = 0.5 * (pk_12r + pk_13r - pk_23r);
    let pk_t2p = 0.5 * (pk_12r + pk_23r - pk_13r);
    let pk_t3p = 0.5 * (pk_13r + pk_23r - pk_12r);
    let pk = (
        pk_t1p,
        pk_t2p * (sn_2 / sn_1).powi(2),
        pk_t3p * (sn_3 / sn_1).powi(2),
    );

    (uk, pk)
}
