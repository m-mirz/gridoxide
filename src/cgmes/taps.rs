//! The positions of CGMES tap changers: what each does to the voltage and the reactance.

use std::collections::HashMap;

use num_complex::Complex;

use crate::model::TapStep;

use super::{CgmesError, CimDataset, Element, GetI64, by_type, get, missing, own};

/// What the tap changer on a `PowerTransformerEnd` does at one step.
#[derive(PartialEq)]
pub(super) struct TapEffect {
    /// The ratio it adds at its own end.
    pub(super) tap: Complex<f64>,
    /// The reactance of its own end, ohm, where a phase changer's `xMin` and `xMax` tell it.
    pub(super) x_override: Option<f64>,
    /// What a table's step multiplies the transformer's resistance and reactance by. They need not
    /// be given at the end the changer is on.
    pub(super) scale: Option<[f64; 2]>,
}

/// A ratio and a phase tap changer on one end act together: CGMES allows both,
/// and a UCTE transformer regulating ratio and angle is converted to exactly
/// that. Their ratios multiply; an impedance the phase changer sets wins.
fn combine(ratio: Option<TapEffect>, phase: Option<TapEffect>) -> Option<TapEffect> {
    match (ratio, phase) {
        (Some(r), Some(p)) => Some(p.with(&r)),
        (r, p) => r.or(p),
    }
}

impl TapEffect {
    /// A phase changer's, with the ratio changer's `held` on the same end.
    fn with(self, held: &TapEffect) -> Self {
        let own = self.x_override.is_some() || self.scale.is_some();
        Self {
            tap: self.tap * held.tap,
            x_override: self.x_override,
            scale: if own { self.scale } else { held.scale },
        }
    }

    /// As a step of the model. `z` is the transformer's resistance and reactance, of this end if
    /// `own` says so.
    pub(super) fn step(&self, z: [f64; 2], own: bool) -> TapStep {
        TapStep {
            ratio: self.tap.norm(),
            angle: self.tap.arg().to_degrees(),
            r: self.scale.map(|[r, _]| z[0] * r),
            x: (self.scale.map(|[_, x]| z[1] * x)).or(self.x_override.filter(|_| own)),
        }
    }
}

/// What a table's point multiplies the impedance by. It has the deviations in percent.
fn scale(point: &Element) -> [f64; 2] {
    ["TapChangerTablePoint.r", "TapChangerTablePoint.x"]
        .map(|key| 1.0 + point.get_f64(key).unwrap_or(0.0) / 100.0)
}

/// The step a tap changer is at: the SSH's `step`, else the EQ's `normalStep`, as an equipment's
/// `normallyInService` stands in for its `inService`. A CGM's SSH may leave out a changer whose
/// transformer its TP has on no node, while the transformer is still connected by its switches.
pub(super) fn step_of(tc: &Element) -> Option<f64> {
    (tc.get_f64("TapChanger.step"))
        .or_else(|| tc.get_i64("TapChanger.normalStep").map(|s| s as f64))
}

/// Every position of one tap changer, before the owning transformer folds in its structural ratio.
pub(super) struct RawTapTable {
    pub(super) low: i32,
    pub(super) position: i32,
    pub(super) neutral: i32,
    /// One per position, from `low` upwards.
    pub(super) effects: Vec<TapEffect>,
}

/// `end_mrid -> tap-changer mrid`, one map per tap changer subtype, built
/// once up front rather than scanned per transformer end.
pub(super) struct TapChangerIndex {
    pub(super) ratio: HashMap<String, String>,
    pub(super) phase_asym: HashMap<String, String>,
    pub(super) phase_sym: HashMap<String, String>,
    pub(super) phase_linear: HashMap<String, String>,
    /// end mrid -> (tabular tap changer mrid, its own PhaseTapChangerTable mrid)
    pub(super) phase_tabular: HashMap<String, (String, String)>,
}

impl TapChangerIndex {
    pub(super) fn build(ds: &CimDataset) -> Self {
        // The changers of a class, by the end each is at.
        let by_end = |class: &str, end: &str| -> HashMap<String, String> {
            by_type(ds, class)
                .iter()
                .filter_map(|mrid| {
                    let end = get(ds, mrid, class)?.get_ref(end)?;
                    Some((end.to_string(), mrid.clone()))
                })
                .collect()
        };
        let ratio = by_end("RatioTapChanger", "RatioTapChanger.TransformerEnd");
        let phase = |class| by_end(class, "PhaseTapChanger.TransformerEnd");
        let phase_asym = phase("PhaseTapChangerAsymmetrical");
        let phase_sym = phase("PhaseTapChangerSymmetrical");
        let phase_linear = phase("PhaseTapChangerLinear");
        let mut phase_tabular = HashMap::new();
        for mrid in by_type(ds, "PhaseTapChangerTabular") {
            if let Some(ptc) = get(ds, mrid, "PhaseTapChangerTabular")
                && let (Some(end), Some(table)) = (
                    ptc.get_ref("PhaseTapChanger.TransformerEnd"),
                    ptc.get_ref("PhaseTapChangerTabular.PhaseTapChangerTable"),
                )
            {
                phase_tabular.insert(end.to_string(), (mrid.clone(), table.to_string()));
            }
        }
        TapChangerIndex {
            ratio,
            phase_asym,
            phase_sym,
            phase_linear,
            phase_tabular,
        }
    }

    /// How many tap changers on this end have no `step` and are read at their `normalStep`.
    pub(super) fn at_normal_step(&self, ds: &CimDataset, end_mrid: &str) -> usize {
        let on_end = [
            self.ratio.get(end_mrid),
            self.phase_asym.get(end_mrid),
            self.phase_sym.get(end_mrid),
            self.phase_linear.get(end_mrid),
            self.phase_tabular.get(end_mrid).map(|(m, _)| m),
        ];
        (on_end.into_iter().flatten())
            .filter_map(|m| ds.entries.get(m.as_str()))
            .filter(|tc| {
                tc.get_f64("TapChanger.step").is_none()
                    && tc.get_i64("TapChanger.normalStep").is_some()
            })
            .count()
    }

    /// `xtx` is the owning `PowerTransformerEnd`'s own static `x` — needed as
    /// the fallback base reactance when `xMin` is absent/non-positive,
    /// mirroring `CgmesPhaseTapChangerBuilder.getXMin()`.
    pub(super) fn effect_for_end(
        &self,
        ds: &CimDataset,
        end_mrid: &str,
        xtx: f64,
    ) -> Result<Option<TapEffect>, CgmesError> {
        let ratio = self.ratio_effect(ds, end_mrid)?;
        let phase = self.phase_effect(ds, end_mrid, xtx)?;
        Ok(combine(ratio, phase))
    }

    /// The `RatioTapChanger` on this end at its step, if there is one.
    fn ratio_effect(
        &self,
        ds: &CimDataset,
        end_mrid: &str,
    ) -> Result<Option<TapEffect>, CgmesError> {
        if let Some(mrid) = self.ratio.get(end_mrid) {
            let rtc = own(ds, mrid, "RatioTapChanger")?;
            let step = step_of(rtc).ok_or_else(|| missing("RatioTapChanger", mrid, "step"))?;
            if let Some(table_ref) = rtc.get_ref("RatioTapChanger.RatioTapChangerTable") {
                if let Some(effect) = ratio_tap_table(ds, table_ref, step.round() as i64) {
                    return Ok(Some(effect));
                }
            }
            let neutral = rtc.get_i64("TapChanger.neutralStep").unwrap_or(0) as f64;
            let inc = rtc
                .get_f64("RatioTapChanger.stepVoltageIncrement")
                .unwrap_or(0.0);
            let ratio = 1.0 + (step - neutral) * inc / 100.0;
            return Ok(Some(TapEffect {
                tap: Complex::new(ratio, 0.0),
                x_override: None,
                scale: None,
            }));
        }
        Ok(None)
    }

    /// The phase tap changer on this end at its step, whichever subtype, if
    /// there is one.
    fn phase_effect(
        &self,
        ds: &CimDataset,
        end_mrid: &str,
        xtx: f64,
    ) -> Result<Option<TapEffect>, CgmesError> {
        if let Some(mrid) = self.phase_asym.get(end_mrid) {
            let ptc = own(ds, mrid, "PhaseTapChangerAsymmetrical")?;
            let theta_deg = ptc
                .get_f64("PhaseTapChangerAsymmetrical.windingConnectionAngle")
                .ok_or_else(|| {
                    missing(
                        "PhaseTapChangerAsymmetrical",
                        mrid,
                        "windingConnectionAngle",
                    )
                })?;
            return Ok(Some(phase_tap_asymmetrical(
                ptc, mrid, theta_deg, xtx, None,
            )?));
        }
        if let Some(mrid) = self.phase_sym.get(end_mrid) {
            let ptc = own(ds, mrid, "PhaseTapChangerSymmetrical")?;
            return Ok(Some(phase_tap_symmetrical(ptc, mrid, xtx, None)?));
        }
        if let Some(mrid) = self.phase_linear.get(end_mrid) {
            let ptc = own(ds, mrid, "PhaseTapChangerLinear")?;
            return Ok(Some(phase_tap_linear(ptc, mrid, xtx, None)?));
        }
        if let Some((ptc_mrid, table_mrid)) = self.phase_tabular.get(end_mrid) {
            let ptc = own(ds, ptc_mrid, "PhaseTapChangerTabular")?;
            let step =
                step_of(ptc).ok_or_else(|| missing("PhaseTapChangerTabular", ptc_mrid, "step"))?;
            return Ok(Some(phase_tap_tabular(
                ds,
                ptc_mrid,
                table_mrid,
                step.round() as i64,
            )?));
        }
        Ok(None)
    }

    /// The `TapChanger` base of whichever subtype sits on this end — where
    /// `TapChangerControl` and `controlEnabled` live, regardless of subtype.
    pub(super) fn control_of(
        &self,
        ds: &CimDataset,
        end_mrid: &str,
    ) -> Option<(Option<String>, bool)> {
        let read = |tc: &Element| {
            (
                tc.get_ref("TapChanger.TapChangerControl")
                    .map(str::to_string),
                tc.get_bool("TapChanger.controlEnabled") == Some(true),
            )
        };
        if let Some(m) = self.ratio.get(end_mrid) {
            return get(ds, m, "RatioTapChanger").map(|t| read(t));
        }
        if let Some(m) = self.phase_asym.get(end_mrid) {
            return get(ds, m, "PhaseTapChangerAsymmetrical").map(|t| read(t));
        }
        if let Some(m) = self.phase_sym.get(end_mrid) {
            return get(ds, m, "PhaseTapChangerSymmetrical").map(|t| read(t));
        }
        if let Some(m) = self.phase_linear.get(end_mrid) {
            return get(ds, m, "PhaseTapChangerLinear").map(|t| read(t));
        }
        if let Some((m, _)) = self.phase_tabular.get(end_mrid) {
            return get(ds, m, "PhaseTapChangerTabular").map(|t| read(t));
        }
        None
    }

    /// Every position of the tap changer on `end_mrid`, not just the one the
    /// SSH profile currently names.
    ///
    /// [`effect_for_end`](Self::effect_for_end) evaluates one step and throws
    /// the rest away, which is all a fixed-tap power flow ever wanted. Anything
    /// that *moves* a tap needs the discarded half back: the map from position
    /// to ratio and angle is nonlinear, and for a table-driven changer it is
    /// not even regular, so it cannot be reconstructed from the current value
    /// plus a step size.
    ///
    /// Shares every formula with `effect_for_end` rather than reimplementing
    /// them — the helpers take the step to evaluate at, and this loops
    /// `lowStep..=highStep`. The current step therefore reads back from the
    /// table bit-for-bit identical to what the single-step path returns.
    ///
    /// A `PhaseTapChangerTabular` or table-driven `RatioTapChanger` whose table
    /// has no row for some position in range yields no changer at all rather
    /// than a table with holes: a position that cannot be evaluated is one a
    /// control must never select.
    pub(super) fn steps_for_end(
        &self,
        ds: &CimDataset,
        end_mrid: &str,
        xtx: f64,
    ) -> Result<Option<RawTapTable>, CgmesError> {
        // `(low, high, neutral, current)` plus a per-step evaluator, chosen by
        // whichever subtype owns this end.
        let build =
            |tc: &Element, eval: &dyn Fn(f64) -> Option<TapEffect>| -> Option<RawTapTable> {
                let low = tc.get_i64("TapChanger.lowStep")? as i32;
                let high = tc.get_i64("TapChanger.highStep")? as i32;
                let neutral = tc.get_i64("TapChanger.neutralStep").unwrap_or(0) as i32;
                let position = step_of(tc).map(|s| s.round() as i32).unwrap_or(neutral);
                if high < low {
                    return None;
                }
                let mut effects = Vec::with_capacity((high - low + 1) as usize);
                for s in low..=high {
                    effects.push(eval(s as f64)?);
                }
                Some(RawTapTable {
                    low,
                    position,
                    neutral,
                    effects,
                })
            };

        // A phase changer owns the table where an end has both, the ratio
        // held at its own step: the table is one-dimensional, and moving the
        // angle is what a phase shifter's remedial action does. gridoxide's
        // UCTE reader and PowSyBl build it the same way.
        let phase = (|| -> Result<Option<RawTapTable>, CgmesError> {
            if let Some(mrid) = self.phase_asym.get(end_mrid) {
                let ptc = own(ds, mrid, "PhaseTapChangerAsymmetrical")?;
                let Some(theta_deg) =
                    ptc.get_f64("PhaseTapChangerAsymmetrical.windingConnectionAngle")
                else {
                    return Ok(None);
                };
                let eval = |s: f64| phase_tap_asymmetrical(ptc, mrid, theta_deg, xtx, Some(s)).ok();
                return Ok(build(ptc, &eval));
            }
            if let Some(mrid) = self.phase_sym.get(end_mrid) {
                let ptc = own(ds, mrid, "PhaseTapChangerSymmetrical")?;
                let eval = |s: f64| phase_tap_symmetrical(ptc, mrid, xtx, Some(s)).ok();
                return Ok(build(ptc, &eval));
            }
            if let Some(mrid) = self.phase_linear.get(end_mrid) {
                let ptc = own(ds, mrid, "PhaseTapChangerLinear")?;
                let eval = |s: f64| phase_tap_linear(ptc, mrid, xtx, Some(s)).ok();
                return Ok(build(ptc, &eval));
            }
            if let Some((ptc_mrid, table_mrid)) = self.phase_tabular.get(end_mrid) {
                let ptc = own(ds, ptc_mrid, "PhaseTapChangerTabular")?;
                let eval =
                    |s: f64| phase_tap_tabular(ds, ptc_mrid, table_mrid, s.round() as i64).ok();
                return Ok(build(ptc, &eval));
            }
            Ok(None)
        })()?;
        if let Some(mut table) = phase {
            if let Some(held) = self.ratio_effect(ds, end_mrid)? {
                table.effects = (table.effects.into_iter())
                    .map(|effect| effect.with(&held))
                    .collect();
            }
            return Ok(Some(table));
        }
        if let Some(mrid) = self.ratio.get(end_mrid) {
            let rtc = own(ds, mrid, "RatioTapChanger")?;
            let table = rtc
                .get_ref("RatioTapChanger.RatioTapChangerTable")
                .map(str::to_string);
            let neutral = rtc.get_i64("TapChanger.neutralStep").unwrap_or(0) as f64;
            let inc = rtc
                .get_f64("RatioTapChanger.stepVoltageIncrement")
                .unwrap_or(0.0);
            let eval = |s: f64| -> Option<TapEffect> {
                if let Some(t) = table.as_deref() {
                    if let Some(effect) = ratio_tap_table(ds, t, s.round() as i64) {
                        return Some(effect);
                    }
                }
                Some(TapEffect {
                    tap: Complex::new(1.0 + (s - neutral) * inc / 100.0, 0.0),
                    x_override: None,
                    scale: None,
                })
            };
            return Ok(build(rtc, &eval));
        }
        Ok(None)
    }
}

/// `PhaseTapChangerTabular`: the current step's ratio/angle/impedance-
/// deviation come directly from a matching `PhaseTapChangerTablePoint` row —
/// no formula, just a lookup. `TapChangerTablePoint.ratio` is documented as
/// "the voltage at the tap step divided by rated voltage" (i.e. already the
/// direct complex-magnitude tap ratio), while `.r`/`.x`/`.g`/`.b` are
/// documented as *percentage deviations* from the nominal values of "the
/// associated power transformer end or ends" (e.g. "calculated reactance = x(nominal) * (1 +
/// x(from this class)/100)") — matches `references/powsybl-core`'s own
/// `x *= 1 + step.getX() / 100` treatment for tabular tap changers.
fn phase_tap_tabular(
    ds: &CimDataset,
    ptc_mrid: &str,
    table_mrid: &str,
    step: i64,
) -> Result<TapEffect, CgmesError> {
    for pt_mrid in by_type(ds, "PhaseTapChangerTablePoint") {
        let pt = own(ds, pt_mrid, "PhaseTapChangerTablePoint")?;
        let Some(owner) = pt.get_ref("PhaseTapChangerTablePoint.PhaseTapChangerTable") else {
            continue;
        };
        if owner != table_mrid || pt.get_i64("TapChangerTablePoint.step") != Some(step) {
            continue;
        }
        let ratio = pt.get_f64("TapChangerTablePoint.ratio").unwrap_or(1.0);
        let angle_rad = pt
            .get_f64("PhaseTapChangerTablePoint.angle")
            .unwrap_or(0.0)
            .to_radians();
        let tap = Complex::from_polar(ratio, angle_rad);
        return Ok(TapEffect {
            tap,
            x_override: None,
            scale: Some(scale(pt)),
        });
    }
    Err(CgmesError::UnresolvedReference {
        from_type: "PhaseTapChangerTabular",
        from_mrid: ptc_mrid.to_string(),
        field: "(no PhaseTapChangerTablePoint matching the current step)",
    })
}

/// `RatioTapChanger.RatioTapChangerTable`: unlike `PhaseTapChangerTabular`
/// (a distinct CGMES class with no fallback formula of its own),
/// `RatioTapChangerTable` is just an *optional* reference a plain
/// `RatioTapChanger` may or may not carry alongside its own
/// `stepVoltageIncrement` — so this returns `None` (rather than erroring)
/// when the table or a matching point isn't found, letting the caller fall
/// back to the linear formula, mirroring
/// `CgmesRatioTapChangerBuilder.addSteps`'s own
/// `tablePoints.isEmpty()`/`isTableValid` fallback (simplified to a
/// per-step lookup, since gridoxide only ever needs the *current* step's
/// effect, not a full exported step table). Of the deviations, those of `g`
/// and `b` are not read, here or in `phase_tap_tabular`.
fn ratio_tap_table(ds: &CimDataset, table_mrid: &str, step: i64) -> Option<TapEffect> {
    for pt_mrid in by_type(ds, "RatioTapChangerTablePoint") {
        let pt = get(ds, pt_mrid, "RatioTapChangerTablePoint")?;
        let Some(owner) = pt.get_ref("RatioTapChangerTablePoint.RatioTapChangerTable") else {
            continue;
        };
        if owner != table_mrid || pt.get_i64("TapChangerTablePoint.step") != Some(step) {
            continue;
        }
        let ratio = pt.get_f64("TapChangerTablePoint.ratio").unwrap_or(1.0);
        return Some(TapEffect {
            tap: Complex::new(ratio, 0.0),
            x_override: None,
            scale: Some(scale(pt)),
        });
    }
    None
}

/// `xMin` (falling back to the transformer end's own static `x`, "xtx", if
/// absent or non-positive — CGMES 3 deprecates `xMin`/`xMax` and documents
/// "PowerTransformerEnd.x shall be consistent with ...xMin... In case of
/// inconsistency, PowerTransformerEnd.x shall be used") and `xMax`, or `None`
/// if either is missing/non-finite — mirrors
/// `CgmesPhaseTapChangerBuilder.getXMin()`/`getXMax()` exactly. Takes the raw
/// `xMin`/`xMax` fields directly (rather than a `PhaseTapChangerNonLinear`)
/// so `PhaseTapChangerLinear` — a distinct CGMES class with its own
/// same-named fields, not a `PhaseTapChangerNonLinear` subtype — can share it.
fn x_min_max(x_min: Option<f64>, x_max: Option<f64>, xtx: f64) -> Option<(f64, f64)> {
    let x_min_raw = x_min.unwrap_or(0.0);
    let x_min = if x_min_raw <= 0.0 { xtx } else { x_min_raw };
    let x_max = x_max?;
    if !(x_min.is_finite() && x_max.is_finite()) || x_min < 0.0 || x_max <= 0.0 || x_min > x_max {
        return None;
    }
    Some((x_min, x_max))
}

/// `PhaseTapChangerAsymmetrical`: cross-checked directly against
/// `references/powsybl-core`'s own
/// `cgmes-conversion/.../transformers/CgmesPhaseTapChangerBuilder.java`
/// (`addStepsAsymmetrical`/`getStepXforAsymmetrical`), not independently
/// derived — that reference wasn't available during this converter's initial
/// draft (which used a materially different, unverified formula), and was
/// checked in specifically to replace it.
///
/// The tapped winding's voltage phasor is the nominal (1∠0°) plus an added
/// vector of magnitude `du = (step−neutralStep)·voltageStepIncrement/100` at
/// the fixed `windingConnectionAngle`, giving both the ratio (`hypot`) and
/// angle (`atan2`) deviation as one complex number. Reactance follows a
/// separate trig curve keyed on `alphaMax`, the *largest angle actually
/// reached* over the tap's full `[lowStep, highStep]` range (not simply the
/// value at either endpoint, since angle isn't necessarily monotonic in step
/// once `windingConnectionAngle` is taken into account).
fn phase_tap_asymmetrical(
    ptc: &Element,
    mrid: &str,
    winding_connection_angle_deg: f64,
    xtx: f64,
    at: Option<f64>,
) -> Result<TapEffect, CgmesError> {
    let step = match at {
        Some(s) => s,
        None => step_of(ptc).ok_or_else(|| missing("PhaseTapChanger", mrid, "step"))?,
    };
    let neutral = ptc.get_i64("TapChanger.neutralStep").unwrap_or(0) as f64;
    let low = ptc.get_i64("TapChanger.lowStep").unwrap_or(0);
    let high = ptc.get_i64("TapChanger.highStep").unwrap_or(0);
    let inc = ptc
        .get_f64("PhaseTapChangerNonLinear.voltageStepIncrement")
        .unwrap_or(0.0);
    let theta = winding_connection_angle_deg.to_radians();

    let angle_rad_at = |s: f64| -> f64 {
        let d = (s - neutral) * inc / 100.0;
        let dx = 1.0 + d * theta.cos();
        let dy = d * theta.sin();
        dy.atan2(dx)
    };
    let ratio_at = |s: f64| -> f64 {
        let d = (s - neutral) * inc / 100.0;
        let dx = 1.0 + d * theta.cos();
        let dy = d * theta.sin();
        dx.hypot(dy)
    };

    let alpha = angle_rad_at(step);
    let tap = Complex::from_polar(ratio_at(step), alpha);

    let alpha_max = (low..=high)
        .map(|s| angle_rad_at(s as f64))
        .fold(f64::MIN, f64::max);
    let x_override = match (
        x_min_max(
            ptc.get_f64("PhaseTapChangerNonLinear.xMin"),
            ptc.get_f64("PhaseTapChangerNonLinear.xMax"),
            xtx,
        ),
        alpha_max != 0.0,
    ) {
        (Some((x_min, x_max)), true) => {
            let numer = theta.sin() - alpha_max.tan() * theta.cos();
            let denom = theta.sin() - alpha.tan() * theta.cos();
            let t = alpha.tan() / alpha_max.tan() * numer / denom;
            Some(x_min + (x_max - x_min) * t * t)
        }
        (Some(_), false) => Some(0.0),
        (None, _) => None,
    };

    Ok(TapEffect {
        tap,
        x_override,
        scale: None,
    })
}

/// `PhaseTapChangerSymmetrical`: cross-checked against powsybl-core's
/// `addStepsSymmetrical`/`getStepXforLinearAndSymmetrical` (see
/// `phase_tap_asymmetrical`'s doc comment for the full provenance note).
/// Ratio is always exactly 1.0 (magnitude never changes) — only the angle
/// varies, via `2·atan(du/2)` where `du = (step−neutralStep)·
/// voltageStepIncrement/100` (CGMES also allows a `stepPhaseShiftIncrement`-
/// based linear angle formula here, but that field only exists on
/// `PhaseTapChangerLinear`, a different, unrelated CGMES class — confirmed
/// absent from `PhaseTapChangerNonLinear`/`Symmetrical`'s own attributes in
/// the CGMES schema, so it's not handled here).
fn phase_tap_symmetrical(
    ptc: &Element,
    mrid: &str,
    xtx: f64,
    at: Option<f64>,
) -> Result<TapEffect, CgmesError> {
    let step = match at {
        Some(s) => s,
        None => step_of(ptc).ok_or_else(|| missing("PhaseTapChanger", mrid, "step"))?,
    };
    let neutral = ptc.get_i64("TapChanger.neutralStep").unwrap_or(0) as f64;
    let low = ptc.get_i64("TapChanger.lowStep").unwrap_or(0);
    let high = ptc.get_i64("TapChanger.highStep").unwrap_or(0);
    let inc = ptc
        .get_f64("PhaseTapChangerNonLinear.voltageStepIncrement")
        .unwrap_or(0.0);

    let angle_rad_at = |s: f64| -> f64 {
        let du = (s - neutral) * inc / 100.0;
        2.0 * (du / 2.0).atan()
    };

    let alpha = angle_rad_at(step);
    let tap = Complex::from_polar(1.0, alpha);

    let alpha_max = (low..=high)
        .map(|s| angle_rad_at(s as f64))
        .fold(f64::MIN, f64::max);
    let x_override = match (
        x_min_max(
            ptc.get_f64("PhaseTapChangerNonLinear.xMin"),
            ptc.get_f64("PhaseTapChangerNonLinear.xMax"),
            xtx,
        ),
        alpha_max != 0.0,
    ) {
        (Some((x_min, x_max)), true) => {
            let ratio = (alpha / 2.0).sin() / (alpha_max / 2.0).sin();
            Some(x_min + (x_max - x_min) * ratio * ratio)
        }
        (Some(_), false) => Some(0.0),
        (None, _) => None,
    };

    Ok(TapEffect {
        tap,
        x_override,
        scale: None,
    })
}

/// `PhaseTapChangerLinear`: cross-checked against powsybl-core's
/// `addStepsLinear` (see `phase_tap_asymmetrical`'s doc comment for the
/// shared provenance note). A distinct CGMES class from
/// `PhaseTapChangerNonLinear`'s Symmetrical/Asymmetrical/Tabular subtypes,
/// not a sibling of them — its own `base` is `PhaseTapChanger` directly, one
/// level shallower. Ratio is always exactly 1.0 (a pure phase shifter, no
/// magnitude change); angle is *linear* in step
/// (`(step−neutralStep)·stepPhaseShiftIncrement`, in degrees) rather than
/// Symmetrical's `2·atan(du/2)` curve. Reactance follows the identical
/// `sin(alpha/2)²` interpolation Symmetrical uses — the Java reference
/// shares one `getStepXforLinearAndSymmetrical` helper between both types.
fn phase_tap_linear(
    ptc: &Element,
    mrid: &str,
    xtx: f64,
    at: Option<f64>,
) -> Result<TapEffect, CgmesError> {
    let step = match at {
        Some(s) => s,
        None => step_of(ptc).ok_or_else(|| missing("PhaseTapChangerLinear", mrid, "step"))?,
    };
    let neutral = ptc.get_i64("TapChanger.neutralStep").unwrap_or(0) as f64;
    let low = ptc.get_i64("TapChanger.lowStep").unwrap_or(0);
    let high = ptc.get_i64("TapChanger.highStep").unwrap_or(0);
    let inc_deg = ptc
        .get_f64("PhaseTapChangerLinear.stepPhaseShiftIncrement")
        .unwrap_or(0.0);

    let angle_rad_at = |s: f64| -> f64 { ((s - neutral) * inc_deg).to_radians() };

    let alpha = angle_rad_at(step);
    let tap = Complex::from_polar(1.0, alpha);

    let alpha_max = (low..=high)
        .map(|s| angle_rad_at(s as f64))
        .fold(f64::MIN, f64::max);
    let x_override = match (
        x_min_max(
            ptc.get_f64("PhaseTapChangerLinear.xMin"),
            ptc.get_f64("PhaseTapChangerLinear.xMax"),
            xtx,
        ),
        alpha_max != 0.0,
    ) {
        (Some((x_min, x_max)), true) => {
            let ratio = (alpha / 2.0).sin() / (alpha_max / 2.0).sin();
            Some(x_min + (x_max - x_min) * ratio * ratio)
        }
        (Some(_), false) => Some(0.0),
        (None, _) => None,
    };

    Ok(TapEffect {
        tap,
        x_override,
        scale: None,
    })
}
