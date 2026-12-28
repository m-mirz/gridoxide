//! The DY profile's data for the generators of the [model](super::model).
//!
//! - **Machines** are matched by `SynchronousMachineDynamics.SynchronousMachine`:
//!   `SynchronousMachineSimplified` is the classical machine, with its reactance in
//!   `statorLeakageReactance`, where that class keeps it; `SynchronousMachineTimeConstantReactance`
//!   is the sixth-order machine with a round rotor and the fifth-order one with salient poles.
//!   Everything per unit is on `RotatingMachine.ratedS`.
//! - **Saturation** is read from its factors at 1.0 and 1.2 per unit, as [`saturation`] says.
//! - **Controls**: `ExcSEXS` and `GovSteam0`. A machine whose control has no model here keeps its
//!   field voltage or mechanical power, and the notes say so.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::{CimDataset, Element};
use crate::model::dynamics::{
    AvrSpec, GenClsParams, GenRoundParams, GenRoundSaturatedParams, GenSalientParams,
    GenSalientSaturatedParams, GovSpec, Limits, MachineSpec, Saturation, SexsParams, Tgov1Params,
    UnitDynamics,
};
use crate::model::{Kind, Note};

/// The data of a dataset's machines.
pub(super) struct DynamicData<'a> {
    of_machine: HashMap<&'a str, &'a Element>,
    controls: Controls,
    /// What is not modelled as stated, of which kind, with the mRIDs it is true of.
    left_out: BTreeMap<(Kind, String), Vec<String>>,
}

impl<'a> DynamicData<'a> {
    pub(super) fn new(ds: &'a CimDataset, base_mva: f64) -> Self {
        // Looking for it takes a pass over the whole dataset, which most do not need.
        let any = (ds.by_type.keys())
            .any(|class| class.starts_with("SynchronousMachine") && class != "SynchronousMachine");
        let of_machine = if any {
            machine_data(ds)
        } else {
            HashMap::new()
        };
        let stated: HashSet<&str> = of_machine.values().map(|e| e.mrid()).collect();
        let (controls, left_out) = if any {
            controls(ds, &stated, base_mva)
        } else {
            Default::default()
        };
        Self {
            of_machine,
            controls,
            left_out,
        }
    }

    /// What the `SynchronousMachine` `sm` does, if the data says it and there is a model for it.
    pub(super) fn of(&mut self, sm: &Element) -> Option<UnitDynamics> {
        let data = *self.of_machine.get(sm.mrid())?;
        let mut note = |kind: Kind, what: String| {
            let of = self.left_out.entry((kind, what)).or_default();
            of.push(sm.mrid().to_string());
        };
        match machine_spec(sm, data) {
            Ok((machine, simplified)) => {
                for what in simplified {
                    note(Kind::DynamicsSimplified, what);
                }
                Some(UnitDynamics {
                    machine,
                    avr: self.controls.avr.remove(data.mrid()),
                    gov: self.controls.gov.remove(data.mrid()),
                    pss: None,
                    step_up: None,
                })
            }
            Err(why) => {
                note(
                    Kind::DynamicsUnused,
                    format!("a machine's dynamic data is not used: {why}"),
                );
                None
            }
        }
    }

    pub(super) fn notes(self) -> impl Iterator<Item = Note> {
        self.left_out.into_iter().map(|((kind, what), of)| {
            let text = match &of[..] {
                [one] => format!("{what} (\"{one}\")"),
                [first, rest @ ..] => format!("{what} (\"{first}\" and {} more)", rest.len()),
                [] => what,
            };
            Note::new(kind, of, text)
        })
    }
}

/// Whether a dynamic function block is switched on. Absent, it is.
fn enabled(block: &Element) -> bool {
    block.get_bool("DynamicsFunctionBlock.enabled") != Some(false)
}

/// Each `SynchronousMachine`'s enabled dynamic model, of whichever class; the first by mRID if a
/// machine has several.
fn machine_data(ds: &CimDataset) -> HashMap<&str, &Element> {
    let mut out: HashMap<&str, &Element> = HashMap::new();
    for element in ds.entries.values() {
        let machine = element.get_ref("SynchronousMachineDynamics.SynchronousMachine");
        if let Some(machine) = machine
            && enabled(element)
        {
            out.entry(machine)
                .and_modify(|kept| {
                    if element.mrid() < kept.mrid() {
                        *kept = element;
                    }
                })
                .or_insert(element);
        }
    }
    out
}

/// The controls of the machines, each by the mRID of its machine's dynamic data.
#[derive(Default)]
struct Controls {
    avr: HashMap<String, AvrSpec>,
    gov: HashMap<String, GovSpec>,
}

/// The enabled controls of the machines with data `stated` (by the mRIDs of their dynamic data). The
/// first by mRID counts if a machine has two of a kind.
fn controls(
    ds: &CimDataset,
    stated: &HashSet<&str>,
    base_mva: f64,
) -> (Controls, BTreeMap<(Kind, String), Vec<String>>) {
    const EXCITER_OF: &str = "ExcitationSystemDynamics.SynchronousMachineDynamics";
    const GOVERNOR_OF: &str = "TurbineGovernorDynamics.SynchronousMachineDynamics";
    let (mut out, mut left_out) = (
        Controls::default(),
        BTreeMap::<(Kind, String), Vec<String>>::new(),
    );
    let mut enabled: Vec<&Element> = ds.entries.values().filter(|e| enabled(e)).collect();
    enabled.sort_by(|a, b| a.mrid().cmp(b.mrid()));
    let machine = |control: &Element, field: &str| {
        let dy = control.get_ref(field).filter(|m| stated.contains(m))?;
        ds.entries.get(dy)
    };
    for control in enabled {
        let mut leave_out = |why: String| {
            let what = format!("{} {why}", control.type_name());
            let of = left_out.entry((Kind::DynamicsUnused, what)).or_default();
            of.push(control.mrid().to_string());
        };
        if let Some(dy) = machine(control, EXCITER_OF) {
            match exciter(control, dy) {
                Ok(_) if out.avr.contains_key(dy.mrid()) => {
                    leave_out("is the machine's second exciter".into())
                }
                Ok(avr) => {
                    out.avr.insert(dy.mrid().to_string(), avr);
                }
                Err(why) => leave_out(format!("{why}: constant field voltage")),
            }
        }
        if let Some(dy) = machine(control, GOVERNOR_OF) {
            match governor(control, base_mva) {
                Ok(_) if out.gov.contains_key(dy.mrid()) => {
                    leave_out("is the machine's second governor".into())
                }
                Ok(gov) => {
                    out.gov.insert(dy.mrid().to_string(), gov);
                }
                Err(why) => leave_out(format!("{why}: constant mechanical power")),
            }
        }
        let exciter = control
            .get_ref("PowerSystemStabilizerDynamics.ExcitationSystemDynamics")
            .and_then(|e| ds.entries.get(e));
        if exciter.is_some_and(|e| machine(e, EXCITER_OF).is_some()) {
            leave_out("is not modelled".into());
        }
    }
    (out, left_out)
}

/// A control's model, or why it has none. The time constants the class requires above zero are.
fn exciter(control: &Element, dy: &Element) -> Result<AvrSpec, String> {
    if control.type_name() != "ExcSEXS" {
        return Err("is not modelled".into());
    }
    let of = |attr: &str| control.get_f64(&format!("ExcSEXS.{attr}"));
    let need = |attr: &str| of(attr).ok_or(format!("has no {attr}"));
    let positive = |attr: &str| match need(attr)? {
        v if v > 0.0 => Ok(v),
        v => Err(format!("has {attr} = {v}")),
    };
    if of("tc").is_some_and(|tc| tc != 0.0) {
        return Err("has a PI controller, which is not modelled".into());
    }
    if dy
        .get_f64("SynchronousMachineDetailed.efdBaseRatio")
        .is_some_and(|r| r != 1.0)
    {
        return Err("is on another field voltage base than its machine".into());
    }
    // The lag and the lead cancel where there is neither.
    let (tb, ratio) = match need("tb")? {
        tb if tb > 0.0 => (tb, need("tatb")?),
        _ => (1.0, 1.0),
    };
    // The output of the gain block and the clipping after it hold the same quantity.
    let tighter = |a: Option<f64>, b: Option<f64>, pick: fn(f64, f64) -> f64| match (a, b) {
        (Some(a), Some(b)) => Some(pick(a, b)),
        (a, b) => a.or(b),
    };
    Ok(AvrSpec::Sexs(SexsParams {
        k: positive("k")?,
        ta: ratio * tb,
        tb,
        te: positive("te")?,
        limits: Limits {
            min: tighter(of("emin"), of("efdmin"), f64::max),
            max: tighter(of("emax"), of("efdmax"), f64::min),
        },
    }))
}

/// As [`exciter`]. The class is per unit on its own `mwbase`, valve limits included, and the model
/// on the network base.
fn governor(control: &Element, base_mva: f64) -> Result<GovSpec, String> {
    if control.type_name() != "GovSteam0" {
        return Err("is not modelled".into());
    }
    let of = |attr: &str| control.get_f64(&format!("GovSteam0.{attr}"));
    let positive = |attr: &str| match of(attr) {
        Some(v) if v > 0.0 => Ok(v),
        Some(v) => Err(format!("has {attr} = {v}")),
        None => Err(format!("has no {attr}")),
    };
    let base = positive("mwbase")? / base_mva;
    Ok(GovSpec::Tgov1(Tgov1Params {
        r: positive("r")? / base,
        t1: positive("t1")?,
        t2: of("t2").unwrap_or(0.0),
        t3: positive("t3")?,
        dt: of("dt").unwrap_or(0.0) * base,
        limits: Limits {
            min: of("vmin").map(|v| v * base),
            max: of("vmax").map(|v| v * base),
        },
        rate: Limits::NONE,
    }))
}

/// One axis's `m` and `n` from its saturation factors at 1.0 and 1.2 per unit.
///
/// A factor is the field current beyond the air-gap line's, as a share of it, with no load: what
/// [`Saturation`] has as `m·ψ^n` at a flux of `ψ`. Two points determine the two. With load the
/// model takes the flux in the air gap, where others take the one behind the subtransient
/// reactance; the factors do not say which.
fn saturation(s1: f64, s12: f64) -> Option<(f64, f64)> {
    match (s1, s12) {
        (0.0, 0.0) => Some((0.0, 0.0)),
        _ if s1 > 0.0 && s12 >= s1 => Some((s1, (s12 / s1).ln() / 1.2f64.ln())),
        _ => None,
    }
}

/// A machine's model from its dynamic data `dy`, with what was simplified; or why there is none.
fn machine_spec(sm: &Element, dy: &Element) -> Result<(MachineSpec, Vec<String>), String> {
    let class = dy.type_name();
    let mbase = sm
        .get_f64("RotatingMachine.ratedS")
        .filter(|s| *s > 0.0)
        .ok_or("no ratedS, which its dynamic data is on")?;
    let need = |attr: &str| dy.get_f64(attr).ok_or(format!("its {class} has no {attr}"));
    let h = need("RotatingMachineDynamics.inertia")?;
    let d = dy.get_f64("RotatingMachineDynamics.damping").unwrap_or(0.0);
    let ra = dy
        .get_f64("RotatingMachineDynamics.statorResistance")
        .unwrap_or(0.0);
    let xl = need("RotatingMachineDynamics.statorLeakageReactance")?;
    if class == "SynchronousMachineSimplified" {
        return Ok((
            MachineSpec::GenCls(GenClsParams {
                h,
                d,
                ra,
                xdp: xl,
                mbase,
            }),
            Vec::new(),
        ));
    }
    if class != "SynchronousMachineTimeConstantReactance" {
        return Err(format!("no model for its {class}"));
    }

    let mut simplified = Vec::new();
    let of = |attr: &str| need(&format!("SynchronousMachineTimeConstantReactance.{attr}"));
    let kind = |attr: &str| {
        dy.get_ref(&format!("SynchronousMachineTimeConstantReactance.{attr}"))
            .and_then(|k| k.rsplit('.').next())
    };
    if let Some(variant) = kind("modelType").filter(|k| *k != "subtransient") {
        simplified.push(format!("{variant} modelled as subtransient"));
    }
    let factor = |attr: &str| dy.get_f64(attr).unwrap_or(0.0);
    let d_axis = saturation(
        factor("RotatingMachineDynamics.saturationFactor"),
        factor("RotatingMachineDynamics.saturationFactor120"),
    );
    let q_factors = [
        "SynchronousMachineDetailed.saturationFactorQAxis",
        "SynchronousMachineDetailed.saturationFactor120QAxis",
    ]
    .map(|attr| dy.get_f64(attr));
    let q_axis = if kind("rotorType") == Some("roundRotor") {
        // IEC 61970-302 has a round rotor's saturation in the quadrature axis in the proportion
        // of the magnetizing reactances, and its factors are the direct axis's if not given.
        // `mq` is a share of the axis's own air-gap current, so the proportion goes into it.
        let [d, q] = [of("xDirectSync")? - xl, of("xQuadSync")? - xl];
        let share = if d > 0.0 { q.max(0.0) / d } else { 0.0 };
        let [s1, s12] = q_factors;
        saturation(
            s1.unwrap_or(factor("RotatingMachineDynamics.saturationFactor")),
            s12.unwrap_or(factor("RotatingMachineDynamics.saturationFactor120")),
        )
        .map(|(m, n)| (m * share, n))
    } else {
        let [s1, s12] = q_factors.map(|s| s.unwrap_or(0.0));
        saturation(s1, s12)
    };
    if d_axis.is_none() || q_axis.is_none() {
        simplified.push("its saturation factors give no curve, and are not used".into());
    }
    let ((md, nd), (mq, nq)) = d_axis.zip(q_axis).unwrap_or_default();
    let saturation = Saturation { md, mq, nd, nq };
    let saturates = md > 0.0 || mq > 0.0;
    if dy
        .get_f64("SynchronousMachineTimeConstantReactance.tc")
        .is_some_and(|v| v != 0.0)
    {
        simplified.push("the Canay damping time constant is not modelled".into());
    }
    let spec = match kind("rotorType") {
        Some("roundRotor") => {
            let machine = GenRoundParams {
                h,
                d,
                ra,
                xd: of("xDirectSync")?,
                xq: of("xQuadSync")?,
                xdp: of("xDirectTrans")?,
                xqp: of("xQuadTrans")?,
                xdpp: of("xDirectSubtrans")?,
                xqpp: of("xQuadSubtrans")?,
                xl,
                td0p: of("tpdo")?,
                tq0p: of("tpqo")?,
                td0pp: of("tppdo")?,
                tq0pp: of("tppqo")?,
                mbase,
            };
            if saturates {
                MachineSpec::GenRoundSaturated(GenRoundSaturatedParams {
                    machine,
                    saturation,
                })
            } else {
                MachineSpec::GenRound(machine)
            }
        }
        Some("salientPole") => {
            let machine = GenSalientParams {
                h,
                d,
                ra,
                xd: of("xDirectSync")?,
                xq: of("xQuadSync")?,
                xdp: of("xDirectTrans")?,
                xdpp: of("xDirectSubtrans")?,
                xqpp: of("xQuadSubtrans")?,
                xl,
                td0p: of("tpdo")?,
                td0pp: of("tppdo")?,
                tq0pp: of("tppqo")?,
                mbase,
            };
            if saturates {
                MachineSpec::GenSalientSaturated(GenSalientSaturatedParams {
                    machine,
                    saturation,
                })
            } else {
                MachineSpec::GenSalient(machine)
            }
        }
        _ => return Err(format!("its {class} has no rotorType")),
    };
    Ok((spec, simplified))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saturation_goes_through_both_factors() {
        let (m, n) = saturation(0.2, 0.7).unwrap();
        assert!((m - 0.2).abs() < 1e-12 && (m * 1.2f64.powf(n) - 0.7).abs() < 1e-12);
        assert_eq!(saturation(0.0, 0.0), Some((0.0, 0.0)));
        // No power of the flux is zero at 1.0, or falls.
        assert_eq!(saturation(0.0, 0.1), None);
        assert_eq!(saturation(0.2, 0.1), None);
    }
}
