//! What CGMES says a machine can produce, a branch carry and a node's voltage be.

use std::collections::HashMap;

use super::{CimDataset, Element, by_type, equipment_terminals, get};
use crate::model::{Limit, TemporaryLimit};

/// The active power a `SynchronousMachine` can produce, MW, or why that is not known. `share` is
/// how many machines in service its `GeneratingUnit` has, whose range is theirs together.
pub(super) fn machine_p_range(
    ds: &CimDataset,
    machine: &Element,
    share: usize,
    assumed: &mut Vec<String>,
) -> PRange {
    if share > 1 {
        assumed.push(format!(
            "its GeneratingUnit's P limits split evenly over the unit's {share} machines"
        ));
    }
    let share = share as f64;
    let unit = machine
        .get_ref("RotatingMachine.GeneratingUnit")
        .and_then(|u| ds.entries.get(u))
        .ok_or("no GeneratingUnit to give its P limits")?;
    let min = unit.get_f64("GeneratingUnit.minOperatingP");
    let max = unit
        .get_f64("GeneratingUnit.maxOperatingP")
        .ok_or("its GeneratingUnit has no maxOperatingP")?;
    if min.is_none() {
        assumed.push("no minOperatingP: 0 MW".into());
    }
    range(min.unwrap_or(0.0f64.min(max)) / share, max / share)
}

/// The reactive power a `SynchronousMachine` can produce, MVAr: `minQ` and `maxQ`, or the widest its
/// capability curve gives.
pub(super) fn machine_q_range(
    ds: &CimDataset,
    machine: &Element,
    assumed: &mut Vec<String>,
) -> (f64, f64) {
    let (min, max) = (
        machine.get_f64("SynchronousMachine.minQ"),
        machine.get_f64("SynchronousMachine.maxQ"),
    );
    let curve = match (min, max) {
        (Some(_), Some(_)) => None,
        _ => machine
            .get_ref("SynchronousMachine.InitialReactiveCapabilityCurve")
            .and_then(|c| curve_envelope(ds, c)),
    };
    q_range(
        min.or(curve.map(|c| c.0)),
        max.or(curve.map(|c| c.1)),
        assumed,
    )
}

/// The active power an `ExternalNetworkInjection` can produce, MW.
pub(super) fn injection_p_range(injection: &Element) -> PRange {
    let get = |attr: &str| injection.get_f64(&format!("ExternalNetworkInjection.{attr}"));
    match (get("minP"), get("maxP")) {
        (Some(min), Some(max)) => range(min, max),
        _ => Err("no minP and maxP".into()),
    }
}

pub(super) type PRange = Result<(f64, f64), String>;

fn range(min: f64, max: f64) -> PRange {
    if min <= max {
        Ok((min, max))
    } else {
        Err(format!(
            "its lowest P, {min} MW, is above its highest, {max}"
        ))
    }
}

/// Infinite where a limit is missing.
pub(super) fn q_range(min: Option<f64>, max: Option<f64>, assumed: &mut Vec<String>) -> (f64, f64) {
    if min.is_none() || max.is_none() {
        assumed.push("no Q limits, or only one: unlimited".into());
    }
    let (min, max) = (
        min.unwrap_or(f64::NEG_INFINITY),
        max.unwrap_or(f64::INFINITY),
    );
    if min > max {
        assumed.push("its lowest Q is above its highest: the two exchanged".into());
        return (max, min);
    }
    (min, max)
}

/// The lowest and highest Q a capability curve gives at any P.
fn curve_envelope(ds: &CimDataset, curve: &str) -> Option<(f64, f64)> {
    by_type(ds, "CurveData")
        .iter()
        .filter_map(|mrid| get(ds, mrid, "CurveData"))
        .filter(|point| point.get_ref("CurveData.Curve") == Some(curve))
        .filter_map(|point| {
            Some((
                point.get_f64("CurveData.y1value")?,
                point.get_f64("CurveData.y2value")?,
            ))
        })
        .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
}

/// A `CurrentLimit` at one terminal.
pub(super) struct TerminalLimit<'a> {
    pub mrid: &'a str,
    pub terminal: &'a str,
    /// Permanent or temporary, never a power.
    pub kind: Limit,
}

/// Every `CurrentLimit` by mRID: its `value`, which the SSH gives, else its `normalValue`. One on an
/// equipment is for all of its terminals. One of zero, which exports write for a limit they do not
/// have, is none.
///
/// A limit is temporary if its type is a TATL or has an `acceptableDuration`, unless that type is a
/// PATL or of infinite duration.
pub(super) fn current_limits(ds: &CimDataset) -> Vec<TerminalLimit<'_>> {
    let terminals_of = equipment_terminals(ds);
    let mut mrids: Vec<&String> = by_type(ds, "CurrentLimit").iter().collect();
    mrids.sort();
    let mut found = Vec::new();
    for mrid in mrids {
        let Some(limit) = get(ds, mrid, "CurrentLimit") else {
            continue;
        };
        let Some(amps) = limit
            .get_f64("CurrentLimit.value")
            .or(limit.get_f64("CurrentLimit.normalValue"))
            .filter(|amps| *amps > 0.0)
        else {
            continue;
        };
        let of = limit
            .get_ref("OperationalLimit.OperationalLimitType")
            .and_then(|t| get(ds, t, "OperationalLimitType"));
        let duration = of.and_then(|t| t.get_f64("OperationalLimitType.acceptableDuration"));
        let is = |kind: &str| {
            of.and_then(|t| t.get_ref("OperationalLimitType.kind"))
                .is_some_and(|k| k.rsplit('.').next() == Some(kind))
        };
        let permanent = is("patl")
            || of.and_then(|t| t.get_bool("OperationalLimitType.isInfiniteDuration")) == Some(true);
        let kind = if !permanent && (is("tatl") || duration.is_some()) {
            Limit::Temporary(TemporaryLimit { amps, duration })
        } else {
            Limit::Current(amps)
        };
        let set = limit
            .get_ref("OperationalLimit.OperationalLimitSet")
            .and_then(|s| get(ds, s, "OperationalLimitSet"));
        found.extend(
            set.map_or_else(Vec::new, |set| terminals_of_set(set, &terminals_of))
                .into_iter()
                .map(|terminal| TerminalLimit {
                    mrid,
                    terminal,
                    kind,
                }),
        );
    }
    found
}

/// The terminals an `OperationalLimitSet` is for: the one it names, or all of its equipment.
fn terminals_of_set<'a>(
    set: &'a Element,
    terminals_of: &HashMap<&str, Vec<&'a str>>,
) -> Vec<&'a str> {
    match set.get_ref("OperationalLimitSet.Terminal") {
        Some(t) => vec![t],
        None => set
            .get_ref("OperationalLimitSet.Equipment")
            .and_then(|e| terminals_of.get(e))
            .cloned()
            .unwrap_or_default(),
    }
}

/// The tightest bounds found for one bus, kV.
#[derive(Clone, Copy, Default)]
pub(super) struct Bounds {
    pub low: Option<f64>,
    pub high: Option<f64>,
}

impl Bounds {
    pub fn tighten(&mut self, low: Option<f64>, high: Option<f64>) {
        // A limit of 0 is no limit: exports write it for one they don't have.
        if let Some(low) = low.filter(|v| *v > 0.0) {
            self.low = Some(self.low.map_or(low, |l| l.max(low)));
        }
        if let Some(high) = high.filter(|v| *v > 0.0) {
            self.high = Some(self.high.map_or(high, |h| h.min(high)));
        }
    }
}

/// Each `VoltageLimit` as the terminal it is for, and the lowest and the highest voltage, kV. One
/// on an equipment is for all of its terminals.
pub(super) fn terminal_voltage_limits(ds: &CimDataset) -> Vec<(&str, Option<f64>, Option<f64>)> {
    let terminals_of = equipment_terminals(ds);
    let mut limits = Vec::new();
    for mrid in by_type(ds, "VoltageLimit") {
        let Some(limit) = get(ds, mrid, "VoltageLimit") else {
            continue;
        };
        let Some(value) = limit
            .get_f64("VoltageLimit.value")
            .or(limit.get_f64("VoltageLimit.normalValue"))
        else {
            continue;
        };
        let Some(set) = limit
            .get_ref("OperationalLimit.OperationalLimitSet")
            .and_then(|s| get(ds, s, "OperationalLimitSet"))
        else {
            continue;
        };
        let Some(kind) = limit
            .get_ref("OperationalLimit.OperationalLimitType")
            .and_then(|t| get(ds, t, "OperationalLimitType"))
        else {
            continue;
        };
        let last = |attr: &str| kind.get_ref(attr).and_then(|v| v.rsplit('.').next());
        // Warnings and alarms are no limits.
        let (low, high) = match (
            last("OperationalLimitType.kind"),
            last("OperationalLimitType.direction"),
        ) {
            (Some("lowVoltage"), _) => (Some(value), None),
            (Some("highVoltage"), _) => (None, Some(value)),
            (Some("operationalVoltageLimit") | None, Some("low")) => (Some(value), None),
            (Some("operationalVoltageLimit") | None, Some("high")) => (None, Some(value)),
            _ => continue,
        };
        let terminals = terminals_of_set(set, &terminals_of);
        limits.extend(terminals.into_iter().map(|t| (t, low, high)));
    }
    limits
}

/// The lowest and the highest voltage, kV, of the `VoltageLevel` a node's container is or is in.
pub(super) fn level_voltage_limits(
    ds: &CimDataset,
    container: Option<&str>,
) -> (Option<f64>, Option<f64>) {
    let level = container.and_then(|c| {
        get(ds, c, "VoltageLevel").or_else(|| {
            let bay = get(ds, c, "Bay")?;
            get(ds, bay.get_ref("Bay.VoltageLevel")?, "VoltageLevel")
        })
    });
    let value = |key: &str| level.and_then(|level| level.get_f64(key));
    (
        value("VoltageLevel.lowVoltageLimit"),
        value("VoltageLevel.highVoltageLimit"),
    )
}
