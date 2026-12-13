//! A CGMES model's own meters: the `Analog`s of its Operation (OP) profile, read into the
//! meters [`se::se_case`](super::se::se_case) places.
//!
//! An OP says where a meter is and what it reads, never what it read: CGMES 3.0 has no
//! `AnalogValue.value`. So [`op_meters`] gives each meter its place, its sigma and how a reading
//! becomes a value, and [`read`] turns readings, keyed by `Analog` mRID, into measurements.
//!
//! Each `Analog` becomes one of these, or is skipped with the reason:
//!
//! - `ThreePhaseActivePower` or `ThreePhaseReactivePower` at a `Terminal` of a line or
//!   transformer: the flow there. `positiveFlowIn` true is the flow into the equipment, the
//!   estimator's own sign; false is the other way.
//! - The same at a `Terminal` of a load, machine, source or converter: that equipment's power,
//!   the opposite of what it injects. The estimator knows only a node's net injection, so the
//!   meters of the equipment at one node are summed into it. Equipment there with no meter
//!   joins the sum with its SSH schedule as a pseudo-measurement, at a sigma of
//!   [`PSEUDO_SHARE`] of its schedule, and at least [`SIGMA_INJECTION`]; equipment not connected
//!   adds nothing.
//! - `Voltage` (line to line) or `PhaseVoltage` (times √3) at a `Terminal`, or on a
//!   `BusbarSection`: |V| at the node.
//! - A meter placed only by `PowerSystemResource` sits on that resource's terminal, if it has
//!   one.
//!
//! Skipped: `Angle`, `LineCurrent`, `ThreePhasePower` (apparent), `Frequency`, `TapPosition` and
//! anything else; a power meter with no `positiveFlowIn`; a meter on a shunt, which is part of
//! the network the estimate fits, not an injection; a unit that does not fit the type; a place
//! that does not resolve to an energized node or a branch carrying flow.
//!
//! The sigma of a metered value is its `sensorAccuracy` (the share of the sensor's full scale
//! its error stays within) times a full scale from the equipment: the permanent current limit
//! times √3 times the nominal voltage for a flow, the machine's `ratedS` for a machine, 1.2
//! times the nominal voltage for a voltage. Without both, or with an accuracy past
//! [`MAX_ACCURACY_PERCENT`], the default: [`SIGMA_V`] of the nominal voltage, [`SIGMA_FLOW`],
//! [`SIGMA_INJECTION`]. A reading with its own sigma overrides either.

use std::collections::{HashMap, HashSet};

use cimmodel::CimDataset;

use super::se::{CgmesMeasurement, CgmesQuantity};
use super::{CgmesError, CgmesNetwork, by_type, cgmes_operational_limits, get, unit_multiplier};
use crate::measurement_file::AnalogReading;

/// A voltage meter's default sigma, as a share of the node's nominal voltage.
pub const SIGMA_V: f64 = 0.004;
/// A flow meter's default sigma, MW or MVAr.
pub const SIGMA_FLOW: f64 = 0.8;
/// An injection meter's default sigma, MW or MVAr; also the least a pseudo-measurement's is.
pub const SIGMA_INJECTION: f64 = 1.0;
/// A pseudo-measurement's sigma, as a share of its schedule.
pub const PSEUDO_SHARE: f64 = 0.2;
/// The largest `sensorAccuracy`, in percent, taken as one.
pub const MAX_ACCURACY_PERCENT: f64 = 10.0;

/// Where a part's sigma came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SigmaFrom {
    /// The `sensorAccuracy` of the `Analog`'s value, of a full scale from its equipment.
    Accuracy,
    /// The default for its kind of meter.
    Default,
    /// A share of the equipment's schedule: a pseudo-measurement.
    Schedule,
    /// The reading's own.
    Reading,
}

/// One term of an [`OpMeter`]'s value: an `Analog`'s reading, or an unmetered equipment's
/// schedule.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    /// The `Analog` read; `None` for a pseudo-measurement.
    pub analog: Option<String>,
    /// The equipment it is on.
    pub equipment: String,
    /// What a reading, in the `Analog`'s own unit, is multiplied by to give this part of the
    /// value: the unit multiplier to MW, MVAr or kV, the sign, √3 for a phase voltage.
    pub scale: f64,
    /// The value of a pseudo-measurement, from the schedule; 0 for a metered part.
    pub schedule: f64,
    /// In the meter's unit.
    pub sigma: f64,
    pub sigma_from: SigmaFrom,
}

/// A meter the estimator takes: one `Analog`, or a node's injection summed from several.
#[derive(Clone, Debug, PartialEq)]
pub struct OpMeter {
    pub quantity: CgmesQuantity,
    /// The `TopologicalNode` of a voltage or an injection, the `Terminal` of a flow.
    pub at: String,
    pub parts: Vec<Part>,
}

impl OpMeter {
    /// The sigma of the sum: the parts' in quadrature.
    pub fn sigma(&self) -> f64 {
        self.parts
            .iter()
            .map(|p| p.sigma * p.sigma)
            .sum::<f64>()
            .sqrt()
    }

    /// Whether any part is a pseudo-measurement.
    pub fn pseudo(&self) -> bool {
        self.parts.iter().any(|p| p.analog.is_none())
    }

    /// The `Analog`s it reads.
    pub fn analogs(&self) -> impl Iterator<Item = &str> {
        self.parts.iter().filter_map(|p| p.analog.as_deref())
    }
}

/// An `Analog` that is no meter of the estimator's, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Skipped {
    pub analog: String,
    pub why: String,
}

/// The model's meters, and the `Analog`s skipped.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OpMeters {
    pub meters: Vec<OpMeter>,
    pub skipped: Vec<Skipped>,
}

/// The classes whose power is part of a node's injection, and where their SSH schedule is.
const INJECTIONS: &[(&str, &str, Option<&str>)] = &[
    (
        "EnergyConsumer",
        "EnergyConsumer.p",
        Some("EnergyConsumer.q"),
    ),
    ("ConformLoad", "EnergyConsumer.p", Some("EnergyConsumer.q")),
    (
        "NonConformLoad",
        "EnergyConsumer.p",
        Some("EnergyConsumer.q"),
    ),
    (
        "StationSupply",
        "EnergyConsumer.p",
        Some("EnergyConsumer.q"),
    ),
    (
        "EnergySource",
        "EnergySource.activePower",
        Some("EnergySource.reactivePower"),
    ),
    (
        "SynchronousMachine",
        "RotatingMachine.p",
        Some("RotatingMachine.q"),
    ),
    (
        "AsynchronousMachine",
        "RotatingMachine.p",
        Some("RotatingMachine.q"),
    ),
    (
        "EquivalentInjection",
        "EquivalentInjection.p",
        Some("EquivalentInjection.q"),
    ),
    (
        "ExternalNetworkInjection",
        "ExternalNetworkInjection.p",
        Some("ExternalNetworkInjection.q"),
    ),
    (
        "PowerElectronicsConnection",
        "PowerElectronicsConnection.p",
        Some("PowerElectronicsConnection.q"),
    ),
    ("StaticVarCompensator", "", Some("StaticVarCompensator.q")),
    ("VsConverter", "ACDCConverter.p", Some("ACDCConverter.q")),
    ("CsConverter", "ACDCConverter.p", Some("ACDCConverter.q")),
];

/// The classes that are part of the network rather than of an injection.
const SHUNTS: &[&str] = &[
    "LinearShuntCompensator",
    "NonlinearShuntCompensator",
    "GroundingImpedance",
    "PetersenCoil",
    "Ground",
];

/// Equipment injecting at a bus: its mRID, and where its SSH schedule's P and Q are.
type Injecting = (String, &'static str, Option<&'static str>);

/// A terminal as the meters see it.
struct TerminalOf {
    equipment: String,
    /// 0-based, by `sequenceNumber`.
    position: usize,
    connected: bool,
}

/// The model's meters, from the `Analog`s of its OP profile.
///
/// `net` must be `ds` converted. Every `Analog` is either a part of a meter or skipped, in mRID
/// order.
pub fn op_meters(ds: &CimDataset, net: &CgmesNetwork) -> Result<OpMeters, CgmesError> {
    use CgmesQuantity as Q;

    // Terminals, by mRID, and each equipment's, in sequence order.
    let mut terminal_of: HashMap<&str, TerminalOf> = HashMap::new();
    let mut terminals_of: HashMap<&str, Vec<(i64, &str)>> = HashMap::new();
    for mrid in by_type(ds, "Terminal") {
        let Some(t) = get(ds, mrid, "Terminal") else {
            continue;
        };
        let Some(ce) = t.get_ref("Terminal.ConductingEquipment") else {
            continue;
        };
        let seq = t
            .get_str("ACDCTerminal.sequenceNumber")
            .and_then(|s| s.parse().ok())
            .unwrap_or(1);
        terminals_of
            .entry(ce)
            .or_default()
            .push((seq, mrid.as_str()));
    }
    for (equipment, list) in &mut terminals_of {
        list.sort();
        for (position, (_, t)) in list.iter().enumerate() {
            let connected = get(ds, t, "Terminal")
                .and_then(|t| t.get_bool("ACDCTerminal.connected"))
                .unwrap_or(true);
            terminal_of.insert(
                t,
                TerminalOf {
                    equipment: equipment.to_string(),
                    position,
                    connected,
                },
            );
        }
    }
    let class_of = |mrid: &str| ds.entries.get(mrid).map(|e| e.type_name().to_string());
    let in_service = |mrid: &str| {
        ds.entries.get(mrid).is_none_or(|e| {
            super::equipment_in_service(
                e.get_bool("Equipment.inService"),
                e.get_bool("Equipment.normallyInService"),
            )
        })
    };
    let (limits, _) = cgmes_operational_limits(ds)?;
    let live = super::se::se_network(net).energized;
    let energized = |bus: usize| live[bus] && net.buses[bus].u_rated > 0.0;
    let kv = |bus: usize| net.buses[bus].u_rated / 1e3;

    // The injecting equipment at each bus, connected and in service, by mRID.
    let mut injecting: HashMap<usize, Vec<Injecting>> = HashMap::new();
    for &(class, p, q) in INJECTIONS {
        for mrid in by_type(ds, class) {
            let Some(&(_, t)) = terminals_of.get(mrid.as_str()).and_then(|l| l.first()) else {
                continue;
            };
            let Some(&bus) = net.terminal_bus.get(t) else {
                continue;
            };
            if terminal_of[t].connected && in_service(mrid) {
                injecting.entry(bus).or_default().push((mrid.clone(), p, q));
            }
        }
    }

    let mut skipped = Vec::new();
    let mut meters: Vec<OpMeter> = Vec::new();
    // Per bus and quantity, the metered equipment's parts, summed after.
    let mut injection_parts: HashMap<(usize, Q), Vec<Part>> = HashMap::new();

    let mut analogs = by_type(ds, "Analog").to_vec();
    analogs.sort();
    // Each Analog's sensorAccuracy, the first value's that gives one.
    let mut accuracy: HashMap<&str, f64> = HashMap::new();
    let mut values = by_type(ds, "AnalogValue").to_vec();
    values.sort();
    for mrid in &values {
        let Some(v) = get(ds, mrid, "AnalogValue") else {
            continue;
        };
        if let (Some(a), Some(acc)) = (
            v.get_ref("AnalogValue.Analog"),
            v.get_f64("MeasurementValue.sensorAccuracy"),
        ) {
            accuracy.entry(a).or_insert(acc);
        }
    }
    let accuracy_of = |mrid: &str| {
        accuracy
            .get(mrid)
            .copied()
            .filter(|&a| a > 0.0 && a <= MAX_ACCURACY_PERCENT)
    };

    for mrid in &analogs {
        let Some(a) = get(ds, mrid, "Analog") else {
            continue;
        };
        let skip = |why: &str| Skipped {
            analog: mrid.clone(),
            why: why.to_string(),
        };
        let kind = a.get_str("Measurement.measurementType").unwrap_or("");
        let symbol = a
            .get_ref("Measurement.unitSymbol")
            .and_then(|u| u.rsplit('.').next())
            .unwrap_or("");
        let multiplier = unit_multiplier(a.get_ref("Measurement.unitMultiplier"));

        // The terminal: its own, or its resource's only one.
        let terminal = match a.get_ref("Measurement.Terminal") {
            Some(t) => Some(t.to_string()),
            None => a
                .get_ref("Measurement.PowerSystemResource")
                .and_then(|psr| match terminals_of.get(psr).map(Vec::as_slice) {
                    Some([(_, t)]) => Some(t.to_string()),
                    _ => None,
                }),
        };
        let Some(terminal) = terminal else {
            skipped.push(skip(
                "no Terminal, and its PowerSystemResource has not exactly one",
            ));
            continue;
        };
        // An open transformer end, or a branch open at one end, carries no flow.
        let carries_flow = net
            .terminal_branch
            .get(&terminal)
            .is_some_and(|&(branch, _)| {
                branch.checked_sub(net.lines.len()).is_none_or(|k| {
                    net.transformers[k].from_status != 0 && net.transformers[k].to_status != 0
                })
            });
        let Some(t) = terminal_of.get(terminal.as_str()) else {
            skipped.push(skip("its Terminal is not in the model"));
            continue;
        };
        let Some(&bus) = net.terminal_bus.get(&terminal) else {
            skipped.push(skip("its Terminal has no node"));
            continue;
        };
        if !energized(bus) {
            skipped.push(skip("its node is not energized"));
            continue;
        }
        let node = net.bus_ids[bus].clone();
        let class = class_of(&t.equipment).unwrap_or_default();

        match kind {
            "Voltage" | "PhaseVoltage" => {
                if symbol != "V" {
                    skipped.push(skip(&format!("a voltage in {symbol}, not V")));
                    continue;
                }
                let phase = if kind == "PhaseVoltage" {
                    3f64.sqrt()
                } else {
                    1.0
                };
                let (sigma, sigma_from) = match accuracy_of(mrid) {
                    Some(acc) => (acc / 100.0 * 1.2 * kv(bus), SigmaFrom::Accuracy),
                    None => (SIGMA_V * kv(bus), SigmaFrom::Default),
                };
                meters.push(OpMeter {
                    quantity: Q::VoltageKv,
                    at: node,
                    parts: vec![Part {
                        analog: Some(mrid.clone()),
                        equipment: t.equipment.clone(),
                        scale: multiplier / 1e3 * phase,
                        schedule: 0.0,
                        sigma,
                        sigma_from,
                    }],
                });
            }
            "ThreePhaseActivePower" | "ThreePhaseReactivePower" => {
                let active = kind == "ThreePhaseActivePower";
                let fits = if active {
                    symbol == "W"
                } else {
                    symbol == "VAr"
                };
                if !fits {
                    skipped.push(skip(&format!("{kind} in {symbol}")));
                    continue;
                }
                let Some(into) = a.get_bool("Analog.positiveFlowIn") else {
                    skipped.push(skip("no positiveFlowIn: which way is positive is not said"));
                    continue;
                };
                // MW or MVAr flowing into the equipment.
                let scale = multiplier / 1e6 * if into { 1.0 } else { -1.0 };
                if SHUNTS.contains(&class.as_str()) {
                    skipped.push(skip(&format!(
                        "on a {class}, part of the network rather than an injection"
                    )));
                    continue;
                }
                if net.terminal_branch.contains_key(&terminal) && !carries_flow {
                    skipped.push(skip("its branch is open at one end and carries no flow"));
                    continue;
                }
                if carries_flow {
                    let full_scale = limits
                        .get(&t.equipment)
                        .and_then(|l| l.terminal(t.position).patl_a)
                        .map(|amps| amps * 3f64.sqrt() * kv(bus) / 1e3);
                    let (sigma, sigma_from) = match (accuracy_of(mrid), full_scale) {
                        (Some(acc), Some(fs)) => (acc / 100.0 * fs, SigmaFrom::Accuracy),
                        _ => (SIGMA_FLOW, SigmaFrom::Default),
                    };
                    meters.push(OpMeter {
                        quantity: if active {
                            Q::ActiveFlow
                        } else {
                            Q::ReactiveFlow
                        },
                        at: terminal.clone(),
                        parts: vec![Part {
                            analog: Some(mrid.clone()),
                            equipment: t.equipment.clone(),
                            scale,
                            schedule: 0.0,
                            sigma,
                            sigma_from,
                        }],
                    });
                } else if INJECTIONS.iter().any(|(c, ..)| *c == class) {
                    let full_scale = ds
                        .entries
                        .get(&t.equipment)
                        .and_then(|e| e.get_f64("RotatingMachine.ratedS"));
                    let (sigma, sigma_from) = match (accuracy_of(mrid), full_scale) {
                        (Some(acc), Some(fs)) => (acc / 100.0 * fs, SigmaFrom::Accuracy),
                        _ => (SIGMA_INJECTION, SigmaFrom::Default),
                    };
                    let quantity = if active {
                        Q::ActiveInjection
                    } else {
                        Q::ReactiveInjection
                    };
                    injection_parts
                        .entry((bus, quantity))
                        .or_default()
                        .push(Part {
                            analog: Some(mrid.clone()),
                            equipment: t.equipment.clone(),
                            // Into the equipment is out of the network.
                            scale: -scale,
                            schedule: 0.0,
                            sigma,
                            sigma_from,
                        });
                } else {
                    skipped.push(skip(&format!(
                        "on a {class}: neither a branch carrying flow nor an injection"
                    )));
                }
            }
            "" => skipped.push(skip("no measurementType")),
            other => skipped.push(skip(&format!("{other} is not estimated from"))),
        }
    }

    // Each node's injection: its metered equipment, and the rest by schedule.
    let mut sums: Vec<((usize, Q), Vec<Part>)> = injection_parts.into_iter().collect();
    sums.sort_by_key(|((bus, quantity), _)| (*bus, *quantity as u8));
    for ((bus, quantity), mut parts) in sums {
        let metered: HashSet<String> = parts.iter().map(|p| p.equipment.clone()).collect();
        if metered.len() < parts.len() {
            // Two meters on one equipment: the sum would count it twice.
            for p in parts {
                skipped.push(Skipped {
                    analog: p.analog.unwrap_or_default(),
                    why: format!("{} has another meter of the same kind", p.equipment),
                });
            }
            continue;
        }
        let mut rest: Vec<&Injecting> = injecting
            .get(&bus)
            .map(|l| l.iter().filter(|(m, ..)| !metered.contains(m)).collect())
            .unwrap_or_default();
        rest.sort_by(|a, b| a.0.cmp(&b.0));
        for (equipment, p, q) in rest {
            let key = if quantity == Q::ActiveInjection {
                Some(*p)
            } else {
                *q
            };
            let consumed = key
                .filter(|k| !k.is_empty())
                .and_then(|k| ds.entries.get(equipment).and_then(|e| e.get_f64(k)))
                .unwrap_or(0.0);
            let schedule = -consumed;
            parts.push(Part {
                analog: None,
                equipment: equipment.clone(),
                scale: 0.0,
                schedule,
                sigma: (PSEUDO_SHARE * schedule.abs()).max(SIGMA_INJECTION),
                sigma_from: SigmaFrom::Schedule,
            });
        }
        meters.push(OpMeter {
            quantity,
            at: net.bus_ids[bus].clone(),
            parts,
        });
    }
    skipped.sort_by(|a, b| a.analog.cmp(&b.analog));
    Ok(OpMeters { meters, skipped })
}

/// The measurements `readings` give the model's meters.
///
/// A meter is measured when every `Analog` it reads has a reading; the others are left out.
/// A reading's value is in its `Analog`'s own unit and sign, as a SCADA system reports it, and
/// its sigma, if given, in the same unit.
///
/// Refused: a reading of an `Analog` the model has not, or two of one.
pub fn read(
    meters: &OpMeters,
    readings: &[AnalogReading],
) -> Result<Vec<CgmesMeasurement>, CgmesError> {
    let mut by_analog: HashMap<&str, &AnalogReading> = HashMap::new();
    let known: HashSet<&str> = meters
        .meters
        .iter()
        .flat_map(OpMeter::analogs)
        .chain(meters.skipped.iter().map(|s| s.analog.as_str()))
        .collect();
    for r in readings {
        if !known.contains(r.analog.as_str()) {
            return Err(CgmesError::Measurement(format!(
                "a reading of {}, which is no Analog of the model",
                r.analog
            )));
        }
        if by_analog.insert(&r.analog, r).is_some() {
            return Err(CgmesError::Measurement(format!(
                "two readings of {}",
                r.analog
            )));
        }
    }
    let mut out = Vec::new();
    'meter: for m in &meters.meters {
        let mut value = 0.0;
        let mut variance = 0.0;
        for p in &m.parts {
            let (v, s) = match &p.analog {
                None => (p.schedule, p.sigma),
                Some(a) => {
                    let Some(r) = by_analog.get(a.as_str()) else {
                        continue 'meter;
                    };
                    let sigma = r.sigma.map_or(p.sigma, |s| s * p.scale.abs());
                    (r.value * p.scale, sigma)
                }
            };
            value += v;
            variance += s * s;
        }
        out.push(CgmesMeasurement {
            quantity: m.quantity,
            at: m.at.clone(),
            value,
            sigma: variance.sqrt(),
        });
    }
    Ok(out)
}
