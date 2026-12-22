//! A file's measurements on a [`Model`] made from CGMES: meters placed by mRID, and readings of the
//! `Analog`s of the model's own Operation (OP) profile.
//!
//! An OP says where a meter is and what it reads, never what it read: CGMES 3.0 has no
//! `AnalogValue.value`. Those used are:
//!
//! - `ThreePhaseActivePower` and `ThreePhaseReactivePower` at a `Terminal`: the power of what the
//!   terminal is of, a branch at that end or equipment. `positiveFlowIn` true is into it.
//! - `Voltage` (line to line) or `PhaseVoltage` (times √3) at a `Terminal`: that of its node.
//! - One placed by `PowerSystemResource` alone is at that resource's terminal, if it has one.
//!
//! Anything else is not used, and the model's notes say so: an `Angle`, a `LineCurrent`, an apparent
//! power, a power without `positiveFlowIn`, a unit that does not fit.
//!
//! The sigma of an `Analog` is the reading's own, else its value's `sensorAccuracy` (a share of full
//! scale, %) times a full scale from the equipment: the permanent current limit times √3 times the
//! nominal voltage for a branch, `ratedS` for a machine, 1.2 times the nominal voltage for a voltage.
//! Without both, or with an accuracy past [`MAX_ACCURACY_PERCENT`], a default.
//!
//! What a bus feeds in is known only if all its equipment is metered. Where some is, the rest is
//! given what it is scheduled to have, as a measurement of its own named `schedule of …`, with a
//! sigma of [`PSEUDO_SHARE`] of it and at least [`SIGMA_INJECTION`].

use std::collections::{BTreeMap, HashMap, HashSet};

use super::{
    CgmesError, CimDataset, Element, GetI64, by_type, equipment_terminals, get, unit_multiplier,
};
use crate::measurement_file::{AnalogReading, Kind, MeasurementFile, Place};
use crate::model::{self, MeasuredAt, Measurement, Model, Note, Reading, Topology};

/// A voltage meter's default sigma, as a share of the node's nominal voltage.
pub const SIGMA_V: f64 = 0.004;
/// A flow meter's default sigma, MW or MVAr.
pub const SIGMA_FLOW: f64 = 0.8;
/// The default sigma of a meter at equipment, MW or MVAr; also the least of a schedule's.
pub const SIGMA_INJECTION: f64 = 1.0;
/// A schedule's sigma, as a share of it.
pub const PSEUDO_SHARE: f64 = 0.2;
/// The largest `sensorAccuracy`, in percent, taken as one.
pub const MAX_ACCURACY_PERCENT: f64 = 10.0;

fn refuse(what: impl Into<String>) -> CgmesError {
    CgmesError::Measurement(what.into())
}

/// Adds the measurements of `file` to `model`, made from `ds`. `file` has its mRIDs as `ds` spells
/// them, which [`fit`](super::gridox::fit) sees to.
///
/// Refused: a meter at a node or a terminal that the model does not have, or placed by MATPOWER's
/// numbers; a reading of an `Analog` the OP does not have, or two of one. A refusal leaves the model
/// as it was.
pub fn add_measurements(
    model: &mut Model,
    ds: &CimDataset,
    file: &MeasurementFile,
) -> Result<(), CgmesError> {
    let places = Places::new(ds);
    let mut added: Vec<(String, Measurement)> = Vec::new();
    for (k, m) in file.meters.iter().enumerate() {
        let refuse = |what: String| refuse(format!("measurement {k}: {what}"));
        let no_place = || {
            refuse(format!(
                "{} is of a MATPOWER case; a CGMES model takes node and terminal mRIDs",
                m.kind.name()
            ))
        };
        let (at, sign, mrid) = match &m.at {
            Place::Node(id) => {
                let node = places
                    .node(model, id)
                    .ok_or_else(|| refuse(format!("the model has no node with the mRID {id}")))?;
                (MeasuredAt::Bus(node), 1.0, id)
            }
            Place::Terminal(id) => {
                let (at, into) = places.power(model, id).ok_or_else(|| {
                    refuse(format!(
                        "the model has no branch or equipment with the terminal {id}"
                    ))
                })?;
                (at, into, id)
            }
            Place::Bus(_) | Place::BranchRow { .. } => return Err(no_place()),
        };
        let (value, sigma) = (Reading::One(sign * m.value), m.sigma);
        let measurement = match m.kind {
            Kind::Vm | Kind::VKv => {
                let MeasuredAt::Bus(node) = at else {
                    return Err(no_place());
                };
                let kv = match m.kind {
                    Kind::Vm => model.nodes.get(&node).expect("found above").kv,
                    _ => 1.0,
                };
                Measurement::voltage(node, m.value * kv, sigma * kv)
            }
            Kind::PInj | Kind::PFlow => Measurement::power(at, Some(value), None, sigma),
            Kind::QInj | Kind::QFlow => Measurement::power(at, None, Some(value), sigma),
            Kind::PFrom | Kind::QFrom | Kind::PTo | Kind::QTo => return Err(no_place()),
        };
        added.push((format!("{} {mrid}", m.kind.name()), measurement));
    }
    let notes = if file.readings.is_empty() {
        Vec::new()
    } else {
        read_analogs(model, ds, &places, &file.readings, &mut added)?
    };
    for (id, m) in added {
        crate::measurement_file::insert(&mut model.measurements, id, m);
    }
    model.notes.extend(notes);
    add_schedules(model)
}

/// Where in the model each terminal and node is.
struct Places<'a> {
    ds: &'a CimDataset,
    of_equipment: HashMap<&'a str, Vec<&'a str>>,
    /// The transformer's end each terminal is at, from 0 by `endNumber`.
    winding: HashMap<&'a str, usize>,
    /// The first `ConnectivityNode` of each `TopologicalNode`.
    first_in: HashMap<&'a str, &'a str>,
}

impl<'a> Places<'a> {
    fn new(ds: &'a CimDataset) -> Self {
        let mut winding = HashMap::new();
        for id in by_type(ds, "PowerTransformerEnd") {
            if let Some(end) = get(ds, id, "PowerTransformerEnd")
                && let Some(terminal) = end.get_ref("TransformerEnd.Terminal")
                && let Some(number) = end.get_i64("TransformerEnd.endNumber")
            {
                winding.insert(terminal, usize::try_from(number - 1).unwrap_or(0));
            }
        }
        let mut nodes: Vec<&str> = (by_type(ds, "ConnectivityNode").iter())
            .map(String::as_str)
            .collect();
        nodes.sort_unstable();
        let mut first_in = HashMap::new();
        for cn in nodes {
            let tn = get(ds, cn, "ConnectivityNode")
                .and_then(|n| n.get_ref("ConnectivityNode.TopologicalNode"));
            if let Some(tn) = tn {
                first_in.entry(tn).or_insert(cn);
            }
        }
        Self {
            ds,
            of_equipment: equipment_terminals(ds),
            winding,
            first_in,
        }
    }

    /// The model's node for a `TopologicalNode` or a `ConnectivityNode`, whichever it was made of.
    fn node(&self, model: &Model, id: &str) -> Option<String> {
        if model.nodes.contains(id) {
            return Some(id.to_string());
        }
        let within = self.first_in.get(id).copied();
        let around = get(self.ds, id, "ConnectivityNode")
            .and_then(|n| n.get_ref("ConnectivityNode.TopologicalNode"));
        (within.into_iter().chain(around))
            .find(|node| model.nodes.contains(node))
            .map(str::to_string)
    }

    fn node_of_terminal(&self, model: &Model, terminal: &str) -> Option<String> {
        let t = get(self.ds, terminal, "Terminal")?;
        ["Terminal.ConnectivityNode", "Terminal.TopologicalNode"]
            .into_iter()
            .filter_map(|key| t.get_ref(key))
            .find_map(|node| self.node(model, node))
    }

    fn equipment(&self, terminal: &str) -> Option<&'a str> {
        get(self.ds, terminal, "Terminal")?.get_ref("Terminal.ConductingEquipment")
    }

    /// What has its power measured at a terminal, and the sign that makes a power into it one in
    /// the direction the model has for it.
    fn power(&self, model: &Model, terminal: &str) -> Option<(MeasuredAt, f64)> {
        let id = self.equipment(terminal)?;
        let of = id.to_string();
        let winding = || self.winding.get(terminal).copied();
        let end = if model.transformers.contains(id) {
            // End 1 is the model's `to`.
            1usize.checked_sub(winding()?)?
        } else if model.transformers3.contains(id) {
            winding()?
        } else if model.lines.contains(id) || model.switches.contains(id) {
            (self.of_equipment.get(id)?.iter()).position(|t| *t == terminal)?
        } else if model.loads.contains(id) {
            return Some((MeasuredAt::Load(of), 1.0));
        } else if model.shunts.contains(id) {
            return Some((MeasuredAt::Shunt(of), 1.0));
        } else if model.converters.contains(id) {
            return Some((MeasuredAt::Converter(of), 1.0));
        } else if model.generators.contains(id) {
            return Some((MeasuredAt::Generator(of), -1.0));
        } else {
            return None;
        };
        Some((MeasuredAt::Branch { id: of, end }, 1.0))
    }
}

/// The permanent current limit of a branch at one end, A.
fn rating(model: &Model, branch: &str, end: usize) -> Option<f64> {
    let ends = if let Some(line) = model.lines.get(branch) {
        line.rating_a.as_slice()
    } else if let Some(t) = model.transformers.get(branch) {
        t.rating_a.as_slice()
    } else {
        model.transformers3.get(branch)?.rating_a.as_slice()
    };
    *ends.get(end)?
}

/// Adds a measurement for each reading of an `Analog` that can be used; of the others, the notes.
fn read_analogs(
    model: &Model,
    ds: &CimDataset,
    places: &Places,
    readings: &[AnalogReading],
    added: &mut Vec<(String, Measurement)>,
) -> Result<Vec<Note>, CgmesError> {
    // The first value's that gives one.
    let mut accuracy: HashMap<&str, f64> = HashMap::new();
    let mut values: Vec<&String> = by_type(ds, "AnalogValue").iter().collect();
    values.sort();
    for id in values {
        if let Some(value) = get(ds, id, "AnalogValue")
            && let Some(analog) = value.get_ref("AnalogValue.Analog")
            && let Some(percent) = value.get_f64("MeasurementValue.sensorAccuracy")
        {
            accuracy.entry(analog).or_insert(percent);
        }
    }
    let mut seen = HashSet::new();
    let mut notes = Vec::new();
    for r in readings {
        let id = r.analog.as_str();
        let Some(analog) = get(ds, id, "Analog") else {
            return Err(refuse(format!(
                "a reading of {id}, which is no Analog of the model"
            )));
        };
        if !seen.insert(id) {
            return Err(refuse(format!("two readings of {id}")));
        }
        let accuracy = (accuracy.get(id).copied())
            .filter(|a| *a > 0.0 && *a <= MAX_ACCURACY_PERCENT)
            .map(|percent| percent / 100.0);
        match read_analog(model, places, analog, accuracy, r) {
            Ok(m) => added.push((id.to_string(), m)),
            Err(why) => notes.push(Note::on(
                model::Kind::MeasurementUnused,
                id.to_string(),
                format!("the Analog \"{id}\" is not used: {why}"),
            )),
        }
    }
    Ok(notes)
}

/// `accuracy` is a share of full scale.
fn read_analog(
    model: &Model,
    places: &Places,
    analog: &Element,
    accuracy: Option<f64>,
    reading: &AnalogReading,
) -> Result<Measurement, String> {
    let kind = analog.get_str("Measurement.measurementType").unwrap_or("");
    let symbol = (analog.get_ref("Measurement.unitSymbol"))
        .and_then(|u| u.rsplit('.').next())
        .unwrap_or("");
    let (unit, scale) = match kind {
        "Voltage" => ("V", 1e-3),
        "PhaseVoltage" => ("V", 1e-3 * 3f64.sqrt()),
        "ThreePhaseActivePower" => ("W", 1e-6),
        "ThreePhaseReactivePower" => ("VAr", 1e-6),
        "" => return Err("it has no measurementType".into()),
        other => return Err(format!("{other} is not estimated from")),
    };
    if symbol != unit {
        return Err(format!("{kind} in {symbol}, not {unit}"));
    }
    let scale = scale * unit_multiplier(analog.get_ref("Measurement.unitMultiplier"));
    let terminal = analog.get_ref("Measurement.Terminal").or_else(|| {
        let resource = analog.get_ref("Measurement.PowerSystemResource")?;
        match places.of_equipment.get(resource)?.as_slice() {
            [only] => Some(*only),
            _ => None,
        }
    });
    let terminal =
        terminal.ok_or("it has no Terminal, and its PowerSystemResource has not exactly one")?;
    let node = (places.node_of_terminal(model, terminal)).ok_or("its Terminal is at no node")?;
    let kv = model.nodes.get(&node).expect("a node of the model").kv;
    let own = reading.sigma.map(|s| s * scale.abs());
    let sigma = |full_scale: Option<f64>, default: f64| {
        own.or_else(|| Some(accuracy? * full_scale?))
            .unwrap_or(default)
    };

    let mut m = if unit == "V" {
        let sigma = sigma(Some(1.2 * kv), SIGMA_V * kv);
        Measurement::voltage(node, reading.value * scale, sigma)
    } else {
        let into = (analog.get_bool("Analog.positiveFlowIn"))
            .ok_or("it has no positiveFlowIn, so which way is positive is not said")?;
        let Some((at, sign)) = places.power(model, terminal) else {
            let equipment = places
                .equipment(terminal)
                .and_then(|e| places.ds.entries.get(e));
            let class = equipment.map_or("", |e| e.type_name());
            return Err(format!("it is on a {class}, which the model does not have"));
        };
        let (full_scale, default) = match &at {
            MeasuredAt::Branch { id, end } => (
                rating(model, id, *end).map(|amps| amps * 3f64.sqrt() * kv / 1e3),
                SIGMA_FLOW,
            ),
            _ => {
                let equipment = places.equipment(terminal).expect("it has a place");
                let rated = places.ds.entries[equipment].get_f64("RotatingMachine.ratedS");
                (rated, SIGMA_INJECTION)
            }
        };
        let sigma = sigma(full_scale, default);
        let value = reading.value * scale * sign * if into { 1.0 } else { -1.0 };
        let (p, q) = match unit {
            "W" => (Some(value.into()), None),
            _ => (None, Some(value.into())),
        };
        Measurement::power(at, p, q, sigma)
    };
    m.name = analog.get_str("IdentifiedObject.name").map(str::to_string);
    Ok(m)
}

/// What of a bus's equipment is metered decides for the rest of it, by p and q.
fn add_schedules(model: &mut Model) -> Result<(), CgmesError> {
    let topology = Topology::new(model).map_err(|e| refuse(e.to_string()))?;
    let bus_of = |node: &str| {
        let node = model.nodes.position(node)?;
        topology.bus_of_node[node]
    };
    let mut metered: HashMap<&MeasuredAt, [bool; 2]> = HashMap::new();
    for (_, m) in model.measurements.iter() {
        let [p, q] = metered.entry(&m.at).or_default();
        *p |= m.p.is_some();
        *q |= m.q.is_some();
    }
    // By bus, its equipment with what each is scheduled to have.
    let mut there: BTreeMap<usize, Vec<(&str, MeasuredAt, [f64; 2])>> = BTreeMap::new();
    for (id, e) in model.loads.iter().filter(|(_, e)| e.in_service) {
        if let Some(bus) = bus_of(&e.node) {
            let at = MeasuredAt::Load(id.into());
            let schedule = [e.p.total(), e.q.total()];
            there.entry(bus).or_default().push((id, at, schedule));
        }
    }
    for (id, e) in model.generators.iter().filter(|(_, e)| e.in_service) {
        if let Some(bus) = bus_of(&e.node) {
            let at = MeasuredAt::Generator(id.into());
            let schedule = [e.p.total(), e.q.total()];
            there.entry(bus).or_default().push((id, at, schedule));
        }
    }
    let mut schedules = Vec::new();
    for equipment in there.into_values() {
        let of = |at: &MeasuredAt| metered.get(at).copied().unwrap_or_default();
        let any = [0, 1].map(|k| equipment.iter().any(|(_, at, _)| of(at)[k]));
        for (id, at, schedule) in equipment {
            let open = [0, 1].map(|k| any[k] && !of(&at)[k]);
            if open == [false; 2] {
                continue;
            }
            let sigma = schedule.map(|s| (PSEUDO_SHARE * s.abs()).max(SIGMA_INJECTION));
            let [p, q] = [0, 1].map(|k| open[k].then_some(Reading::One(schedule[k])));
            let mut m = Measurement::power(at, p, q, sigma[0]);
            m.sigma_q = Some(Reading::One(sigma[1]));
            schedules.push((format!("schedule of {id}"), m));
        }
    }
    for (id, m) in schedules {
        crate::measurement_file::insert(&mut model.measurements, id, m);
    }
    Ok(())
}
