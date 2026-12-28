//! A CGMES model's own meters, the `Analog`s of an OP profile (`cgmes::measurements`).
//!
//! IEEE 14, converted to CGMES, is given an OP profile written here: |V| at every node, the
//! power at every load and machine, the flow at both ends of every branch, in a mix of units,
//! multipliers and directions, with readings taken at the solved state. Noise-free and
//! complete, they determine that state exactly, so an `Analog` read with the wrong sign, unit
//! or place, or a node's injection summed wrongly from its equipment, misses it.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use gridoxide::cgmes::measurements::{SIGMA_V, add_measurements};
use gridoxide::cgmes::{CgmesError, CimDataset, load_profiles};
use gridoxide::measurement_file::{AnalogReading, Kind, MeasurementFile, Place};
use gridoxide::model::{Measurement, Model, Reading};

use crate::cgmes_se_test::{Converted, convert};
use crate::matpower_se_test::measurements_at;

const CIM: &str = "http://iec.ch/TC57/CIM100#";

/// One `Analog` of the profile, and its reading.
struct Meter {
    id: String,
    kind: &'static str,
    /// `Measurement.Terminal`, or `Measurement.PowerSystemResource` when `on_resource`.
    at: String,
    on_resource: bool,
    symbol: &'static str,
    multiplier: &'static str,
    positive_flow_in: Option<bool>,
    accuracy: Option<f64>,
    reading: f64,
}

fn op_profile(meters: &[Meter]) -> String {
    let mut xml = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<rdf:RDF xmlns:cim=\"{CIM}\" \
         xmlns:md=\"http://iec.ch/TC57/61970-552/ModelDescription/1#\" \
         xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n\
         <md:FullModel rdf:about=\"urn:uuid:7d1e5c2a-0000-4000-8000-000000000001\">\
         <md:Model.profile>http://iec.ch/TC57/ns/CIM/Operation-EU/3.0</md:Model.profile>\
         </md:FullModel>\n"
    );
    for m in meters {
        let place = if m.on_resource {
            "Measurement.PowerSystemResource"
        } else {
            "Measurement.Terminal"
        };
        xml += &format!(
            "<cim:Analog rdf:ID=\"{id}\"><cim:IdentifiedObject.mRID>{mrid}</cim:IdentifiedObject.mRID>\
             <cim:{place} rdf:resource=\"#{at}\"/>\
             <cim:Measurement.measurementType>{kind}</cim:Measurement.measurementType>\
             <cim:Measurement.unitSymbol rdf:resource=\"{CIM}UnitSymbol.{symbol}\"/>\
             <cim:Measurement.unitMultiplier rdf:resource=\"{CIM}UnitMultiplier.{multiplier}\"/>",
            id = m.id,
            mrid = &m.id[1..],
            at = m.at,
            kind = m.kind,
            symbol = m.symbol,
            multiplier = m.multiplier,
        );
        if let Some(into) = m.positive_flow_in {
            xml += &format!("<cim:Analog.positiveFlowIn>{into}</cim:Analog.positiveFlowIn>");
        }
        xml += "</cim:Analog>\n";
        if let Some(a) = m.accuracy {
            xml += &format!(
                "<cim:AnalogValue rdf:ID=\"{id}_value\"><cim:AnalogValue.Analog rdf:resource=\"#{id}\"/>\
                 <cim:MeasurementValue.sensorAccuracy>{a}</cim:MeasurementValue.sensorAccuracy>\
                 </cim:AnalogValue>\n",
                id = m.id
            );
        }
    }
    xml + "</rdf:RDF>\n"
}

/// The converted profiles with `op` beside them.
fn with_op(c: &Converted, op: &str) -> CimDataset {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("cgmes-op")
        .join(format!("{:?}", std::thread::current().id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("OP.xml");
    std::fs::write(&path, op).unwrap();
    let mut paths: Vec<PathBuf> = c.paths.clone();
    paths.push(path);
    let refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    load_profiles(&refs).expect("decode the profiles and the OP")
}

/// An equipment's scheduled consumption in SSH, MW and MVAr.
fn consumption(ds: &CimDataset, equipment: &str) -> (f64, f64) {
    let e = &ds.entries[equipment];
    for (p, q) in [
        ("EnergyConsumer.p", "EnergyConsumer.q"),
        ("RotatingMachine.p", "RotatingMachine.q"),
        ("EquivalentInjection.p", "EquivalentInjection.q"),
    ] {
        if let Some(p) = e.get_f64(p) {
            return (p, e.get_f64(q).unwrap_or(0.0));
        }
    }
    (0.0, 0.0)
}

/// IEEE 14's profile, and what it should become.
struct Case {
    c: Converted,
    meters: Vec<Meter>,
    /// The load of bus 2, which is left unmetered.
    pseudo: String,
    /// The active power of bus 2's machine.
    machine: String,
    /// The Analogs that must be skipped.
    skipped: Vec<String>,
}

fn ieee14() -> Option<Case> {
    let c = convert("case14")?;
    let truth = measurements_at(&c.solved);
    let ends = c.branch_ends();

    // Every load, machine or shunt with its terminal, by bus.
    let mut equipment_at: HashMap<String, Vec<(String, String, &str)>> = HashMap::new();
    for class in [
        "EnergyConsumer",
        "SynchronousMachine",
        "EquivalentInjection",
        "LinearShuntCompensator",
    ] {
        for id in c.ds.by_type.get(class).into_iter().flatten() {
            let terminal = c.ds.by_type["Terminal"]
                .iter()
                .find(|t| c.ds.entries[*t].get_ref("Terminal.ConductingEquipment") == Some(id))
                .unwrap()
                .clone();
            if let Some(node) = c.node_of_terminal(&terminal) {
                equipment_at.entry(node.to_string()).or_default().push((
                    id.clone(),
                    terminal,
                    class,
                ));
            }
        }
    }
    for list in equipment_at.values_mut() {
        list.sort();
    }

    let mut meters = Vec::new();
    let mut n = 0;
    let mut next = || {
        n += 1;
        format!("_op-{n}")
    };
    let (mut pseudo, mut machine) = (None, None);
    for m in &truth {
        match (m.kind, &m.at) {
            (Kind::Vm, &Place::Bus(number)) => {
                // At a terminal of a branch at the node; at every even-numbered bus as a phase
                // voltage in V.
                let (row, end) = c
                    .solved
                    .case
                    .branch
                    .iter()
                    .enumerate()
                    .find_map(|(row, br)| {
                        (0..2)
                            .find(|&e| br[e] as u64 == number)
                            .map(|e| (row as u64, e))
                    })
                    .unwrap();
                // IEEE 14 gives no base kV; the conversion gives each node a nominal voltage.
                let kv = m.value * c.model.nodes.get(c.model_node(number)).unwrap().kv;
                let phase = number % 2 == 0;
                meters.push(Meter {
                    id: next(),
                    kind: if phase { "PhaseVoltage" } else { "Voltage" },
                    at: ends[&row][end].clone(),
                    on_resource: false,
                    symbol: "V",
                    multiplier: if phase { "none" } else { "k" },
                    positive_flow_in: None,
                    accuracy: match number {
                        1 => Some(0.5),
                        3 => Some(98.0),
                        _ => None,
                    },
                    reading: if phase { kv * 1e3 / 3f64.sqrt() } else { kv },
                });
            }
            (kind, Place::BranchRow { row, .. }) => {
                let end = usize::from(matches!(kind, Kind::PTo | Kind::QTo));
                let active = matches!(kind, Kind::PFrom | Kind::PTo);
                let into = row % 2 == 0;
                let kilo = row % 3 == 0;
                let signed = if into { m.value } else { -m.value };
                meters.push(Meter {
                    id: next(),
                    kind: if active {
                        "ThreePhaseActivePower"
                    } else {
                        "ThreePhaseReactivePower"
                    },
                    at: ends[row][end].clone(),
                    on_resource: false,
                    symbol: if active { "W" } else { "VAr" },
                    multiplier: if kilo { "k" } else { "M" },
                    positive_flow_in: Some(into),
                    accuracy: None,
                    reading: if kilo { signed * 1e3 } else { signed },
                });
            }
            (kind, &Place::Bus(number)) => {
                let active = kind == Kind::PInj;
                let here: Vec<&(String, String, &str)> = equipment_at
                    .get(c.node(number))
                    .into_iter()
                    .flatten()
                    .filter(|e| e.2 != "LinearShuntCompensator")
                    .collect();
                // The machine, if any, reads what the others leave; the rest their schedule.
                let residual = here
                    .iter()
                    .position(|e| e.2 == "SynchronousMachine")
                    .unwrap_or(0);
                let of = |e: &str| {
                    let (p, q) = consumption(&c.ds, e);
                    if active { p } else { q }
                };
                let others: f64 = here
                    .iter()
                    .enumerate()
                    .filter(|&(k, _)| k != residual)
                    .map(|(_, e)| of(&e.0))
                    .sum();
                for (k, (id, terminal, class)) in here.iter().map(|e| (&e.0, &e.1, e.2)).enumerate()
                {
                    let consumed = if k == residual {
                        -m.value - others
                    } else {
                        of(id)
                    };
                    // Bus 2's load is left to its schedule.
                    if number == 2 && class == "EnergyConsumer" {
                        pseudo = Some(id.clone());
                        continue;
                    }
                    let into = number % 2 == 1;
                    let on_resource = class == "EnergyConsumer" && number % 3 == 0;
                    let meter = next();
                    if number == 2 && active {
                        machine = Some(meter.clone());
                    }
                    meters.push(Meter {
                        id: meter,
                        kind: if active {
                            "ThreePhaseActivePower"
                        } else {
                            "ThreePhaseReactivePower"
                        },
                        at: if on_resource {
                            id.clone()
                        } else {
                            terminal.clone()
                        },
                        on_resource,
                        symbol: if active { "W" } else { "VAr" },
                        multiplier: "M",
                        positive_flow_in: Some(into),
                        accuracy: (class == "SynchronousMachine" && number == 1 && active)
                            .then_some(1.0),
                        reading: if into { consumed } else { -consumed },
                    });
                }
            }
            (kind, at) => panic!("{kind:?} at {at:?} is not of a MATPOWER case"),
        }
    }

    // The shunt, 19 MVAr at 1 p.u., consumes less than nothing.
    let shunt = equipment_at.values().flatten();
    let shunt = shunt.clone().find(|e| e.2 == "LinearShuntCompensator");
    let pu = c.solved.truth.voltages.get("bus 9").unwrap().pu;
    meters.push(Meter {
        id: next(),
        kind: "ThreePhaseReactivePower",
        at: shunt.unwrap().1.clone(),
        on_resource: false,
        symbol: "VAr",
        multiplier: "M",
        positive_flow_in: Some(true),
        accuracy: None,
        reading: -19.0 * pu * pu,
    });

    // Skipped: an angle, a power in the wrong unit, a power with no direction.
    let some_terminal = meters[0].at.clone();
    let mut skipped = Vec::new();
    for (kind, symbol, into) in [
        ("Angle", "deg", None),
        ("ThreePhaseReactivePower", "W", Some(true)),
        ("ThreePhaseActivePower", "W", None),
    ] {
        let id = next();
        skipped.push(id.clone());
        meters.push(Meter {
            id,
            kind,
            at: some_terminal.clone(),
            on_resource: false,
            symbol,
            multiplier: "none",
            positive_flow_in: into,
            accuracy: None,
            reading: 0.0,
        });
    }
    Some(Case {
        c,
        meters,
        pseudo: pseudo.expect("bus 2 has a load"),
        machine: machine.expect("bus 2 has a machine"),
        skipped,
    })
}

fn readings(meters: &[Meter]) -> Vec<AnalogReading> {
    meters
        .iter()
        .map(|m| AnalogReading {
            analog: m.id.clone(),
            value: m.reading,
            sigma: None,
        })
        .collect()
}

/// The model with its OP profile read so.
fn read(case: &Case, readings: Vec<AnalogReading>) -> Result<Model, CgmesError> {
    let ds = with_op(&case.c, &op_profile(&case.meters));
    let file = MeasurementFile {
        readings,
        ..Default::default()
    };
    let mut model = case.c.model.clone();
    add_measurements(&mut model, &ds, &file)?;
    Ok(model)
}

fn one(reading: Option<Reading>) -> f64 {
    match reading {
        Some(Reading::One(v)) => v,
        other => panic!("{other:?}"),
    }
}

/// The model's meters, read at the solved state, estimate that state.
#[test]
fn the_models_own_meters_estimate_the_state_they_read() {
    let Some(case) = ieee14() else {
        return;
    };
    let model = read(&case, readings(&case.meters)).unwrap();
    let got = model.state_estimation(&Default::default()).unwrap();
    assert!(got.unused.is_empty(), "{:?}", got.unused);
    case.c.assert_state("case14", &got, 1e-8);
}

/// Every `Analog` is a measurement or skipped, and the skipped say why.
#[test]
fn what_is_not_estimated_from_is_skipped_and_said_so() {
    let Some(case) = ieee14() else {
        return;
    };
    let model = read(&case, readings(&case.meters)).unwrap();
    for meter in &case.meters {
        let skipped = case.skipped.contains(&meter.id);
        let note = format!("the Analog \"{}\" is not used", meter.id);
        assert_eq!(model.measurements.contains(&meter.id), !skipped, "{note}");
        let said = (model.notes.iter()).any(|n| {
            n.kind == gridoxide::model::Kind::MeasurementUnused && n.ids == [meter.id.clone()]
        });
        assert_eq!(said, skipped, "{note}: {:?}", model.notes);
    }
    for why in [
        "Angle is not estimated from",
        "ThreePhaseReactivePower in W, not VAr",
        "no positiveFlowIn",
    ] {
        assert!(model.notes.iter().any(|n| n.text.contains(why)), "{why}");
    }

    let nowhere = AnalogReading {
        analog: "_nowhere".into(),
        value: 1.0,
        sigma: None,
    };
    let e = read(&case, vec![nowhere]).unwrap_err();
    assert!(e.to_string().contains("no Analog of the model"), "{e}");
    let first = || readings(&case.meters).swap_remove(0);
    let e = read(&case, vec![first(), first()]).unwrap_err();
    assert!(e.to_string().contains("two readings"), "{e}");
}

/// Where a bus's equipment is metered in part, the rest has its schedule, at a wide sigma.
#[test]
fn unmetered_equipment_beside_metered_has_its_schedule() {
    let Some(case) = ieee14() else {
        return;
    };
    let schedules = |model: &Model| -> Vec<(String, Measurement)> {
        (model.measurements.iter())
            .filter(|(id, _)| id.starts_with("schedule of"))
            .map(|(id, m)| (id.to_string(), m.clone()))
            .collect()
    };
    let name = format!("schedule of {}", case.pseudo);
    let all = schedules(&read(&case, readings(&case.meters)).unwrap());
    let [(id, m)] = all.as_slice() else {
        panic!("{all:?}")
    };
    assert_eq!(*id, name);
    assert!((one(m.p) - 21.7).abs() < 1e-9 && (one(m.q) - 12.7).abs() < 1e-9);
    assert!((one(Some(m.sigma)) - 0.2 * 21.7).abs() < 1e-9, "{m:?}");
    assert!((one(m.sigma_q) - 0.2 * 12.7).abs() < 1e-9, "{m:?}");

    // With nothing else metered there, it would be no more than its schedule said.
    let mut without = readings(&case.meters);
    without.retain(|r| r.analog != case.machine);
    let left = schedules(&read(&case, without).unwrap());
    assert!(left[0].1.p.is_none() && left[0].1.q.is_some(), "{left:?}");
}

/// A sigma is a plausible sensorAccuracy of a full scale, else the default; a reading's own
/// wins.
#[test]
fn a_sigma_comes_from_the_accuracy_the_default_or_the_reading() {
    let Some(case) = ieee14() else {
        return;
    };
    let mut all = readings(&case.meters);
    // A reading's sigma is in its own unit: a flow read in kW.
    let kilo = (case.meters.iter())
        .find(|m| m.multiplier == "k" && m.kind == "ThreePhaseActivePower")
        .unwrap();
    let reading = all.iter_mut().find(|r| r.analog == kilo.id).unwrap();
    reading.sigma = Some(500.0);
    let model = read(&case, all).unwrap();
    let sigma = |id: &str| one(Some(model.measurements.get(id).unwrap().sigma));
    let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-9, "{a} {b}");

    let voltage = |accuracy: f64| {
        let meter = (case.meters.iter())
            .find(|m| m.kind.ends_with("Voltage") && m.accuracy == Some(accuracy))
            .unwrap();
        // Bus 1 and bus 3, as the profile has it.
        let node = case.c.model_node(if accuracy < 1.0 { 1 } else { 3 });
        (sigma(&meter.id), model.nodes.get(node).unwrap().kv)
    };
    let (half, kv) = voltage(0.5);
    near(half, 0.005 * 1.2 * kv);
    let (placeholder, kv) = voltage(98.0);
    near(placeholder, SIGMA_V * kv);

    let machine = (case.meters.iter())
        .find(|m| m.kind == "ThreePhaseActivePower" && m.accuracy == Some(1.0))
        .unwrap();
    near(sigma(&machine.id), 0.01 * 332.4);
    near(sigma(&kilo.id), 0.5);
}
