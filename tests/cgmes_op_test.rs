//! A CGMES model's own meters, the `Analog`s of an OP profile (`cgmes::analogs`).
//!
//! IEEE 14, converted to CGMES, is given an OP profile written here: |V| at every node, the
//! power at every load and machine, the flow at both ends of every branch, in a mix of units,
//! multipliers and directions, with readings taken at the solved state. Noise-free and
//! complete, they determine that state exactly, so an `Analog` read with the wrong sign, unit
//! or place, or a node's injection summed wrongly from its equipment, misses it.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use gridoxide::cgmes::analogs::{self, OpMeter, OpMeters, SigmaFrom};
use gridoxide::cgmes::se::CgmesQuantity;
use gridoxide::cgmes::{CgmesNetwork, CimDataset, cgmes_to_network, load_profiles, se};
use gridoxide::matpower::MeasuredQuantity as Q;
use gridoxide::measurement_file::AnalogReading;
use gridoxide::se::nr::SeStatus;

use crate::cgmes_se_test::{Converted, convert, run};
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
    /// The bus whose load is left unmetered, and that load.
    pseudo: (usize, String),
    /// The Analogs that must be skipped.
    skipped: Vec<String>,
}

fn ieee14() -> Option<Case> {
    let c = convert("case14")?;
    let truth = measurements_at(&c.case, &c.truth);
    let ends = c.branch_ends();

    // Every load, machine or shunt with its terminal, by bus.
    let mut equipment_at: HashMap<usize, Vec<(String, String, &str)>> = HashMap::new();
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
            if let Some(&bus) = c.net.terminal_bus.get(&terminal) {
                equipment_at
                    .entry(bus)
                    .or_default()
                    .push((id.clone(), terminal, class));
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
    let mut pseudo = None;
    for m in &truth {
        match m.quantity {
            Q::VoltageMagnitude => {
                // At a terminal of a branch at the node; at every even-numbered bus as a phase
                // voltage in V.
                let (row, end) = c
                    .case
                    .branch
                    .iter()
                    .enumerate()
                    .find_map(|(row, br)| {
                        (0..2)
                            .find(|&e| br[e] as u64 == m.at)
                            .map(|e| (row as u64, e))
                    })
                    .unwrap();
                // IEEE 14 gives no base kV; the conversion gives each node a nominal voltage.
                let kv = m.value * c.net.buses[c.bus(m.at)].u_rated / 1e3;
                let phase = m.at % 2 == 0;
                meters.push(Meter {
                    id: next(),
                    kind: if phase { "PhaseVoltage" } else { "Voltage" },
                    at: ends[&row][end].clone(),
                    on_resource: false,
                    symbol: "V",
                    multiplier: if phase { "none" } else { "k" },
                    positive_flow_in: None,
                    accuracy: match m.at {
                        1 => Some(0.5),
                        3 => Some(98.0),
                        _ => None,
                    },
                    reading: if phase { kv * 1e3 / 3f64.sqrt() } else { kv },
                });
            }
            Q::ActiveFlowFrom | Q::ReactiveFlowFrom | Q::ActiveFlowTo | Q::ReactiveFlowTo => {
                let end = usize::from(matches!(m.quantity, Q::ActiveFlowTo | Q::ReactiveFlowTo));
                let active = matches!(m.quantity, Q::ActiveFlowFrom | Q::ActiveFlowTo);
                let into = m.at % 2 == 0;
                let kilo = m.at % 3 == 0;
                let signed = if into { m.value } else { -m.value };
                meters.push(Meter {
                    id: next(),
                    kind: if active {
                        "ThreePhaseActivePower"
                    } else {
                        "ThreePhaseReactivePower"
                    },
                    at: ends[&m.at][end].clone(),
                    on_resource: false,
                    symbol: if active { "W" } else { "VAr" },
                    multiplier: if kilo { "k" } else { "M" },
                    positive_flow_in: Some(into),
                    accuracy: None,
                    reading: if kilo { signed * 1e3 } else { signed },
                });
            }
            Q::ActiveInjection | Q::ReactiveInjection => {
                let active = m.quantity == Q::ActiveInjection;
                let bus = c.bus(m.at);
                let here: Vec<&(String, String, &str)> = equipment_at
                    .get(&bus)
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
                    if m.at == 2 && class == "EnergyConsumer" {
                        pseudo = Some((bus, id.clone()));
                        continue;
                    }
                    let into = m.at % 2 == 1;
                    let on_resource = class == "EnergyConsumer" && m.at % 3 == 0;
                    meters.push(Meter {
                        id: next(),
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
                        accuracy: (class == "SynchronousMachine" && m.at == 1 && active)
                            .then_some(1.0),
                        reading: if into { consumed } else { -consumed },
                    });
                }
            }
        }
    }

    // Skipped: an angle, a meter on a shunt, a power with no direction.
    let some_terminal = meters[0].at.clone();
    let shunt_terminal = equipment_at
        .values()
        .flatten()
        .find(|e| e.2 == "LinearShuntCompensator")
        .unwrap()
        .1
        .clone();
    let mut skipped = Vec::new();
    for (kind, symbol, at, into) in [
        ("Angle", "deg", some_terminal.clone(), None),
        ("ThreePhaseReactivePower", "VAr", shunt_terminal, Some(true)),
        ("ThreePhaseActivePower", "W", some_terminal, None),
    ] {
        let id = next();
        skipped.push(id.clone());
        meters.push(Meter {
            id,
            kind,
            at,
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

fn op_of(case: &Case) -> (OpMeters, CgmesNetwork) {
    let ds = with_op(&case.c, &op_profile(&case.meters));
    let net = cgmes_to_network(&ds, case.c.direct.base_mva * 1e6).unwrap();
    let op = analogs::op_meters(&ds, &net).unwrap();
    (op, net)
}

/// The model's meters, read at the solved state, estimate that state.
#[test]
fn the_models_own_meters_estimate_the_state_they_read() {
    let Some(case) = ieee14() else {
        return;
    };
    let (op, net) = op_of(&case);
    let measurements = analogs::read(&op, &readings(&case.meters)).unwrap();
    let se_case = se::se_case(&net, case.c.direct.base_mva * 1e6, &measurements).unwrap();
    let (buses, report) = run(&se_case);
    assert_eq!(report.status, SeStatus::Converged, "{report:?}");
    assert!(report.objective < 1e-12, "{report:?}");

    let reference = buses[case.c.bus(case.c.case.bus[0][0] as u64)].voltage_ang;
    let t0 = case.c.truth[0].arg();
    for (k, row) in case.c.case.bus.iter().enumerate() {
        let b = &buses[case.c.bus(row[0] as u64)];
        let t = case.c.truth[k];
        assert!((b.voltage_mag - t.norm()).abs() < 1e-8, "bus {}", row[0]);
        assert!(
            ((b.voltage_ang - reference) - (t.arg() - t0)).abs() < 1e-8,
            "bus {}",
            row[0]
        );
    }
}

/// Every `Analog` is a part of a meter or skipped, and the skipped say why.
#[test]
fn what_is_not_estimated_from_is_skipped_and_said_so() {
    let Some(case) = ieee14() else {
        return;
    };
    let (op, _) = op_of(&case);
    let parts: usize = op.meters.iter().map(|m| m.analogs().count()).sum();
    assert_eq!(parts + op.skipped.len(), case.meters.len());
    let mut skipped: Vec<&str> = op.skipped.iter().map(|s| s.analog.as_str()).collect();
    skipped.sort();
    let mut expected: Vec<&str> = case.skipped.iter().map(String::as_str).collect();
    expected.sort();
    assert_eq!(skipped, expected, "{:?}", op.skipped);
    let why: Vec<&str> = op.skipped.iter().map(|s| s.why.as_str()).collect();
    assert!(
        why.iter()
            .any(|w| w.contains("Angle is not estimated from")),
        "{why:?}"
    );
    assert!(
        why.iter().any(|w| w.contains("LinearShuntCompensator")),
        "{why:?}"
    );
    assert!(
        why.iter().any(|w| w.contains("no positiveFlowIn")),
        "{why:?}"
    );

    // A reading of a skipped Analog makes no meter; one of an Analog the model has not is
    // refused.
    let all = analogs::read(&op, &readings(&case.meters)).unwrap();
    let mut with = readings(&case.meters);
    with.iter_mut()
        .find(|r| r.analog == case.skipped[0])
        .unwrap()
        .value = 1.0;
    assert_eq!(analogs::read(&op, &with).unwrap().len(), all.len());
    let e = analogs::read(
        &op,
        &[AnalogReading {
            analog: "_nowhere".into(),
            value: 1.0,
            sigma: None,
        }],
    )
    .unwrap_err();
    assert!(e.to_string().contains("no Analog of the model"), "{e}");
}

/// A node's injection with unmetered equipment takes its schedule, at a wide sigma; a meter
/// missing a reading is left out.
#[test]
fn unmetered_equipment_joins_its_nodes_injection_by_its_schedule() {
    let Some(case) = ieee14() else {
        return;
    };
    let (op, net) = op_of(&case);
    let (bus, load) = &case.pseudo;
    let node = &net.bus_ids[*bus];
    let injection = op
        .meters
        .iter()
        .find(|m| &m.at == node && m.quantity == CgmesQuantity::ActiveInjection)
        .unwrap();
    assert!(injection.pseudo());
    let part = injection.parts.iter().find(|p| p.analog.is_none()).unwrap();
    assert_eq!(&part.equipment, load);
    assert_eq!(part.sigma_from, SigmaFrom::Schedule);
    assert!((part.schedule + 21.7).abs() < 1e-9, "{part:?}");
    assert!((part.sigma - 0.2 * 21.7).abs() < 1e-9, "{part:?}");

    // Without its machine's reading, the injection is no meter.
    let machine = injection.analogs().next().unwrap().to_string();
    let all = analogs::read(&op, &readings(&case.meters)).unwrap();
    let mut without = readings(&case.meters);
    without.retain(|r| r.analog != machine);
    assert_eq!(analogs::read(&op, &without).unwrap().len(), all.len() - 1);
}

/// A sigma is a plausible sensorAccuracy of a full scale, else the default; a reading's own
/// wins.
#[test]
fn a_sigma_comes_from_the_accuracy_the_default_or_the_reading() {
    let Some(case) = ieee14() else {
        return;
    };
    let (op, net) = op_of(&case);
    let kv = |m: &OpMeter| net.buses[net.node_bus[&m.at]].u_rated / 1e3;
    let of = |id: &str| {
        op.meters
            .iter()
            .find(|m| m.analogs().any(|a| a == id))
            .unwrap()
    };
    let voltage_with = |a: f64| {
        case.meters
            .iter()
            .find(|m| m.kind.ends_with("Voltage") && m.accuracy == Some(a))
            .unwrap()
    };
    let half = of(&voltage_with(0.5).id);
    assert_eq!(half.parts[0].sigma_from, SigmaFrom::Accuracy);
    assert!((half.sigma() - 0.005 * 1.2 * kv(half)).abs() < 1e-12);
    let placeholder = of(&voltage_with(98.0).id);
    assert_eq!(placeholder.parts[0].sigma_from, SigmaFrom::Default);
    assert!((placeholder.sigma() - analogs::SIGMA_V * kv(placeholder)).abs() < 1e-12);

    let machine = case
        .meters
        .iter()
        .find(|m| m.kind == "ThreePhaseActivePower" && m.accuracy == Some(1.0))
        .unwrap();
    let part = of(&machine.id)
        .parts
        .iter()
        .find(|p| p.analog.as_deref() == Some(machine.id.as_str()))
        .unwrap();
    assert_eq!(part.sigma_from, SigmaFrom::Accuracy);
    assert!((part.sigma - 0.01 * 332.4).abs() < 1e-9, "{part:?}");

    // A reading's sigma is in its own unit: a flow read in kW.
    let kilo = case
        .meters
        .iter()
        .find(|m| m.multiplier == "k" && m.kind == "ThreePhaseActivePower")
        .unwrap();
    let mut with = readings(&case.meters);
    with.iter_mut().find(|r| r.analog == kilo.id).unwrap().sigma = Some(500.0);
    let at = &of(&kilo.id).at;
    let measured = analogs::read(&op, &with).unwrap();
    let m = measured
        .iter()
        .find(|m| &m.at == at && m.quantity == CgmesQuantity::ActiveFlow)
        .unwrap();
    assert!((m.sigma - 0.5).abs() < 1e-12, "{m:?}");
}

/// FullGrid, the one conformity configuration with an OP, has one `Analog`: a flow, whose
/// placeholder accuracy of 98 % gives way to the default sigma.
#[test]
fn fullgrids_one_analog_is_a_flow_at_the_default_sigma() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/CGMES-Test-Configurations/v3.0/FullGrid/FullGrid-Merged");
    if !dir.exists() {
        eprintln!("skipping: FullGrid fixture not checked out");
        return;
    }
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "xml"))
        .collect();
    paths.sort();
    let refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    let ds = load_profiles(&refs).unwrap();
    let net = cgmes_to_network(&ds, 100e6).unwrap();
    let op = analogs::op_meters(&ds, &net).unwrap();
    assert!(op.skipped.is_empty(), "{:?}", op.skipped);
    let [meter] = op.meters.as_slice() else {
        panic!("{:?}", op.meters);
    };
    assert_eq!(meter.quantity, CgmesQuantity::ActiveFlow);
    assert_eq!(meter.parts[0].scale, 1.0);
    assert_eq!(meter.parts[0].sigma_from, SigmaFrom::Default);
    assert_eq!(meter.sigma(), analogs::SIGMA_FLOW);
}
