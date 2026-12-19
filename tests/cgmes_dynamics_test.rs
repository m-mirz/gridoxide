//! A CGMES model with a DY profile as a dynamic system (`cgmes::dynamics`), on two small grids
//! written for it (benchmark-grids' `cgmes-dynamics`).
//!
//! `kundur13` is the case `dynamics_reference_test.rs` checks against Dynawo, so here it only
//! has to come out the same through CGMES. `two_area` is checked against ANDES, whose curves are
//! stored beside it: a fault at bus 8, cleared after 100 ms by tripping one of the two lines to
//! bus 9.

use std::collections::HashMap;
use std::path::Path;

use cimmodel::base::FieldValue;
use gridoxide::cgmes::dynamics::{CgmesDynamics, CgmesDynamicsOptions, cgmes_to_dynamics};
use gridoxide::cgmes::{CgmesNetwork, CimDataset, cgmes_to_network, load_profiles};
use gridoxide::dynamics::json::{DynamicsData, DynamicsDocument, EventSpec, MachineSpec, UnitSpec};
use gridoxide::dynamics::{
    DynamicsOptions, DynamicsReport, DynamicsStatus, Event, EventKind, run_dynamics,
};
use gridoxide::json::NetworkData;
use gridoxide::solver::SolveStatus;
use gridoxide::types::{Bus, BusType, Line};
use gridoxide::{PowerFlowOptions, TapData, run_power_flow};
use num_complex::Complex;

const DIR: &str = "tests/data/benchmark-grids/cgmes-dynamics";

const KUNDUR13: CgmesDynamicsOptions = CgmesDynamicsOptions {
    s_base_va: 100e6,
    f_nom: 50.0,
    speed_voltages: true,
};
const TWO_AREA: CgmesDynamicsOptions = CgmesDynamicsOptions {
    s_base_va: 100e6,
    f_nom: 60.0,
    speed_voltages: false,
};

fn dataset(name: &str) -> CimDataset {
    let files = ["EQ", "SSH", "TP", "DY"]
        .map(|p| Path::new(DIR).join(name).join(format!("{name}_{p}.xml")));
    let paths: Vec<&Path> = files.iter().map(|p| p.as_path()).collect();
    load_profiles(&paths).expect("decodes")
}

/// The mRID of the object of `class` called `name`.
fn named(ds: &CimDataset, class: &str, name: &str) -> String {
    ds.by_type[class]
        .iter()
        .find(|m| ds.entries[*m].get_str("IdentifiedObject.name") == Some(name))
        .unwrap_or_else(|| panic!("no {class} {name}"))
        .clone()
}

/// Replaces a field the object has.
fn edit(ds: &mut CimDataset, mrid: &str, key: &'static str, value: FieldValue) {
    let element = ds.entries.get_mut(mrid).unwrap();
    let old = element.get(key).unwrap().clone();
    element.remove_value(key, &old);
    element.add_field(key, value);
}

fn solve(net: &CgmesNetwork) -> Vec<Bus> {
    let report = run_power_flow(
        net.buses.clone(),
        &net.lines,
        &net.transformers,
        &net.shunts,
        TapData::none(),
        PowerFlowOptions {
            tol: 1e-11,
            ..Default::default()
        },
    );
    assert_eq!(report.stats.status, SolveStatus::Converged);
    report.buses
}

fn system(ds: &CimDataset, opts: &CgmesDynamicsOptions) -> (CgmesNetwork, CgmesDynamics) {
    let net = cgmes_to_network(ds, opts.s_base_va).expect("converts");
    let solved = solve(&net);
    let dynamics = cgmes_to_dynamics(ds, &net, &solved, opts).expect("builds");
    (net, dynamics)
}

fn refused(ds: &CimDataset) -> String {
    let net = cgmes_to_network(ds, 100e6).expect("converts");
    // Refused before the operating point matters, so it needs no solve.
    cgmes_to_dynamics(ds, &net, &net.buses, &TWO_AREA)
        .map(|_| ())
        .expect_err("refused")
        .to_string()
}

fn run(
    dynamics: &mut CgmesDynamics,
    events: Vec<Event>,
    end_time: f64,
    step: f64,
) -> DynamicsReport {
    let report = run_dynamics(
        &mut dynamics.system,
        &DynamicsOptions {
            end_time,
            step,
            events,
            ..Default::default()
        },
    );
    assert_eq!(report.status, DynamicsStatus::Completed);
    report
}

/// The fault at the junction of the two lines, cleared by tripping line 2.
fn kundur13_events(ds: &CimDataset, net: &CgmesNetwork, clear_at: f64) -> Vec<Event> {
    let bus = net.node_bus[&named(ds, "TopologicalNode", "HT")];
    let line = named(ds, "ACLineSegment", "Line 2");
    let branch = net.branch_ids.iter().position(|b| *b == line).unwrap();
    vec![
        Event::bolted_fault(1.0, bus),
        Event::new(clear_at, EventKind::ClearFault { bus }),
        Event::new(clear_at, EventKind::BranchTrip { branch }),
    ]
}

/// Nothing happens, so nothing moves: the operating point is one.
#[test]
fn undisturbed_machines_stay_where_they_are() {
    for (name, opts) in [("kundur13", KUNDUR13), ("two_area", TWO_AREA)] {
        let ds = dataset(name);
        let (_, mut dynamics) = system(&ds, &opts);
        assert!(dynamics.system.network_residual_norm() < 1e-9);
        let report = run(&mut dynamics, Vec::new(), 5.0, 0.005);
        let (first, last) = (&report.trajectory.rows[0], report.trajectory.rows.last());
        for (k, (a, b)) in first.iter().zip(last.unwrap()).enumerate() {
            let what = &report.trajectory.names[k];
            assert!((a - b).abs() < 1e-7, "{name}: {what} moves by {}", b - a);
        }
    }
}

/// Grid A through CGMES is the case built by hand from Dynawo's parameters, state for state.
#[test]
fn kundurs_example_is_the_same_through_cgmes() {
    let ds = dataset("kundur13");
    let (net, mut dynamics) = system(&ds, &KUNDUR13);
    assert_eq!(dynamics.infinite_buses.len(), 1);
    assert_eq!(dynamics.report, Default::default());
    let MachineSpec::GenRound(machine) = dynamics.machines[0].model else {
        panic!("a round rotor is a sixth-order machine");
    };
    let events = kundur13_events(&ds, &net, 1.07);
    let cgmes = run(&mut dynamics, events, 5.0, 0.001);

    let bus = |idx, bus_type, voltage_mag, p_spec| Bus {
        idx,
        bus_type,
        voltage_mag,
        voltage_ang: 0.0,
        p_spec,
        q_spec: 0.0,
        q_min: f64::NEG_INFINITY,
        q_max: f64::INFINITY,
        u_rated: 1.0,
        zip_terms: Vec::new(),
    };
    let line = |from, to, x| Line {
        from,
        to,
        r: 0.0,
        x,
        b_shunt: 0.0,
        g_shunt: 0.0,
    };
    let by_hand = DynamicsDocument {
        network: NetworkData {
            buses: vec![
                bus(0, BusType::Slack, 0.90081, 0.0),
                bus(1, BusType::PQ, 1.0, 0.0),
                bus(2, BusType::PV, 1.0, 19.98),
            ],
            lines: vec![
                line(0, 1, 0.022522),
                line(0, 1, 0.04189),
                line(1, 2, 0.00675),
            ],
        },
        dynamics: DynamicsData {
            s_base: 100.0,
            f_nom: 50.0,
            speed_voltages: true,
            units: vec![UnitSpec {
                id: "SM".into(),
                bus: 2,
                p: None,
                q: None,
                machine: MachineSpec::GenRound(machine),
                avr: None,
                gov: None,
                pss: None,
                step_up: None,
            }],
            loads: Vec::new(),
            fixed_buses: vec![0],
            events: vec![
                EventSpec::BusFault {
                    t: 1.0,
                    bus: 1,
                    y: None,
                },
                EventSpec::ClearFault { t: 1.07, bus: 1 },
                EventSpec::BranchTrip { t: 1.07, branch: 1 },
            ],
            relays: Vec::new(),
        },
    };
    let (mut system, events) = by_hand.build().expect("builds");
    let reference = run_dynamics(
        &mut system,
        &DynamicsOptions {
            end_time: 5.0,
            step: 0.001,
            events,
            ..Default::default()
        },
    );

    let mrid = &dynamics.machines[0].mrid;
    for state in ["delta", "omega", "eqp", "edp", "psi1d", "psi2q"] {
        let ours = cgmes.trajectory.series(&format!("{mrid}.{state}")).unwrap();
        let theirs = reference.trajectory.series(&format!("SM.{state}")).unwrap();
        assert_eq!(ours.len(), theirs.len());
        let worst = ours
            .iter()
            .zip(&theirs)
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(worst < 1e-6, "{state} is off by {worst:e}");
    }
}

/// The case's own question: 70 ms of fault is survived, half a second is not.
#[test]
fn kundurs_machine_survives_the_short_fault_only() {
    let ds = dataset("kundur13");
    for (clear_at, stays) in [(1.07, true), (1.5, false)] {
        let (net, mut dynamics) = system(&ds, &KUNDUR13);
        let events = kundur13_events(&ds, &net, clear_at);
        let report = run(&mut dynamics, events, 5.0, 0.001);
        let delta = format!("{}.delta", dynamics.machines[0].mrid);
        let delta = report.trajectory.series(&delta).unwrap();
        // The infinite bus is at angle zero.
        let largest = delta.iter().fold(0.0f64, |m, d| m.max(d.abs()));
        assert_eq!(largest < std::f64::consts::PI, stays, "{largest} rad");
        // Which is what the run itself says. One machine is its own centre of inertia, so only
        // the infinite bus can tell.
        assert_eq!(report.loss_of_synchronism.is_none(), stays);
    }
}

/// Grid B against ANDES: four machines through a fault and ten seconds of swinging.
#[test]
fn the_two_area_grid_swings_as_in_andes() {
    let ds = dataset("two_area");
    let (net, mut dynamics) = system(&ds, &TWO_AREA);
    let bus_of = |i: usize| net.node_bus[&named(&ds, "TopologicalNode", &format!("Bus {i}"))];
    let line = named(&ds, "ACLineSegment", "Line 8");
    let branch = net.branch_ids.iter().position(|b| *b == line).unwrap();
    let bus = bus_of(8);
    let events = vec![
        Event::new(
            1.0,
            EventKind::BusFault {
                bus,
                y: Complex::new(0.0, -1e4),
            },
        ),
        Event::new(1.1, EventKind::ClearFault { bus }),
        Event::new(1.1, EventKind::BranchTrip { branch }),
    ];
    let report = run(&mut dynamics, events, 10.0, 0.001);

    let csv = std::fs::read_to_string(format!("{DIR}/two_area/two_area_andes.csv")).unwrap();
    let mut lines = csv.lines();
    let names: Vec<&str> = lines.next().unwrap().split(';').collect();
    let rows: Vec<Vec<f64>> = lines
        .map(|l| l.split(';').map(|v| v.parse().unwrap()).collect())
        .collect();
    let mut ours: HashMap<String, Vec<f64>> = HashMap::new();
    for i in 1..=4 {
        let mrid = named(&ds, "SynchronousMachine", &format!("G{i}"));
        for state in ["delta", "omega"] {
            let series = report.trajectory.series(&format!("{mrid}.{state}"));
            ours.insert(format!("{state}{i}"), series.unwrap());
        }
    }
    for i in 1..=11 {
        let series = report.trajectory.series(&format!("bus{}.vmag", bus_of(i)));
        ours.insert(format!("v{i}"), series.unwrap());
    }
    let time = &report.trajectory.time;
    for (k, name) in names.iter().enumerate().skip(1) {
        let tolerance = match &name[..1] {
            "d" => 5e-4,
            "o" => 5e-6,
            _ => 5e-5,
        };
        let worst = rows
            .iter()
            .map(|row| {
                let at = time.iter().position(|t| (t - row[0]).abs() < 1e-6).unwrap();
                (ours[*name][at] - row[k]).abs()
            })
            .fold(0.0f64, f64::max);
        println!("{name}: {worst:.2e}");
        assert!(worst < tolerance, "{name} is off by {worst:e}");
    }
}

#[test]
fn a_machine_without_data_is_refused_by_name() {
    let mut ds = dataset("two_area");
    let g2 = named(&ds, "SynchronousMachine", "G2");
    let data = named(&ds, "SynchronousMachineSimplified", "G2");
    edit(
        &mut ds,
        &data,
        "DynamicsFunctionBlock.enabled",
        FieldValue::Text("false".into()),
    );
    let why = refused(&ds);
    assert!(
        why.starts_with("1 of 4 machines") && why.contains(&g2),
        "{why}"
    );
}

#[test]
fn a_machine_at_an_infinite_bus_is_left_out() {
    let mut ds = dataset("kundur13");
    // The machine's terminal moves to the infinite bus.
    let node = named(&ds, "TopologicalNode", "Infinite bus");
    let terminal = named(&ds, "Terminal", "SM 1");
    edit(
        &mut ds,
        &terminal,
        "Terminal.TopologicalNode",
        FieldValue::Resource(node),
    );
    let why = refused(&ds);
    assert!(why.contains("nothing can swing"), "{why}");
}

/// Two machines on one node: only the sum of their reactive power is known.
#[test]
fn machines_sharing_a_node_are_refused_by_name() {
    let mut ds = dataset("two_area");
    let node = named(&ds, "TopologicalNode", "Bus 1");
    let terminal = named(&ds, "Terminal", "G2 1");
    edit(
        &mut ds,
        &terminal,
        "Terminal.TopologicalNode",
        FieldValue::Resource(node.clone()),
    );
    let why = refused(&ds);
    for mrid in ["G1", "G2"].map(|g| named(&ds, "SynchronousMachine", g)) {
        assert!(why.contains(&mrid), "{why}");
    }
    assert!(why.contains(&node), "{why}");
}

/// The machine of Kundur's example with salient poles: the fifth-order model, without the
/// reactance and time constant such a rotor does not have.
#[test]
fn a_salient_pole_machine_is_of_the_fifth_order() {
    let mut ds = dataset("kundur13");
    let data = named(&ds, "SynchronousMachineTimeConstantReactance", "SM");
    for (field, value) in [
        (
            "SynchronousMachineTimeConstantReactance.rotorType",
            FieldValue::Resource("http://iec.ch/TC57/CIM100#RotorKind.salientPole".into()),
        ),
        (
            "RotatingMachineDynamics.saturationFactor",
            FieldValue::Text("0.02".into()),
        ),
    ] {
        edit(&mut ds, &data, field, value);
    }
    let (_, mut dynamics) = system(&ds, &KUNDUR13);
    let MachineSpec::GenSalient(p) = dynamics.machines[0].model else {
        panic!("{:?}", dynamics.machines[0].model);
    };
    assert_eq!(
        (p.xdpp, p.xqpp, p.tq0pp, p.mbase),
        (0.23, 0.25, 0.07, 2220.0)
    );
    assert_eq!(dynamics.report.simplified.len(), 1);
    assert_eq!(
        dynamics.report.simplified[0].note,
        "saturation is not modelled"
    );
    run(&mut dynamics, Vec::new(), 1.0, 0.005);
}

/// ENTSO-E's MicroGrid, Belgium: two machines, whose controls and saturation are not modelled,
/// and five boundary injections that produce.
#[test]
fn microgrid_says_what_it_leaves_out() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/CGMES-Test-Configurations/v3.0/MicroGrid/MicroGid-BaseCase");
    if !dir.exists() {
        eprintln!("skipping: {} not found", dir.display());
        return;
    }
    let files: Vec<_> = ["MicroGrid-BD-MAS", "MicroGrid-BE-MAS"]
        .iter()
        .flat_map(|d| std::fs::read_dir(dir.join(d)).unwrap())
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|x| x == "xml"))
        .collect();
    let paths: Vec<&Path> = files.iter().map(|p| p.as_path()).collect();
    let ds = load_profiles(&paths).expect("decodes");
    let (_, mut dynamics) = system(&ds, &CgmesDynamicsOptions::default());

    assert_eq!(dynamics.machines.len(), 2);
    let report = &dynamics.report;
    for class in ["ExcIEEEAC4A", "GovSteam1", "PssIEEE2B"] {
        assert!(
            report.left_out.iter().any(|n| n.note.starts_with(class)),
            "{class} is not in {:?}",
            report.left_out
        );
    }
    assert_eq!(report.left_out.len(), 3);
    assert_eq!(report.simplified.len(), 2);
    assert_eq!(report.injecting.len(), 5);
    run(&mut dynamics, Vec::new(), 1.0, 0.005);
}
