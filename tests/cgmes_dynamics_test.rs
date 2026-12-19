//! A CGMES model with a DY profile as a dynamic system (`cgmes::dynamics`), on two small grids
//! written for it (benchmark-grids' `cgmes-dynamics`).
//!
//! Both are cases Dynawo has curves for. `kundur13` is the one `dynamics_reference_test.rs` checks
//! against them, so here it only has to come out the same through CGMES. `ieee14` is compared with
//! its curves in `dynamics_dynawo_fault_test.rs`.

use std::path::Path;

use cimmodel::base::{Element, FieldValue};
use cimmodel::registry::type_registry;
use gridoxide::cgmes::dynamics::{CgmesDynamics, CgmesDynamicsOptions, cgmes_to_dynamics};
use gridoxide::cgmes::{CgmesNetwork, CimDataset, cgmes_to_network, load_profiles};
use gridoxide::dynamics::json::{DynamicsData, DynamicsDocument, EventSpec, MachineSpec, UnitSpec};
use gridoxide::dynamics::{
    DynamicsOptions, DynamicsReport, DynamicsStatus, Event, EventKind, run_dynamics,
};
use gridoxide::json::NetworkData;
use gridoxide::network::{build_ybus, power_injections, stamp_shunts};
use gridoxide::solver::SolveStatus;
use gridoxide::types::{Bus, BusType, Line};
use gridoxide::{PowerFlowOptions, TapData, run_power_flow};
use num_complex::Complex;

const DIR: &str = "tests/data/benchmark-grids/cgmes-dynamics";

/// As Dynawo has its machines.
const DYNAWO: CgmesDynamicsOptions = CgmesDynamicsOptions {
    s_base_va: 100e6,
    f_nom: 50.0,
    speed_voltages: true,
    typical_data: false,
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
    cgmes_to_dynamics(ds, &net, &net.buses, &DYNAWO)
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
    for name in ["kundur13", "ieee14"] {
        let ds = dataset(name);
        let (_, mut dynamics) = system(&ds, &DYNAWO);
        assert!(dynamics.system.network_residual_norm() < 1e-9);
        let report = run(&mut dynamics, Vec::new(), 5.0, 0.005);
        let (first, last) = (&report.trajectory.rows[0], report.trajectory.rows.last());
        for (k, (a, b)) in first.iter().zip(last.unwrap()).enumerate() {
            let what = &report.trajectory.names[k];
            assert!((a - b).abs() < 1e-7, "{name}: {what} moves by {}", b - a);
        }
    }
}

/// Kundur's example through CGMES is the case built by hand from Dynawo's parameters, state for state.
#[test]
fn kundurs_example_is_the_same_through_cgmes() {
    let ds = dataset("kundur13");
    let (net, mut dynamics) = system(&ds, &DYNAWO);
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
        let (net, mut dynamics) = system(&ds, &DYNAWO);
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

#[test]
fn a_machine_without_data_is_refused_by_name() {
    let mut ds = dataset("ieee14");
    let g2 = named(&ds, "SynchronousMachine", "Gen 2");
    let data = named(&ds, "SynchronousMachineTimeConstantReactance", "Gen 2");
    edit(
        &mut ds,
        &data,
        "DynamicsFunctionBlock.enabled",
        FieldValue::Text("false".into()),
    );
    let why = refused(&ds);
    assert!(
        why.starts_with("1 of 5 machines") && why.contains(&g2),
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

/// A round rotor whose transient and subtransient reactances are equal on the q axis has one
/// winding there, as salient poles do: the sixth-order machine is then the fifth-order one.
#[test]
fn a_round_rotor_with_one_q_winding_swings_as_the_fifth_order() {
    const DATA: &str = "SynchronousMachineTimeConstantReactance";
    let mut angles = Vec::new();
    for rotor in ["roundRotor", "salientPole"] {
        let mut ds = dataset("kundur13");
        let data = named(&ds, DATA, "SM");
        let text = |v: &str| FieldValue::Text(v.into());
        let kind = format!("http://iec.ch/TC57/CIM100#RotorKind.{rotor}");
        for (field, value) in [
            (
                "SynchronousMachineTimeConstantReactance.rotorType",
                FieldValue::Resource(kind),
            ),
            (
                "SynchronousMachineTimeConstantReactance.xQuadTrans",
                text("0.25"),
            ),
            (
                "SynchronousMachineTimeConstantReactance.xQuadSubtrans",
                text("0.25"),
            ),
            ("SynchronousMachineTimeConstantReactance.tpqo", text("0.07")),
            (
                "SynchronousMachineTimeConstantReactance.tppqo",
                text("0.07"),
            ),
        ] {
            edit(&mut ds, &data, field, value);
        }
        let (net, mut dynamics) = system(&ds, &DYNAWO);
        let events = kundur13_events(&ds, &net, 1.07);
        let report = run(&mut dynamics, events, 5.0, 0.005);
        let delta = format!("{}.delta", dynamics.machines[0].mrid);
        angles.push(report.trajectory.series(&delta).unwrap());
    }
    let swing = angles[0]
        .iter()
        .fold(0.0f64, |m, a| m.max((a - angles[0][0]).abs()));
    assert!(swing > 0.1, "{swing}");
    for (round, salient) in angles[0].iter().zip(&angles[1]) {
        assert!((round - salient).abs() < 1e-6, "{round} and {salient}");
    }
}

/// Without data a machine is taken as typical of its kind if that is asked for, and said to be.
#[test]
fn a_machine_without_data_can_be_a_typical_one() {
    let mut ds = dataset("ieee14");
    let g2 = named(&ds, "SynchronousMachine", "Gen 2");
    let data = named(&ds, "SynchronousMachineTimeConstantReactance", "Gen 2");
    edit(
        &mut ds,
        &data,
        "DynamicsFunctionBlock.enabled",
        FieldValue::Text("false".into()),
    );
    let opts = CgmesDynamicsOptions {
        typical_data: true,
        ..DYNAWO
    };
    let (_, mut dynamics) = system(&ds, &opts);
    for m in &dynamics.machines {
        assert_eq!(m.typical, m.mrid == g2);
    }
    let of_g2 = dynamics.machines.iter().find(|m| m.mrid == g2).unwrap();
    let MachineSpec::GenCls(p) = of_g2.model else {
        panic!("{:?}", of_g2.model);
    };
    // The RTS-96's coal unit: 3 MJ/MW at 350 MW and 412 MVA.
    assert!((p.h - 2.5485).abs() < 1e-4 && p.xdp == 0.3, "{p:?}");
    // The controls are for the data that is not used.
    assert!(of_g2.avr.is_none() && of_g2.gov.is_none());
    assert_eq!(dynamics.report.assumed.len(), 1);
    let note = &dynamics.report.assumed[0];
    assert!(
        note.mrid == g2 && note.note.contains("no data in a DY profile"),
        "{note:?}"
    );
    run(&mut dynamics, Vec::new(), 1.0, 0.005);
}

/// A wind unit has no rotor to swing, whatever class the model has it as: it needs no data, and
/// its current holds while the voltage falls.
#[test]
fn a_wind_unit_is_a_constant_current() {
    let mut ds = dataset("ieee14");
    let g2 = named(&ds, "SynchronousMachine", "Gen 2");
    let data = named(&ds, "SynchronousMachineTimeConstantReactance", "Gen 2");
    edit(
        &mut ds,
        &data,
        "DynamicsFunctionBlock.enabled",
        FieldValue::Text("false".into()),
    );
    let wind = Element::new(
        type_registry().by_type_name("WindGeneratingUnit").unwrap(),
        "wind".into(),
    );
    ds.entries.insert("wind".into(), wind);
    edit(
        &mut ds,
        &g2,
        "RotatingMachine.GeneratingUnit",
        FieldValue::Resource("wind".into()),
    );
    let (_, mut dynamics) = system(&ds, &DYNAWO);
    assert_eq!(dynamics.machines.len(), 4);
    assert_eq!(dynamics.sources.len(), 1);
    assert_eq!(dynamics.sources[0].mrid, g2);
    assert!(dynamics.report.assumed.is_empty());
    assert!(dynamics.report.injecting.is_empty());
    run(&mut dynamics, Vec::new(), 1.0, 0.005);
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
        (
            "RotatingMachineDynamics.saturationFactor120",
            FieldValue::Text("0.12".into()),
        ),
    ] {
        edit(&mut ds, &data, field, value);
    }
    let (_, mut dynamics) = system(&ds, &DYNAWO);
    let MachineSpec::GenSalientSaturated(salient) = dynamics.machines[0].model else {
        panic!("{:?}", dynamics.machines[0].model);
    };
    let p = salient.machine;
    assert_eq!(
        (p.xdpp, p.xqpp, p.tq0pp, p.mbase),
        (0.23, 0.25, 0.07, 2220.0)
    );
    // The curve goes through both factors.
    let curve = salient.saturation;
    assert_eq!((curve.md, curve.mq), (0.02, 0.0));
    assert!((curve.md * 1.2f64.powf(curve.nd) - 0.12).abs() < 1e-12);
    assert_eq!(dynamics.report, Default::default());
    run(&mut dynamics, Vec::new(), 1.0, 0.005);
}

/// The classical machine, whose reactance is where its class keeps it.
#[test]
fn a_simplified_machine_is_the_classical_one() {
    let mut ds = dataset("kundur13");
    let data = named(&ds, "SynchronousMachineTimeConstantReactance", "SM");
    let machine = named(&ds, "SynchronousMachine", "SM");
    let class = "SynchronousMachineSimplified";
    let mut simplified = Element::new(type_registry().by_type_name(class).unwrap(), data.clone());
    simplified.add_field(
        "SynchronousMachineDynamics.SynchronousMachine",
        FieldValue::Resource(machine),
    );
    for (field, value) in [
        ("RotatingMachineDynamics.inertia", "3.5"),
        ("RotatingMachineDynamics.damping", "2"),
        ("RotatingMachineDynamics.statorLeakageReactance", "0.3"),
    ] {
        simplified.add_field(field, FieldValue::Text(value.into()));
    }
    ds.entries.insert(data, simplified);
    let (net, mut dynamics) = system(&ds, &DYNAWO);
    let MachineSpec::GenCls(p) = dynamics.machines[0].model else {
        panic!("{:?}", dynamics.machines[0].model);
    };
    assert_eq!((p.h, p.d, p.xdp, p.mbase), (3.5, 2.0, 0.3, 2220.0));
    let events = kundur13_events(&ds, &net, 1.07);
    run(&mut dynamics, events, 5.0, 0.005);
}

/// A control the models do not have is left out and named, and the machine keeps the other.
#[test]
fn a_control_with_no_model_is_left_out() {
    let mut ds = dataset("ieee14");
    let exciter = named(&ds, "ExcSEXS", "Gen 1 exciter");
    edit(
        &mut ds,
        &exciter,
        "ExcSEXS.tc",
        FieldValue::Text("1".into()),
    );
    let g1 = named(&ds, "SynchronousMachine", "Gen 1");
    let (_, dynamics) = system(&ds, &DYNAWO);
    let of_g1 = dynamics.machines.iter().find(|m| m.mrid == g1).unwrap();
    assert!(of_g1.avr.is_none() && of_g1.gov.is_some());
    let left_out = &dynamics.report.left_out;
    assert_eq!(left_out.len(), 1);
    assert!(
        left_out[0].mrid == exciter && left_out[0].note.contains("PI controller"),
        "{left_out:?}"
    );
}

fn microgrid(sets: &[&str]) -> Option<CimDataset> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/CGMES-Test-Configurations/v3.0/MicroGrid/MicroGid-BaseCase");
    if !dir.exists() {
        eprintln!("skipping: {} not found", dir.display());
        return None;
    }
    let files: Vec<_> = sets
        .iter()
        .flat_map(|d| std::fs::read_dir(dir.join(d)).unwrap())
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|x| x == "xml"))
        .collect();
    let paths: Vec<&Path> = files.iter().map(|p| p.as_path()).collect();
    Some(load_profiles(&paths).expect("decodes"))
}

/// ENTSO-E's MicroGrid, the Netherlands: three machines, all on one node.
#[test]
fn microgrid_nl_has_three_machines_on_a_node() {
    let Some(ds) = microgrid(&["MicroGrid-BD-MAS", "MicroGrid-NL-MAS"]) else {
        return;
    };
    let net = cgmes_to_network(&ds, 100e6).expect("converts");
    let solved = solve(&net);
    let options = CgmesDynamicsOptions::default();
    let mut dynamics = cgmes_to_dynamics(&ds, &net, &solved, &options).expect("builds");
    assert_eq!(dynamics.machines.len(), 3);
    assert!(dynamics.report.assumed.is_empty());

    // What the machines of a bus produce is what flows out of it, less what else is there.
    let mut ybus = build_ybus(net.buses.len(), &net.lines, &net.transformers);
    stamp_shunts(&mut ybus, &net.shunts);
    let (p, q) = power_injections(&solved, &ybus.finish());
    let bus = dynamics.machines[0].bus;
    assert!(dynamics.machines.iter().all(|m| m.bus == bus));
    let sum: Complex<f64> = dynamics.machines.iter().map(|m| m.s).sum();
    assert!((sum - Complex::new(p[bus], q[bus])).norm() < 1e-9, "{sum}");
    assert!(dynamics.machines.iter().all(|m| m.s.re > 0.5));
    run(&mut dynamics, Vec::new(), 1.0, 0.005);
}

/// ENTSO-E's MicroGrid, Belgium: two machines that saturate, whose controls are not modelled, and
/// five boundary injections that produce.
#[test]
fn microgrid_says_what_it_leaves_out() {
    let Some(ds) = microgrid(&["MicroGrid-BD-MAS", "MicroGrid-BE-MAS"]) else {
        return;
    };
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
    assert!(report.simplified.is_empty());
    for m in &dynamics.machines {
        assert!(
            matches!(
                m.model,
                MachineSpec::GenRoundSaturated(_) | MachineSpec::GenSalientSaturated(_)
            ),
            "{m:?}"
        );
    }
    assert_eq!(report.injecting.len(), 5);
    run(&mut dynamics, Vec::new(), 1.0, 0.005);
}
