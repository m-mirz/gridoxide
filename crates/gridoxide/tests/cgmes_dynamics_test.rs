//! A CGMES model with a DY profile as a dynamic system (`dynamics::from_model`), on two small grids
//! written for it (benchmark-grids' `cgmes-dynamics`).
//!
//! Both are cases Dynawo has curves for. `kundur13` is the one `dynamics_reference_test.rs` checks
//! against them, so here it only has to come out the same through CGMES. `ieee14` is compared with
//! its curves in `dynamics_dynawo_fault_test.rs`.

use std::path::Path;

use cimmodel::base::{Element, FieldValue};
use cimmodel::registry::type_registry;
use gridoxide::cgmes::model::to_model;
use gridoxide::cgmes::{CgmesTopologyMode, CimDataset, load_profiles};
use gridoxide::dynamics::from_model::{Disturbance, ModelDynamics, Options, What, build};
use gridoxide::dynamics::json::{DynamicsData, DynamicsDocument, EventSpec, UnitSpec};
use gridoxide::dynamics::{DynamicsOptions, DynamicsReport, DynamicsStatus, run_dynamics};
use gridoxide::model::Kind;
use gridoxide::model::Model;
use gridoxide::model::dynamics::MachineSpec;
use gridoxide::network::NetworkData;
use gridoxide::network::{Bus, BusType, Line};

const DIR: &str = "../../testdata/benchmark-grids/cgmes-dynamics";

/// As Dynawo has its machines.
fn dynawo() -> Options {
    Options {
        speed_voltages: true,
        ..Default::default()
    }
}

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

fn model(ds: &CimDataset) -> Model {
    to_model(ds, CgmesTopologyMode::BusBranchFromTp).expect("a model")
}

fn system(ds: &CimDataset, options: &Options) -> ModelDynamics {
    build(&model(ds), options).expect("builds")
}

fn refused(ds: &CimDataset) -> String {
    build(&model(ds), &dynawo())
        .map(|_| ())
        .expect_err("refused")
        .to_string()
}

fn run_for(dynamics: &mut ModelDynamics, end_time: f64) {
    run(dynamics, Vec::new(), end_time, 0.005);
}

fn run(
    dynamics: &mut ModelDynamics,
    events: Vec<Disturbance>,
    end_time: f64,
    step: f64,
) -> DynamicsReport {
    let events = (events.iter())
        .flat_map(|e| dynamics.events(e).expect("is there"))
        .collect();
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
fn kundur13_events(ds: &CimDataset, clear_at: f64) -> Vec<Disturbance> {
    let node = named(ds, "TopologicalNode", "HT");
    let branch = named(ds, "ACLineSegment", "Line 2");
    let at = |t, what| Disturbance { t, what };
    let (r, x) = (0.0, 0.0);
    vec![
        at(
            1.0,
            What::Fault {
                node: node.clone(),
                r,
                x,
            },
        ),
        at(clear_at, What::ClearFault { node }),
        at(clear_at, What::BranchTrip { branch }),
    ]
}

/// Nothing happens, so nothing moves: the operating point is one.
#[test]
fn undisturbed_machines_stay_where_they_are() {
    for name in ["kundur13", "ieee14"] {
        let ds = dataset(name);
        let mut dynamics = system(&ds, &dynawo());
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
    let mut dynamics = system(&ds, &dynawo());
    assert_eq!(dynamics.infinite_buses.len(), 1);
    assert_eq!(dynamics.notes, []);
    let MachineSpec::GenRound(machine) = dynamics.units[0].dynamics.machine else {
        panic!("a round rotor is a sixth-order machine");
    };
    let events = kundur13_events(&ds, 1.07);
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

    let mrid = &dynamics.units[0].id;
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
        let mut dynamics = system(&ds, &dynawo());
        let events = kundur13_events(&ds, clear_at);
        let report = run(&mut dynamics, events, 5.0, 0.001);
        let delta = format!("{}.delta", dynamics.units[0].id);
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
    assert!(why.contains("dynamics is") && why.contains(&g2), "{why}");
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
        let mut dynamics = system(&ds, &dynawo());
        let events = kundur13_events(&ds, 1.07);
        let report = run(&mut dynamics, events, 5.0, 0.005);
        let delta = format!("{}.delta", dynamics.units[0].id);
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
    let options = Options {
        typical_data: true,
        ..dynawo()
    };
    let mut dynamics = system(&ds, &options);
    for m in &dynamics.units {
        assert_eq!(m.typical, m.id == g2);
    }
    let of_g2 = dynamics.units.iter().find(|m| m.id == g2).unwrap();
    let MachineSpec::GenCls(p) = of_g2.dynamics.machine else {
        panic!("{:?}", of_g2.dynamics.machine);
    };
    // The RTS-96's coal unit: 3 MJ/MW at 350 MW and 412 MVA.
    assert!((p.h - 2.5485).abs() < 1e-4 && p.xdp == 0.3, "{p:?}");
    // The controls are for the data that is not used.
    assert!(of_g2.dynamics.avr.is_none() && of_g2.dynamics.gov.is_none());
    let [note] = dynamics.notes.as_slice() else {
        panic!("{:?}", dynamics.notes);
    };
    assert!(
        note.ids == [g2.clone()] && note.text.contains("steam unit"),
        "{note}"
    );
    run_for(&mut dynamics, 1.0);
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
    let mut dynamics = system(&ds, &dynawo());
    assert_eq!(dynamics.units.len(), 4);
    assert_eq!(dynamics.sources, [g2]);
    assert_eq!(dynamics.notes, []);
    run_for(&mut dynamics, 1.0);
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
    let mut dynamics = system(&ds, &dynawo());
    let MachineSpec::GenSalientSaturated(salient) = dynamics.units[0].dynamics.machine else {
        panic!("{:?}", dynamics.units[0].dynamics.machine);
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
    assert_eq!(dynamics.notes, []);
    run_for(&mut dynamics, 1.0);
}

/// A round rotor saturates in the quadrature axis in the proportion of the magnetizing reactances,
/// by the direct axis's factors where it has none of its own.
#[test]
fn a_round_rotor_saturates_in_proportion_across_the_pole() {
    let mut ds = dataset("kundur13");
    let data = named(&ds, "SynchronousMachineTimeConstantReactance", "SM");
    let of = |ds: &CimDataset| {
        let dynamics = system(ds, &dynawo());
        let MachineSpec::GenRoundSaturated(round) = dynamics.units[0].dynamics.machine else {
            panic!("{:?}", dynamics.units[0].dynamics.machine);
        };
        round.saturation
    };
    let share = (1.76 - 0.15) / (1.81 - 0.15);
    let mut set = |field: &'static str, value: &str| {
        edit(&mut ds, &data, field, FieldValue::Text(value.into()));
    };
    set("RotatingMachineDynamics.saturationFactor", "0.02");
    set("RotatingMachineDynamics.saturationFactor120", "0.12");
    set("SynchronousMachineDetailed.saturationFactorQAxis", "0.03");
    set(
        "SynchronousMachineDetailed.saturationFactor120QAxis",
        "0.09",
    );
    let own = of(&ds);
    assert_eq!(own.md, 0.02);
    assert!((own.mq - 0.03 * share).abs() < 1e-12, "{own:?}");
    assert!((own.mq * 1.2f64.powf(own.nq) - 0.09 * share).abs() < 1e-12);
    let machine = ds.entries.get_mut(&data).unwrap();
    for field in [
        "SynchronousMachineDetailed.saturationFactorQAxis",
        "SynchronousMachineDetailed.saturationFactor120QAxis",
    ] {
        let value = machine.get(field).unwrap().clone();
        machine.remove_value(field, &value);
    }
    let same = of(&ds);
    assert!((same.mq - 0.02 * share).abs() < 1e-12, "{same:?}");
    assert_eq!(same.nq, same.nd);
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
    let mut dynamics = system(&ds, &dynawo());
    let MachineSpec::GenCls(p) = dynamics.units[0].dynamics.machine else {
        panic!("{:?}", dynamics.units[0].dynamics.machine);
    };
    assert_eq!((p.h, p.d, p.xdp, p.mbase), (3.5, 2.0, 0.3, 2220.0));
    let events = kundur13_events(&ds, 1.07);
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
    let model = model(&ds);
    let dynamics = build(&model, &dynawo()).expect("builds");
    let of_g1 = dynamics.units.iter().find(|m| m.id == g1).unwrap();
    assert!(of_g1.dynamics.avr.is_none() && of_g1.dynamics.gov.is_some());
    let left_out: Vec<_> = (model.notes.iter())
        .filter(|n| n.kind == Kind::DynamicsUnused)
        .collect();
    assert!(
        left_out.len() == 1 && left_out[0].ids == [exciter.clone()],
        "{left_out:?}"
    );
}

fn microgrid(sets: &[&str]) -> Option<CimDataset> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/CGMES-Test-Configurations/v3.0/MicroGrid/MicroGid-BaseCase");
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
    let mut dynamics = system(&ds, &Options::default());
    assert_eq!(dynamics.units.len(), 3);
    let bus = dynamics.units[0].bus;
    assert!(dynamics.units.iter().all(|m| m.bus == bus));
    // Nothing else is there, so nothing is left for the bus to feed in beside them.
    assert!(
        !dynamics
            .notes
            .iter()
            .any(|n| n.kind == Kind::ConstantCurrent)
    );
    assert!(dynamics.units.iter().all(|m| m.s.re > 0.5));
    run_for(&mut dynamics, 1.0);
}

/// ENTSO-E's MicroGrid, Belgium: two machines that saturate, whose controls are not modelled, and
/// five boundary injections that produce.
#[test]
fn microgrid_says_what_it_leaves_out() {
    let Some(ds) = microgrid(&["MicroGrid-BD-MAS", "MicroGrid-BE-MAS"]) else {
        return;
    };
    let model = model(&ds);
    let mut dynamics = build(&model, &Options::default()).expect("builds");

    assert_eq!(dynamics.units.len(), 2);
    for class in ["ExcIEEEAC4A", "GovSteam1", "PssIEEE2B"] {
        assert!(
            model.notes.iter().any(|n| n.text.starts_with(class)),
            "{class} is not in {:?}",
            model.notes
        );
    }
    for m in &dynamics.units {
        assert!(
            matches!(
                m.dynamics.machine,
                MachineSpec::GenRoundSaturated(_) | MachineSpec::GenSalientSaturated(_)
            ),
            "{m:?}"
        );
    }
    let feed_in = (dynamics.notes.iter()).filter(|n| n.kind == Kind::ConstantCurrent);
    assert_eq!(feed_in.count(), 5, "{:?}", dynamics.notes);
    run_for(&mut dynamics, 1.0);
}
