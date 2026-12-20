//! A model of no file format as a dynamic system (`dynamics::from_model`).

use gridoxide::dynamics::from_model::{Disturbance, ModelDynamics, Options, What, build};
use gridoxide::dynamics::{DynamicsOptions, DynamicsStatus, Trajectory, run_dynamics};
use gridoxide::model::dynamics::{
    EnergySource, GenClsParams, GeneratorDynamics, MachineSpec, UnitDynamics,
};
use gridoxide::model::{ExternalGrid, Generator, Line, Load, Model, ModelError, Node};

/// A machine at `g`, two lines to `m`, where a load is, and one on to a grid at `n`.
fn model() -> Model {
    let mut model = Model::default();
    for id in ["g", "m", "n"] {
        model.nodes.insert(id, Node::new(110.0));
    }
    let grid = ExternalGrid::ideal("n", 110.0);
    model.external_grids.insert("grid", grid);
    for (id, from, to) in [("one", "g", "m"), ("two", "g", "m"), ("tie", "m", "n")] {
        model.lines.insert(id, Line::new(from, to, 0.5, 12.0));
    }
    model.loads.insert("load", Load::new("m", 40.0, 10.0));
    let mut g = Generator::new("g", 60.0, 0.0);
    g.voltage = Some(111.0);
    g.dynamics = Some(GeneratorDynamics::SynchronousMachine(Box::new(machine())));
    model.generators.insert("G", g);
    model
}

fn machine() -> UnitDynamics {
    UnitDynamics {
        machine: MachineSpec::GenCls(GenClsParams {
            h: 4.0,
            d: 10.0,
            ra: 0.0,
            xdp: 0.3,
            mbase: 80.0,
        }),
        avr: None,
        gov: None,
        pss: None,
        step_up: None,
    }
}

fn at(t: f64, what: What) -> Disturbance {
    Disturbance { t, what }
}

fn run(dynamics: &mut ModelDynamics, events: &[Disturbance]) -> Trajectory {
    let events = (events.iter())
        .flat_map(|e| dynamics.events(e).expect("is there"))
        .collect();
    let options = DynamicsOptions {
        end_time: 3.0,
        step: 0.005,
        events,
        ..Default::default()
    };
    let mut report = run_dynamics(&mut dynamics.system, &options);
    assert_eq!(report.status, DynamicsStatus::Completed);
    dynamics.name_buses(&mut report.trajectory);
    report.trajectory
}

fn built(model: &Model) -> ModelDynamics {
    build(model, &Options::default()).expect("builds")
}

fn refused(model: &Model) -> ModelError {
    build(model, &Options::default())
        .map(|_| ())
        .expect_err("refused")
}

#[test]
fn it_starts_at_the_power_flow_and_stays_there() {
    let model = model();
    let flow = model.power_flow(Default::default()).unwrap();
    let mut dynamics = built(&model);
    assert_eq!(dynamics.infinite_buses.len(), 1);
    let start = flow.generators.get("G").unwrap();
    assert!((dynamics.units[0].s.re * 100.0 - start.p).abs() < 1e-6);
    let trajectory = run(&mut dynamics, &[]);
    for (node, v) in flow.voltages.iter() {
        for kv in trajectory.series(&format!("{node}.vmag")).unwrap() {
            assert!((kv - v.pu).abs() < 1e-7, "{node}: {kv} and {}", v.pu);
        }
    }
}

#[test]
fn events_name_what_the_model_has() {
    let model = model();
    let fault = |r, x| What::Fault {
        node: "m".into(),
        r,
        x,
    };
    let clear = What::ClearFault { node: "m".into() };
    let lowest = |r, x| {
        let events = [at(0.5, fault(r, x)), at(0.6, clear.clone())];
        let v = run(&mut built(&model), &events).series("m.vmag").unwrap();
        v.into_iter().fold(f64::INFINITY, f64::min)
    };
    assert!(lowest(0.0, 0.0) < 1e-3);
    // The grid's 12 ohm and the fault's share the voltage, with some from the machine.
    let dip = lowest(0.0, 12.0);
    assert!(dip > 0.5 && dip < 0.75, "{dip}");

    // With one line out the machine's angle has to be wider for the same power.
    let trip = What::BranchTrip {
        branch: "two".into(),
    };
    let delta = run(&mut built(&model), &[at(0.5, trip)]);
    let delta = delta.series("G.delta").unwrap();
    assert!(delta.last().unwrap() > &(delta[0] + 0.02), "{delta:?}");

    // Without its machine, the node has no current in the lines and so the voltage beyond them.
    let trip = What::GeneratorTrip {
        generator: "G".into(),
    };
    let after = run(&mut built(&model), &[at(0.5, trip)]);
    let last = |name: &str| *after.series(name).unwrap().last().unwrap();
    assert!((last("g.vmag") - last("m.vmag")).abs() < 1e-9);

    let step = What::LoadStep {
        node: "m".into(),
        p: 0.0,
        q: 50.0,
    };
    let after = run(&mut built(&model), &[at(0.5, step)]);
    let v = after.series("m.vmag").unwrap();
    assert!(v.last().unwrap() < &(v[0] - 0.02), "{v:?}");

    let dynamics = built(&model);
    for (what, named) in [
        (
            What::ClearFault {
                node: "nowhere".into(),
            },
            "nowhere",
        ),
        (What::BranchTrip { branch: "G".into() }, "G"),
        (
            What::GeneratorTrip {
                generator: "grid".into(),
            },
            "grid",
        ),
    ] {
        let why = dynamics.events(&at(1.0, what)).unwrap_err().to_string();
        assert!(why.contains(&format!("\"{named}\"")), "{why}");
    }
}

/// Behind an impedance, what is held is the voltage behind it and not the node's.
#[test]
fn a_grid_behind_an_impedance_lets_its_node_move() {
    let mut model = model();
    let grid = model.external_grids.get_mut("grid").unwrap();
    grid.short_circuit_mva = Some(1000.0);
    let fault = What::Fault {
        node: "n".into(),
        r: 0.0,
        x: 0.0,
    };
    let clear = What::ClearFault { node: "n".into() };
    let trajectory = run(&mut built(&model), &[at(0.5, fault), at(0.6, clear)]);
    let lowest = |name: &str| {
        let v = trajectory.series(name).unwrap();
        v.into_iter().fold(f64::INFINITY, f64::min)
    };
    assert!(lowest("n.vmag") < 1e-3);
    assert!(lowest("grid source.vmag") > 0.99);
}

#[test]
fn a_generator_without_data_is_refused_or_typical() {
    let mut model = model();
    model.generators.get_mut("G").unwrap().dynamics = None;
    assert!(matches!(refused(&model), ModelError::Missing { elements, .. } if elements == ["G"]));
    let typical = Options {
        typical_data: true,
        ..Default::default()
    };
    // It is on the machine's rating, which is not guessed at.
    assert!(build(&model, &typical).is_err());
    let g = model.generators.get_mut("G").unwrap();
    (g.rated_mva, g.source) = (Some(80.0), Some(EnergySource::Hydro));
    g.x_transient = Some(0.25);
    let dynamics = build(&model, &typical).expect("builds");
    let MachineSpec::GenCls(p) = dynamics.units[0].dynamics.machine else {
        panic!("{:?}", dynamics.units[0]);
    };
    assert!(dynamics.units[0].typical && p.xdp == 0.25 && p.mbase == 80.0);
    assert!((p.h - 3.302).abs() < 1e-3, "{p:?}");

    // A solar unit needs none, but without a machine nothing swings.
    model.generators.get_mut("G").unwrap().source = Some(EnergySource::Solar);
    assert!(refused(&model).to_string().contains("nothing can swing"));
}

/// Two at one node start from the output each has in the power flow.
#[test]
fn several_generators_share_a_node() {
    let mut model = model();
    let g = model.generators.get("G").unwrap().clone();
    for (id, p, dynamics) in [
        ("H", 20.0, g.dynamics),
        ("S", 15.0, Some(GeneratorDynamics::ConstantCurrent)),
    ] {
        let mut other = Generator::new("g", p, 0.0);
        other.dynamics = dynamics;
        model.generators.insert(id, other);
    }
    let mut dynamics = built(&model);
    let p: Vec<f64> = dynamics.units.iter().map(|u| u.s.re * 100.0).collect();
    assert!(
        (p[0] - 60.0).abs() < 1e-6 && (p[1] - 20.0).abs() < 1e-6,
        "{p:?}"
    );
    assert_eq!(dynamics.sources, ["S"]);
    // Also a source can trip, and takes its 15 MW with it: the machines stay in step.
    let trip = What::GeneratorTrip {
        generator: "S".into(),
    };
    run(&mut dynamics, &[at(0.5, trip)]);
}
