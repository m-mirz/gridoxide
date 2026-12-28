//! Gates for what Dynawo's cases needed: the machine whose iron saturates, the
//! step-up transformer inside a generating unit, and the exponent load.
//!
//! Each has a case whose answer is known without a reference tool. A saturating
//! machine with a characteristic of zero is the unsaturated one; at no load its
//! field voltage is the characteristic itself; a step-up is a line the network
//! could have had; and a load whose exponents are whole is a ZIP load. The
//! comparison with Dynawo's own curves is `dynamics_dynawo_fault_test.rs`.

use num_complex::Complex;

use gridoxide::dynamics::json::{DynamicsError, UnitSpec, parse};
use gridoxide::dynamics::models::load::{ExponentialLoad, ZipLoad};
use gridoxide::dynamics::models::machine::{GenRound, GenSalient, Machine, bare};
use gridoxide::dynamics::models::saturated::GenSaturated;
use gridoxide::dynamics::models::{DynamicModel, InitError, ModelJacobian, finite_difference};
use gridoxide::dynamics::{
    DeviceSpec, DynamicsOptions, DynamicsStatus, Event, EventKind, SystemSpec, Trajectory, build,
    run_dynamics,
};
use gridoxide::model::dynamics::{
    AvrSpec, GenRoundParams, GenRoundSaturatedParams, GenSalientParams, GenSalientSaturatedParams,
    MachineSpec, Saturation, StepUp,
};
use gridoxide::network::{Bus, BusType, Line};
use gridoxide::network::{build_ybus, power_injections};

const S_BASE: f64 = 100.0;
const F_NOM: f64 = 50.0;

const NONE: Saturation = Saturation {
    md: 0.0,
    mq: 0.0,
    nd: 0.0,
    nq: 0.0,
};
/// Unequal by axis, so a swapped pair shows.
const SOME: Saturation = Saturation {
    md: 0.2,
    mq: 0.12,
    nd: 6.5,
    nq: 5.0,
};

fn round() -> GenRoundParams {
    GenRoundParams {
        h: 5.0,
        d: 2.0,
        ra: 0.003,
        xd: 1.8,
        xq: 1.7,
        xdp: 0.30,
        xqp: 0.55,
        xdpp: 0.22,
        xqpp: 0.25,
        xl: 0.15,
        td0p: 8.0,
        tq0p: 0.4,
        td0pp: 0.03,
        tq0pp: 0.05,
        mbase: 125.0,
    }
}

fn salient() -> GenSalientParams {
    GenSalientParams {
        h: 5.0,
        d: 1.0,
        ra: 0.003,
        xd: 1.5,
        xq: 0.9,
        xdp: 0.30,
        xdpp: 0.22,
        xqpp: 0.25,
        xl: 0.15,
        td0p: 8.0,
        td0pp: 0.03,
        tq0pp: 0.05,
        mbase: 125.0,
    }
}

fn saturated(is_round: bool, saturation: Saturation, speed_voltages: bool) -> Box<dyn Machine> {
    let machine = if is_round {
        GenSaturated::round(
            GenRoundSaturatedParams {
                machine: round(),
                saturation,
            },
            S_BASE,
            F_NOM,
        )
    } else {
        GenSaturated::salient(
            GenSalientSaturatedParams {
                machine: salient(),
                saturation,
            },
            S_BASE,
            F_NOM,
        )
    };
    Box::new(machine.unwrap().with_speed_voltages(speed_voltages))
}

fn unsaturated(is_round: bool, speed_voltages: bool) -> Box<dyn Machine> {
    if is_round {
        let m = GenRound::new(round(), S_BASE, F_NOM).unwrap();
        Box::new(m.with_speed_voltages(speed_voltages))
    } else {
        let m = GenSalient::new(salient(), S_BASE, F_NOM).unwrap();
        Box::new(m.with_speed_voltages(speed_voltages))
    }
}

/// A chain of buses joined by lines of the given reactances, with a load at its
/// end, solved; and what the first bus injects.
fn chain(reactances: &[f64]) -> (Vec<Bus>, Vec<Line>, Complex<f64>) {
    let n = reactances.len() + 1;
    let buses = (0..n)
        .map(|idx| Bus {
            idx,
            bus_type: if idx == 0 {
                BusType::Slack
            } else {
                BusType::PQ
            },
            voltage_mag: if idx == 0 { 1.03 } else { 1.0 },
            voltage_ang: 0.0,
            p_spec: if idx == n - 1 { -0.8 } else { 0.0 },
            q_spec: if idx == n - 1 { -0.25 } else { 0.0 },
            q_min: f64::NEG_INFINITY,
            q_max: f64::INFINITY,
            u_rated: 1.0,
            zip_terms: Vec::new(),
        })
        .collect();
    let lines: Vec<Line> = reactances
        .iter()
        .enumerate()
        .map(|(from, &x)| Line {
            from,
            to: from + 1,
            r: 0.0,
            x,
            b_shunt: 0.0,
            g_shunt: 0.0,
        })
        .collect();
    let report = gridoxide::powerflow::run_power_flow(
        buses,
        gridoxide::powerflow::NetworkView {
            lines: &lines,
            ..Default::default()
        },
        Default::default(),
    );
    assert_eq!(
        report.stats.status,
        gridoxide::powerflow::solver::SolveStatus::Converged
    );
    let ybus = build_ybus(report.buses.len(), &lines, &[]).finish();
    let (p, q) = power_injections(&report.buses, &ybus);
    (report.buses, lines, Complex::new(p[0], q[0]))
}

/// The model at the first bus, through a fault at the last.
fn through_a_fault(
    buses: &[Bus],
    lines: &[Line],
    s: Complex<f64>,
    model: Box<dyn DynamicModel>,
) -> Trajectory {
    let mut system = build(SystemSpec {
        buses,
        lines,
        transformers: &[],
        shunts: &[],
        devices: vec![DeviceSpec {
            id: "G".into(),
            bus: 0,
            s,
            model,
        }],
        fixed_buses: Vec::new(),
    })
    .expect("an equilibrium");
    assert!(system.max_derivative() < 1e-9);
    let bus = buses.len() - 1;
    let report = run_dynamics(
        &mut system,
        &DynamicsOptions {
            end_time: 3.0,
            step: 0.005,
            events: vec![
                Event::bolted_fault(0.5, bus),
                Event::new(0.62, EventKind::ClearFault { bus }),
            ],
            ..Default::default()
        },
    );
    assert_eq!(report.status, DynamicsStatus::Completed);
    report.trajectory
}

fn worst(a: &Trajectory, b: &Trajectory, series: (&str, &str)) -> f64 {
    let (a, b) = (a.series(series.0).unwrap(), b.series(series.1).unwrap());
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(&b)
        .fold(0.0, |m, (x, y)| f64::max(m, (x - y).abs()))
}

/// The gate on the circuit itself: with nothing to saturate it has to be the
/// machine written in EMFs, in either form of the stator equations, from the
/// field voltage it starts at to the last step after a fault.
#[test]
fn without_saturation_it_is_the_unsaturated_machine() {
    let (buses, lines, s) = chain(&[0.1]);
    let v = Complex::from_polar(buses[0].voltage_mag, buses[0].voltage_ang);
    for is_round in [true, false] {
        for speed in [true, false] {
            let case = format!("round {is_round}, speed voltages {speed}");
            let a = unsaturated(is_round, speed).initialize(v, s).unwrap();
            let b = saturated(is_round, NONE, speed).initialize(v, s).unwrap();
            assert!((a.e_fd - b.e_fd).abs() < 1e-12, "{case}");
            assert!((a.p_m - b.p_m).abs() < 1e-12, "{case}");

            let run = |m| through_a_fault(&buses, &lines, s, bare(m));
            let emf = run(unsaturated(is_round, speed));
            let flux = run(saturated(is_round, NONE, speed));
            for name in ["G.delta", "G.omega", "bus0.vmag", "bus1.vang"] {
                let off = worst(&emf, &flux, (name, name));
                assert!(off < 1e-8, "{case}: {name} differs by {off:e}");
            }
        }
    }
}

/// At no load the air-gap flux is the terminal voltage, all of it on the `d`
/// axis, and the field voltage is the open-circuit characteristic.
#[test]
fn at_no_load_the_field_voltage_is_the_characteristic() {
    for is_round in [true, false] {
        for v in [0.8, 1.0, 1.1] {
            let mut m = saturated(is_round, SOME, true);
            let init = m
                .initialize(Complex::from_polar(v, 0.3), Complex::new(0.0, 0.0))
                .unwrap();
            let expected = v * (1.0 + SOME.md * v.powf(SOME.nd));
            assert!(
                (init.e_fd - expected).abs() < 1e-9,
                "at {v} pu the field needs {expected}, got {}",
                init.e_fd
            );
        }
    }
}

/// It delivers the power it was started at, and needs more field for it than
/// the unsaturated machine.
#[test]
fn it_starts_at_its_operating_point() {
    let (v, s) = (Complex::from_polar(1.04, 0.2), Complex::new(0.9, 0.35));
    for is_round in [true, false] {
        let mut m = saturated(is_round, SOME, true);
        let init = m.initialize(v, s).unwrap();
        let i = m.injection(&init.states, v) - m.norton_admittance() * v;
        assert!((i - (s / v).conj()).norm() < 1e-9);
        let mut rates = vec![0.0; m.n_states()];
        m.derivatives(&init.states, v, init.e_fd, init.p_m, &mut rates);
        assert!(rates.iter().all(|r| r.abs() < 1e-8), "{rates:?}");
        let linear = unsaturated(is_round, true).initialize(v, s).unwrap();
        assert!(init.e_fd > linear.e_fd + 0.05);
    }
}

fn assert_matches_the_oracle(model: &dyn DynamicModel, x: &[f64], v: Complex<f64>, case: &str) {
    let mut analytic = ModelJacobian::zeros(x.len());
    analytic.clear();
    model.jacobian(x, v, &mut analytic);
    let numeric = finite_difference(model, x, v, 1e-6);
    for (name, a, b) in [
        ("dfdx", &analytic.dfdx[..], &numeric.dfdx[..]),
        ("dfdv", &analytic.dfdv[..], &numeric.dfdv[..]),
        ("didx", &analytic.didx[..], &numeric.didx[..]),
        ("didv", &analytic.didv[..], &numeric.didv[..]),
    ] {
        for (k, (a, b)) in a.iter().zip(b).enumerate() {
            let scale = a.abs().max(b.abs()).max(1.0);
            assert!(
                (a - b).abs() / scale < 1e-6,
                "{case}: {name}[{k}] analytic {a:e} vs numeric {b:e}"
            );
        }
    }
}

fn unit(machine: MachineSpec, step_up: Option<StepUp>) -> UnitSpec {
    UnitSpec {
        id: "G".into(),
        bus: 0,
        p: None,
        q: None,
        machine,
        step_up,
        avr: Some(AvrSpec::VrProportional {
            k: 20.0,
            limits: Default::default(),
        }),
        gov: None,
        pss: None,
    }
}

/// The derivatives through the flux solve, and through the exciter that reads
/// its voltage behind the step-up, against a central difference.
#[test]
fn the_jacobians_match_the_finite_difference_oracle() {
    let machines = [
        MachineSpec::GenRoundSaturated(GenRoundSaturatedParams {
            machine: round(),
            saturation: SOME,
        }),
        MachineSpec::GenSalientSaturated(GenSalientSaturatedParams {
            machine: salient(),
            saturation: SOME,
        }),
        // Without saturation too: the step-up is any machine's.
        MachineSpec::GenRound(round()),
    ];
    for (k, machine) in machines.into_iter().enumerate() {
        for step_up in [None, Some(StepUp { r: 0.004, x: 0.11 })] {
            for speed in [true, false] {
                let mut model = unit(machine, step_up)
                    .into_model(S_BASE, F_NOM, speed)
                    .unwrap();
                let x0 = model
                    .initialize(Complex::from_polar(1.02, 0.15), Complex::new(0.8, 0.3))
                    .unwrap();
                // Off the equilibrium, and at a voltage a fault leaves.
                for (scale, v) in [
                    (0.0, Complex::from_polar(1.02, 0.15)),
                    (0.02, Complex::new(0.97, 0.11)),
                    (-0.03, Complex::new(0.31, -0.12)),
                ] {
                    let x: Vec<f64> = x0
                        .iter()
                        .enumerate()
                        .map(|(i, x)| x + scale * (1.0 + i as f64))
                        .collect();
                    let case = format!("machine {k}, {step_up:?}, speed {speed}, v {v}");
                    assert_matches_the_oracle(model.as_ref(), &x, v, &case);
                }
            }
        }
    }
}

/// A unit with a step-up inside is the machine on a bus of its own behind a
/// line, and its exciter reads that bus.
///
/// Without speed voltages, which the line has none of.
#[test]
fn a_step_up_is_the_line_the_network_could_have_had() {
    let x = 0.12;
    let machine = MachineSpec::GenRoundSaturated(GenRoundSaturatedParams {
        machine: round(),
        saturation: SOME,
    });
    let (buses, lines, s) = chain(&[x * S_BASE / round().mbase, 0.1]);
    let model = |step_up| {
        unit(machine, step_up)
            .into_model(S_BASE, F_NOM, false)
            .unwrap()
    };
    let explicit = through_a_fault(&buses, &lines, s, model(None));

    // The same solution, from the second bus on.
    let mut inner = buses[1..].to_vec();
    for (idx, b) in inner.iter_mut().enumerate() {
        b.idx = idx;
    }
    let line = Line {
        from: 0,
        to: 1,
        ..lines[1].clone()
    };
    let at = |b: &Bus| Complex::from_polar(b.voltage_mag, b.voltage_ang);
    let i = (s / at(&buses[0])).conj();
    let folded = through_a_fault(
        &inner,
        &[line],
        at(&buses[1]) * i.conj(),
        model(Some(StepUp { r: 0.0, x })),
    );
    for names in [
        ("G.delta", "G.delta"),
        ("G.omega", "G.omega"),
        ("bus1.vmag", "bus0.vmag"),
        ("bus2.vmag", "bus1.vmag"),
    ] {
        let off = worst(&explicit, &folded, names);
        assert!(off < 1e-8, "{names:?} differs by {off:e}");
    }
}

/// Whole exponents are the ZIP load's parts, below its cutoff as well, and the
/// two powers follow an exponent each.
#[test]
fn an_exponent_load_follows_its_exponents() {
    let (v0, s0) = (Complex::from_polar(1.02, 0.1), Complex::new(-0.8, -0.3));
    for (n, [z, i, p]) in [
        (2.0, [1.0, 0.0, 0.0]),
        (1.0, [0.0, 1.0, 0.0]),
        (0.0, [0.0, 0.0, 1.0]),
    ] {
        let mut zip = ZipLoad::new(z, i, p, 0.5).unwrap();
        let mut exponent = ExponentialLoad::new(n, n, 0.5).unwrap();
        zip.initialize(v0, s0).unwrap();
        exponent.initialize(v0, s0).unwrap();
        for v in [0.0, 0.2, 0.5, 0.8, 1.1] {
            let v = Complex::from_polar(v, -0.4);
            assert!((zip.injection(&[], v) - exponent.injection(&[], v)).norm() < 1e-12);
        }
    }

    let mut load = ExponentialLoad::new(1.5, 2.5, 0.5).unwrap();
    load.initialize(v0, s0).unwrap();
    for m in [0.6, 0.9, 1.1] {
        let v = Complex::from_polar(m, 0.7);
        let s = v * load.injection(&[], v).conj();
        let u: f64 = m / 1.02;
        assert!((s.re - s0.re * u.powf(1.5)).abs() < 1e-12);
        assert!((s.im - s0.im * u.powf(2.5)).abs() < 1e-12);
    }
    let near = |m: f64| load.injection(&[], Complex::from_polar(m, 0.2));
    assert!((near(0.5 - 1e-9) - near(0.5 + 1e-9)).norm() < 1e-7);

    for v in [
        Complex::new(1.0, 0.0),
        Complex::new(0.62, 0.10),
        Complex::new(0.20, 0.05),
    ] {
        assert_matches_the_oracle(&load, &[], v, "exponent load");
    }
}

/// A load says how it follows the voltage one way, not two and not none.
#[test]
fn a_load_states_one_characteristic() {
    let text = std::fs::read_to_string("../../testdata/dynamics/smib.json").unwrap();
    let mut document: serde_json::Value = serde_json::from_str(&text).unwrap();
    let mut built = |zip: bool, exponents: bool| {
        let load = document["dynamics"]["loads"][0].as_object_mut().unwrap();
        load.remove("zip");
        load.remove("exponents");
        if zip {
            load.insert("zip".into(), serde_json::json!([0.2, 0.3, 0.5]));
        }
        if exponents {
            load.insert("exponents".into(), serde_json::json!([1.5, 2.5]));
        }
        parse(&document.to_string()).expect("valid").build()
    };
    let (system, _) = built(false, true).expect("exponents alone");
    assert!(system.max_derivative() < 1e-11);
    assert!(built(true, false).is_ok());
    for both in [true, false] {
        match built(both, both) {
            Err(DynamicsError::Model { source, .. }) => {
                let given = if both { 2 } else { 0 };
                assert_eq!(source, InitError::LoadCharacteristic { given });
            }
            _ => panic!("both or neither should be refused"),
        }
    }
}
