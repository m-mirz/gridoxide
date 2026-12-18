//! Two of Dynawo's fault cases, network and machines read from its files,
//! against the curves its own solver recorded.
//!
//! The cases use what `dynamics_reference_test.rs`'s single machine leaves out:
//! saturation, step-up transformers inside the generators, loads that follow
//! the voltage by an exponent, and regulators that reach their limits. A bolted
//! fault of 100 ms, at bus 2 in both.
//!
//! Dynawo solved these with a second-order method at a tolerance of 1e-4, whose
//! steps grow to 65 ms in the fourth second. Steps like that stretch the period
//! of a 0.7 s swing by some 6 %, which is how much the recorded swing of
//! IEEE 14's generator 6 slows down while this one keeps its pace. So the
//! first second after the fault is held closer than the rest.

use std::path::PathBuf;

use num_complex::Complex;

use gridoxide::dynamics::dyd::{self, CaseOptions};
use gridoxide::dynamics::json::MachineSpec;
use gridoxide::dynamics::models::machine::{GenSalient, Machine};
use gridoxide::dynamics::models::saturated::GenSaturated;
use gridoxide::dynamics::{
    DynamicsOptions, DynamicsStatus, Event, EventKind, Trajectory, run_dynamics,
};
use gridoxide::iidm::dynamics::load_case;

const FAULT: f64 = 1.0;
const CLEARED: f64 = 1.1;

fn file(case: &str, name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/benchmark-grids/dynawo")
        .join(case)
        .join(name)
}

/// Dynawo's recorded curves: their names, and a row per instant.
fn recorded(case: &str) -> (Vec<String>, Vec<Vec<f64>>) {
    let text = std::fs::read_to_string(file(case, "reference.csv")).unwrap();
    let mut lines = text.lines();
    let names = lines.next().unwrap().split(';').map(|n| n.trim().into());
    let names: Vec<String> = names.filter(|n: &String| !n.is_empty()).collect();
    let rows = lines
        .map(|l| l.split(';').filter_map(|f| f.trim().parse().ok()).collect())
        .filter(|r: &Vec<f64>| r.len() == names.len())
        .collect();
    (names, rows)
}

/// The case through its fault, with each bus's id.
fn simulated(case: &str, stem: &str, bus: &str, end: f64) -> (Trajectory, Vec<String>) {
    let network = file(case, &format!("{stem}.iidm"));
    let labels = gridoxide::iidm::read(&network).unwrap().bus_labels;
    let bus = labels.iter().position(|l| l == bus).expect("the bus");
    let (mut system, warnings) = load_case(
        &network,
        file(case, &format!("{stem}.dyd")),
        file(case, &format!("{stem}.par")),
        CaseOptions::default(),
    )
    .unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");
    assert!(system.max_derivative() < 1e-9);

    let report = run_dynamics(
        &mut system,
        &DynamicsOptions {
            end_time: end,
            step: 0.002,
            events: vec![
                // Dynawo's fault has an impedance, of 1e-4 pu.
                Event::new(
                    FAULT,
                    EventKind::BusFault {
                        bus,
                        y: Complex::new(0.0, -1e4),
                    },
                ),
                Event::new(CLEARED, EventKind::ClearFault { bus }),
            ],
            ..Default::default()
        },
    );
    assert_eq!(report.status, DynamicsStatus::Completed);
    (report.trajectory, labels)
}

/// The largest differences of one quantity before the fault, during it, in the
/// second after it, and from then on. The instants of the fault itself are left
/// out: the recording has values from both sides there.
fn differences(
    ours: &Trajectory,
    series: &str,
    recorded: &[Vec<f64>],
    column: usize,
    base: f64,
) -> [f64; 4] {
    let ours = (
        &ours.time,
        ours.series(series)
            .unwrap_or_else(|| panic!("no series {series}")),
    );
    let mut worst = [0.0f64; 4];
    for row in recorded {
        let t = row[0];
        if (t - FAULT).abs() < 2e-3 || (t - CLEARED).abs() < 2e-3 {
            continue;
        }
        let window = match t {
            t if t < FAULT => 0,
            t if t < CLEARED => 1,
            t if t < CLEARED + 1.0 => 2,
            _ => 3,
        };
        let (time, values) = (ours.0, &ours.1);
        let k = time
            .partition_point(|x| *x <= t)
            .saturating_sub(1)
            .min(time.len() - 2);
        let step = time[k + 1] - time[k];
        let f = if step > 0.0 {
            (t - time[k]) / step
        } else {
            0.0
        };
        let value = values[k] + f * (values[k + 1] - values[k]);
        worst[window] = worst[window].max((value - row[column] / base).abs());
    }
    worst
}

fn assert_within(what: &str, worst: [f64; 4], allowed: [f64; 4]) {
    println!("{what:34} {}", worst.map(|w| format!("{w:.1e}")).join("  "));
    for ((window, worst), allowed) in ["before", "fault", "after", "later"]
        .iter()
        .zip(worst)
        .zip(allowed)
    {
        assert!(
            worst < allowed,
            "{what}, {window}: off by {worst:e}, allowed {allowed:e}"
        );
    }
}

/// Dynawo states the field voltage each machine starts at, and the voltage and
/// power it starts from, so the saturation and the step-up are checked here
/// with no network and no solver in between.
///
/// Without saturation generator 1's comes out 0.3 pu low.
#[test]
fn the_field_voltages_start_where_dynawo_has_them() {
    let case = "ieee14_fault";
    let read = |name: &str| std::fs::read_to_string(file(case, name)).unwrap();
    let (dyd, par) = (
        dyd::parse_dyd(&read("IEEE14.dyd")).unwrap(),
        dyd::parse_par(&read("IEEE14.par")).unwrap(),
    );
    let bus_of = dyd
        .models
        .iter()
        .filter_map(|m| m.static_id.clone())
        .map(|id| (id, 0))
        .collect();
    let (units, _) = dyd::to_units(&dyd, &par, &bus_of, 100.0).unwrap();
    let (names, rows) = recorded(case);

    for g in [1, 2, 3, 6, 8] {
        let id = format!("GEN____{g}_SM");
        let start = |what: &str| {
            let name = format!("{id}_{what}");
            rows[0][names.iter().position(|n| *n == name).expect("recorded")]
        };
        let unit = units.iter().find(|u| u.id == id).unwrap();
        let x_t = unit.step_up.map_or(0.0, |z| z.x);
        let (mut machine, mbase): (Box<dyn Machine>, f64) = match unit.machine {
            MachineSpec::GenRoundSaturated(p) => (
                Box::new(GenSaturated::round(p, 100.0, 50.0).unwrap()),
                p.machine.mbase,
            ),
            MachineSpec::GenSalientSaturated(p) => (
                Box::new(GenSaturated::salient(p, 100.0, 50.0).unwrap()),
                p.machine.mbase,
            ),
            MachineSpec::GenSalient(p) => {
                (Box::new(GenSalient::new(p, 100.0, 50.0).unwrap()), p.mbase)
            }
            ref other => panic!("unexpected {other:?}"),
        };
        // The recorded power is the bus's; the voltage is the stator's. What
        // the step-up takes is x·|I|², and |I| is the same on both sides.
        let u = start("generator_UStatorPu");
        let (p, q) = (
            start("generator_PGen") / 100.0,
            start("generator_QGen") / 100.0,
        );
        let x = x_t * 100.0 / mbase;
        let mut lost = 0.0;
        for _ in 0..50 {
            lost = x * (p * p + (q + lost) * (q + lost)) / (u * u);
        }
        let init = machine
            .initialize(Complex::new(u, 0.0), Complex::new(p, q + lost))
            .unwrap();
        let theirs = start("voltageRegulator_EfdPu");
        assert!((init.e_fd - theirs).abs() < 3e-3, "{id}");
    }
}

/// WSCC's nine buses, three machines, ten seconds.
#[test]
fn wscc_9_follows_dynawo_through_a_fault() {
    let (names, rows) = recorded("wscc9_fault");
    let end = rows.last().unwrap()[0];
    let (ours, labels) = simulated("wscc9_fault", "WSCC9", "B2", end);
    assert_eq!(labels.len(), 9);
    let column = |name: &str| names.iter().position(|n| n == name).unwrap();
    let speed = ours
        .names
        .iter()
        .find(|n| n.starts_with("B2-G1") && n.ends_with(".omega"))
        .unwrap();
    assert_within(
        "bus 2, voltage",
        differences(&ours, "bus2.vmag", &rows, column("NETWORK_B2_U"), 18.0),
        [5e-5, 1e-5, 1e-3, 2e-3],
    );
    assert_within(
        "generator 2, speed",
        differences(&ours, speed, &rows, column("B2-G1 _generator_omegaPu"), 1.0),
        [5e-6, 5e-6, 1.5e-4, 3e-4],
    );
}

/// IEEE 14's five machines, with every bus's voltage.
#[test]
fn ieee_14_follows_dynawo_through_a_fault() {
    let (names, rows) = recorded("ieee14_fault");
    let end = rows.last().unwrap()[0];
    let (ours, labels) = simulated("ieee14_fault", "IEEE14", "_BUS____2_TN", end);
    let mut seen = 0;
    for (column, name) in names.iter().enumerate() {
        if let Some(bus) = name
            .strip_prefix("NETWORK_")
            .and_then(|n| n.strip_suffix("_Upu"))
        {
            let bus = labels.iter().position(|l| l == bus).expect("the bus");
            let worst = differences(&ours, &format!("bus{bus}.vmag"), &rows, column, 1.0);
            assert_within(name, worst, [4e-4, 3e-4, 1e-3, 1.5e-3]);
            seen += 1;
        } else if let Some(id) = name.strip_suffix("_generator_omegaPu") {
            let worst = differences(&ours, &format!("{id}.omega"), &rows, column, 1.0);
            assert_within(name, worst, [5e-6, 1e-5, 5e-4, 1e-3]);
            seen += 1;
        }
    }
    assert_eq!(seen, 14 + 5);
}
