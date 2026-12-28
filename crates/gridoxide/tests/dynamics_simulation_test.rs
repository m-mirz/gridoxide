//! A run that is followed (`Simulation`): cut into pieces, recorded in part, judged and left
//! early.
//!
//! The network is four buses in a row, with three machines and no infinite bus:
//!
//! ```text
//! G1 0 ─── 1 ═══ 2 ─── 3 G3
//!         G2
//! ```

use std::f64::consts::PI;

use gridoxide::dynamics::{
    DynamicSystem, DynamicsOptions, DynamicsReport, DynamicsStatus, Event, EventKind, Quantity,
    Recording, Relay, Simulation, json, run_dynamics,
};

/// Each machine's `H` and rating in MVA, on a network base of 100 MVA.
const MACHINES: [(f64, f64); 3] = [(5.0, 100.0), (3.0, 200.0), (4.0, 300.0)];
const FIRST_TIE: usize = 1;
const SECOND_TIE: usize = 2;

fn system() -> DynamicSystem {
    let bus = |idx: usize, kind: &str, p: f64, q: f64| {
        format!(
            r#"{{"idx": {idx}, "bus_type": "{kind}", "voltage_mag": 1.0, "voltage_ang": 0.0,
                "p_spec": {p}, "q_spec": {q}, "q_min": -1e9, "q_max": 1e9, "u_rated": 1.0}}"#
        )
    };
    let line = |from: usize, to: usize, x: f64| {
        format!(r#"{{"from": {from}, "to": {to}, "r": 0.002, "x": {x}, "b_shunt": 0.0}}"#)
    };
    let unit = |k: usize, bus: usize| {
        let (h, mbase) = MACHINES[k];
        format!(
            r#"{{"id": "G{}", "bus": {bus}, "machine": {{"model": "gen_cls", "h": {h}, "d": 1.0,
                "ra": 0.0, "xdp": 0.25, "mbase": {mbase}}}}}"#,
            k + 1
        )
    };
    let text = format!(
        r#"{{"buses": [{}], "lines": [{}],
            "dynamics": {{"s_base": 100.0, "f_nom": 50.0, "units": [{}]}}}}"#,
        [
            bus(0, "PV", 0.8, 0.0),
            bus(1, "PV", 0.5, 0.0),
            bus(2, "PQ", -3.0, -0.5),
            bus(3, "Slack", 0.0, 0.0)
        ]
        .join(","),
        [
            line(0, 1, 0.05),
            line(1, 2, 0.1),
            line(1, 2, 0.1),
            line(2, 3, 0.05)
        ]
        .join(","),
        [unit(0, 0), unit(1, 1), unit(2, 3)].join(","),
    );
    json::parse(&text).unwrap().build().unwrap().0
}

/// A fault at bus 0, cleared at `clear`.
fn fault(clear: f64) -> Vec<Event> {
    vec![
        Event::bolted_fault(0.5, 0),
        Event::new(clear, EventKind::ClearFault { bus: 0 }),
    ]
}

fn options(end_time: f64, events: Vec<Event>) -> DynamicsOptions {
    DynamicsOptions {
        end_time,
        events,
        ..Default::default()
    }
}

/// Rotor angles from the centre of inertia, out of a row of the full trajectory.
fn from_centre(report: &DynamicsReport, k: usize) -> [f64; 3] {
    let at = |u: usize| {
        let column = report.trajectory.column(&format!("G{}.delta", u + 1));
        report.trajectory.rows[k][column.unwrap()]
    };
    let weight = |u: usize| MACHINES[u].0 * MACHINES[u].1 / 100.0;
    let total: f64 = (0..3).map(weight).sum();
    let centre = (0..3).map(|u| weight(u) * at(u)).sum::<f64>() / total;
    [0, 1, 2].map(|u| at(u) - centre)
}

/// Everything a run says, with no tolerance: NaN is equal to itself here.
fn bits(report: &DynamicsReport) -> String {
    let rows = |r: &Vec<f64>| r.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let trajectory: Vec<_> = report.trajectory.rows.iter().map(rows).collect();
    let recordings: Vec<_> = report
        .recordings
        .iter()
        .map(|r| {
            let values: Vec<u32> = r.values.iter().map(|x| x.to_bits()).collect();
            (rows(&r.time), values)
        })
        .collect();
    format!(
        "{:?} {:?} {} {} {} {:?} {:?} {:?} {trajectory:?} {recordings:?}",
        report.status,
        report.loss_of_synchronism,
        report.steps,
        report.newton_iterations,
        report.events_applied,
        report.relay_actions,
        report.warnings,
        rows(&report.trajectory.time),
    )
}

/// Following a run does not change it, across events, a relay and a step that is no multiple
/// of either.
#[test]
fn a_run_cut_into_pieces_is_the_same_to_the_last_bit() {
    let opts = DynamicsOptions {
        step: 0.007,
        relays: vec![Relay::under_voltage(
            "uv",
            1,
            0.8,
            0.06,
            EventKind::BranchTrip { branch: FIRST_TIE },
        )],
        ..options(3.0, fault(0.6))
    };
    let run = |piece: usize| {
        let mut simulation = Simulation::new(system(), opts.clone())
            .keep_trajectory()
            .record(Recording::new(
                vec![Quantity::Voltage(2), Quantity::RotorAngle(0)],
                0.04,
            ));
        while simulation.advance(piece) {}
        let (system, report) = simulation.finish();
        assert_eq!(report.status, DynamicsStatus::Completed);
        assert_eq!(report.relay_actions.len(), 1);
        (bits(&report), system.state().to_vec())
    };
    let whole = run(usize::MAX);
    for piece in [1, 2, 7, 100] {
        assert!(run(piece) == whole, "differs in pieces of {piece}");
    }

    let mut one_call = system();
    let report = run_dynamics(&mut one_call, &opts);
    let mut simulation = Simulation::new(system(), opts).keep_trajectory();
    while simulation.advance(1) {}
    assert!(bits(&simulation.finish().1) == bits(&report));
}

/// A recording at every step is the trajectory, in single precision and with angles measured
/// from the centre of inertia.
#[test]
fn a_recording_is_the_trajectory_from_the_centre_of_inertia() {
    let quantities = vec![
        Quantity::Voltage(1),
        Quantity::RotorAngle(0),
        Quantity::RotorAngle(1),
        Quantity::RotorAngle(2),
        Quantity::Speed(1),
        Quantity::Frequency(3),
        Quantity::VoltageAngle(2),
    ];
    let mut simulation = Simulation::new(system(), options(2.0, fault(0.6)))
        .keep_trajectory()
        .record(Recording::new(quantities, 0.0));
    while simulation.advance(50) {}
    let (_, report) = simulation.finish();
    let (all, kept) = (&report.trajectory, &report.recordings[0]);
    assert_eq!(all.time, kept.time);

    let column = |name: &str| all.column(name).unwrap();
    let total: f64 = MACHINES.iter().map(|(h, mva)| h * mva).sum();
    for (k, row) in all.rows.iter().enumerate() {
        let angles = from_centre(&report, k);
        let frequency: f64 = (0..3)
            .map(|u| MACHINES[u].0 * MACHINES[u].1 * row[column(&format!("G{}.omega", u + 1))])
            .sum::<f64>()
            / total;
        let centre = row[column("G1.delta")] - angles[0];
        let expected = [
            row[column("bus1.vmag")],
            angles[0],
            angles[1],
            angles[2],
            row[column("G2.omega")],
            frequency,
        ];
        for (got, want) in kept.row(k).iter().zip(expected) {
            assert!((f64::from(*got) - want).abs() < 2e-7 * want.abs().max(1.0));
        }
        let apart = f64::from(kept.row(k)[6]) - (row[column("bus2.vang")] - centre);
        assert!((apart - 2.0 * PI * (apart / (2.0 * PI)).round()).abs() < 1e-6);
    }
    let speed = kept.series(Quantity::Speed(1)).unwrap();
    assert_eq!(speed[10], kept.row(10)[4]);
    assert!(kept.series(Quantity::Speed(0)).is_none());
}

/// At 25 points a second, each interval has its first step, and both sides of every event and
/// the last point are there besides.
#[test]
fn an_interval_thins_a_recording_but_not_at_events() {
    let mut simulation = Simulation::new(system(), options(2.0, fault(0.613)))
        .record(Recording::new(vec![Quantity::Voltage(0)], 0.04));
    while simulation.advance(1) {}
    let (_, report) = simulation.finish();
    assert!(report.trajectory.rows.is_empty());
    let kept = &report.recordings[0];

    let at = |t: f64| {
        let same = |k: &usize| (kept.time[*k] - t).abs() < 1e-9;
        (0..kept.time.len()).filter(same).collect::<Vec<_>>()
    };
    for t in [0.5, 0.613] {
        let points = at(t);
        assert_eq!(points.len(), 2, "both sides of the event at {t}");
        let [before, after] = [points[0], points[1]].map(|k| kept.row(k)[0]);
        assert!((before - after).abs() > 0.1, "the voltage jumps at {t}");
    }
    assert_eq!(at(0.0).len(), 1);
    assert_eq!(at(2.0).len(), 1);
    // 50 intervals and the end, and the points at the events.
    assert!((51..=55).contains(&kept.time.len()), "{}", kept.time.len());
    for i in 0..50 {
        let from = f64::from(i) * 0.04 - 1e-9;
        let first = kept.time.iter().find(|t| **t >= from).unwrap();
        assert!(*first < from + 0.0051, "interval {i} begins at {first}");
    }
}

/// The machines are in step while they are within half a turn of one another.
#[test]
fn the_first_machine_out_of_step_is_named_with_its_time() {
    let mut held = system();
    let report = run_dynamics(&mut held, &options(3.0, fault(0.6)));
    assert_eq!(report.loss_of_synchronism, None);

    let mut lost = system();
    let report = run_dynamics(&mut lost, &options(3.0, fault(1.4)));
    assert_eq!(report.status, DynamicsStatus::Completed);
    let loss = report.loss_of_synchronism.expect("out of step");
    assert_eq!(lost.device_id(loss.unit), "G1");
    let spread = |k: usize| {
        let angles = from_centre(&report, k);
        angles.iter().fold(f64::MIN, |m, a| m.max(*a))
            - angles.iter().fold(f64::MAX, |m, a| m.min(*a))
    };
    let k = report
        .trajectory
        .time
        .iter()
        .position(|t| *t == loss.time)
        .unwrap();
    assert!(spread(k) > PI && spread(k - 1) <= PI);
    assert!((from_centre(&report, k)[0] - loss.angle).abs() < 1e-12);

    // The same run, told to end there.
    let mut stopped = system();
    let opts = DynamicsOptions {
        stop_out_of_step: true,
        ..options(3.0, fault(1.4))
    };
    let short = run_dynamics(&mut stopped, &opts);
    assert_eq!(
        short.status,
        DynamicsStatus::LostSynchronism { time: loss.time }
    );
    assert_eq!(short.loss_of_synchronism, Some(loss));
    assert_eq!(short.trajectory.time.last(), Some(&loss.time));
}

/// Two halves of a split grid run at frequencies of their own and drift apart, which is no
/// machine falling out of step.
#[test]
fn islands_are_judged_each_on_its_own() {
    let split = [FIRST_TIE, SECOND_TIE]
        .map(|branch| Event::new(0.5, EventKind::BranchTrip { branch }))
        .to_vec();
    let mut simulation = Simulation::new(system(), options(4.0, split))
        .keep_trajectory()
        .record(Recording::new(
            vec![
                Quantity::Frequency(0),
                Quantity::Frequency(3),
                Quantity::RotorAngle(2),
            ],
            0.0,
        ));
    while simulation.advance(100) {}
    let (_, report) = simulation.finish();
    assert_eq!(report.loss_of_synchronism, None);

    let last = |name: &str| *report.trajectory.series(name).unwrap().last().unwrap();
    assert!(last("G1.delta") - last("G3.delta") > 2.0 * PI);
    let kept = &report.recordings[0];
    let row = kept.row(kept.time.len() - 1);
    assert!(row[0] > 1.005 && row[1] < 0.995, "{row:?}");
    assert_eq!(row[2], 0.0, "alone, it is its island's centre");
}

/// A tripped machine is frozen: it has no angle to show and cannot fall out of step.
#[test]
fn a_tripped_machine_is_out_of_the_picture() {
    let trip = vec![Event::new(0.5, EventKind::UnitTrip { unit: 0 })];
    let mut simulation = Simulation::new(system(), options(4.0, trip)).record(Recording::new(
        vec![
            Quantity::RotorAngle(0),
            Quantity::Speed(0),
            Quantity::RotorAngle(1),
            Quantity::Frequency(0),
        ],
        0.0,
    ));
    while simulation.advance(100) {}
    let (_, report) = simulation.finish();
    assert_eq!(report.loss_of_synchronism, None);
    let kept = &report.recordings[0];
    assert!(kept.row(0).iter().all(|x| x.is_finite()));
    let row = kept.row(kept.time.len() - 1);
    assert!(row[0].is_nan() && row[1].is_nan());
    assert!(row[2].is_finite());
    assert!(row[3] < 0.99, "the others slow down: {}", row[3]);
}

/// In an island with an infinite bus, angles are from that bus, and one machine alone can
/// fall out of step with it.
#[test]
fn a_lone_machine_is_compared_with_the_infinite_bus() {
    let run = |clear: f64| {
        let document = json::read("../../testdata/dynamics/smib.json").unwrap();
        let (system, _) = document.build().unwrap();
        let events = vec![
            Event::bolted_fault(0.5, 1),
            Event::new(clear, EventKind::ClearFault { bus: 1 }),
        ];
        let mut simulation = Simulation::new(system, options(3.0, events))
            .keep_trajectory()
            .record(Recording::new(
                vec![Quantity::RotorAngle(0), Quantity::VoltageAngle(2)],
                0.0,
            ));
        while simulation.advance(10) {}
        simulation.finish().1
    };
    let held = run(0.55);
    assert_eq!(held.loss_of_synchronism, None);
    let angle = held.trajectory.series("G1.delta").unwrap();
    let bus = held.trajectory.series("bus2.vang").unwrap();
    for (k, (a, b)) in angle.iter().zip(&bus).enumerate() {
        let row = held.recordings[0].row(k);
        assert!((f64::from(row[0]) - (a - b)).abs() < 1e-6);
        assert!(row[1].abs() < 1e-6);
    }

    let loss = run(1.5).loss_of_synchronism.expect("out of step");
    assert!(loss.angle.abs() > PI);
}

/// Left early, a run says so and leaves the system at the point it reached.
#[test]
fn a_run_can_be_left_before_its_end() {
    let mut system = system();
    let mut simulation = Simulation::new(&mut system, options(3.0, fault(0.6))).keep_trajectory();
    assert_eq!(simulation.time(), 0.0);
    assert!(simulation.advance(20));
    assert_eq!(simulation.status(), None);
    let time = simulation.time();
    assert!((time - 0.1).abs() < 1e-9);
    let (_, report) = simulation.finish();
    assert_eq!(report.status, DynamicsStatus::Stopped { time });
    assert_eq!(report.steps, 20);
    let last = report.trajectory.rows.last().unwrap();
    assert_eq!(&last[..system.n_states()], system.state());
}
