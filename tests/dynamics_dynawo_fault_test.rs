//! Dynawo's cases of a fault, a trip or a load step, from 9 buses to 118, network and machines read from its files,
//! against the curves its own solver recorded.
//!
//! The cases use what `dynamics_reference_test.rs`'s single machine leaves out:
//! saturation, step-up transformers inside the generators, loads that follow
//! the voltage by an exponent, and regulators that reach their limits. A fault
//! is one of 100 ms.
//!
//! Dynawo solved the two small ones with a second-order method at a tolerance of 1e-4, whose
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
use gridoxide::model::Model;

const FAULT: f64 = 1.0;
const CLEARED: f64 = 1.1;

/// Dynawo's faults have an impedance, pu: a reactance in the two small cases,
/// with a resistance as large in the others.
const REACTANCE: Complex<f64> = Complex::new(0.0, 1e-4);
const IMPEDANCE: Complex<f64> = Complex::new(1e-4, 1e-4);

fn file(case: &str, name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/benchmark-grids/dynawo")
        .join(case)
        .join(name)
}

/// Dynawo's recorded curves: their names, and a row per instant. A case with
/// several events is named `folder/event`.
fn recorded(case: &str) -> (Vec<String>, Vec<Vec<f64>>) {
    let (folder, curves) = match case.split_once('/') {
        Some((folder, event)) => (folder, format!("reference_{event}.csv")),
        None => (case, "reference.csv".into()),
    };
    let text = std::fs::read_to_string(file(folder, &curves)).unwrap();
    let mut lines = text.lines();
    let names = lines.next().unwrap().split(';').map(|n| n.trim().into());
    let names: Vec<String> = names.filter(|n: &String| !n.is_empty()).collect();
    let rows = lines
        .map(|l| l.split(';').filter_map(|f| f.trim().parse().ok()).collect())
        .filter(|r: &Vec<f64>| r.len() == names.len())
        .collect();
    (names, rows)
}

/// The case through its fault, of impedance `z`, with each bus's id.
fn simulated(
    case: &str,
    stem: &str,
    bus: &str,
    z: Complex<f64>,
    end: f64,
) -> (Trajectory, Vec<String>) {
    let (bus, y) = (bus.to_string(), z.inv());
    run(case, stem, end, move |network, _| {
        let bus = at(&network.bus_ids, &bus);
        vec![
            Event::new(FAULT, EventKind::BusFault { bus, y }),
            Event::new(CLEARED, EventKind::ClearFault { bus }),
        ]
    })
}

/// The ids of a model's buses and branches, in the order the simulation has them.
struct Network {
    bus_ids: Vec<String>,
    branch_ids: Vec<String>,
}

impl Network {
    fn new(model: &Model) -> Self {
        let network = model.balanced().unwrap();
        Self {
            bus_ids: network.bus_ids(model),
            branch_ids: (network.branch_ids(model).iter())
                .map(|(id, _)| id.to_string())
                .collect(),
        }
    }
}

fn at(labels: &[String], label: &str) -> usize {
    (labels.iter().position(|l| l == label)).unwrap_or_else(|| panic!("no {label}"))
}

/// The case through the events that `events` makes of its network and its
/// machines' ids, with each bus's id.
fn run(
    case: &str,
    stem: &str,
    end: f64,
    events: impl FnOnce(&Network, &[String]) -> Vec<Event>,
) -> (Trajectory, Vec<String>) {
    let case = case.split('/').next().unwrap();
    let network = file(case, &format!("{stem}.iidm"));
    let imported = Network::new(&gridoxide::iidm::read(&network).unwrap());
    let (mut system, warnings) = load_case(
        &network,
        file(case, &format!("{stem}.dyd")),
        file(case, &format!("{stem}.par")),
        CaseOptions::default(),
    )
    .unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");
    assert!(system.max_derivative() < 1e-9);

    // The machines are the first devices, in the order of their speeds.
    let machines: Vec<String> = (system.observable_names().iter())
        .filter_map(|n| n.strip_suffix(".omega").map(String::from))
        .collect();
    let events = events(&imported, &machines);
    let report = run_dynamics(
        &mut system,
        &DynamicsOptions {
            end_time: end,
            step: 0.002,
            events,
            ..Default::default()
        },
    );
    assert_eq!(report.status, DynamicsStatus::Completed);
    (report.trajectory, imported.bus_ids)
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
    let (ours, labels) = simulated("wscc9_fault", "WSCC9", "B2", REACTANCE, end);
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
    let case = "ieee14_fault";
    let end = recorded(case).1.last().unwrap()[0];
    let ran = simulated(case, "IEEE14", "_BUS____2_TN", REACTANCE, end);
    let allowed = ([4e-4, 5e-4, 1e-3, 1.5e-3], [5e-6, 1e-5, 5e-4, 1e-3]);
    assert_eq!(compare(case, &ran, (end, 1.0), allowed, None), 14 + 5);
}

/// Every bus voltage, with `base` the recording's, and every speed that Dynawo
/// recorded, against ours; how many there were. `faulted` is a bus allowed
/// 6e-3 in the second after the event.
fn compare(
    case: &str,
    (ours, labels): &(Trajectory, Vec<String>),
    (end, base): (f64, f64),
    (voltage, speed): ([f64; 4], [f64; 4]),
    faulted: Option<&str>,
) -> usize {
    let (names, rows) = recorded(case);
    let rows: Vec<Vec<f64>> = rows.into_iter().filter(|r| r[0] <= end).collect();
    let mut seen = 0;
    for (column, name) in names.iter().enumerate() {
        if let Some(label) = (name.strip_prefix("NETWORK_"))
            .and_then(|n| n.strip_suffix("_Upu").or_else(|| n.strip_suffix("_U")))
        {
            let mut allowed = voltage;
            if faulted == Some(label) {
                allowed[2] = 6e-3;
            }
            let series = format!("bus{}.vmag", at(labels, label));
            assert_within(
                name,
                differences(ours, &series, &rows, column, base),
                allowed,
            );
            seen += 1;
        } else if let Some(id) = name.strip_suffix("_generator_omegaPu") {
            let series = format!("{id}.omega");
            assert_within(name, differences(ours, &series, &rows, column, 1.0), speed);
            seen += 1;
        }
    }
    seen
}

/// IEEE 30's six machines. Its curves are in kV, and the machine at bus 2 starts
/// at its reactive limit, below the voltage it aims for.
#[test]
fn ieee_30_follows_dynawo_through_a_fault() {
    let case = "ieee30_fault";
    let ran = simulated(case, "IEEE30", "B2", IMPEDANCE, 5.0);
    let allowed = ([5e-4, 1e-3, 1.5e-3, 1e-3], [5e-5, 5e-5, 2e-4, 3e-4]);
    assert_eq!(ran.1.len(), 30);
    assert_eq!(compare(case, &ran, (5.0, 132.0), allowed, None), 3 + 3);
}

/// IEEE 57's seven machines, with the voltages at them. Its faulted bus is the
/// one that differs most once the fault is cleared.
#[test]
fn ieee_57_follows_dynawo_through_a_fault() {
    let (case, bus) = ("ieee57/fault", "_GLEN__12_TN");
    let ran = simulated(case, "IEEE57", bus, IMPEDANCE, 5.0);
    let allowed = ([1e-4, 1e-3, 2e-3, 2e-3], [5e-6, 1e-5, 5e-4, 5e-4]);
    assert_eq!(ran.1.len(), 57);
    assert_eq!(compare(case, &ran, (5.0, 1.0), allowed, Some(bus)), 7 + 7);
}

/// IEEE 118's 54 machines, with the voltages at the first fifteen buses and the
/// speed of one machine.
#[test]
fn ieee_118_follows_dynawo_through_a_fault() {
    let case = "ieee118_fault";
    let ran = simulated(case, "IEEE118", "B19", IMPEDANCE, 4.0);
    let allowed = ([5e-5, 1e-3, 3e-4, 4e-4], [5e-6, 5e-6, 5e-5, 1e-4]);
    assert_eq!(ran.1.len(), 118);
    assert_eq!(compare(case, &ran, (4.0, 138.0), allowed, None), 15 + 1);
}

/// The machine at bus 12 gone with its 310 MW, which leaves its bus 0.1 pu
/// lower. No load has a model here, so each follows the voltage by the
/// exponents in Dynawo's network parameters: as constant impedances they leave
/// that bus 3.8e-3 pu off. The speeds settle where the governors' gains put
/// them, one of which states another rating than its turbine's.
#[test]
fn ieee_57_follows_dynawo_through_a_machine_trip() {
    let case = "ieee57/machine_trip";
    let ran = run(case, "IEEE57", 10.0, |_, machines| {
        let unit = at(machines, "GEN___12_SM");
        vec![Event::new(FAULT, EventKind::UnitTrip { unit })]
    });
    let allowed = ([1e-4, 1e-3, 1e-3, 1e-3], [5e-6, 2e-4, 2e-4, 2e-4]);
    assert_eq!(compare(case, &ran, (10.0, 1.0), allowed, None), 7 + 7);
}

/// A line opened at one end. Dynawo leaves it energised from the other, where
/// its charging stays: as an admittance, what its near half has and what the far
/// half has behind the line's impedance.
#[test]
fn ieee_57_follows_dynawo_through_a_line_trip() {
    let case = "ieee57/line_trip";
    let ran = run(case, "IEEE57", 10.0, |network, _| {
        let branch = at(&network.branch_ids, "_BEAV___6-CLIN___8-1_AC");
        let bus = at(&network.bus_ids, "_CLIN___8_TN");
        // Ohms and siemens as in the file, on 69 kV and 100 MVA.
        let base = 69.0f64.powi(2) / 100.0;
        let z = Complex::new(1.61398, 8.23653) / base;
        let half = Complex::new(0.0, 4.93594e-4) * base;
        let y = half + (z + half.inv()).inv();
        vec![
            Event::new(FAULT, EventKind::BranchTrip { branch }),
            Event::new(FAULT, EventKind::BusFault { bus, y }),
        ]
    });
    let allowed = ([1e-4, 3e-4, 3e-4, 5e-4], [5e-6, 5e-5, 5e-5, 1e-4]);
    assert_eq!(compare(case, &ran, (10.0, 1.0), allowed, None), 7 + 7);
}

/// The load at bus 9 doubled.
#[test]
fn ieee_57_follows_dynawo_through_a_load_step() {
    let case = "ieee57/load_step";
    let ran = run(case, "IEEE57", 10.0, |network, _| {
        let bus = at(&network.bus_ids, "_SALT___9_TN");
        let ds = -Complex::new(1.21, 0.26);
        vec![Event::new(FAULT, EventKind::LoadStep { bus, ds })]
    });
    let allowed = ([1e-4, 5e-4, 5e-4, 5e-4], [5e-6, 1e-4, 1e-4, 2e-4]);
    assert_eq!(compare(case, &ran, (10.0, 1.0), allowed, None), 7 + 7);
}

/// IEEE 14 through CGMES: the same fault and curves as for Dynawo's own files above, read from a
/// model with a DY profile (benchmark-grids' `cgmes-dynamics`).
///
/// CGMES states some of it otherwise. The controls have a lag of 1 ms, salient poles no
/// saturation on the q axis, the step-up transformers are branches, and a capacitor gives the
/// reactive power of the one load that does.
#[cfg(feature = "cgmes")]
#[test]
fn ieee_14_through_cgmes_follows_dynawo_through_a_fault() {
    use gridoxide::cgmes::dynamics::{CgmesDynamicsOptions, cgmes_to_dynamics};
    use gridoxide::cgmes::{cgmes_to_network, load_profiles};
    use gridoxide::dynamics::json::{AvrSpec, GovSpec, MachineSpec};

    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/benchmark-grids/cgmes-dynamics/ieee14");
    let files = ["EQ", "SSH", "TP", "DY"].map(|p| dir.join(format!("ieee14_{p}.xml")));
    let ds = load_profiles(&files.each_ref().map(|f| f.as_path())).expect("decodes");
    let name = |mrid: &str| ds.entries[mrid].get_str("IdentifiedObject.name").unwrap();
    let net = cgmes_to_network(&ds, 100e6).expect("converts");
    let solved = gridoxide::run_power_flow(
        net.buses.clone(),
        &net.lines,
        &net.transformers,
        &net.shunts,
        gridoxide::TapData::none(),
        gridoxide::PowerFlowOptions::default(),
    );
    let options = CgmesDynamicsOptions {
        speed_voltages: true,
        ..Default::default()
    };
    let mut dynamics = cgmes_to_dynamics(&ds, &net, &solved.buses, &options).expect("builds");
    assert_eq!(dynamics.report, Default::default());
    let count =
        |of: fn(&MachineSpec) -> bool| (dynamics.machines.iter()).filter(|m| of(&m.model)).count();
    assert_eq!(count(|m| matches!(m, MachineSpec::GenRoundSaturated(_))), 3);
    assert_eq!(
        count(|m| matches!(m, MachineSpec::GenSalientSaturated(_))),
        1
    );
    assert_eq!(count(|m| matches!(m, MachineSpec::GenSalient(_))), 1);
    for m in &dynamics.machines {
        assert!(matches!(m.avr, Some(AvrSpec::Sexs(_))), "{m:?}");
        assert!(matches!(m.gov, Some(GovSpec::Tgov1(_))), "{m:?}");
    }
    assert!(dynamics.system.max_derivative() < 1e-9);

    // Under the names of Dynawo's recording: `_BUS____2_TN` is `Bus 2` here.
    let dynawo = |mrid: &str, end: &str| {
        let (kind, number) = name(mrid).split_once(' ').unwrap();
        format!("{}{number:_>5}_{end}", kind.to_uppercase())
    };
    let labels: Vec<String> = (net.bus_ids.iter())
        .map(|id| format!("_{}", dynawo(id, "TN")))
        .collect();
    let bus = at(&labels, "_BUS____2_TN");
    let case = "ieee14_fault";
    let end = recorded(case).1.last().unwrap()[0];
    let mut report = run_dynamics(
        &mut dynamics.system,
        &DynamicsOptions {
            end_time: end,
            step: 0.002,
            events: vec![
                Event::new(
                    FAULT,
                    EventKind::BusFault {
                        bus,
                        y: REACTANCE.inv(),
                    },
                ),
                Event::new(CLEARED, EventKind::ClearFault { bus }),
            ],
            ..Default::default()
        },
    );
    assert_eq!(report.status, DynamicsStatus::Completed);
    for series in &mut report.trajectory.names {
        if let Some((mrid, state)) = series.split_once('.')
            && ds.entries.contains_key(mrid)
        {
            *series = format!("{}.{state}", dynawo(mrid, "SM"));
        }
    }
    let allowed = ([4e-4, 6e-4, 1.2e-3, 1.5e-3], [5e-6, 1e-5, 5e-4, 1e-3]);
    let ran = (report.trajectory, labels);
    assert_eq!(compare(case, &ran, (end, 1.0), allowed, None), 14 + 5);
}
