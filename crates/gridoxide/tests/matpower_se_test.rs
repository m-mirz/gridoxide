//! State estimation on a MATPOWER case read directly.
//!
//! The measurements are taken at a solved state with MATPOWER's own formulas
//! (`makeYbus`, `makeSbus`, and the branch admittances behind `PF`/`QF` and
//! `PT`/`QT`), rebuilt here from the raw matrices and sharing nothing with
//! gridoxide but the parser. Noise-free and complete, they determine that
//! state exactly, so an estimate that places a measurement wrongly (a bus, a
//! branch row, an end, a sign, a unit) misses it.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use num_complex::Complex;

use gridoxide::matpower::{self, MatpowerCase, add_measurements};
use gridoxide::measurement_file::{FileMeasurement, Kind, Place};
use gridoxide::model::{EstimationNetwork, EstimationOptions, Model, PowerFlow, StateEstimation};
use gridoxide::powerflow::PowerFlowOptions;
use gridoxide::se::nr::{SeOptions, SeStatus, estimate, estimate_from_starts, linear_start};

pub(crate) fn case_path(name: &str) -> Option<PathBuf> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/benchmark-grids/matpower")
        .join(format!("{name}.m"));
    if path.exists() {
        Some(path)
    } else {
        eprintln!(
            "skipping: {} not found — run `git submodule update --init testdata/benchmark-grids`",
            path.display()
        );
        None
    }
}

/// A case, its model and the state it solves to.
pub(crate) struct Solved {
    pub(crate) case: MatpowerCase,
    pub(crate) model: Model,
    pub(crate) truth: PowerFlow<f64>,
}

pub(crate) fn solved(name: &str) -> Option<Solved> {
    let path = case_path(name)?;
    let case = matpower::parse(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let model = gridoxide::load::model(&[path], &Default::default()).unwrap();
    let options = PowerFlowOptions {
        tol: 1e-10,
        max_iter: 30,
        ..Default::default()
    };
    let truth = model.power_flow(options).unwrap();
    assert!(truth.converged, "{name}");
    Some(Solved { case, model, truth })
}

/// |V| and the injection at every energized bus, and the flow at both ends of
/// every branch in service, at the solved state.
pub(crate) fn measurements_at(Solved { case, truth, .. }: &Solved) -> Vec<FileMeasurement> {
    let base = case.base_mva;
    let index: HashMap<u64, usize> = case
        .bus
        .iter()
        .enumerate()
        .map(|(i, b)| (b[0] as u64, i))
        .collect();
    let v: Vec<Option<Complex<f64>>> = (case.bus.iter())
        .map(|b| truth.voltages.get(&format!("bus {}", b[0] as u64)))
        .map(|v| v.map(|v| Complex::from_polar(v.pu, v.angle.to_radians())))
        .collect();
    let measure = |kind, at, value: f64| FileMeasurement {
        kind,
        at,
        value,
        sigma: 1e-3 + 1e-2 * value.abs(),
    };

    let mut current = vec![Complex::new(0.0, 0.0); v.len()];
    let mut out = Vec::new();
    for (row, br) in case.branch.iter().enumerate() {
        let (f, t) = (index[&(br[0] as u64)], index[&(br[1] as u64)]);
        let (Some(vf), Some(vt)) = (v[f], v[t]) else {
            continue;
        };
        if br[10] == 0.0 {
            continue;
        }
        let ys = Complex::new(1.0, 0.0) / Complex::new(br[2], br[3]);
        let ratio = if br[8] == 0.0 { 1.0 } else { br[8] };
        let tap = Complex::from_polar(ratio, br[9].to_radians());
        let ytt = ys + Complex::new(0.0, br[4] / 2.0);
        let i_from = ytt / (ratio * ratio) * vf - ys / tap.conj() * vt;
        let i_to = -ys / tap * vf + ytt * vt;
        current[f] += i_from;
        current[t] += i_to;
        let (s_from, s_to) = (vf * i_from.conj() * base, vt * i_to.conj() * base);
        let row = || Place::BranchRow {
            row: row as u64,
            from_bus: None,
            to_bus: None,
        };
        out.push(measure(Kind::PFrom, row(), s_from.re));
        out.push(measure(Kind::QFrom, row(), s_from.im));
        out.push(measure(Kind::PTo, row(), s_to.re));
        out.push(measure(Kind::QTo, row(), s_to.im));
    }
    for (i, b) in case.bus.iter().enumerate() {
        let Some(v) = v[i] else { continue };
        // The shunt is part of the network: its current is in the bus's
        // total, and the injection is what remains, generation less load.
        current[i] += Complex::new(b[4], b[5]) / base * v;
        let s = v * current[i].conj() * base;
        let at = || Place::Bus(b[0] as u64);
        out.push(measure(Kind::Vm, at(), v.norm()));
        out.push(measure(Kind::PInj, at(), s.re));
        out.push(measure(Kind::QInj, at(), s.im));
    }
    out
}

/// What is estimated is the solved state, up to one turn of all angles. Returns how many nodes.
pub(crate) fn assert_state(
    what: &str,
    got: &StateEstimation<f64>,
    truth: &PowerFlow<f64>,
    tolerance: f64,
) -> usize {
    assert_eq!(got.status, SeStatus::Converged, "{what}");
    assert!(got.objective < 1e-9, "{what}: {:.3e}", got.objective);
    let mut turn = None;
    for (id, v) in got.voltages.iter() {
        let t = truth.voltages.get(id).unwrap();
        assert!((v.pu - t.pu).abs() < tolerance, "{what} {id}: {v:?}, {t:?}");
        let off = (v.angle - t.angle).to_radians();
        let off = off - *turn.get_or_insert(off);
        assert!(off.sin().abs() < tolerance, "{what} {id}: {v:?}, {t:?}");
    }
    got.voltages.len()
}

/// Plain bus-branch cases, PEGASE's phase shifters, and case3120sp's
/// transformers with line charging and branches of negative impedance: the
/// losses a conversion to PGM would bring.
#[test]
fn estimates_the_state_the_measurements_were_taken_at() {
    for name in ["case14", "case300", "case1354pegase", "case3120sp"] {
        let Some(mut c) = solved(name) else {
            return;
        };
        let meters = measurements_at(&c);
        add_measurements(&mut c.model, &meters).unwrap();
        assert_eq!(c.model.measurements.len(), meters.len());
        let got = c.model.state_estimation(&Default::default()).unwrap();
        assert!(got.unused.is_empty(), "{name}: {:?}", got.unused);
        let nodes = assert_state(name, &got, &c.truth, 1e-7);
        assert_eq!(nodes, c.truth.voltages.len(), "{name}");
    }
}

/// A measurement that names nothing in the case, or that belongs to a CGMES model, is refused by
/// name rather than dropped.
#[test]
fn a_measurement_on_nothing_is_refused() {
    let Some(c) = solved("case14") else {
        return;
    };
    let one = |kind, at| {
        let m = FileMeasurement {
            kind,
            at,
            value: 1.0,
            sigma: 0.01,
        };
        let mut model = c.model.clone();
        let error = add_measurements(&mut model, &[m]).unwrap_err().to_string();
        assert!(model.measurements.is_empty());
        error
    };
    let row = |row, from_bus, to_bus| Place::BranchRow {
        row,
        from_bus,
        to_bus,
    };
    assert!(one(Kind::Vm, Place::Bus(99)).contains("no bus 99"));
    assert!(one(Kind::PFrom, row(99, None, None)).contains("mpc.branch has 20 rows"));
    let shifted = one(Kind::PFrom, row(1, Some(1), Some(2)));
    assert!(
        shifted.contains("says branch row 1 has to_bus 2"),
        "{shifted}"
    );
    assert!(one(Kind::Vm, Place::Node("_n".into())).contains("bus and branch_row"));
    assert!(one(Kind::PFlow, Place::Terminal("_t".into())).contains("bus and branch_row"));
}

/// What the meters of every second bus and every third branch read, and one voltage.
fn scarce(c: &Solved) -> Vec<FileMeasurement> {
    let reference = c.case.bus.iter().find(|b| b[1] == 3.0).unwrap()[0] as u64;
    let mut buses = 0;
    let mut out = measurements_at(c);
    out.retain(|m| match (m.kind, &m.at) {
        (Kind::Vm, at) => {
            buses += 1;
            *at == Place::Bus(reference)
        }
        (Kind::PInj | Kind::QInj, _) => buses % 2 == 1,
        (Kind::PFrom | Kind::QFrom, Place::BranchRow { row, .. }) => row % 3 == 0,
        _ => false,
    });
    out
}

/// The network, start and estimator an estimate leaves for the next one must not show in it,
/// whatever changed since: the readings, the meters, the options or the grid.
#[test]
fn what_is_kept_of_the_last_estimate_does_not_show() {
    use gridoxide::model::Reading;

    let Some(mut c) = solved("case118") else {
        return;
    };
    let meters = measurements_at(&c);
    add_measurements(&mut c.model, &meters).unwrap();
    let mut model = c.model;
    // A copy makes its own.
    let check = |model: &Model, options: &EstimationOptions, what: &str| {
        for _ in 0..2 {
            let kept = model.state_estimation(options).unwrap();
            let first = model.clone().state_estimation(options).unwrap();
            assert_eq!(kept.status, SeStatus::Converged, "{what}");
            assert_eq!(first.status, SeStatus::Converged, "{what}");
            assert_eq!(kept.iterations, first.iterations, "{what}");
            assert_eq!(kept.voltages.ids(), first.voltages.ids(), "{what}");
            for ((id, a), (_, b)) in kept.voltages.iter().zip(first.voltages.iter()) {
                assert!((a.pu - b.pu).abs() < 1e-9, "{what} {id}: {a:?}, {b:?}");
                assert!((a.angle - b.angle).abs() < 1e-7, "{what} {id}");
            }
            assert_eq!(kept.residuals.len(), first.residuals.len(), "{what}");
            let [a, b] = [&kept, &first].map(|e| e.chi_squared.unwrap());
            assert_eq!(a.degrees_of_freedom, b.degrees_of_freedom, "{what}");
            let suspects = |e: &StateEstimation<f64>| {
                (e.residuals.iter().filter(|r| r.normalized.is_some())).count()
            };
            assert_eq!(suspects(&kept), suspects(&first), "{what}");
        }
    };
    let of = EstimationOptions::default();
    check(&model, &of, "nothing");
    let of_power: Vec<String> = (model.measurements.iter())
        .filter(|(_, m)| m.p.is_some())
        .map(|(id, _)| id.to_string())
        .collect();
    for (k, id) in of_power.iter().enumerate() {
        let m = model.measurements.get_mut(id).unwrap();
        if let Some(Reading::One(p)) = &mut m.p {
            *p += if k % 2 == 0 { 0.5 } else { -0.5 };
        }
    }
    check(&model, &of, "the readings");
    for id in of_power.iter().step_by(7) {
        model.measurements.remove(id);
    }
    check(&model, &of, "fewer meters");
    let without = EstimationOptions {
        zero_injection: false,
        suspects: 0,
        ..of
    };
    check(&model, &without, "no zero injections, no suspects");
    check(&model, &of, "and back");
    let mut iterative = of;
    iterative.solver.method = gridoxide::se::nr::SeMethod::IterativeLinear;
    iterative.solver.max_iter = 100;
    check(&model, &iterative, "the other method");
    model.lines.get_mut("branch 3").unwrap().x *= 1.01;
    check(&model, &of, "an impedance");
    model.loads.get_mut("load 59").unwrap().p = 50.0.into();
    check(&model, &of, "a load, which only moves the start");
}

/// With too few meters to determine the whole state, what they do determine is estimated alone and
/// comes out exact; with every meter, nothing is set aside.
#[test]
fn estimates_the_part_scarce_meters_determine() {
    for name in [
        "case14",
        "case118",
        "case300",
        "case1354pegase",
        "case9241pegase",
    ] {
        let Some(mut c) = solved(name) else {
            return;
        };
        let without = c.model.clone();
        let largest = name == "case9241pegase";
        let options = EstimationOptions {
            partial: true,
            // With them these meters determine twice as many of the largest case's buses, but neither
            // start is close enough for Gauss-Newton.
            zero_injection: !largest,
            ..Default::default()
        };
        // Once more would be slow without optimization.
        if !largest {
            let every = measurements_at(&c);
            add_measurements(&mut c.model, &every).unwrap();
            let got = c.model.state_estimation(&options).unwrap();
            assert!(
                got.undetermined.is_empty(),
                "{name}: {:?}",
                got.undetermined
            );
            assert!(got.unused.is_empty(), "{name}: {:?}", got.unused);
        }
        let meters = scarce(&c);
        c.model = without;
        add_measurements(&mut c.model, &meters).unwrap();
        let got = c.model.state_estimation(&options).unwrap();
        assert!(
            !got.undetermined.is_empty() && !got.unused.is_empty(),
            "{name}"
        );
        let nodes = assert_state(name, &got, &c.truth, 1e-6);
        assert!(nodes > 0, "{name}");
        assert_eq!(
            nodes + got.undetermined.len(),
            c.truth.voltages.len(),
            "{name}"
        );
    }
}

/// The start the measurements fit best is not always one Gauss-Newton converges from: on the part
/// of case9241pegase a scarce, noisy set determines, the linear solve fits best and stalls, and
/// the DC state converges, to the objective a start at the solved state reaches. Ignored: too
/// slow unoptimized; `cargo test --release --features matpower --test all -- --ignored starts`.
#[test]
#[ignore]
fn another_start_converges_where_the_best_fit_stalls() {
    use gridoxide::se::constraints::Constraints;
    use gridoxide::se::jacobian::StateLayout;
    use gridoxide::se::observability::observable_part;

    let Some(mut c) = solved("case9241pegase") else {
        return;
    };
    // Sigmas of 0.005 p.u. and of 1 MW or Mvar, and seeded noise of one sigma.
    let mut seed = 1u64;
    let mut normal = move || {
        let mut uniform = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let (a, b) = (uniform(), uniform());
        (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
    };
    let mut meters = scarce(&c);
    for m in &mut meters {
        m.sigma = if m.kind == Kind::Vm { 0.005 } else { 1.0 };
        m.value += m.sigma * normal();
    }
    add_measurements(&mut c.model, &meters).unwrap();
    // The measurements stay on their own buses, as the solved state is by bus number.
    let mut net = EstimationNetwork::balanced(&c.model, false).unwrap();
    let rows = net.rows(&c.model).unwrap().rows;
    let part = observable_part(
        &rows,
        &net.buses,
        &net.network,
        &StateLayout::new(&net.buses, &rows, &net.network),
        &Constraints::new(&net.network),
    );
    let kept = part.measurements(&rows);
    part.restrict(&mut net.network);
    let options = SeOptions::default();

    let mut best_fit = net.buses.clone();
    linear_start(&mut best_fit, &net.network, &kept);
    let stalled = estimate(&kept, &mut best_fit, &net.network, &options);
    assert_ne!(
        stalled.status,
        SeStatus::Converged,
        "the case no longer needs another start"
    );

    let mut buses = net.buses.clone();
    let report = estimate_from_starts(&kept, &mut buses, &net.network, &options);
    assert_eq!(report.status, SeStatus::Converged, "{report:?}");

    let mut at_truth = net.buses.clone();
    for (id, bus) in c.model.nodes.ids().iter().zip(&net.topology.bus_of_node) {
        if let (Some(v), Some(bus)) = (c.truth.voltages.get(id), bus) {
            at_truth[*bus].voltage_mag = v.pu;
            at_truth[*bus].voltage_ang = v.angle.to_radians();
        }
    }
    let from_truth = estimate(&kept, &mut at_truth, &net.network, &options);
    assert_eq!(from_truth.status, SeStatus::Converged);
    assert!(
        (report.objective - from_truth.objective).abs() < 1e-6 * from_truth.objective.max(1.0),
        "{} against {} from the solved state",
        report.objective,
        from_truth.objective
    );
}
