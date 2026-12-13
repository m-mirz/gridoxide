//! State estimation on a MATPOWER case read directly (`matpower::se_case`).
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

use gridoxide::matpower::{self, CaseMeasurement, MatpowerCase, MeasuredQuantity as Q};
use gridoxide::se::constraints::Constraints;
use gridoxide::se::jacobian::StateLayout;
use gridoxide::se::nr::{SeOptions, SeStatus, estimate, estimate_from_starts, linear_start};
use gridoxide::se::observability::{Quantity, observable_part};
use gridoxide::solver::SolveStatus;
use gridoxide::{PowerFlowInit, PowerFlowOptions, TapData, run_power_flow};

pub(crate) fn case_path(name: &str) -> Option<PathBuf> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/benchmark-grids/matpower")
        .join(format!("{name}.m"));
    if path.exists() {
        Some(path)
    } else {
        eprintln!(
            "skipping: {} not found — run `git submodule update --init tests/data/benchmark-grids`",
            path.display()
        );
        None
    }
}

/// |V| and the injection at every energized bus, and the flow at both ends of
/// every branch in service, at the state `v` (one per row of `mpc.bus`).
pub(crate) fn measurements_at(case: &MatpowerCase, v: &[Complex<f64>]) -> Vec<CaseMeasurement> {
    let base = case.base_mva;
    let index: HashMap<u64, usize> = case
        .bus
        .iter()
        .enumerate()
        .map(|(i, b)| (b[0] as u64, i))
        .collect();
    let live: Vec<bool> = case.bus.iter().map(|b| b[1] != 4.0).collect();
    let measure = |quantity, at, value: f64| CaseMeasurement {
        quantity,
        at,
        value,
        sigma: 1e-3 + 1e-2 * value.abs(),
    };

    let mut current = vec![Complex::new(0.0, 0.0); v.len()];
    let mut out = Vec::new();
    for (row, br) in case.branch.iter().enumerate() {
        let (f, t) = (index[&(br[0] as u64)], index[&(br[1] as u64)]);
        if br[10] == 0.0 || !live[f] || !live[t] {
            continue;
        }
        let ys = Complex::new(1.0, 0.0) / Complex::new(br[2], br[3]);
        let ratio = if br[8] == 0.0 { 1.0 } else { br[8] };
        let tap = Complex::from_polar(ratio, br[9].to_radians());
        let ytt = ys + Complex::new(0.0, br[4] / 2.0);
        let i_from = ytt / (ratio * ratio) * v[f] - ys / tap.conj() * v[t];
        let i_to = -ys / tap * v[f] + ytt * v[t];
        current[f] += i_from;
        current[t] += i_to;
        let (s_from, s_to) = (v[f] * i_from.conj() * base, v[t] * i_to.conj() * base);
        let row = row as u64;
        out.push(measure(Q::ActiveFlowFrom, row, s_from.re));
        out.push(measure(Q::ReactiveFlowFrom, row, s_from.im));
        out.push(measure(Q::ActiveFlowTo, row, s_to.re));
        out.push(measure(Q::ReactiveFlowTo, row, s_to.im));
    }
    for (i, b) in case.bus.iter().enumerate() {
        if !live[i] {
            continue;
        }
        // The shunt is part of the network: its current is in the bus's
        // total, and the injection is what remains, generation less load.
        current[i] += Complex::new(b[4], b[5]) / base * v[i];
        let s = v[i] * current[i].conj() * base;
        let number = b[0] as u64;
        out.push(measure(Q::VoltageMagnitude, number, v[i].norm()));
        out.push(measure(Q::ActiveInjection, number, s.re));
        out.push(measure(Q::ReactiveInjection, number, s.im));
    }
    out
}

/// Plain bus-branch cases, PEGASE's phase shifters, and case3120sp's
/// transformers with line charging and branches of negative impedance: the
/// losses a conversion to PGM would bring.
#[test]
fn estimates_the_state_the_measurements_were_taken_at() {
    for name in ["case14", "case300", "case1354pegase", "case3120sp"] {
        let Some(path) = case_path(name) else {
            return;
        };
        let case = matpower::parse(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let net = matpower::read(&path).unwrap();
        let solved = run_power_flow(
            net.buses.clone(),
            &net.lines,
            &net.transformers,
            &net.shunts,
            TapData::none(),
            PowerFlowOptions {
                init: PowerFlowInit::Flat,
                tol: 1e-10,
                max_iter: 30,
                ..Default::default()
            },
        );
        assert_eq!(solved.stats.status, SolveStatus::Converged, "{name}");
        let truth: Vec<Complex<f64>> = solved
            .buses
            .iter()
            .map(|b| Complex::from_polar(b.voltage_mag, b.voltage_ang))
            .collect();

        let se = matpower::se_case(&net, &measurements_at(&case, &truth)).unwrap();
        let mut buses = se.buses.clone();
        linear_start(&mut buses, &se.network, &se.measurements);
        let report = estimate(
            &se.measurements,
            &mut buses,
            &se.network,
            &SeOptions::default(),
        );
        assert_eq!(report.status, SeStatus::Converged, "{name}: {report:?}");
        assert!(
            report.objective < 1e-9,
            "{name}: objective {:.3e}",
            report.objective
        );

        let reference = se.network.reference_bus(&buses);
        let shift = buses[reference].voltage_ang - truth[reference].arg();
        for (i, (b, t)) in buses.iter().zip(&truth).enumerate() {
            if !se.network.energized[i] {
                continue;
            }
            assert!(
                (b.voltage_mag - t.norm()).abs() < 1e-7,
                "{name} bus {}: |V| {} estimated, {} true",
                net.bus_numbers[i],
                b.voltage_mag,
                t.norm()
            );
            assert!(
                (b.voltage_ang - shift - t.arg()).abs() < 1e-7,
                "{name} bus {}: angle {} estimated, {} true",
                net.bus_numbers[i],
                b.voltage_ang - shift,
                t.arg()
            );
        }
    }
}

/// A measurement that names nothing in the solved network is refused, by
/// name, rather than dropped.
#[test]
fn a_measurement_on_nothing_is_refused() {
    let Some(path) = case_path("case14") else {
        return;
    };
    let net = matpower::read(&path).unwrap();
    let one = |quantity, at, sigma| {
        let m = CaseMeasurement {
            quantity,
            at,
            value: 1.0,
            sigma,
        };
        matpower::se_case(&net, &[m])
            .map(|_| ())
            .unwrap_err()
            .to_string()
    };
    assert!(one(Q::VoltageMagnitude, 99, 0.01).contains("does not define"));
    assert!(one(Q::ActiveFlowFrom, 20, 0.01).contains("no such branch in service"));
    assert!(one(Q::ActiveInjection, 2, 0.0).contains("positive sigma"));
    assert!(
        matpower::se_case(&net, &[])
            .map(|_| ())
            .unwrap_err()
            .to_string()
            .contains("no measurements")
    );
}

/// Too few meters to determine the whole state: |V| at the reference, the
/// injection at every other bus, the from-end flow of every third branch. The
/// observable part is estimated alone and comes out exact wherever it says the
/// state is determined; with every meter, nothing is set aside. Before, only
/// `analyze` said what was undetermined, one bus per dependent group, and the
/// rest of each group was drawn as estimated: case14's bus 11 19 % off, case118
/// not converging, case300 and case1354 singular.
#[test]
fn estimates_the_part_scarce_meters_determine() {
    for name in [
        "case14",
        "case118",
        "case300",
        "case1354pegase",
        "case9241pegase",
    ] {
        let Some(path) = case_path(name) else {
            return;
        };
        let case = matpower::parse(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let net = matpower::read(&path).unwrap();
        let solved = run_power_flow(
            net.buses.clone(),
            &net.lines,
            &net.transformers,
            &net.shunts,
            TapData::none(),
            PowerFlowOptions {
                init: PowerFlowInit::Flat,
                tol: 1e-10,
                max_iter: 30,
                ..Default::default()
            },
        );
        let truth: Vec<Complex<f64>> = solved
            .buses
            .iter()
            .map(|b| Complex::from_polar(b.voltage_mag, b.voltage_ang))
            .collect();
        // Every meter: nothing is set aside.
        let full = matpower::se_case(&net, &measurements_at(&case, &truth)).unwrap();
        let everything = observable_part(
            &full.measurements,
            &full.buses,
            &full.network,
            &StateLayout::new(&full.buses, &full.measurements, &full.network),
            &Constraints::new(&full.network),
        );
        assert!(
            everything.undetermined.is_empty(),
            "{name}: {:?}",
            everything.undetermined
        );
        assert!(everything.kept.iter().all(|&k| k), "{name}");

        let reference_number = case.bus.iter().find(|b| b[1] == 3.0).unwrap()[0] as u64;
        let mut injections = 0;
        let scarce: Vec<CaseMeasurement> = measurements_at(&case, &truth)
            .into_iter()
            .filter(|m| match m.quantity {
                Q::VoltageMagnitude => m.at == reference_number,
                Q::ActiveInjection => {
                    injections += 1;
                    injections % 2 == 1
                }
                Q::ReactiveInjection => injections % 2 == 1,
                Q::ActiveFlowFrom | Q::ReactiveFlowFrom => m.at % 3 == 0,
                Q::ActiveFlowTo | Q::ReactiveFlowTo => false,
            })
            .collect();

        let mut se = matpower::se_case(&net, &scarce).unwrap();
        let layout = StateLayout::new(&se.buses, &se.measurements, &se.network);
        let part = observable_part(
            &se.measurements,
            &se.buses,
            &se.network,
            &layout,
            &Constraints::new(&se.network),
        );
        assert!(
            !part.undetermined.is_empty(),
            "{name}: scarce, yet all determined"
        );
        let kept = part.measurements(&se.measurements);
        assert!(kept.len() < se.measurements.len(), "{name}");
        part.restrict(&mut se.network);

        let mut buses = se.buses.clone();
        let report = estimate_from_starts(&kept, &mut buses, &se.network, &SeOptions::default());
        assert_eq!(report.status, SeStatus::Converged, "{name}: {report:?}");

        let mut angle = vec![true; buses.len()];
        let mut magnitude = vec![true; buses.len()];
        for u in &part.undetermined {
            match u.quantity {
                Quantity::Angle => angle[u.bus] = false,
                Quantity::Magnitude => magnitude[u.bus] = false,
            }
        }
        let reference = se.network.reference_bus(&buses);
        let shift = buses[reference].voltage_ang - truth[reference].arg();
        let mut determined = 0;
        for (i, (b, t)) in buses.iter().zip(&truth).enumerate() {
            if !se.network.energized[i] {
                continue;
            }
            if magnitude[i] {
                assert!(
                    (b.voltage_mag - t.norm()).abs() < 1e-6,
                    "{name} bus {}: |V| {} estimated, {} true",
                    net.bus_numbers[i],
                    b.voltage_mag,
                    t.norm()
                );
            }
            if angle[i] {
                assert!(
                    (b.voltage_ang - shift - t.arg()).abs() < 1e-6,
                    "{name} bus {}: angle {} estimated, {} true",
                    net.bus_numbers[i],
                    b.voltage_ang - shift,
                    t.arg()
                );
            }
            if angle[i] && magnitude[i] {
                determined += 1;
            }
        }
        assert!(determined > 0, "{name}");
    }
}

/// The start the measurements fit best is not always one Gauss-Newton converges from: on the part
/// of case9241pegase a scarce, noisy set determines, the linear solve fits best and stalls, and
/// the DC state converges, to the objective a start at the solved state reaches. Ignored: too
/// slow unoptimized; `cargo test --release --features matpower --test all -- --ignored starts`.
#[test]
#[ignore]
fn another_start_converges_where_the_best_fit_stalls() {
    let name = "case9241pegase";
    let Some(path) = case_path(name) else {
        return;
    };
    let case = matpower::parse(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let net = matpower::read(&path).unwrap();
    let solved = run_power_flow(
        net.buses.clone(),
        &net.lines,
        &net.transformers,
        &net.shunts,
        TapData::none(),
        PowerFlowOptions {
            init: PowerFlowInit::Flat,
            tol: 1e-10,
            max_iter: 30,
            ..Default::default()
        },
    );
    let truth: Vec<Complex<f64>> = solved
        .buses
        .iter()
        .map(|b| Complex::from_polar(b.voltage_mag, b.voltage_ang))
        .collect();
    let reference_number = case.bus.iter().find(|b| b[1] == 3.0).unwrap()[0] as u64;
    // Sparlectra's sigmas (0.005 p.u., 1 MW or Mvar) and seeded noise of one sigma.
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
    let mut bus_rank = 0;
    let scarce: Vec<CaseMeasurement> = measurements_at(&case, &truth)
        .into_iter()
        .filter(|m| match m.quantity {
            Q::VoltageMagnitude => {
                bus_rank += 1;
                m.at == reference_number
            }
            Q::ActiveInjection | Q::ReactiveInjection => bus_rank % 2 == 1,
            Q::ActiveFlowFrom | Q::ReactiveFlowFrom => m.at % 3 == 0,
            Q::ActiveFlowTo | Q::ReactiveFlowTo => false,
        })
        .map(|mut m| {
            m.sigma = if m.quantity == Q::VoltageMagnitude {
                0.005
            } else {
                1.0
            };
            m.value += m.sigma * normal();
            m
        })
        .collect();
    let mut se = matpower::se_case(&net, &scarce).unwrap();
    let layout = StateLayout::new(&se.buses, &se.measurements, &se.network);
    let part = observable_part(
        &se.measurements,
        &se.buses,
        &se.network,
        &layout,
        &Constraints::new(&se.network),
    );
    let kept = part.measurements(&se.measurements);
    part.restrict(&mut se.network);

    let mut best_fit = se.buses.clone();
    linear_start(&mut best_fit, &se.network, &kept);
    let stalled = estimate(&kept, &mut best_fit, &se.network, &SeOptions::default());
    assert_ne!(
        stalled.status,
        SeStatus::Converged,
        "the case no longer needs another start"
    );

    let mut buses = se.buses.clone();
    let report = estimate_from_starts(&kept, &mut buses, &se.network, &SeOptions::default());
    assert_eq!(report.status, SeStatus::Converged, "{report:?}");

    let mut at_truth = se.buses.clone();
    for (b, t) in at_truth.iter_mut().zip(&truth) {
        b.voltage_mag = t.norm();
        b.voltage_ang = t.arg();
    }
    let from_truth = estimate(&kept, &mut at_truth, &se.network, &SeOptions::default());
    assert_eq!(from_truth.status, SeStatus::Converged);
    assert!(
        (report.objective - from_truth.objective).abs() < 1e-6 * from_truth.objective.max(1.0),
        "{} against {} from the solved state",
        report.objective,
        from_truth.objective
    );
}
