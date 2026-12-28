//! `Model::state_estimation`: against power-grid-model's estimates, and on grids whose state is
//! known because the measurements were read off it.

mod common;

use std::path::{Path, PathBuf};

use num_complex::Complex;

use gridoxide::model::{
    EstimationNetwork, EstimationOptions, ExternalGrid, Flow, Line, Load, MeasuredAt, Measurement,
    Model, Node, PerPhase, Reading, Shunt, StateEstimation, Switch, Table, Transformer, Winding,
    ZeroSequence,
};
use gridoxide::pgm::model::to_model;
use gridoxide::powerflow::PowerFlowOptions;
use gridoxide::powerflow::solver::JacobianBackend;
use gridoxide::se::measurement::MeasurementKind;
use gridoxide::se::nr::{SeMethod, SeOptions, SeStatus, estimate, flat_start, linear_start};

const METHODS: [SeMethod; 2] = [SeMethod::NewtonRaphson, SeMethod::IterativeLinear];

fn dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/pgm/state_estimation")
        .join(name)
}

fn fixture(name: &str) -> Model {
    gridoxide::load::model(&[dir(name).join("input.json")], &Default::default()).unwrap()
}

fn with(method: SeMethod) -> EstimationOptions {
    EstimationOptions {
        solver: SeOptions {
            method,
            max_iter: 200,
            ..Default::default()
        },
        ..Default::default()
    }
}

/// Compares with a list of power-grid-model's nodes, and returns how many values it compared. Where
/// no voltage's angle is measured the angles are right up to a turn of all of them.
fn assert_nodes<T: PerPhase>(
    what: &str,
    got: &StateEstimation<T>,
    of: impl Fn(T) -> Vec<f64>,
    nodes: &serde_json::Value,
    tolerance: f64,
) -> usize {
    assert_eq!(got.status, SeStatus::Converged, "{what}");
    let values = |v: &serde_json::Value| match v {
        serde_json::Value::Array(v) => v.iter().filter_map(|v| v.as_f64()).collect(),
        v => v.as_f64().into_iter().collect::<Vec<f64>>(),
    };
    let referred = (got.residuals.iter()).any(|r| r.kind == MeasurementKind::VoltageAngle);
    let mut turn = referred.then_some(0.0);
    let mut compared = 0;
    for node in nodes.as_array().expect("node output") {
        let id = node["id"].as_u64().expect("an id").to_string();
        if node["energized"].as_u64() == Some(0) {
            assert!(got.voltages.get(&id).is_none(), "{what}: node {id}");
            continue;
        }
        let v = got.voltages.get(&id);
        let v = v.unwrap_or_else(|| panic!("{what}: node {id} has no voltage"));
        let (pu, kv, angle) = (of(v.pu), of(v.kv), of(v.angle));
        for (k, expected) in values(&node["u_pu"]).into_iter().enumerate() {
            let pu = pu[k];
            assert!(
                (pu - expected).abs() < tolerance,
                "{what}: node {id} {pu}, not {expected}"
            );
            compared += 1;
        }
        for (k, expected) in values(&node["u"]).into_iter().enumerate() {
            // Of a phase it is the voltage to earth.
            let volts = kv[k] * 1e3 / if T::PHASES == 3 { 3f64.sqrt() } else { 1.0 };
            let off = (volts - expected).abs();
            assert!(
                off < tolerance * expected.max(1.0),
                "{what}: node {id} {volts}, not {expected}"
            );
            compared += 1;
        }
        for (k, expected) in values(&node["u_angle"]).into_iter().enumerate() {
            let off = angle[k].to_radians() - expected;
            let off = off - *turn.get_or_insert(off);
            assert!(
                off.sin().abs() < tolerance,
                "{what}: the angle of node {id} is {off} rad off"
            );
            compared += 1;
        }
    }
    compared
}

#[test]
fn balanced_estimates_are_power_grid_models() {
    let mut compared = 0;
    for name in [
        "1os2msr",
        "1os2msr-no-angle",
        "dummy-test-sym",
        "global-current-sensor",
        "high-variance-measurement",
        "ill-conditioned-by-line-meshed",
        "ill-conditioned-by-link-meshed",
        "inf-measurement-with-injection",
        "inf-measurement-with-injection-measured-unmeasured-appliances",
        "line-power-sensor",
        "local-current-sensor",
        "node-injection-sensor-and-zero-injection",
        "node-injection-sensor-with-shunt",
        "node-injection-with-injection-sensor-sym-sensors",
        "node-injection-wo-injection-sensor-sym-sensors",
        "residual-test",
        "single-line-load-il",
        "single-node-source-asym-voltage-sensor",
        "single-node-source-asym-voltage-sensor-no-angle",
        "single-node-source-sym-voltage-sensor",
        "single-node-source-sym-voltage-sensor-no-angle",
        "three_winding_transformer",
        "transmission-case",
    ] {
        let model = fixture(name);
        let expected = common::load_json(&dir(name).join("sym_output.json"));
        // Where the data contradict each other, the two methods do not have one answer.
        let said = common::load_json(&dir(name).join("params.json"))["calculation_method"].clone();
        let said = said.to_string();
        for method in METHODS {
            let its_name = match method {
                SeMethod::NewtonRaphson => "newton_raphson",
                SeMethod::IterativeLinear => "iterative_linear",
            };
            if !said.contains(its_name) {
                continue;
            }
            let got = model.state_estimation(&with(method)).unwrap();
            let nodes = &expected["data"]["node"];
            if nodes.is_array() {
                let what = format!("{name} {method:?}");
                compared += assert_nodes(&what, &got, |v| vec![v], nodes, 1e-5);
            } else {
                assert_eq!(got.status, SeStatus::Converged, "{name} {method:?}");
            }
        }
    }
    assert!(compared > 100, "{compared}");
}

#[test]
fn three_phase_estimates_are_power_grid_models() {
    for (name, method) in [
        ("transmission-case", SeMethod::NewtonRaphson),
        ("transmission-case", SeMethod::IterativeLinear),
        (
            "single-node-source-asym-voltage-sensor",
            SeMethod::NewtonRaphson,
        ),
        (
            "single-node-source-asym-voltage-sensor",
            SeMethod::IterativeLinear,
        ),
    ] {
        let got = fixture(name).state_estimation_3ph(&with(method)).unwrap();
        let expected = common::load_json(&dir(name).join("asym_output.json"));
        let nodes = &expected["data"]["node"];
        assert_nodes(
            &format!("{name} {method:?}"),
            &got,
            |v| v.to_vec(),
            nodes,
            1e-5,
        );
    }
}

/// Each phase's magnitude alone says nothing of how the phases are to each other.
#[test]
fn magnitudes_alone_do_not_determine_the_phases() {
    let model = fixture("single-node-source-asym-voltage-sensor-no-angle");
    let options = with(SeMethod::NewtonRaphson);
    let status = model.state_estimation_3ph(&options).unwrap().status;
    assert_eq!(status, SeStatus::Singular);
    let open = model.observability(true, true).unwrap();
    assert!(!open.undetermined.is_empty());
    assert!(
        open.undetermined
            .iter()
            .all(|u| u.node == "1" && u.phase.is_some()),
        "{open:?}"
    );
    assert!(
        model
            .observability(false, true)
            .unwrap()
            .undetermined
            .is_empty()
    );
}

/// The measurements of each scenario of a fixture's batch, and power-grid-model's answers.
fn batch(name: &str) -> (Model, Vec<Table<Measurement>>, Vec<serde_json::Value>) {
    let base = common::load_json(&dir(name).join("input.json"));
    let load = |file: &str| {
        let doc = common::load_json(&dir(name).join(file));
        doc["data"].as_array().expect("a list").clone()
    };
    let sets = (load("update_batch.json").iter())
        .map(|s| common::apply_batch_scenario(&base, s))
        .map(|input| to_model(&input, 50.0).unwrap().measurements)
        .collect();
    (fixture(name), sets, load("sym_output_batch.json"))
}

#[test]
fn a_batch_gives_what_each_scenario_does_alone() {
    let mut names = Vec::new();
    for entry in std::fs::read_dir(dir("")).unwrap() {
        let path = entry.unwrap().path();
        if path.join("update_batch.json").exists() {
            names.push(path.file_name().unwrap().to_string_lossy().into_owned());
        }
    }
    assert_eq!(names.len(), 5);
    for name in names {
        let (method, tolerance) = match name.as_str() {
            // Its data contradict each other enough that the two programs' linearizations differ;
            // with Newton-Raphson they agree on the same grid.
            "sensor-update-il" => (SeMethod::IterativeLinear, 1e-3),
            n if n.ends_with("iterative-linear") => (SeMethod::IterativeLinear, 1e-5),
            _ => (SeMethod::NewtonRaphson, 1e-5),
        };
        let (mut model, sets, expected) = batch(&name);
        let options = with(method);
        let one = model
            .state_estimation_batch(sets.clone(), &options, 1)
            .unwrap();
        assert_eq!(one.len(), expected.len(), "{name}");
        for threads in [2, 4] {
            let more = model
                .state_estimation_batch(sets.clone(), &options, threads)
                .unwrap();
            for (a, b) in one.iter().zip(&more) {
                let bits = |r: &StateEstimation<f64>| {
                    let voltages: Vec<_> = r.voltages.iter().collect();
                    format!("{:?}", (voltages, &r.residuals))
                };
                assert_eq!(bits(a), bits(b), "{name} on {threads} threads");
            }
        }
        for (k, (got, expected)) in one.iter().zip(&expected).enumerate() {
            let what = format!("{name} {k}");
            assert!(assert_nodes(&what, got, |v| vec![v], &expected["node"], tolerance) > 0);
            model.measurements = sets[k].clone();
            let alone = model.state_estimation(&options).unwrap();
            assert_eq!(alone.residuals.len(), got.residuals.len(), "{what}");
            for (id, v) in alone.voltages.iter() {
                let off = (v.pu - got.voltages.get(id).unwrap().pu).abs();
                assert!(off < 1e-7, "{what}: node {id} {off}");
            }
        }
    }
}

#[test]
fn a_batch_refuses_what_it_cannot_share() {
    let (model, mut sets, _) = batch("sensor-update-nr");
    let ids = sets[0].ids().to_vec();
    for id in ids {
        sets[0].get_mut(&id).unwrap().angle = None;
    }
    let options = EstimationOptions::default();
    let error = model
        .state_estimation_batch(sets.clone(), &options, 1)
        .unwrap_err();
    assert!(error.to_string().contains("angle"), "{error}");
    let partial = EstimationOptions {
        partial: true,
        ..options
    };
    assert!(model.state_estimation_batch(sets, &partial, 1).is_err());
}

/// A grid behind an impedance, a transformer with a clock number, a line that is open at one end, a
/// shunt, a switch, and a load on its phases `p`, MW.
fn grid(p: [f64; 3]) -> Model {
    let mut model = Model::new(10.0);
    model.nodes.insert("hv", Node::new(110.0));
    for id in ["mv", "far", "beyond", "end"] {
        model.nodes.insert(id, Node::new(10.0));
    }
    let source = ExternalGrid {
        short_circuit_mva: Some(2000.0),
        ..ExternalGrid::ideal("hv", 112.0)
    };
    model.external_grids.insert("grid", source);
    let t = Transformer {
        g: 1e-5,
        b: -1e-4,
        shift: 150.0,
        windings: Some([Winding::Delta, Winding::WyeGrounded]),
        ..Transformer::new("hv", "mv", [110.0, 10.5], 0.02, 0.5)
    };
    model.transformers.insert("t", t);
    for (id, from, to) in [
        ("l1", "mv", "far"),
        ("l2", "mv", "far"),
        ("l3", "beyond", "end"),
    ] {
        let zero = Some(ZeroSequence {
            r: 0.9,
            x: 1.2,
            g: 0.0,
            b: 5e-5,
        });
        let line = Line {
            b: 1e-4,
            zero,
            ..Line::new(from, to, 0.3, 0.35)
        };
        model.lines.insert(id, line);
    }
    let switch = Switch {
        name: None,
        from: "far".into(),
        to: "beyond".into(),
        open: false,
    };
    model.switches.insert("s", switch);
    let shunt = Shunt {
        name: None,
        node: "far".into(),
        in_service: true,
        g: 0.0,
        b: 4e-3,
        zero: Some([0.0, 4e-3]),
    };
    model.shunts.insert("c", shunt);
    let load = |node: &str, share: f64| Load::new(node, p.map(|p| share * p), p.map(|p| 0.2 * p));
    model.loads.insert("a", load("end", 1.0));
    model.loads.insert("b", load("end", 0.5));
    model
}

/// `v` is a phase's voltage to earth times √3 in kV and `f` its power in MW: the current, A.
fn current(v: f64, angle: f64, f: Flow<f64>) -> Complex<f64> {
    let v = Complex::from_polar(v / 3f64.sqrt(), angle.to_radians());
    (Complex::new(f.p, f.q) / v).conj() * 1e3
}

/// Every reading of the three phases that the solved state has, as `kinds` has it: voltages with an
/// angle, powers, currents on the scale of the voltages or as a lag.
fn measured_by_phase(model: &Model, phasors: bool, currents: Option<bool>) -> Table<Measurement> {
    let solved = model.power_flow_3ph().unwrap();
    assert!(solved.converged);
    let mut all = Table::default();
    let phases = |f: &dyn Fn(usize) -> f64| Reading::Phases([0, 1, 2].map(|k| Some(f(k))));
    for (id, v) in solved.voltages.iter() {
        let mut m = Measurement::voltage(id, phases(&|k| v.kv[k] / 3f64.sqrt()), 0.01);
        m.angle = phasors.then(|| phases(&|k| v.angle[k]));
        all.insert(format!("U {id}"), m);
    }
    let ends = (solved.lines.iter()).chain(solved.transformers.iter());
    for (id, ends) in ends {
        for (end, f) in ends.iter().enumerate() {
            let node = match (model.lines.get(id), model.transformers.get(id)) {
                (Some(l), _) => [&l.from, &l.to][end],
                (_, Some(t)) => [&t.from, &t.to][end],
                _ => unreachable!(),
            };
            let name = format!("{id} {end}");
            let at = MeasuredAt::Branch { id: id.into(), end };
            let Some(lag) = currents else {
                let m = Measurement::power(
                    at,
                    Some(phases(&|k| f.p[k])),
                    Some(phases(&|k| f.q[k])),
                    0.01,
                );
                all.insert(name, m);
                continue;
            };
            let v = solved.voltages.get(node).unwrap();
            let i = [0, 1, 2].map(|k| {
                let flow = Flow {
                    p: f.p[k],
                    q: f.q[k],
                };
                current(v.kv[k], v.angle[k], flow)
            });
            let angle = |k: usize| match lag {
                true => v.angle[k] - i[k].arg().to_degrees(),
                false => i[k].arg().to_degrees(),
            };
            let mut m =
                Measurement::current(id, end, phases(&|k| i[k].norm()), phases(&angle), 0.5, 0.5);
            m.lag = lag;
            all.insert(name, m);
        }
    }
    all
}

/// Readings without an error are met by the state they were taken at, unbalanced as it is.
#[test]
fn unbalanced_readings_give_the_state_they_were_taken_at() {
    let mut model = grid([1.4, 0.5, 0.9]);
    let truth = model.power_flow_3ph().unwrap();
    for (phasors, currents) in [
        (false, None),
        (true, None),
        (true, Some(false)),
        (true, Some(true)),
    ] {
        model.measurements = measured_by_phase(&model, phasors, currents);
        for method in METHODS {
            let got = model.state_estimation_3ph(&with(method)).unwrap();
            let what = format!("phasors {phasors}, lag {currents:?}, {method:?}");
            assert_eq!(got.status, SeStatus::Converged, "{what}");
            // The iterative-linear method weighs a power by the voltage of the step before.
            let (objective, tolerance) = match method {
                SeMethod::NewtonRaphson => (1e-9, 1e-6),
                SeMethod::IterativeLinear => (1e-3, 1e-4),
            };
            assert!(got.objective < objective, "{what}: {}", got.objective);
            assert!(got.unused.is_empty(), "{what}: {:?}", got.unused);
            for (id, v) in truth.voltages.iter() {
                let g = got.voltages.get(id).unwrap();
                for k in 0..3 {
                    assert!(
                        (g.pu[k] - v.pu[k]).abs() < tolerance,
                        "{what}: {id} {g:?} {v:?}"
                    );
                }
            }
            for (id, ends) in truth.lines.iter() {
                let [g, _] = got.lines.get(id).unwrap();
                for k in 0..3 {
                    assert!(
                        (g.p[k] - ends[0].p[k]).abs() < 10.0 * tolerance,
                        "{what}: {id} {g:?}"
                    );
                    assert!(
                        (g.q[k] - ends[0].q[k]).abs() < 10.0 * tolerance,
                        "{what}: {id} {g:?}"
                    );
                }
            }
            let test = got.chi_squared.unwrap();
            assert!(
                test.p_value > 0.99 && test.degrees_of_freedom > 0,
                "{what}: {test:?}"
            );
        }
    }
}

/// Where the phases are balanced, readings of each give the balanced estimate what one of them all
/// does, and the other way round.
#[test]
fn balanced_readings_by_phase_and_together_are_the_same() {
    let mut model = grid([1.0; 3]);
    let options = with(SeMethod::NewtonRaphson);
    let truth = model.power_flow(PowerFlowOptions::default()).unwrap();
    for currents in [None, Some(false), Some(true)] {
        let by_phase = measured_by_phase(&model, true, currents);
        let mut together = by_phase.clone();
        let ids = together.ids().to_vec();
        for id in ids {
            let m = together.get_mut(&id).unwrap();
            let first = |r: Option<Reading>, times: f64| match r {
                Some(Reading::Phases(v)) => v[0].map(|v| Reading::One(v * times)),
                other => other,
            };
            m.voltage = first(m.voltage, 3f64.sqrt());
            m.current = first(m.current, 1.0);
            m.angle = first(m.angle, 1.0);
            m.p = first(m.p, 3.0);
            m.q = first(m.q, 3.0);
        }
        for measurements in [by_phase, together] {
            model.measurements = measurements;
            let one = model.state_estimation(&options).unwrap();
            let three = model.state_estimation_3ph(&options).unwrap();
            assert_eq!(
                (one.status, three.status),
                (SeStatus::Converged, SeStatus::Converged)
            );
            assert!(
                one.objective < 1e-9 && three.objective < 1e-9,
                "{currents:?}"
            );
            for (id, v) in truth.voltages.iter() {
                let off = (one.voltages.get(id).unwrap().pu - v.pu).abs();
                assert!(off < 1e-6, "{currents:?}: {id} {off}");
                for pu in three.voltages.get(id).unwrap().pu {
                    assert!((pu - v.pu).abs() < 1e-6, "{currents:?}: {id}");
                }
            }
        }
    }
}

/// The balanced grid's state, each quantity read once and without an error.
fn measured(mut model: Model) -> Model {
    let solved = model.power_flow(PowerFlowOptions::default()).unwrap();
    for (id, v) in solved.voltages.iter() {
        (model.measurements).insert(format!("U {id}"), Measurement::voltage(id, v.kv, 0.02));
    }
    for (id, ends) in solved.lines.iter().chain(solved.transformers.iter()) {
        for (end, f) in ends.iter().enumerate() {
            let at = MeasuredAt::Branch { id: id.into(), end };
            let m = Measurement::power(at, Some(f.p.into()), Some(f.q.into()), 0.01);
            model.measurements.insert(format!("S {id} {end}"), m);
        }
    }
    model
}

fn power(at: MeasuredAt, p: f64) -> Measurement {
    Measurement::power(at, Some(p.into()), None, 0.01)
}

#[test]
fn a_buss_equipment_counts_only_where_all_of_it_is_measured() {
    let mut model = measured(grid([1.0; 3]));
    let options = EstimationOptions::default();
    let a = MeasuredAt::Load("a".into());
    model.measurements.insert("a", power(a, 3.0));
    let got = model.state_estimation(&options).unwrap();
    assert!(
        got.unused.get("a").unwrap().contains("not everything"),
        "{:?}",
        got.unused
    );

    model
        .measurements
        .insert("b", power(MeasuredAt::Load("b".into()), 1.5));
    let got = model.state_estimation(&options).unwrap();
    assert!(got.unused.is_empty(), "{:?}", got.unused);
    let both = (got.residuals.iter())
        .find(|r| r.measurements == ["a", "b"])
        .unwrap();
    assert!(
        (both.value + 4.5).abs() < 1e-12 && both.residual.abs() < 1e-6,
        "{both:?}"
    );
    assert!((both.sigma - 0.01 * 2f64.sqrt()).abs() < 1e-12, "{both:?}");

    // And one that is out of service has nothing to say.
    model.loads.get_mut("b").unwrap().in_service = false;
    let got = model.state_estimation(&options).unwrap();
    assert!(got.unused.get("b").unwrap().contains("out of service"));
    assert!(got.residuals.iter().any(|r| r.measurements == ["a"]));
}

#[test]
fn each_place_is_read_in_its_own_direction() {
    let mut model = measured(grid([1.0; 3]));
    let solved = model.power_flow(PowerFlowOptions::default()).unwrap();
    let grid = solved.external_grids.get("grid").unwrap().p;
    let kv = solved.voltages.get("far").unwrap().kv;
    for (id, at, p) in [
        ("grid", MeasuredAt::ExternalGrid("grid".into()), Some(grid)),
        ("hv", MeasuredAt::Node("hv".into()), Some(grid)),
        ("end", MeasuredAt::Node("end".into()), Some(-4.5)),
        ("bus", MeasuredAt::Bus("end".into()), Some(-4.5)),
        ("c", MeasuredAt::Shunt("c".into()), None),
    ] {
        let q = p.is_none().then_some(Reading::One(-4e-3 * kv * kv));
        let m = Measurement::power(at, p.map(Reading::One), q, 0.01);
        model.measurements.insert(id, m);
    }
    let got = model
        .state_estimation(&EstimationOptions::default())
        .unwrap();
    assert!(got.unused.is_empty(), "{:?}", got.unused);
    assert!(got.objective < 1e-9, "{:?}", got.residuals);
    // Two readings of one quantity are one, and more certain.
    let twice = (got.residuals.iter())
        .find(|r| r.measurements == ["bus", "end"])
        .unwrap();
    assert!(
        (twice.sigma - 0.01 / 2f64.sqrt()).abs() < 1e-12,
        "{twice:?}"
    );
    assert!((got.injections.get("end").unwrap().p + 4.5).abs() < 1e-6);
    assert!((got.injections.get("hv").unwrap().p - grid).abs() < 1e-6);
}

/// The nodes of a closed switch are one bus, until its own flow is measured.
#[test]
fn a_measured_switch_has_a_flow() {
    let mut model = measured(grid([1.0; 3]));
    let options = EstimationOptions::default();
    assert!(
        model
            .state_estimation(&options)
            .unwrap()
            .switches
            .is_empty()
    );
    let at = |end| MeasuredAt::Branch {
        id: "s".into(),
        end,
    };
    let into_l3 = {
        let solved = model.power_flow(PowerFlowOptions::default()).unwrap();
        solved.lines.get("l3").unwrap()[0].p
    };
    model.measurements.insert("s", power(at(0), into_l3));
    let got = model.state_estimation(&options).unwrap();
    assert_eq!(got.status, SeStatus::Converged);
    assert!(got.unused.is_empty(), "{:?}", got.unused);
    // Its impedance is next to nothing, which costs some accuracy.
    assert!(got.objective < 1e-6, "{}", got.objective);
    let [from, to] = got.switches.get("s").unwrap();
    assert!((from.p - into_l3).abs() < 1e-5 && (from.p + to.p).abs() < 1e-6);

    let phases = model.state_estimation_3ph(&options).unwrap();
    assert!(
        phases
            .unused
            .get("s")
            .unwrap()
            .contains("makes its two nodes one")
    );
    model.switches.get_mut("s").unwrap().open = true;
    let got = model.state_estimation(&options).unwrap();
    assert!(
        got.unused.get("s").unwrap().contains("open"),
        "{:?}",
        got.unused
    );
    assert!(got.voltages.get("end").is_none());
    assert!(
        got.unused
            .get("U end")
            .unwrap()
            .contains("nothing supplies")
    );
}

/// A wrong reading of `k` sigmas is found however large it is, and an estimate that was cut short
/// says so.
#[test]
fn a_gross_error_is_named() {
    for k in [15.0, 1000.0] {
        let mut model = fixture("transmission-case");
        let options = with(SeMethod::NewtonRaphson);
        let clean = model.state_estimation_3ph(&options).unwrap();
        assert!(clean.chi_squared.unwrap().p_value > 0.05);

        let id = (model.measurements.iter())
            .find(|(_, m)| m.voltage.is_some())
            .map(|(id, _)| id.to_string())
            .unwrap();
        let m = model.measurements.get_mut(&id).unwrap();
        let (Some(Reading::One(v)), Reading::One(sigma)) = (m.voltage, m.sigma) else {
            panic!("a balanced sensor")
        };
        m.voltage = Some(Reading::One(v + k * sigma));
        let got = model.state_estimation(&options).unwrap();
        assert_eq!(got.status, SeStatus::Converged);
        assert!(got.chi_squared.unwrap().p_value < 1e-6);
        let worst = (got.residuals.iter())
            .filter(|r| r.normalized.is_some())
            .max_by(|a, b| {
                a.normalized
                    .unwrap()
                    .abs()
                    .total_cmp(&b.normalized.unwrap().abs())
            })
            .unwrap();
        assert_eq!(worst.measurements, [id], "{worst:?}");
        assert!(
            (got.objective - k * k / 2.0).abs() < 0.2 * k * k,
            "{}",
            got.objective
        );

        let mut short = options;
        short.solver.max_iter = 1;
        let got = model.state_estimation(&short).unwrap();
        assert_eq!(got.status, SeStatus::MaxIterations);
        assert!(got.chi_squared.is_none());
    }
}

/// The fixture measures an injection at a node where nothing is.
#[test]
fn where_nothing_is_nothing_feeds_in() {
    let model = fixture("node-injection-sensor-and-zero-injection");
    let mut options = EstimationOptions::default();
    let held = model.state_estimation(&options).unwrap();
    assert!(held.chi_squared.unwrap().p_value < 0.05);
    let worst = held.residuals.iter().max_by(|a, b| {
        let of = |r: &gridoxide::model::Residual| r.normalized.unwrap_or(0.0).abs();
        of(a).total_cmp(&of(b))
    });
    let of = &worst.unwrap().measurements[0];
    assert!(matches!(
        model.measurements.get(of).unwrap().at,
        MeasuredAt::Node(_)
    ));
    assert!(held.injections.get("2").unwrap().p.abs() < 1e-9);

    options.zero_injection = false;
    let fitted = model.state_estimation(&options).unwrap();
    assert_eq!(fitted.status, SeStatus::Converged);
    assert!(fitted.objective < 1e-12, "{}", fitted.objective);
    assert!(
        fitted
            .voltages
            .iter()
            .any(|(_, v)| (v.pu - 1.0).abs() > 1e-6)
    );
}

#[test]
fn an_ideal_source_is_read_at_its_node() {
    let name = "node-injection-sensor-with-shunt";
    let mut model = fixture(name);
    let nodes = common::load_json(&dir(name).join("sym_output.json"))["data"]["node"].clone();
    model.external_grids.get_mut("6").unwrap().short_circuit_mva = None;
    let of = |key: &str| Some(Reading::One(nodes[0][key].as_f64().unwrap() / 1e6));
    let at = MeasuredAt::ExternalGrid("6".into());
    let m = Measurement::power(at, of("p"), of("q"), 0.01);
    model.measurements.insert("99", m);
    let got = model
        .state_estimation(&EstimationOptions::default())
        .unwrap();
    assert!(got.unused.is_empty(), "{:?}", got.unused);
    assert!(got.objective < 1e-12, "{}", got.objective);
    assert_nodes(name, &got, |v| vec![v], &nodes, 1e-6);
}

/// What the loads and generators are scheduled to have, and what would hold a voltage, is not
/// measured.
#[test]
fn the_schedule_has_no_influence() {
    let mut model = fixture("transmission-case");
    let options = EstimationOptions::default();
    let before = model.state_estimation(&options).unwrap();
    let ids = model.loads.ids().to_vec();
    for id in ids {
        let load = model.loads.get_mut(&id).unwrap();
        (load.p, load.q) = ((load.p.total() * 200.0).into(), 50.0.into());
    }
    let ids = model.generators.ids().to_vec();
    for id in ids {
        model.generators.get_mut(&id).unwrap().voltage = Some(80.0);
    }
    let after = model.state_estimation(&options).unwrap();
    let phases = model.state_estimation_3ph(&options).unwrap();
    for (id, v) in before.voltages.iter() {
        assert!(
            (after.voltages.get(id).unwrap().pu - v.pu).abs() < 1e-6,
            "{id}"
        );
        assert!(
            (phases.voltages.get(id).unwrap().pu[1] - v.pu).abs() < 1e-5,
            "{id}"
        );
    }
}

/// A flat start converges too, to a much worse fit: behind a transformer that turns the angle it is
/// in another basin.
#[test]
fn a_flat_start_finds_the_wrong_basin_behind_a_phase_shift() {
    let model = fixture("three_winding_transformer");
    let net = EstimationNetwork::balanced(&model, true).unwrap();
    let rows = net.rows(&model).unwrap().rows;
    let run = |flat: bool| {
        let mut buses = net.buses.clone();
        match flat {
            true => flat_start(&mut buses, &rows),
            false => linear_start(&mut buses, &net.network, &rows),
        }
        estimate(&rows, &mut buses, &net.network, &SeOptions::default())
    };
    let (flat, linear) = (run(true), run(false));
    assert_eq!(
        (flat.status, linear.status),
        (SeStatus::Converged, SeStatus::Converged)
    );
    assert!(linear.objective < 1e-6 && flat.objective > 1.0);
}

#[test]
fn every_backend_agrees() {
    let model = fixture("transmission-case");
    let solve = |backend| {
        let mut options = EstimationOptions::default();
        options.solver.backend = backend;
        model.state_estimation(&options).unwrap()
    };
    let scalar = solve(JacobianBackend::Scalar);
    let native = solve(JacobianBackend::KluNative);
    assert!((scalar.objective - native.objective).abs() < 1e-9);
    for (id, v) in scalar.voltages.iter() {
        assert!(
            (native.voltages.get(id).unwrap().pu - v.pu).abs() < 1e-9,
            "{id}"
        );
    }
}

/// The fixtures measure what their nodes need, with the source's own bus left out.
#[test]
fn fixtures_are_observable() {
    for name in [
        "1os2msr",
        "1os2msr-no-angle",
        "inf-measurement-with-injection",
        "transmission-case",
        "node-injection-sensor-and-zero-injection",
    ] {
        let open = fixture(name).observability(false, true).unwrap();
        assert!(
            open.undetermined.is_empty() && !open.partial,
            "{name}: {open:?}"
        );
    }
    let open = fixture("transmission-case")
        .observability(true, true)
        .unwrap();
    assert!(open.undetermined.is_empty(), "{open:?}");
}

#[test]
fn a_partial_estimate_leaves_out_what_is_not_determined() {
    let mut model = grid([1.0; 3]);
    // Else that bus feeds in nothing, which says what goes on to the next.
    model.loads.insert("c", Load::new("beyond", 0.5, 0.1));
    let mut model = measured(model);
    let solved = model.power_flow(PowerFlowOptions::default()).unwrap();
    for id in ["U end", "S l3 0", "S l3 1"] {
        model.measurements.remove(id);
    }
    let got = model
        .state_estimation(&EstimationOptions::default())
        .unwrap();
    assert_eq!(got.undetermined, ["end"]);
    assert!(got.voltages.get("end").is_none() && got.lines.get("l3").is_none());
    // It says how much arrives there together with the next node, and so nothing of either.
    let at = MeasuredAt::Branch {
        id: "l3".into(),
        end: 1,
    };
    model.measurements.insert("p only", power(at, -4.5));
    let mut options = EstimationOptions::default();
    assert!(
        !model
            .observability(false, true)
            .unwrap()
            .undetermined
            .is_empty()
    );
    options.partial = true;
    let got = model.state_estimation(&options).unwrap();
    assert_eq!(got.status, SeStatus::Converged);
    assert_eq!(got.undetermined, ["end"]);
    assert!(
        got.unused
            .get("p only")
            .unwrap()
            .contains("do not determine")
    );
    assert!(got.lines.get("l3").is_none() && got.lines.get("l1").is_some());
    for id in ["hv", "mv", "far", "beyond"] {
        let off = (got.voltages.get(id).unwrap().pu - solved.voltages.get(id).unwrap().pu).abs();
        assert!(off < 1e-6, "{id}: {off}");
    }
}

#[test]
fn what_is_no_measurement_is_refused_by_name() {
    let clean = measured(grid([1.0; 3]));
    let refused = |m: Measurement| {
        let mut model = clean.clone();
        model.measurements.insert("wrong", m);
        let options = EstimationOptions::default();
        let error = model.state_estimation(&options).unwrap_err().to_string();
        assert!(error.contains("\"wrong\""), "{error}");
        error
    };
    let voltage = || Measurement::voltage("far", 10.0, 0.1);
    let mut m = voltage();
    m.p = Some(1.0.into());
    assert!(refused(m).contains("only one"));
    let mut m = voltage();
    m.voltage = None;
    assert!(refused(m).contains("only one"));
    for sigma in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut m = voltage();
        m.sigma = sigma.into();
        assert!(refused(m).contains("positive"));
    }
    let mut m = voltage();
    m.voltage = Some(f64::NAN.into());
    assert!(refused(m).contains("not a value"));
    let mut m = voltage();
    m.at = MeasuredAt::Load("a".into());
    assert!(refused(m).contains("that of a node"));
    assert!(refused(Measurement::voltage("nowhere", 10.0, 0.1)).contains("no node \"nowhere\""));
    let branch = |id: &str, end| MeasuredAt::Branch { id: id.into(), end };
    assert!(refused(power(branch("l9", 0), 1.0)).contains("no branch \"l9\""));
    assert!(refused(power(branch("l1", 2), 1.0)).contains("no end 2"));
    assert!(refused(power(MeasuredAt::Generator("g".into()), 1.0)).contains("no generator"));
    assert!(refused(Measurement::current("l1", 0, 90.0, -10.0, 1.0, 1.0)).contains("two meters"));
    let mut m = Measurement::current("l1", 0, 90.0, -10.0, 1.0, 1.0);
    m.sigma_angle = None;
    assert!(refused(m).contains("sigma_angle"));

    let mut none = clean.clone();
    none.measurements = Table::default();
    let error = none
        .state_estimation(&EstimationOptions::default())
        .unwrap_err();
    assert!(error.to_string().contains("no measurements"), "{error}");
}
