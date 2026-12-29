//! The model against what its formats' own paths give, the reference outputs of power-grid-model,
//! and itself after a change.

#[path = "common/mod.rs"]
mod common;

use std::path::{Path, PathBuf};

use gridoxide::matpower::{self, MatpowerCase};
use gridoxide::model::{
    Area, BalancedNetwork, Converter, ConverterControl, DcLine, DcNode, Ends, ExternalGrid,
    Generator, Line, Load, Model, ModelError, Node, Power, PowerFlow, Switch, TapChanger,
    TapControl, TapStep, Transformer, Transformer3, Winding, ZeroSequence,
};
use gridoxide::model::{Kind, Note};
use gridoxide::network::ZipKind;
use gridoxide::opf::ac::AcOpfOptions;
use gridoxide::opf::dc::{DcOpf, DcOpfOptions};
use gridoxide::opf::ipm::IpmSolver;
use gridoxide::opf::{OptStatus, Solver, from_model};
use gridoxide::pgm::model::to_model;
use gridoxide::pgm::{PgmInput, PgmNodeAsymOutput, PgmNodeOutput, PgmOutputData};
use gridoxide::powerflow::linear::DcApproximation;
use gridoxide::powerflow::outerloop::ControllerOutcome;
use gridoxide::powerflow::{NetworkView, PowerFlowInit, PowerFlowOptions, run_power_flow};

fn data(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata")
        .join(rel)
}

fn case(rel: &str) -> MatpowerCase {
    let path = data("benchmark-grids").join(rel);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "{}: {e} — run `git submodule update --init testdata/benchmark-grids`",
            path.display()
        )
    });
    matpower::parse(&text).unwrap()
}

fn options() -> PowerFlowOptions {
    PowerFlowOptions {
        tol: 1e-9,
        max_iter: 30,
        ..Default::default()
    }
}

fn solved(model: &Model) -> PowerFlow<f64> {
    let result = model.power_flow(options()).unwrap();
    assert!(result.converged);
    result
}

/// The largest difference in voltage between two results, per unit and degrees.
fn difference(a: &PowerFlow<f64>, b: &PowerFlow<f64>) -> f64 {
    assert_eq!(a.voltages.ids(), b.voltages.ids());
    a.voltages
        .iter()
        .zip(b.voltages.iter())
        .map(|((_, a), (_, b))| (a.pu - b.pu).abs().max((a.angle - b.angle).abs()))
        .fold(0.0, f64::max)
}

/// Only differences between angles have a meaning, so the angle the reference is given must not
/// decide whether, or how fast, the solve gets there.
#[test]
fn the_reference_angle_only_turns_the_result() {
    let model = matpower::to_model(&case("matpower/case118.m")).unwrap();
    let mut turned = model.clone();
    for id in model.nodes.ids() {
        if let Some(angle) = &mut turned.nodes.get_mut(id).unwrap().reference {
            *angle += 98.0;
        }
    }
    for init in [
        PowerFlowInit::Flat,
        PowerFlowInit::LinearImpedance,
        PowerFlowInit::Dc,
    ] {
        let solve = |model: &Model| {
            let options = PowerFlowOptions { init, ..options() };
            model.power_flow(options).unwrap()
        };
        let (a, b) = (solve(&model), solve(&turned));
        assert!(a.converged && b.converged, "{init:?}");
        assert_eq!(a.iterations, b.iterations, "{init:?}");
        for ((id, a), (_, b)) in a.voltages.iter().zip(b.voltages.iter()) {
            assert!((a.pu - b.pu).abs() < 1e-9, "{init:?} {id}");
            assert!(
                degrees_apart(a.angle + 98.0, b.angle) < 1e-7,
                "{init:?} {id}"
            );
        }
    }
}

/// Ratios, shifts, shunts, buses without a nominal voltage, branches and generators out of service,
/// a reference angle that is not zero: solved as the case's own path solves them.
#[test]
fn a_matpower_case_solves_as_without_the_model() {
    for name in [
        "matpower/case14.m",
        "matpower/case118.m",
        "matpower/case300.m",
        "matpower/case_ACTIVSg200.m",
        "matpower/case1354pegase.m",
        "matpower/case3120sp.m",
        "matpower-plain/case33bw.m",
        "matpower-plain/case141.m",
    ] {
        let case = case(name);
        let direct = matpower::to_network(&case).unwrap();
        let report = run_power_flow(
            direct.buses,
            NetworkView {
                lines: &direct.lines,
                transformers: &direct.transformers,
                shunts: &direct.shunts,
                ..Default::default()
            },
            options(),
        );
        let result = solved(&matpower::to_model(&case).unwrap());
        for (bus, number) in report.buses.iter().zip(&direct.bus_numbers) {
            let Some(v) = result.voltages.get(&format!("bus {number}")) else {
                assert_eq!(bus.voltage_mag, 0.0, "{name}: bus {number} has a voltage");
                continue;
            };
            assert!(
                (v.pu - bus.voltage_mag).abs() < 1e-8
                    && (v.angle - bus.voltage_ang.to_degrees()).abs() < 1e-6,
                "{name}: bus {number} is at {v:?}, not {} pu, {}°",
                bus.voltage_mag,
                bus.voltage_ang.to_degrees()
            );
        }
    }
}

/// What feeds in equals what is drawn and lost, so the output of the generators at the reference
/// and of those that hold a voltage is the solve's.
#[test]
fn the_generators_feed_what_the_grid_takes() {
    for name in ["matpower/case14.m", "matpower/case118.m"] {
        let model = matpower::to_model(&case(name)).unwrap();
        let result = solved(&model);
        let (mut p, mut q) = (0.0, 0.0);
        for (_, g) in result.generators.iter() {
            p += g.p;
            q += g.q;
        }
        for (_, l) in model.loads.iter() {
            p -= l.p.total();
            q -= l.q.total();
        }
        for (_, s) in model.shunts.iter() {
            let kv = result.voltages.get(&s.node).unwrap().kv;
            p -= s.g * kv * kv;
            q += s.b * kv * kv;
        }
        for [from, to] in result
            .lines
            .iter()
            .chain(result.transformers.iter())
            .map(|(_, ends)| *ends)
        {
            p -= from.p + to.p;
            q -= from.q + to.q;
        }
        assert!(p.abs() < 1e-5 && q.abs() < 1e-5, "{name}: {p} MW, {q} MVAr");
    }
}

#[test]
fn the_optimal_power_flow_reaches_pglibs_costs() {
    for (name, published) in [
        ("pglib/pglib_opf_case5_pjm.m", 1.7552e4),
        ("pglib/pglib_opf_case14_ieee.m", 2.1781e3),
        ("pglib/sad/pglib_opf_case14_ieee__sad.m", 2.7768e3),
        ("pglib/pglib_opf_case118_ieee.m", 9.7214e4),
        ("pglib/api/pglib_opf_case118_ieee__api.m", 2.4961e5),
        ("pglib/pglib_opf_case300_ieee.m", 5.6522e5),
    ] {
        let model = matpower::to_model(&case(name)).unwrap();
        let result = from_model::solve(&model, AcOpfOptions::default()).unwrap();
        assert_eq!(result.status, OptStatus::Optimal, "{name}");
        assert!(
            (result.cost / published - 1.0).abs() < 1e-4,
            "{name}: {} per hour, published {published}",
            result.cost
        );
        assert!(
            result.notes.is_empty(),
            "{name}: something was assumed: {:?}",
            result.notes
        );
    }
}

/// A change to the model is the change to the case: also right after a solve, whose network is
/// kept.
#[test]
fn a_changed_model_solves_as_the_changed_case() {
    const P: usize = 2;
    const STATUS_OF_GENERATOR: usize = 7;
    const STATUS_OF_BRANCH: usize = 10;
    let mut case = case("matpower/case118.m");
    let mut model = matpower::to_model(&case).unwrap();
    let mut last = solved(&model);
    let mut check = |model: &Model, case: &MatpowerCase, what: &str| {
        let result = solved(model);
        let anew = solved(&matpower::to_model(case).unwrap());
        assert!(difference(&result, &anew) < 1e-9, "{what}");
        assert!(difference(&result, &last) > 1e-4, "{what}: nothing changed");
        last = result;
    };

    let row = case.bus.iter().position(|b| b[0] == 59.0).unwrap();
    case.bus[row][P] = 50.0;
    model.loads.get_mut("load 59").unwrap().p = 50.0.into();
    check(&model, &case, "a load");

    case.branch[7][STATUS_OF_BRANCH] = 0.0;
    let of_branch = match model.lines.get_mut("branch 8") {
        Some(line) => &mut line.in_service,
        None => &mut model.transformers.get_mut("branch 8").unwrap().in_service,
    };
    *of_branch = false.into();
    check(&model, &case, "a branch");

    case.gens[4][STATUS_OF_GENERATOR] = 0.0;
    model.generators.get_mut("gen 5").unwrap().in_service = false;
    check(&model, &case, "a generator that holds a voltage");
}

/// What a power flow keeps for the next one must not show in its result, whatever the change leaves
/// valid of it: everything, the pattern of the matrix, or nothing.
#[test]
fn what_is_kept_of_the_last_power_flow_does_not_show() {
    let mut model = matpower::to_model(&case("matpower/case118.m")).unwrap();
    let limits = PowerFlowOptions {
        enforce_q_limits: true,
        max_outer_iter: 30,
        ..options()
    };
    let check = |model: &Model, what: &str| {
        for options in [options(), limits.clone(), options()] {
            let kept = model.power_flow(options.clone()).unwrap();
            let first = model.clone().power_flow(options).unwrap();
            assert!(kept.converged && first.converged, "{what}");
            assert!(difference(&kept, &first) < 1e-9, "{what}");
        }
    };
    check(&model, "nothing");
    model.loads.get_mut("load 59").unwrap().p = 50.0.into();
    check(&model, "a load");
    model.lines.get_mut("branch 3").unwrap().x *= 1.5;
    check(&model, "an impedance");
    model.lines.get_mut("branch 3").unwrap().in_service = false.into();
    check(&model, "a line out of service");
    model.lines.get_mut("branch 3").unwrap().in_service = true.into();
    check(&model, "and back");
    model.generators.get_mut("gen 5").unwrap().in_service = false;
    check(&model, "a generator that holds a voltage");
}

/// The model without anything it keeps.
fn anew(model: &Model) -> Model {
    let mut fresh = Model::new(model.base_mva);
    fresh.nodes = model.nodes.clone();
    fresh.switches = model.switches.clone();
    fresh.lines = model.lines.clone();
    fresh.transformers = model.transformers.clone();
    fresh.transformers3 = model.transformers3.clone();
    fresh.loads = model.loads.clone();
    fresh.generators = model.generators.clone();
    fresh.external_grids = model.external_grids.clone();
    fresh.shunts = model.shunts.clone();
    fresh.measurements = model.measurements.clone();
    fresh
}

/// The factorizations a DC power flow leaves for the next one must not show in it, nor in its
/// outages, whatever changed since: to the bit, as both solve the same system.
#[test]
fn what_is_kept_of_the_last_dc_power_flow_does_not_show() {
    use gridoxide::powerflow::linear::DcOptions;

    fn check(model: &Model, options: DcOptions, what: &str) -> Vec<f64> {
        let kept = model.dc_power_flow(options).unwrap();
        let first = anew(model).dc_power_flow(options).unwrap();
        assert_eq!(kept.nodes(), first.nodes(), "{what}");
        assert_eq!(kept.branches(), first.branches(), "{what}");
        assert_eq!(kept.angles(), first.angles(), "{what}");
        assert_eq!(kept.flows(), first.flows(), "{what}");
        assert_eq!(kept.slack_pickup(), first.slack_pickup(), "{what}");
        let out: Vec<&str> = (kept.branches().iter().take(20))
            .map(String::as_str)
            .collect();
        let [a, b] = [&kept, &first].map(|dc| dc.contingencies(&out).unwrap());
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(a.solved, b.solved, "{what}");
        assert_eq!(bits(&a.angles), bits(&b.angles), "{what}");
        assert_eq!(bits(&a.flows), bits(&b.flows), "{what}");
        kept.flows().to_vec()
    }
    let mut model = matpower::to_model(&case("matpower/case118.m")).unwrap();
    let of = DcOptions::default();
    let mut last = check(&model, of, "nothing kept");
    let mut changes = |model: &Model, options, what: &str| {
        check(model, options, what);
        let now = check(model, options, what);
        assert_ne!(now, last, "{what}: nothing changed");
        last = now;
    };
    let other = DcOptions {
        approximation: DcApproximation::IgnoreG,
        ..of
    };
    changes(&model, other, "the other approximation");
    changes(&model, of, "and back");
    model.loads.get_mut("load 59").unwrap().p = 50.0.into();
    changes(&model, of, "a load");
    model.shunts.get_mut("shunt 5").unwrap().g = 1e-3;
    changes(&model, of, "a shunt");
    model.lines.get_mut("branch 3").unwrap().x *= 1.5;
    changes(&model, of, "an impedance");
    model.lines.get_mut("branch 3").unwrap().in_service = false.into();
    changes(&model, of, "a line out of service");
    let line = model.lines.remove("branch 3").unwrap();
    model.lines.insert("another name", line);
    check(&model, of, "a line with another name, at another place");
    // The reference goes to another bus.
    let slack = (model.generators.iter())
        .find(|(_, g)| g.node == "bus 69")
        .map(|(id, _)| id.to_string());
    model
        .generators
        .get_mut(&slack.unwrap())
        .unwrap()
        .in_service = false;
    changes(&model, of, "a generator at the reference");
    // A part without a source.
    let at_117 = |ends: [&String; 2]| ends.iter().any(|n| *n == "bus 117");
    let cut: Vec<String> = (model.lines.iter())
        .filter(|(_, l)| at_117([&l.from, &l.to]))
        .map(|(id, _)| id.to_string())
        .collect();
    assert!(!cut.is_empty());
    for id in cut {
        model.lines.get_mut(&id).unwrap().in_service = false.into();
    }
    check(&model, of, "a node cut off");
    let dc = model.dc_power_flow(of).unwrap();
    assert!(!dc.nodes().contains(&"bus 117".to_string()));
}

/// A result that is read after the model changed is that of the model it was solved for.
#[test]
fn a_lazy_power_flow_is_of_the_model_as_it_was() {
    let mut model = matpower::to_model(&case("matpower/case118.m")).unwrap();
    model.lines.get_mut("branch 3").unwrap().in_service = false.into();
    let limits = PowerFlowOptions {
        enforce_q_limits: true,
        max_outer_iter: 30,
        ..options()
    };
    for options in [options(), limits] {
        let mut model = model.clone();
        let expected = model.power_flow(options.clone()).unwrap();
        let lazy = model.power_flow_lazy(options).unwrap();
        assert!(lazy.converged);
        assert_eq!(lazy.iterations, expected.iterations);
        model
            .nodes
            .insert("new", model.nodes.get("bus 1").unwrap().clone());
        model.lines.remove("branch 4");
        model.lines.get_mut("branch 7").unwrap().x *= 3.0;
        model.generators.remove("gen 5");
        model.generators.get_mut("gen 6").unwrap().p = 1.0.into();
        model.loads.get_mut("load 59").unwrap().p = 1.0.into();
        model.base_mva = 50.0;
        assert_eq!(lazy.voltages().ids(), expected.voltages.ids());
        assert!(lazy.unsupplied().is_empty());
        // Debug prints every value to the bit.
        let all = |flow: &PowerFlow<f64>| {
            let tables = [&flow.lines, &flow.transformers].map(|t| t.iter().collect::<Vec<_>>());
            let generators: Vec<_> = flow.generators.iter().collect();
            let voltages: Vec<_> = flow.voltages.iter().collect();
            let rest = (&flow.islands, &flow.q_limited, &flow.notes);
            format!("{tables:?} {generators:?} {voltages:?} {rest:?}")
        };
        let last = model.power_flow(PowerFlowOptions::default()).unwrap();
        assert_ne!(all(&last), all(&expected));
        assert!(difference(lazy.flow().unwrap(), &expected) < 1e-9);
        let [a, b] = [lazy.flow().unwrap(), &expected].map(|f| (f.lines.len(), f.generators.len()));
        assert_eq!(a, b);
        assert!(lazy.flow().unwrap().lines.contains("branch 4"));
        let of = |f: &PowerFlow<f64>, id: &str| f.lines.get(id).unwrap()[0].p;
        assert!((of(lazy.flow().unwrap(), "branch 7") - of(&expected, "branch 7")).abs() < 1e-6);
        assert!((of(&last, "branch 7") - of(&expected, "branch 7")).abs() > 1e-2);
        let of = |f: &PowerFlow<f64>, id: &str| f.generators.get(id).unwrap().q;
        assert!((of(lazy.flow().unwrap(), "gen 5") - of(&expected, "gen 5")).abs() < 1e-6);
    }
}

#[test]
fn a_transformer_opened_after_a_power_flow_cuts_off_what_is_behind_it() {
    let mut model = small();
    assert!(solved(&model).voltages.contains("far"));
    model.transformers.get_mut("t").unwrap().in_service = false.into();
    let cut = solved(&model);
    assert_eq!(cut.voltages.ids(), ["hv"]);
    model.transformers.get_mut("t").unwrap().in_service = true.into();
    assert_eq!(difference(&solved(&model), &solved(&small())), 0.0);
}

#[test]
fn a_copy_changes_apart_from_the_model() {
    let model = matpower::to_model(&case("matpower/case14.m")).unwrap();
    let before = solved(&model);
    let mut copy = model.clone();
    copy.loads.get_mut("load 3").unwrap().in_service = false;
    assert!(difference(&before, &solved(&copy)) > 1e-3);
    assert_eq!(difference(&before, &solved(&model)), 0.0);
}

/// Every scenario of a power-grid-model fixture: its document with the updates of each.
fn scenarios(dir: &Path) -> Vec<PgmInput> {
    let updates = dir.join("update_batch.json");
    if !updates.exists() {
        return vec![common::load_pgm_input(&dir.join("input.json"))];
    }
    let input = common::load_json(&dir.join("input.json"));
    common::load_json(&updates)["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|update| common::apply_batch_scenario(&input, update))
        .collect()
}

fn expected<N: serde::de::DeserializeOwned>(dir: &Path, kind: &str) -> Vec<PgmOutputData<N>> {
    let one = dir.join(format!("{kind}_output.json"));
    if one.exists() {
        return vec![common::load_output(&one).data];
    }
    common::load_batch_output(&dir.join(format!("{kind}_output_batch.json"))).data
}

fn degrees_apart(a: f64, b: f64) -> f64 {
    let turn = (a - b).rem_euclid(360.0);
    turn.min(360.0 - turn)
}

#[test]
fn balanced_results_are_power_grid_models() {
    for (name, tolerance) in [
        ("symmetric/node", 1e-5),
        ("symmetric/basic-node", 1e-5),
        ("symmetric/line", 1e-5),
        ("symmetric/source", 1e-5),
        ("symmetric/shunt", 1e-5),
        ("symmetric/sym_load", 1e-5),
        ("symmetric/sym_gen", 1e-5),
        ("symmetric/transformer", 1e-3),
        ("symmetric/three_winding_transformer", 1e-3),
        ("symmetric/distribution-case", 1e-5),
        ("symmetric/transmission-case", 1e-5),
        ("link/dummy-test", 1e-5),
    ] {
        let dir = data("pgm/powerflow").join(name);
        let expected = expected::<PgmNodeOutput>(&dir, "sym");
        let inputs = scenarios(&dir);
        assert_eq!(inputs.len(), expected.len(), "{name}");
        for (k, (input, expected)) in inputs.iter().zip(&expected).enumerate() {
            let result = solved(&to_model(input, 50.0).unwrap());
            for node in &expected.node {
                let Some(v) = result.voltages.get(&node.id.to_string()) else {
                    assert_eq!(node.u_pu, 0.0, "{name} {k}: node {}", node.id);
                    continue;
                };
                assert!(
                    (v.pu - node.u_pu).abs() < tolerance
                        && degrees_apart(v.angle, node.u_angle.to_degrees())
                            < tolerance.to_degrees(),
                    "{name} {k}: node {} at {v:?}, not {} pu, {} rad",
                    node.id,
                    node.u_pu,
                    node.u_angle
                );
            }
        }
    }
}

#[test]
fn three_phase_results_are_power_grid_models() {
    for (name, tolerance) in [
        ("asymmetric/node", 1e-5),
        ("asymmetric/line", 1e-5),
        ("asymmetric/source", 1e-5),
        ("asymmetric/shunt", 1e-5),
        ("asymmetric/sym_load", 1e-5),
        ("asymmetric/asym_load", 1e-5),
        ("asymmetric/sym_gen", 1e-5),
        ("asymmetric/asym_gen", 1e-5),
        ("asymmetric/transformer", 1e-3),
        ("asymmetric/three-winding-transformer", 1e-5),
        ("asymmetric/distribution-case", 1e-5),
        ("asymmetric/transmission-case", 1e-5),
    ] {
        let dir = data("pgm/powerflow").join(name);
        let expected = expected::<PgmNodeAsymOutput>(&dir, "asym");
        let inputs = scenarios(&dir);
        assert_eq!(inputs.len(), expected.len(), "{name}");
        for (k, (input, expected)) in inputs.iter().zip(&expected).enumerate() {
            let result = to_model(input, 50.0).unwrap().power_flow_3ph().unwrap();
            assert!(result.converged, "{name} {k}");
            for node in &expected.node {
                let Some(v) = result.voltages.get(&node.id.to_string()) else {
                    assert_eq!(node.u_pu, [0.0; 3], "{name} {k}: node {}", node.id);
                    continue;
                };
                for phase in 0..3 {
                    assert!(
                        (v.pu[phase] - node.u_pu[phase]).abs() < tolerance
                            && degrees_apart(v.angle[phase], node.u_angle[phase].to_degrees())
                                < tolerance.to_degrees(),
                        "{name} {k}: node {} at {v:?}, not {node:?}",
                        node.id
                    );
                }
            }
        }
    }
}

fn load_at(node: &str) -> Load {
    Load::new(node, 6.0, 1.5)
}

/// A grid at 110 kV, a transformer, and two lines at 10 kV to a load.
fn small() -> Model {
    let mut model = Model::new(10.0);
    model.nodes.insert("hv", Node::new(110.0));
    for id in ["mv", "far", "spare"] {
        model.nodes.insert(id, Node::new(10.0));
    }
    let grid = ExternalGrid {
        short_circuit_mva: Some(2000.0),
        ..ExternalGrid::ideal("hv", 112.0)
    };
    model.external_grids.insert("grid", grid);
    model.transformers.insert(
        "t",
        Transformer {
            in_service: true.into(),
            g: 1e-5,
            b: -1e-4,
            shift: 150.0,
            windings: Some([Winding::Delta, Winding::WyeGrounded]),
            ..Transformer::new("hv", "mv", [110.0, 10.5], 0.02, 0.5)
        },
    );
    for (id, to) in [("l1", "far"), ("l2", "spare")] {
        model.lines.insert(
            id,
            Line {
                b: 1e-4,
                zero: Some(ZeroSequence {
                    r: 0.9,
                    x: 1.2,
                    g: 0.0,
                    b: 5e-5,
                }),
                ..Line::new("mv", to, 0.3, 0.35)
            },
        );
    }
    model.switches.insert(
        "s",
        Switch {
            name: None,
            from: "far".into(),
            to: "spare".into(),
            open: true,
        },
    );
    model.loads.insert("load", load_at("far"));
    model
}

/// Balanced data give the same in each phase as the balanced solve, also where the voltage decides
/// the load, and the phases' power adds up to the total.
#[test]
fn balanced_data_give_balanced_phases() {
    for kind in [
        ZipKind::ConstPower,
        ZipKind::ConstCurrent,
        ZipKind::ConstImpedance,
    ] {
        for behind_impedance in [true, false] {
            let mut model = small();
            model.loads.get_mut("load").unwrap().kind = kind;
            if !behind_impedance {
                let grid = model.external_grids.get_mut("grid").unwrap();
                grid.short_circuit_mva = None;
            }
            let one = solved(&model);
            let three = model.power_flow_3ph().unwrap();
            for (id, v) in one.voltages.iter() {
                let phases = three.voltages.get(id).unwrap();
                for (k, turn) in [0.0, -120.0, 120.0].into_iter().enumerate() {
                    assert!(
                        (phases.pu[k] - v.pu).abs() < 1e-7,
                        "{id}: {phases:?}, {v:?}"
                    );
                    assert!(degrees_apart(phases.angle[k], v.angle + turn) < 1e-5);
                }
            }
            let pairs = [
                (
                    one.lines.get("l1").unwrap()[0],
                    three.lines.get("l1").unwrap()[0],
                ),
                (
                    one.transformers.get("t").unwrap()[1],
                    three.transformers.get("t").unwrap()[1],
                ),
                (
                    *one.external_grids.get("grid").unwrap(),
                    *three.external_grids.get("grid").unwrap(),
                ),
            ];
            for (one, three) in pairs {
                assert!((one.p - three.p.iter().sum::<f64>()).abs() < 1e-5);
                assert!((one.q - three.q.iter().sum::<f64>()).abs() < 1e-5);
            }
            assert!(one.external_grids.get("grid").unwrap().p > 5.0);
        }
    }
}

/// One phase loaded: the phases differ, and a balanced analysis of the same model takes the total.
#[test]
fn a_load_on_one_phase_lowers_that_phase() {
    let mut model = small();
    model
        .loads
        .insert("load", Load::new("far", [3.0, 0.0, 0.0], 0.0));
    let v = *model.power_flow_3ph().unwrap().voltages.get("far").unwrap();
    assert!(
        v.pu[0] < v.pu[1] - 0.01 && v.pu[0] < v.pu[2] - 0.01,
        "{v:?}"
    );

    let as_total = solved(&model);
    model.loads.insert("load", Load::new("far", 3.0, 0.0));
    assert!(difference(&as_total, &solved(&model)) < 1e-12);
}

#[test]
fn a_closed_switch_makes_two_nodes_one_bus() {
    let mut model = small();
    let open = solved(&model);
    assert_ne!(
        open.voltages.get("far").unwrap().pu,
        open.voltages.get("spare").unwrap().pu
    );
    model.switches.get_mut("s").unwrap().open = false;
    let closed = solved(&model);
    assert_eq!(closed.voltages.get("far"), closed.voltages.get("spare"));
    // Both lines carry the load now, in equal parts.
    let into = |id: &str| closed.lines.get(id).unwrap()[0].p;
    assert!((into("l1") - into("l2")).abs() < 1e-9 && into("l1") > 2.9);
}

#[test]
fn what_is_cut_off_has_no_voltage() {
    let mut model = small();
    model.lines.get_mut("l1").unwrap().in_service = false.into();
    let result = solved(&model);
    assert!(result.voltages.get("far").is_none());
    assert!(result.voltages.get("mv").is_some());
    assert_eq!(result.lines.get("l1").unwrap()[0].p, 0.0);
    assert!(
        model
            .power_flow_3ph()
            .unwrap()
            .voltages
            .get("far")
            .is_none()
    );
}

/// Each part of the grid that nothing joins to the rest is an island, and one without a source has
/// no reference and is not solved.
#[test]
fn what_is_cut_off_is_an_island_of_its_own() {
    use gridoxide::powerflow::solver::IslandStatus;

    let mut model = small();
    model.lines.get_mut("l1").unwrap().in_service = false.into();
    let islands = solved(&model).islands;
    assert_eq!(islands.len(), 2, "{islands:?}");
    let (fed, alone) = (&islands[0], &islands[1]);
    assert_eq!(fed.status, IslandStatus::Converged);
    assert_eq!(fed.nodes, ["hv", "mv", "spare"]);
    // Behind the grid's impedance, which stands for its node.
    assert_eq!(fed.references, ["hv"]);
    assert!(fed.mismatch.unwrap() < 1e-6 && fed.shared.is_none());
    assert_eq!(alone.status, IslandStatus::NoReferenceBus);
    assert_eq!(alone.nodes, ["far"]);
    assert!(alone.references.is_empty() && alone.mismatch.is_none());
}

#[test]
fn what_is_missing_is_named() {
    let mut model = small();
    model.lines.get_mut("l2").unwrap().zero = None;
    model.transformers.get_mut("t").unwrap().windings = None;
    match model.power_flow_3ph() {
        Err(ModelError::Missing { elements, .. }) => {
            assert_eq!(elements, ["line \"l2\"", "transformer \"t\""])
        }
        other => panic!("{other:?}"),
    }

    let mut held = small();
    let generator = Generator {
        voltage: Some(10.2),
        voltage_node: None,
        ..Generator::new("far", 1.0, 0.0)
    };
    held.generators.insert("g", generator);
    let error = held.power_flow_3ph().unwrap_err().to_string();
    assert!(error.contains("generator \"g\" holds a voltage"), "{error}");

    let mut case = matpower::to_model(&case("pglib/pglib_opf_case5_pjm.m")).unwrap();
    let refused = |model: &Model| {
        let error = from_model::solve(model, AcOpfOptions::default());
        error.unwrap_err().to_string()
    };
    case.generators.get_mut("gen 2").unwrap().p_max = None;
    let error = refused(&case);
    assert!(
        error.contains("p_max") && error.contains("\"gen 2\""),
        "{error}"
    );
    for id in case.generators.ids().to_vec() {
        case.generators.get_mut(&id).unwrap().cost = None;
    }
    let error = refused(&case);
    assert!(
        error.contains("costs") && error.contains("\"gen 2\""),
        "{error}"
    );

    let mut lost = small();
    lost.loads.insert("stray", load_at("nowhere"));
    let error = lost.power_flow(options()).unwrap_err().to_string();
    assert_eq!(error, "load \"stray\": there is no node \"nowhere\"");
}

/// An optimal power flow after a change: cutting the cheap generator costs more, and a grid in two
/// pieces is refused.
#[test]
fn the_optimal_power_flow_follows_a_change() {
    let mut model = matpower::to_model(&case("pglib/pglib_opf_case5_pjm.m")).unwrap();
    let cost = |model: &Model| {
        let result = from_model::solve(model, AcOpfOptions::default()).unwrap();
        assert_eq!(result.status, OptStatus::Optimal);
        result.cost
    };
    let before = cost(&model);
    model.loads.get_mut("load 2").unwrap().p = Power::Balanced(250.0);
    assert!(cost(&model) < before);

    let at = model.loads.get("load 2").unwrap().node.clone();
    let lines: Vec<String> = model
        .lines
        .iter()
        .filter(|(_, l)| l.from == at || l.to == at)
        .map(|(id, _)| id.to_string())
        .collect();
    for id in &lines {
        model.lines.get_mut(id).unwrap().in_service = false.into();
    }
    let error = from_model::solve(&model, AcOpfOptions::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("\"bus 2\" has no connection"), "{error}");
}

/// A line between nodes of 380 and 400 kV has no ratio, so both are solved on one base, and each
/// node's result is per unit of its own nominal voltage.
#[test]
fn nodes_joined_by_a_line_share_a_base() {
    let mut model = Model::new(100.0);
    for (id, kv) in [("a", 400.0), ("b", 400.0), ("c", 380.0)] {
        model.nodes.insert(id, Node::new(kv));
    }
    model
        .external_grids
        .insert("grid", ExternalGrid::ideal("a", 400.0));
    model.lines.insert("ab", Line::new("a", "b", 0.5, 5.0));
    model.lines.insert("bc", Line::new("b", "c", 0.5, 5.0));
    let result = model.power_flow(PowerFlowOptions::default()).unwrap();
    assert!(result.converged);
    let c = result.voltages.get("c").unwrap();
    assert!((c.kv - 400.0).abs() < 1e-9, "{c:?}");
    assert!((c.pu - 400.0 / 380.0).abs() < 1e-9, "{c:?}");
    assert!(
        (result.notes.iter()).any(|n| n.kind == Kind::VoltageBases && n.text.contains("380 kV")),
        "{:?}",
        result.notes
    );
}

/// A Q-V curve is per unit of the node's own voltage and in MVAr: at a node of 380 kV on a 400 kV
/// base it is the curve of its bus, its voltages scaled by 400/380 and its reactive power by the
/// base, and it crosses zero where the power flow puts the node.
#[test]
fn a_qv_curve_is_of_the_node() {
    use gridoxide::analysis::qv;
    use gridoxide::model::{QvOptions, QvStatus};

    let mut model = Model::new(100.0);
    for (id, kv) in [("a", 400.0), ("b", 400.0), ("c", 380.0)] {
        model.nodes.insert(id, Node::new(kv));
    }
    model
        .external_grids
        .insert("grid", ExternalGrid::ideal("a", 400.0));
    model.lines.insert("ab", Line::new("a", "b", 0.5, 5.0));
    model.lines.insert("bc", Line::new("b", "c", 0.5, 5.0));
    model.loads.insert("load", Load::new("c", 300.0, 100.0));
    let options = QvOptions {
        v_min: 0.2,
        ..Default::default()
    };
    let curve = model.qv_curve("c", options.clone()).unwrap();
    assert_eq!(curve.status, QvStatus::NoseFound);
    let at = solved(&model).voltages.get("c").unwrap().pu;
    assert!(
        (curve.base_voltage - at).abs() < 1e-6,
        "{} against {at}",
        curve.base_voltage
    );
    for p in &curve.points {
        let past = p.voltage - at;
        assert!(
            past.abs() < 0.01 || past.signum() == p.q.signum(),
            "{p:?} with the node at {at}"
        );
    }

    let network = model.balanced().unwrap();
    let ratio = 400.0 / 380.0;
    let bus = qv::qv_curve(
        &network.buses,
        &network.lines,
        &network.transformers,
        &network.shunts,
        2,
        qv::QvOptions {
            v_max: options.v_max / ratio,
            v_min: options.v_min / ratio,
            step: options.step / ratio,
            ..Default::default()
        },
    );
    assert_eq!(bus.points.len(), curve.points.len());
    for (b, n) in bus.points.iter().zip(&curve.points) {
        assert!((b.voltage * ratio - n.voltage).abs() < 1e-12, "{b:?} {n:?}");
        assert!((b.q * 100.0 - n.q).abs() < 1e-9, "{b:?} {n:?}");
    }
    let nose = curve.nose.unwrap();
    assert!((bus.nose.unwrap().margin_pu * 100.0 - nose.margin).abs() < 1e-9);

    assert!(
        matches!(model.qv_curve("a", options.clone()), Err(ModelError::Invalid(why)) if why.contains("angle reference"))
    );
    assert!(
        matches!(model.qv_curve("d", options), Err(ModelError::Invalid(why)) if why.contains("no node"))
    );
}

/// A generator that holding its voltage takes past a reactive limit is named, unless the power flow
/// holds the limits. At the angle reference nothing holds them: case14's draws 16.5 MVAr, where its
/// lower limit is 0.
#[test]
fn a_generator_past_its_reactive_limit_is_noted() {
    let mut model = matpower::to_model(&case("matpower/case14.m")).unwrap();
    let result = solved(&model);
    let past = |notes: &[Note]| -> Vec<Note> {
        (notes.iter())
            .filter(|n| n.kind == Kind::PastReactiveLimit)
            .cloned()
            .collect()
    };
    let reference = past(&result.notes);
    assert_eq!(reference.len(), 1, "{reference:?}");
    assert!(
        reference[0].ids == ["gen 1"] && reference[0].text.contains("feeds in -16.5 MVAr"),
        "{reference:?}"
    );
    let (id, q) = (model.generators.iter())
        .filter(|(id, g)| g.voltage.is_some() && *id != "gen 1")
        .map(|(id, _)| (id.to_string(), result.generators.get(id).unwrap().q))
        .find(|(_, q)| *q > 5.0)
        .expect("case14 has a generator that feeds in reactive power");
    model.generators.get_mut(&id).unwrap().q_max = Some(q - 5.0);

    let notes = past(&solved(&model).notes);
    assert_eq!(notes.len(), 2, "{notes:?}");
    assert!(notes[1].ids == [id.clone()], "{notes:?}");
    let held = model
        .power_flow(PowerFlowOptions {
            enforce_q_limits: true,
            ..options()
        })
        .unwrap();
    assert_eq!(
        held.q_limited,
        [model.generators.get(&id).unwrap().node.clone()]
    );
    let held = past(&held.notes);
    assert!(held.len() == 1 && held[0].ids == ["gen 1"], "{held:?}");
}

/// The model's DC power flow is MATPOWER's case solved without the model, branch by branch, and
/// an outage's predicted flows are those of the model without the branch.
#[test]
fn a_dc_power_flow_is_the_cases_and_knows_its_outages() {
    use gridoxide::powerflow::linear::{DcOptions, DcSolver, shunts_as_load};

    for name in [
        "matpower/case14.m",
        "matpower/case118.m",
        "matpower/case1354pegase.m",
    ] {
        let case = case(name);
        let direct = matpower::to_network(&case).unwrap();
        let mut buses = direct.buses.clone();
        shunts_as_load(&mut buses, &direct.shunts);
        let solver = DcSolver::new(
            &buses,
            &direct.lines,
            &direct.transformers,
            DcOptions::default(),
        );
        let solution = solver.solve(&mut buses);
        let mut model = matpower::to_model(&case).unwrap();
        let dc = model.dc_power_flow(DcOptions::default()).unwrap();
        let by_id: std::collections::HashMap<&str, f64> = (dc.branches().iter())
            .map(String::as_str)
            .zip(dc.flows().iter().copied())
            .collect();
        for (row, p) in direct.branch_rows.iter().zip(&solution.branch_p) {
            let id = format!("branch {}", row + 1);
            let found = by_id[id.as_str()];
            assert!(
                (found - p * 100.0).abs() < 1e-8,
                "{name}: {id} {found} MW, not {p}"
            );
        }
        let pickup: f64 = solution.islands.iter().map(|i| i.slack_pickup).sum();
        let found: f64 = dc.slack_pickup().iter().sum();
        assert!((found - pickup * 100.0).abs() < 1e-8, "{name}: {found} MW");

        let lines: Vec<(usize, &String)> = (dc.branches().iter().enumerate())
            .filter(|(_, id)| model.lines.get(id).is_some())
            .step_by(dc.branches().len() / 10)
            .take(10)
            .collect();
        let mut outages = 0;
        for (k, id) in lines {
            let Some(after) = dc.outage_flows(&[id], None).unwrap() else {
                assert!(dc.separates(&[id]).unwrap());
                continue;
            };
            assert_eq!(after[k], 0.0);
            model.lines.get_mut(id).unwrap().in_service = false.into();
            let again = model.dc_power_flow(DcOptions::default()).unwrap();
            let solved: std::collections::HashMap<&str, f64> = (again.branches().iter())
                .map(String::as_str)
                .zip(again.flows().iter().copied())
                .collect();
            for (other, p) in dc.branches().iter().zip(&after) {
                if other != id {
                    let q = solved[other.as_str()];
                    assert!(
                        (p - q).abs() < 1e-7,
                        "{name}: {id} out, {other} {p} MW, not {q}"
                    );
                }
            }
            model.lines.get_mut(id).unwrap().in_service = true.into();
            outages += 1;
        }
        assert!(outages >= 5, "{name}: {outages} outages checked");
    }
}

/// The legs of a three-winding transformer are branches of their own, and a node's sensitivity
/// covers them.
#[test]
fn a_dc_power_flow_names_the_legs_of_a_three_winding_transformer() {
    use gridoxide::powerflow::linear::DcOptions;

    let dc = three_windings(0)
        .dc_power_flow(DcOptions::default())
        .unwrap();
    let legs: Vec<&String> = (dc.branches().iter())
        .filter(|b| b.contains(" winding "))
        .collect();
    assert_eq!(legs.len(), 3, "{:?}", dc.branches());
    for leg in legs {
        assert!(dc.ptdf_row(leg).unwrap().is_some(), "{leg}");
    }
    assert!(dc.ptdf_column("nowhere").is_err());
}

/// Each power flow of a batch is the model's own power flow with its change made, from a linear
/// start or from the solved model, on one thread or several.
#[test]
fn a_batch_is_the_power_flows_of_its_changes() {
    use gridoxide::model::{BatchOptions, Change, Start};
    use gridoxide::powerflow::PowerFlowInit;
    use gridoxide::powerflow::solver::SolveStatus;

    let model = matpower::to_model(&case("matpower/case118.m")).unwrap();
    let loads: Vec<String> = model.loads.ids().iter().step_by(9).cloned().collect();
    let line = model.lines.ids()[40].clone();
    let generator = (model.generators.iter())
        .find(|(_, g)| g.voltage.is_some() && g.p.total() > 50.0)
        .map(|(id, _)| id.to_string())
        .unwrap();
    let scenarios: Vec<Change> = [0.9, 1.1, 1.2]
        .iter()
        .map(|f| Change {
            loads: (loads.iter())
                .map(|id| {
                    let l = model.loads.get(id).unwrap();
                    (id.as_str().into(), l.p.total() * f, l.q.total() * f)
                })
                .collect(),
            ..Default::default()
        })
        .chain([
            Change {
                out: vec![line.clone()],
                ..Default::default()
            },
            Change {
                generators: vec![(generator.as_str().into(), 20.0)],
                out: vec![line.clone()],
                ..Default::default()
            },
        ])
        .collect();
    let batch = BatchOptions {
        tol: 1e-10,
        threads: Some(3),
        ..Default::default()
    };
    let found = model.power_flows(&scenarios, batch).unwrap();
    let n = found.nodes.len();
    assert_eq!(found.v_pu.len(), n * scenarios.len());

    for (k, change) in scenarios.iter().enumerate() {
        assert_eq!(found.status[k], SolveStatus::Converged, "{k}");
        let mut alone = model.clone();
        for (id, p, q) in &change.loads {
            let l = alone.loads.get_mut(id).unwrap();
            (l.p, l.q) = (Power::Balanced(*p), Power::Balanced(*q));
        }
        for (id, p) in &change.generators {
            alone.generators.get_mut(id).unwrap().p = Power::Balanced(*p);
        }
        for id in &change.out {
            alone.lines.get_mut(id).unwrap().in_service = false.into();
        }
        let expected = alone
            .power_flow(PowerFlowOptions {
                tol: 1e-10,
                ..options()
            })
            .unwrap();
        for (j, node) in found.nodes.iter().enumerate() {
            let v = expected.voltages.get(node).unwrap();
            let (pu, angle) = (found.v_pu[k * n + j], found.angles[k * n + j]);
            assert!(
                (pu - v.pu).abs() < 1e-8 && (angle - v.angle).abs() < 1e-6,
                "{k} {node}: {pu} pu, {angle}°, not {v:?}"
            );
        }
    }

    // Ids that are clones of one another, in the first scenario's order and in others.
    let shared: Vec<std::sync::Arc<str>> = loads.iter().map(|id| id.as_str().into()).collect();
    let mut again = scenarios.clone();
    for change in &mut again {
        for (at, id) in change.loads.iter_mut().zip(&shared) {
            at.0 = id.clone();
        }
    }
    let last = again[1].loads.len() - 1;
    again[1].loads.swap(0, last);
    again[2].loads.remove(0);
    let mut own = again.clone();
    for (id, ..) in own.iter_mut().flat_map(|c| &mut c.loads) {
        *id = id.to_string().into();
    }
    let [a, b] = [&again, &own].map(|s| model.power_flows(s, batch).unwrap());
    assert_eq!(a, b);
    assert!((0..2 * n).all(|k| (a.v_pu[k] - found.v_pu[k]).abs() < 1e-9));
    assert!((2 * n..3 * n).any(|k| (a.v_pu[k] - found.v_pu[k]).abs() > 1e-6));

    let one = BatchOptions {
        threads: Some(1),
        start: Start::Base,
        ..batch
    };
    let from_base = model.power_flows(&scenarios, one).unwrap();
    for (a, b) in found.v_pu.iter().zip(&from_base.v_pu) {
        assert!((a - b).abs() < 1e-8);
    }
    let flat = BatchOptions {
        init: PowerFlowInit::Flat,
        ..one
    };
    let from_flat = model.power_flows(&scenarios, flat).unwrap();
    for (a, b) in found.v_pu.iter().zip(&from_flat.v_pu) {
        assert!((a - b).abs() < 1e-8);
    }
    let unchanged = model.power_flows(&[Change::default()], one).unwrap();
    assert_eq!(
        unchanged.iterations,
        vec![1],
        "the base case is solved already"
    );

    for (wrong, why) in [
        (
            Change {
                out: vec!["nothing".into()],
                ..Default::default()
            },
            "no branch",
        ),
        (
            Change {
                loads: vec![("nothing".into(), 1.0, 0.0)],
                ..Default::default()
            },
            "no load",
        ),
    ] {
        let found = model.power_flows(&[wrong], batch);
        assert!(
            matches!(&found, Err(ModelError::Invalid(e)) if e.contains(why)),
            "{why}"
        );
    }
}

/// A sweep given as matrices has the results of the same changes one by one, to the last bit.
#[test]
fn a_sweep_of_matrices_is_its_changes() {
    use gridoxide::model::{BatchOptions, Change, Start, Sweep};

    let model = matpower::to_model(&case("matpower/case118.m")).unwrap();
    // Not in the order of the buses.
    let loads: Vec<String> = model.loads.ids().iter().rev().cloned().collect();
    let generators: Vec<String> = model.generators.ids().iter().rev().cloned().collect();
    let mut sweep = Sweep {
        scenarios: 4,
        loads: loads.clone(),
        generators: generators.clone(),
        ..Default::default()
    };
    let mut changes = Vec::new();
    for k in 0..sweep.scenarios {
        let mut change = Change::default();
        for (j, id) in loads.iter().enumerate() {
            let l = model.loads.get(id).unwrap();
            let f = 0.9 + 0.03 * ((3 * k + j) % 7) as f64;
            let (p, q) = (l.p.total() * f, l.q.total() * f);
            sweep.load_p.push(p);
            sweep.load_q.push(q);
            change.loads.push((id.as_str().into(), p, q));
        }
        for (j, id) in generators.iter().enumerate() {
            let p = model.generators.get(id).unwrap().p.total() * (1.0 + 0.01 * (k + j % 3) as f64);
            sweep.generator_p.push(p);
            change.generators.push((id.as_str().into(), p));
        }
        changes.push(change);
    }
    for start in [Start::Linear, Start::Base] {
        let options = BatchOptions {
            start,
            threads: Some(2),
            ..Default::default()
        };
        let found = model.power_flow_sweep(&sweep, options).unwrap();
        assert_eq!(found, model.power_flows(&changes, options).unwrap());
        assert_eq!(found.status.len(), 4);
    }

    let mut twice = sweep.clone();
    twice.loads[1] = twice.loads[0].clone();
    let mut short = sweep.clone();
    short.load_q.pop();
    let mut unknown = sweep.clone();
    unknown.generators[0] = "nothing".into();
    // Gaps, as a time series has them: from the model's solution they would pass as solved.
    let gap = |of: fn(&mut Sweep) -> &mut Vec<f64>, at: usize| {
        let mut gap = sweep.clone();
        of(&mut gap)[at] = f64::NAN;
        gap
    };
    let n = loads.len();
    let named = |kind: &str, id: &str, k: usize| {
        format!("{kind} \"{id}\": NaN is not a value, in scenario {k}, counted from 0")
    };
    let (gap_p, no_p) = (
        gap(|s| &mut s.load_p, 2 * n + 1),
        named("load", &loads[1], 2),
    );
    let (gap_q, no_q) = (gap(|s| &mut s.load_q, n), named("load", &loads[0], 1));
    let (gap_output, no_output) = (
        gap(|s| &mut s.generator_p, 2),
        named("generator", &generators[2], 0),
    );
    let mut endless = sweep.clone();
    endless.load_p[0] = f64::INFINITY;
    for (wrong, why) in [
        (gap_p, no_p.as_str()),
        (gap_q, &no_q),
        (gap_output, &no_output),
        (endless, "inf is not a value"),
        (twice, "twice"),
        (short, "load q has"),
        (unknown, "no generator"),
    ] {
        let found = model.power_flow_sweep(&wrong, BatchOptions::default());
        assert!(
            matches!(&found, Err(ModelError::Invalid(e)) if e.contains(why)),
            "{why}"
        );
    }

    // A change by itself is refused alike.
    changes[2].loads[1].1 = f64::NAN;
    let base = BatchOptions {
        start: Start::Base,
        ..Default::default()
    };
    let found = model.power_flows(&changes, base);
    assert!(matches!(&found, Err(ModelError::Invalid(e)) if *e == no_p));
    changes[2].loads.clear();
    changes[3].generators[0].1 = f64::NAN;
    let found = model.power_flows(&changes, base);
    let no_output = named("generator", &generators[0], 3);
    assert!(matches!(&found, Err(ModelError::Invalid(e)) if *e == no_output));
}

/// A tap changer that is a table of one equal step each is the one given by its step, and a table
/// without a step per position is refused.
#[test]
fn a_tap_table_is_equal_steps_written_out() {
    let mut model = Model::new(100.0);
    model.nodes.insert("a", Node::new(110.0));
    model.nodes.insert("b", Node::new(20.0));
    model
        .external_grids
        .insert("grid", ExternalGrid::ideal("a", 110.0));
    model.loads.insert("load", Load::new("b", 20.0, 5.0));
    let steps = TapChanger {
        winding: 0,
        position: 3,
        low: -5,
        high: 5,
        neutral: 0,
        step_kv: 1.1,
        table: None,
        control: None,
        on_load: false,
    };
    let transformer = |tap: TapChanger| Transformer {
        tap: Some(tap),
        ..Transformer::new("a", "b", [110.0, 20.0], 0.05, 1.2)
    };
    let mut kv = |tap: TapChanger| {
        model.transformers.insert("t", transformer(tap));
        let result = model.power_flow(PowerFlowOptions::default())?;
        Ok::<_, ModelError>(result.voltages.get("b").unwrap().kv)
    };
    let equal = kv(steps.clone()).unwrap();
    let row = |k: i32| TapStep {
        ratio: 1.0 + 0.01 * f64::from(k),
        angle: 0.0,
        r: None,
        x: None,
    };
    let mut table = TapChanger {
        table: Some((-5..=5).map(row).collect()),
        ..steps
    };
    assert!((kv(table.clone()).unwrap() - equal).abs() < 1e-9);
    // The reactance of the position it is at counts, instead of the transformer's.
    table.table.as_mut().unwrap()[8].x = Some(2.4);
    let reactance = kv(table.clone()).unwrap();
    assert!(reactance < equal - 0.1);
    // And its resistance.
    table.table.as_mut().unwrap()[8].r = Some(0.5);
    assert!(kv(table.clone()).unwrap() < reactance - 0.01);
    table.table.as_mut().unwrap().pop();
    let error = kv(table).unwrap_err().to_string();
    assert!(error.contains("one step per position"), "{error}");
}

/// The start of the solve is found for the whole grid at once, which one node without supply must
/// not spoil for the rest.
#[test]
fn what_has_no_supply_does_not_change_the_rest() {
    let mut model = matpower::to_model(&case("matpower/case118.m")).unwrap();
    let before = solved(&model);
    model.nodes.insert("alone", Node::new(110.0));
    model
        .loads
        .insert("unsupplied", Load::new("alone", 5.0, 1.0));
    let after = solved(&model);
    assert_eq!(before.iterations, after.iterations);
    assert!(after.voltages.get("alone").is_none());
    assert!(difference(&before, &after) < 1e-12);
}

/// 110 kV behind a three-winding transformer, whose 20 kV winding has the tap changer.
fn three_windings(position: i32) -> Model {
    let mut model = Model::new(100.0);
    for (id, kv) in [("a", 110.0), ("b", 20.0), ("c", 10.0), ("d", 20.0)] {
        model.nodes.insert(id, Node::new(kv));
    }
    (model.external_grids).insert("grid", ExternalGrid::ideal("a", 110.0));
    model.loads.insert("b", Load::new("d", 20.0, 8.0));
    model.loads.insert("c", Load::new("c", 5.0, 2.0));
    model.lines.insert("bd", Line::new("b", "d", 0.1, 0.4));
    let tap = TapChanger {
        winding: 1,
        position,
        low: -8,
        high: 8,
        neutral: 0,
        step_kv: 0.25,
        table: None,
        control: None,
        on_load: false,
    };
    model.transformers3.insert(
        "t",
        Transformer3 {
            g: [1e-6, 0.0, 0.0],
            b: [-1e-5, -1e-4, 0.0],
            taps: vec![tap],
            ..Transformer3::new(
                ["a".into(), "b".into(), "c".into()],
                [110.0, 20.0, 10.0],
                [0.3, 0.02, 0.01],
                [12.0, 0.2, 0.1],
            )
        },
    );
    model
}

/// A controlled tap changer ends where trying every position finds the closest voltage, from
/// wherever it starts, and the result is that of a model with this position.
#[test]
fn a_tap_changer_finds_the_position_that_holds_the_voltage() {
    const TARGET: f64 = 20.3;
    let kv = |p: i32| solved(&three_windings(p)).voltages.get("d").unwrap().kv;
    let best = (-8..=8)
        .min_by(|a, b| (kv(*a) - TARGET).abs().total_cmp(&(kv(*b) - TARGET).abs()))
        .unwrap();
    assert!(best.abs() < 8);
    for start in [-8, 0, 8] {
        let mut model = three_windings(start);
        let control = |enabled| TapControl::Voltage {
            node: "d".into(),
            target: TARGET,
            deadband: 0.25,
            enabled,
        };
        let set = |model: &mut Model, enabled| {
            model.transformers3.get_mut("t").unwrap().taps[0].control = Some(control(enabled));
        };
        let controlled = || PowerFlowOptions {
            control_taps: true,
            max_outer_iter: 60,
            ..options()
        };
        set(&mut model, false);
        let off = model.power_flow(controlled()).unwrap();
        assert!(off.taps.is_empty());
        assert!(difference(&off, &solved(&three_windings(start))) < 1e-9);

        set(&mut model, true);
        assert!(solved(&model).taps.is_empty());
        let result = model.power_flow(controlled()).unwrap();
        assert!(result.converged);
        let [tap] = result.taps.as_slice() else {
            panic!("{:?}", result.taps);
        };
        assert_eq!((tap.transformer.as_str(), tap.winding), ("t", 1));
        assert_eq!((tap.before, tap.position), (start, best));
        assert_eq!(tap.outcome, ControllerOutcome::InDeadband);

        let there = solved(&three_windings(best));
        assert!(difference(&result, &there) < 1e-7);
        let flows = |r: &PowerFlow<f64>| *r.transformers3.get("t").unwrap();
        for (a, b) in flows(&result).iter().zip(flows(&there)) {
            assert!(
                (a.p - b.p).abs() < 1e-4 && (a.q - b.q).abs() < 1e-4,
                "{a:?} {b:?}"
            );
        }
        let grid = |r: &PowerFlow<f64>| *r.external_grids.get("grid").unwrap();
        assert!((grid(&result).q - grid(&there).q).abs() < 1e-4);
    }
}

/// A phase shifter in one of two parallel paths holds the power through a line of the other.
#[test]
fn a_phase_shifter_holds_the_power_into_a_line() {
    let mut model = Model::new(100.0);
    for id in ["a", "m", "b"] {
        model.nodes.insert(id, Node::new(220.0));
    }
    (model.external_grids).insert("grid", ExternalGrid::ideal("a", 220.0));
    model.loads.insert("load", Load::new("b", 300.0, 50.0));
    model.lines.insert("direct", Line::new("a", "b", 2.0, 30.0));
    model.lines.insert("beyond", Line::new("m", "b", 2.0, 30.0));
    let row = |k: i32| TapStep {
        ratio: 1.0,
        angle: f64::from(k),
        r: None,
        x: None,
    };
    let control = |branch: &str, end| TapControl::ActivePower {
        branch: branch.into(),
        end,
        target: 100.0,
        deadband: 30.0,
        enabled: true,
    };
    let shifter = |control| Transformer {
        tap: Some(TapChanger {
            winding: 1,
            position: 0,
            low: -15,
            high: 15,
            neutral: 0,
            step_kv: 0.0,
            table: Some((-15..=15).map(row).collect()),
            control: Some(control),
            on_load: false,
        }),
        ..Transformer::new("a", "m", [220.0, 220.0], 0.1, 10.0)
    };
    let mut solve = |branch: &str, end| {
        (model.transformers).insert("shifter", shifter(control(branch, end)));
        model.power_flow(PowerFlowOptions {
            control_taps: true,
            max_outer_iter: 60,
            ..options()
        })
    };
    let result = solve("direct", 0).unwrap();
    assert_eq!(result.taps[0].outcome, ControllerOutcome::InDeadband);
    assert_ne!(result.taps[0].position, 0);
    let p = result.lines.get("direct").unwrap()[0].p;
    assert!((p - 100.0).abs() <= 15.0, "{p}");

    let error = |r: Result<PowerFlow<f64>, ModelError>| r.unwrap_err().to_string();
    assert!(error(solve("nothing", 0)).contains("no line or transformer \"nothing\""));
    assert!(error(solve("direct", 2)).contains("no end 2"));
}

/// A generator without a cost keeps its output, and what is apart without power is left out.
#[test]
fn an_optimal_power_flow_holds_what_has_no_cost() {
    let solve = |model: &Model| {
        let result = from_model::solve(model, AcOpfOptions::default()).unwrap();
        assert_eq!(result.status, OptStatus::Optimal);
        result
    };
    let mut model = matpower::to_model(&case("pglib/pglib_opf_case5_pjm.m")).unwrap();
    let free = solve(&model);
    let g = model.generators.get_mut("gen 3").unwrap();
    (g.cost, g.p) = (None, 200.0.into());
    let held = solve(&model);
    assert!((held.generators.get("gen 3").unwrap().p - 200.0).abs() < 1e-4);
    assert!((free.generators.get("gen 3").unwrap().p - 200.0).abs() > 10.0);
    assert!(
        held.notes
            .iter()
            .any(|n| n.kind == Kind::NoCost && n.ids.len() == 1)
    );

    let g = model.generators.get_mut("gen 3").unwrap();
    (g.voltage, g.q) = (None, 30.0.into());
    let fixed = solve(&model);
    let output = fixed.generators.get("gen 3").unwrap();
    assert_eq!((output.p, output.q), (200.0, 30.0));

    // A line to it, open there, is still charged from the other end.
    model
        .nodes
        .insert("apart", Node::new(model.nodes.get("bus 1").unwrap().kv));
    let mut line = model.lines.get("branch 1").unwrap().clone();
    (line.from, line.to) = ("bus 1".into(), "apart".into());
    line.in_service = Ends([true, false]);
    line.b *= 10.0;
    let charging = line.b;
    model.lines.insert("stub", line);
    let stub = solve(&model);
    assert!(stub.voltages.get("apart").is_none());
    let kv = stub.voltages.get("bus 1").unwrap().kv;
    let q = stub.lines.get("stub").unwrap()[0].q;
    assert!((q / (-charging * kv * kv) - 1.0).abs() < 0.05, "{q}");
    assert!(
        stub.notes.iter().any(|n| n.kind == Kind::Disconnected),
        "{:?}",
        stub.notes
    );
}

/// A rating in amperes bounds the current at its own end.
#[test]
fn an_optimal_power_flow_keeps_to_a_current() {
    let mut model = matpower::to_model(&case("pglib/pglib_opf_case5_pjm.m")).unwrap();
    let amps = |result: &from_model::OptimalPowerFlow, model: &Model| {
        let line = model.lines.get("branch 1").unwrap();
        let s = result.lines.get("branch 1").unwrap()[1];
        s.p.hypot(s.q) * 1e3 / (3f64.sqrt() * result.voltages.get(&line.to).unwrap().kv)
    };
    let free = from_model::solve(&model, AcOpfOptions::default()).unwrap();
    let allowed = 0.7 * amps(&free, &model);
    model.lines.get_mut("branch 1").unwrap().rating_a = [None, Some(allowed)];
    let result = from_model::solve(&model, AcOpfOptions::default()).unwrap();
    assert_eq!(result.status, OptStatus::Optimal);
    assert!((amps(&result, &model) / allowed - 1.0).abs() < 1e-4);
    assert!(result.cost > free.cost);
}

/// Two AC grids of 100 kV, each with an external grid behind a line, and a DC side of `nodes`.
fn two_grids(nodes: &[(&str, Option<f64>)]) -> Model {
    let mut model = Model::default();
    for side in ["a", "b"] {
        let (far, near) = (format!("{side} far"), format!("{side} near"));
        model.nodes.insert(&*far, Node::new(100.0));
        model.nodes.insert(&*near, Node::new(100.0));
        let grid = ExternalGrid::ideal(&*far, 100.0);
        model.external_grids.insert(format!("grid {side}"), grid);
        let line = Line::new(&*far, &*near, 1.0, 5.0);
        model.lines.insert(format!("line {side}"), line);
    }
    for (id, ground) in nodes {
        let node = DcNode {
            ground: *ground,
            ..Default::default()
        };
        model.dc_nodes.insert(*id, node);
    }
    model
}

fn holds_dc(target: f64) -> ConverterControl {
    ConverterControl::DcVoltage { target }
}

/// 200 kV at `a`, `power` into the AC grid at `b`, and 2 ohm between, with earth as the return.
fn monopole(power: f64) -> Model {
    let mut model = two_grids(&[("a+", None), ("b+", None), ("earth", Some(0.0))]);
    model.dc_lines.insert("cable", DcLine::new("a+", "b+", 2.0));
    let a = Converter::new("a near", "a+", "earth", holds_dc(200.0));
    model.converters.insert("a", a);
    let control = ConverterControl::Power { target: -power };
    let b = Converter::new("b near", "b+", "earth", control);
    model.converters.insert("b", b);
    model
}

#[test]
fn a_dc_link_moves_power_between_grids_that_are_apart() {
    let mut model = monopole(50.0);
    {
        let b = model.converters.get_mut("b").unwrap();
        (b.loss_idle, b.loss_linear, b.loss_quadratic) = (0.5, 1.0, 2.0);
        b.q = 10.0;
    }
    let result = solved(&model);
    let (a, b) = (
        result.converters.get("a").unwrap(),
        result.converters.get("b").unwrap(),
    );
    let i = a.dc_current / 1e3;
    assert!((b.dc_current / 1e3 + i).abs() < 1e-9);
    assert!((result.dc_lines.get("cable").unwrap() / 1e3 - i).abs() < 1e-9);
    assert!((b.loss - (0.5 + i + 2.0 * i * i)).abs() < 1e-9);
    assert!((b.dc_kv - (200.0 - 2.0 * i)).abs() < 1e-9);
    assert!((b.p + 50.0).abs() < 1e-9 && b.q == 10.0);
    // What `a` draws is what arrives, with the losses on the way.
    assert!((a.p - (50.0 + b.loss + 2.0 * i * i)).abs() < 1e-9);
    assert!((result.external_grids.get("grid a").unwrap().p - a.p) > 0.0);
    assert!((result.external_grids.get("grid b").unwrap().p + 50.0).abs() < 0.5);

    // The same in thirds, with the lines' zero sequence.
    for id in ["line a", "line b"] {
        model.lines.get_mut(id).unwrap().zero = Some(ZeroSequence {
            r: 3.0,
            x: 15.0,
            g: 0.0,
            b: 0.0,
        });
    }
    let phases = model.power_flow_3ph().unwrap();
    assert!(phases.converged);
    for (id, v) in result.voltages.iter() {
        for pu in phases.voltages.get(id).unwrap().pu {
            assert!((pu - v.pu).abs() < 1e-6, "{id}");
        }
    }

    // It holds a voltage with its reactive power, which a limit then ends.
    model.converters.get_mut("b").unwrap().voltage = Some(102.0);
    let result = solved(&model);
    assert!((result.voltages.get("b near").unwrap().kv - 102.0).abs() < 1e-6);
    let q = result.converters.get("b").unwrap().q;
    assert!(q < 0.0, "it feeds in to raise the voltage: {q}");
    let into = result.lines.get("line b").unwrap()[1];
    assert!((into.q + q).abs() < 1e-6 && (into.p - 50.0).abs() < 1e-6);
    model.converters.get_mut("b").unwrap().q_min = Some(q / 2.0);
    let limited = PowerFlowOptions {
        enforce_q_limits: true,
        ..options()
    };
    let result = model.power_flow(limited).unwrap();
    assert!((result.converters.get("b").unwrap().q - q / 2.0).abs() < 1e-6);
    assert!(result.voltages.get("b near").unwrap().kv < 102.0);
    assert!(matches!(
        model.power_flow_3ph(),
        Err(ModelError::Unsupported(_))
    ));
}

#[test]
fn the_neutral_of_a_bipole_carries_what_the_poles_do_not_share() {
    // 100 kV a pole, 1 ohm each way; without losses.
    let mut model = two_grids(&[
        ("a+", None),
        ("a0", Some(0.0)),
        ("a-", None),
        ("b+", None),
        ("b0", None),
        ("b-", None),
    ]);
    for pole in ["+", "0", "-"] {
        let line = DcLine::new(format!("a{pole}"), format!("b{pole}"), 1.0);
        model.dc_lines.insert(pole, line);
    }
    for (pole, [plus, minus]) in [("upper", ["+", "0"]), ("lower", ["0", "-"])] {
        let [a, b] = ["a", "b"].map(|side| {
            let control = match side {
                "a" => holds_dc(100.0),
                _ => ConverterControl::DcCurrent { target: -500.0 },
            };
            let nodes = [plus, minus].map(|pole| format!("{side}{pole}"));
            let [plus, minus] = nodes;
            Converter::new(format!("{side} near"), plus, minus, control)
        });
        model.converters.insert(format!("a {pole}"), a);
        model.converters.insert(format!("b {pole}"), b);
    }
    let result = solved(&model);
    assert!(result.dc_lines.get("0").unwrap().abs() < 1e-9);
    assert!((result.dc_voltages.get("b-").unwrap() + 99.5).abs() < 1e-9);

    // With one pole out the neutral has all of its current, and the drop doubles.
    model.converters.get_mut("a lower").unwrap().in_service = false;
    let result = solved(&model);
    assert!((result.dc_lines.get("0").unwrap() + 500.0).abs() < 1e-9);
    assert!((result.converters.get("b upper").unwrap().dc_kv - 99.0).abs() < 1e-9);
    assert_eq!(result.converters.get("b lower").unwrap().p, 0.0);
    assert!(
        result
            .notes
            .iter()
            .any(|n| n.kind == Kind::ConverterIdle && n.ids == ["b lower"])
    );
}

#[test]
fn poles_without_earth_are_as_far_above_it_as_below() {
    let mut model = monopole(50.0);
    model.dc_nodes.get_mut("earth").unwrap().ground = None;
    let result = solved(&model);
    assert!((result.dc_voltages.get("a+").unwrap() - 100.0).abs() < 1e-9);
    assert!((result.dc_voltages.get("earth").unwrap() + 100.0).abs() < 1e-9);
}

#[test]
fn a_dc_link_without_a_way_for_its_current_moves_nothing() {
    type Change = fn(&mut Model);
    let changes: [Change; 4] = [
        |m| m.dc_lines.get_mut("cable").unwrap().in_service = false,
        |m| m.converters.get_mut("a").unwrap().in_service = false,
        |m| m.nodes.get_mut("a near").unwrap().in_service = false,
        // Another holds its power, so none holds the voltage.
        |m| m.converters.get_mut("a").unwrap().control = ConverterControl::Power { target: 50.0 },
    ];
    for (k, change) in changes.into_iter().enumerate() {
        let mut model = monopole(50.0);
        model.converters.get_mut("b").unwrap().q = 10.0;
        change(&mut model);
        let result = solved(&model);
        let b = result.converters.get("b").unwrap();
        assert_eq!((b.p, b.q, b.dc_current), (0.0, 0.0, 0.0), "{k}");
        assert!((result.voltages.get("b near").unwrap().pu - 1.0).abs() < 1e-9);
        assert!(
            result.notes.iter().any(|n| n.kind == Kind::ConverterIdle),
            "{k}"
        );
    }
}

#[test]
fn closed_dc_switches_are_lines_without_resistance() {
    let mut model = monopole(50.0);
    let straight = solved(&model);
    model.dc_nodes.insert("yard", DcNode::default());
    model.dc_lines.get_mut("cable").unwrap().to = "yard".into();
    // Two in parallel, between which the current could divide in any way.
    model.dc_lines.insert("s1", DcLine::new("yard", "b+", 0.0));
    model.dc_lines.insert("s2", DcLine::new("b+", "yard", 0.0));
    let result = solved(&model);
    let current = |r: &PowerFlow<f64>| *r.dc_lines.get("cable").unwrap();
    assert!((current(&result) - current(&straight)).abs() < 1e-9);
    assert!((result.dc_lines.get("s1").unwrap() - current(&straight)).abs() < 1e-9);
}

#[test]
fn a_dc_grid_that_cannot_be_is_refused() {
    // 200 kV over 2 ohm carry 5000 MW at most.
    let refused = |model: &Model| match model.power_flow(options()) {
        Err(ModelError::Invalid(what)) => what,
        other => panic!("{other:?}"),
    };
    assert!(refused(&monopole(6000.0)).contains("no solution"));
    let mut model = monopole(50.0);
    let mut twin = model.converters.get("a").unwrap().clone();
    twin.control = holds_dc(210.0);
    model.converters.insert("twin", twin);
    assert!(refused(&model).contains("no solution"));
    let mut model = monopole(50.0);
    model.converters.get_mut("a").unwrap().dc_nodes[0] = "nowhere".into();
    assert!(refused(&model).contains("no DC node \"nowhere\""));
}

#[test]
fn a_converter_cannot_be_the_angle_reference() {
    let mut model = monopole(50.0);
    model.external_grids.remove("grid b");
    model.converters.get_mut("b").unwrap().voltage = Some(100.0);
    model.nodes.get_mut("b near").unwrap().reference = Some(0.0);
    let result = solved(&model);
    assert!(!result.voltages.contains("b near"));
    assert!(
        result
            .notes
            .iter()
            .any(|n| n.kind == Kind::ConverterUnsupplied)
    );
}

#[test]
fn an_optimal_power_flow_serves_a_converter() {
    let mut model = monopole(50.0);
    for side in ["a", "b"] {
        model.external_grids.remove(&format!("grid {side}"));
    }
    // One AC grid, with the link beside a line of it.
    model
        .lines
        .insert("tie", Line::new("a far", "b far", 1.0, 5.0));
    let mut g = Generator::new("a far", 0.0, 0.0);
    (g.voltage, g.p_min, g.p_max) = (Some(100.0), Some(-500.0), Some(500.0));
    g.cost = Some(gridoxide::model::cost::CostCurve::Polynomial {
        coefficients: vec![0.0, 20.0],
    });
    model.generators.insert("g", g);
    model.nodes.get_mut("a far").unwrap().reference = Some(0.0);
    model.loads.insert("load", Load::new("b near", 80.0, 0.0));
    for holds in [None, Some(100.0)] {
        model.converters.get_mut("b").unwrap().voltage = holds;
        let result = from_model::solve(&model, AcOpfOptions::default()).unwrap();
        assert_eq!(result.status, OptStatus::Optimal);
        let b = result.converters.get("b").unwrap();
        assert!((b.p + 50.0).abs() < 1e-6, "{b:?}");
        assert_eq!(b.q.abs() > 1e-3, holds.is_some(), "{b:?}");
        assert!(result.generators.get("g").unwrap().p > 80.0);
    }
}

fn dc_solved(model: &Model) -> from_model::DcOptimalPowerFlow {
    let problem = from_model::dc_problem(model, DcApproximation::IgnoreG).unwrap();
    let opf = DcOpf::build(problem.network, DcOpfOptions::default()).unwrap();
    let result = opf.interpret(&IpmSolver::new().solve(opf.problem()).unwrap());
    let result = problem.back.read_dc(model, &result);
    assert_eq!(result.status, OptStatus::Optimal);
    result
}

/// A generator at `a` and a load at `b`, with a line rated in amperes between them.
fn fed_over_a_line(amps: [Option<f64>; 2]) -> Model {
    let mut model = Model::default();
    for id in ["a", "b"] {
        model.nodes.insert(id, Node::new(100.0));
    }
    model.nodes.get_mut("a").unwrap().reference = Some(0.0);
    let mut line = Line::new("a", "b", 1.0, 5.0);
    line.rating_a = amps;
    model.lines.insert("line", line);
    let mut g = Generator::new("a", 0.0, 0.0);
    (g.voltage, g.p_min, g.p_max) = (Some(100.0), Some(0.0), Some(500.0));
    g.cost = Some(gridoxide::model::cost::CostCurve::Polynomial {
        coefficients: vec![0.0, 20.0],
    });
    model.generators.insert("g", g);
    model.loads.insert("load", Load::new("b", 80.0, 0.0));
    model
}

/// The lower current limit of a line's two ends holds, as the power it carries at nominal voltage,
/// and a load goes without the rest. What a converter draws cannot be shed.
#[test]
fn a_dc_optimal_power_flow_sheds_what_a_line_cannot_carry() {
    let model = fed_over_a_line([Some(1000.0), Some(300.0)]);
    let carried = 3f64.sqrt() * 100.0 * 0.3;
    let result = dc_solved(&model);
    assert!((result.lines.get("line").unwrap() - carried).abs() < 1e-5);
    assert!((result.generators.get("g").unwrap() - carried).abs() < 1e-5);
    assert!((result.shed.get("load").unwrap() - (80.0 - carried)).abs() < 1e-5);
    let [binding] = &result.binding[..] else {
        panic!("{:?}", result.binding)
    };
    assert_eq!(binding.id, "line");
    assert!((binding.flow - carried).abs() < 1e-5 && binding.price > 0.0);

    // Held, the generator at `b` takes from what the line has to carry.
    let mut helped = model.clone();
    helped
        .generators
        .insert("held", Generator::new("b", 50.0, 0.0));
    let result = dc_solved(&helped);
    assert!((result.lines.get("line").unwrap() - 30.0).abs() < 1e-5);
    assert_eq!(result.generators.get("held"), Some(&50.0));
    assert!(result.shed.get("load").unwrap().abs() < 1e-5 && result.binding.is_empty());
}

#[test]
fn a_dc_optimal_power_flow_serves_a_converter() {
    let mut model = monopole(50.0);
    for side in ["a", "b"] {
        model.external_grids.remove(&format!("grid {side}"));
    }
    model
        .lines
        .insert("tie", Line::new("a far", "b far", 1.0, 5.0));
    let mut g = Generator::new("a far", 0.0, 0.0);
    (g.voltage, g.p_min, g.p_max) = (Some(100.0), Some(-500.0), Some(500.0));
    g.cost = Some(gridoxide::model::cost::CostCurve::Polynomial {
        coefficients: vec![0.0, 20.0],
    });
    model.generators.insert("g", g);
    model.nodes.get_mut("a far").unwrap().reference = Some(0.0);
    model.loads.insert("load", Load::new("b near", 80.0, 0.0));
    let result = dc_solved(&model);
    let (a, b) = (
        result.converters.get("a").unwrap(),
        result.converters.get("b").unwrap(),
    );
    assert!((b + 50.0).abs() < 1e-6 && *a > 50.0, "{a} {b}");
    // The link's losses are served too.
    let fed = result.generators.get("g").unwrap();
    assert!((fed - (80.0 + a + b)).abs() < 1e-5, "{fed}");
}

/// What is apart is refused, and solved without it once it is taken out of service.
#[test]
fn an_optimal_power_flow_takes_the_largest_part() {
    let mut model = fed_over_a_line([None; 2]);
    assert!(from_model::keep_largest_part(&mut model).unwrap().is_none());
    let alone = dc_solved(&model).cost;
    model.nodes.insert("apart", Node::new(100.0));
    model.loads.insert("other", Load::new("apart", 7.0, 0.0));
    model
        .generators
        .insert("small", Generator::new("apart", 7.0, 0.0));
    assert!(from_model::dc_problem(&model, DcApproximation::IgnoreG).is_err());
    let note = from_model::keep_largest_part(&mut model).unwrap().unwrap();
    assert!(note.contains("1 generator(s) and 7.0 MW"), "{note}");
    assert!(!model.loads.get("other").unwrap().in_service);
    assert!(!model.generators.get("small").unwrap().in_service);
    assert!(model.loads.get("load").unwrap().in_service);
    assert!((dc_solved(&model).cost - alone).abs() < 1e-6);
}

/// A node per entry of `areas`, in a row, each with a generator that holds its voltage and a load.
/// The first has the angle reference.
fn row(areas: &[(Option<&str>, f64, f64)]) -> Model {
    let mut model = Model::default();
    for (k, (area, generation, load)) in areas.iter().enumerate() {
        let id = format!("n{k}");
        let node = Node {
            area: area.map(str::to_string),
            ..Node::new(110.0)
        };
        model.nodes.insert(&*id, node);
        if let Some(area) = area {
            model.areas.insert(*area, Area::default());
        }
        if *generation > 0.0 {
            let mut g = Generator::new(&*id, *generation, 0.0);
            g.voltage = Some(110.0);
            model.generators.insert(format!("g{k}"), g);
        }
        model
            .loads
            .insert(format!("l{k}"), Load::new(&*id, *load, 5.0));
        if k > 0 {
            let line = Line::new(format!("n{}", k - 1), &*id, 1.0, 8.0);
            model.lines.insert(format!("line {k}"), line);
        }
    }
    model.nodes.get_mut("n0").unwrap().reference = Some(0.0);
    model
}

fn held(model: &Model) -> PowerFlow<f64> {
    let options = PowerFlowOptions {
        area_interchange: Some(model.area_interchange().unwrap()),
        max_outer_iter: 60,
        ..options()
    };
    let result = model.power_flow(options).unwrap();
    assert!(result.converged);
    result
}

/// That each node's generators and loads are what leaves it by its lines.
fn balances(model: &Model, result: &PowerFlow<f64>) {
    for id in model.nodes.ids() {
        let mut p = 0.0;
        for (g, flow) in result.generators.iter() {
            p += if model.generators.get(g).unwrap().node == *id {
                flow.p
            } else {
                0.0
            };
        }
        for (_, load) in model.loads.iter().filter(|(_, l)| l.node == *id) {
            p -= load.p.total();
        }
        for (c, flow) in result.converters.iter() {
            p -= if model.converters.get(c).unwrap().node == *id {
                flow.p
            } else {
                0.0
            };
        }
        for (l, ends) in result.lines.iter() {
            let line = model.lines.get(l).unwrap();
            p -= if line.from == *id { ends[0].p } else { 0.0 };
            p -= if line.to == *id { ends[1].p } else { 0.0 };
        }
        assert!(p.abs() < 2e-3, "{id}: {p} MW too much");
    }
}

#[test]
fn areas_export_what_they_are_scheduled_to() {
    let mut model = row(&[
        (Some("west"), 100.0, 60.0),
        (Some("west"), 40.0, 60.0),
        (Some("east"), 30.0, 40.0),
        (Some("east"), 60.0, 40.0),
    ]);
    // A second one beside the first, for the two to share what that node has to move.
    let twin = Generator::new("n3", 20.0, 0.0);
    model.generators.insert("twin", twin);
    let before = solved(&model);
    let east = *before.areas.get("east").unwrap();
    assert!(
        (east - 30.0).abs() < 1.0,
        "110 MW less 80 MW and losses: {east}"
    );
    let lost = before
        .lines
        .get("line 2")
        .unwrap()
        .iter()
        .map(|f| f.p)
        .sum::<f64>();
    let both = before.areas.get("west").unwrap() + east;
    assert!(
        (both - lost).abs() < 1e-6,
        "they differ by the loss of the line between"
    );

    assert!(matches!(
        model.area_interchange(),
        Err(ModelError::Missing { .. })
    ));
    model.areas.get_mut("east").unwrap().export = Some(-10.0);
    let after = held(&model);
    assert!((after.areas.get("east").unwrap() + 10.0).abs() < 2e-3);
    let p = |r: &PowerFlow<f64>, id: &str| r.generators.get(id).unwrap().p;
    // By output: 30, 60 and 20 of 110.
    let moved = |id: &str| p(&after, id) - p(&before, id);
    assert!(moved("g2") < -10.0);
    assert!((moved("g3") / moved("g2") - 2.0).abs() < 1e-6);
    assert!((moved("twin") / moved("g2") - 2.0 / 3.0).abs() < 1e-6);
    balances(&model, &before);
    balances(&model, &after);
    // The area with the reference has no schedule, and takes up the rest by output too.
    assert!((p(&after, "g0") / p(&after, "g1") - 2.5).abs() < 1e-4);
    assert!(after.notes.is_empty(), "{:?}", after.notes);

    model.areas.get_mut("west").unwrap().export = Some(50.0);
    model.generators.get_mut("g3").unwrap().p_min = Some(50.0);
    let notes = held(&model).notes;
    let said = |kind: Kind, id: &str| notes.iter().any(|n| n.kind == kind && n.ids == [id]);
    assert!(said(Kind::AreaFollows, "west"), "{notes:?}");
    assert!(said(Kind::PastActiveLimit, "g3"), "{notes:?}");
    for g in ["g2", "g3", "twin"] {
        model.generators.get_mut(g).unwrap().p = 0.0.into();
    }
    let notes = held(&model).notes;
    assert!(
        (notes.iter()).any(|n| n.kind == Kind::ExportNotHeld && n.ids == ["east"]),
        "{notes:?}"
    );
}

#[test]
fn a_shared_slack_is_in_the_generators_output() {
    let model = row(&[(None, 100.0, 60.0), (None, 40.0, 60.0), (None, 30.0, 80.0)]);
    let buses = model.balanced().unwrap().buses.clone();
    let options = PowerFlowOptions {
        distribute_slack: Some(gridoxide::powerflow::outerloop::SlackDistribution::uniform(
            &buses,
        )),
        max_outer_iter: 60,
        ..options()
    };
    let result = model.power_flow(options).unwrap();
    let moved = |id: &str, p: f64| result.generators.get(id).unwrap().p - p;
    assert!(moved("g1", 40.0) > 5.0);
    assert!((moved("g0", 100.0) - moved("g1", 40.0)).abs() < 1e-3);
    balances(&model, &result);
    let all = moved("g0", 100.0) + moved("g1", 40.0) + moved("g2", 30.0);
    let shared = result.islands[0].shared.unwrap();
    assert!((shared - all).abs() < 1e-6, "{shared} {all}");
}

#[test]
fn a_dc_link_between_areas_is_part_of_their_export() {
    let mut model = row(&[
        (Some("west"), 100.0, 60.0),
        (Some("east"), 30.0, 40.0),
        (Some("east"), 60.0, 40.0),
    ]);
    for (id, ground) in [("w+", None), ("e+", None), ("earth", Some(0.0))] {
        let node = DcNode {
            ground,
            ..Default::default()
        };
        model.dc_nodes.insert(id, node);
    }
    model.dc_lines.insert("cable", DcLine::new("w+", "e+", 2.0));
    let w = Converter::new("n0", "w+", "earth", holds_dc(200.0));
    model.converters.insert("w", w);
    let control = ConverterControl::Power { target: 25.0 };
    let e = Converter::new("n1", "e+", "earth", control);
    model.converters.insert("e", e);
    let before = solved(&model);
    let tie = before.lines.get("line 1").unwrap();
    assert!((before.areas.get("east").unwrap() - tie[1].p - 25.0).abs() < 1e-6);
    let west = before.converters.get("w").unwrap().p;
    assert!((before.areas.get("west").unwrap() - tie[0].p - west).abs() < 1e-6);

    model.areas.get_mut("east").unwrap().export = Some(5.0);
    let after = held(&model);
    assert!((after.areas.get("east").unwrap() - 5.0).abs() < 2e-3);
    balances(&model, &after);

    // Within an area it is no export.
    model.converters.get_mut("w").unwrap().node = "n2".into();
    let within = solved(&model);
    let tie = within.lines.get("line 1").unwrap();
    assert!((within.areas.get("east").unwrap() - tie[1].p).abs() < 1e-6);
}

#[test]
fn a_transformer_with_three_windings_is_inside_its_area() {
    let mut model = row(&[(Some("a"), 50.0, 10.0), (Some("b"), 20.0, 10.0)]);
    for (id, kv) in [("mv", 20.0), ("lv", 10.0)] {
        let node = Node {
            area: Some("b".into()),
            ..Node::new(kv)
        };
        model.nodes.insert(id, node);
        model.loads.insert(id, Load::new(id, 8.0, 2.0));
    }
    let three = Transformer3::new(
        ["n1", "mv", "lv"].map(String::from),
        [110.0, 20.0, 10.0],
        [0.5, 0.02, 0.005],
        [15.0, 0.5, 0.1],
    );
    model.transformers3.insert("t", three);
    let result = solved(&model);
    let tie = result.lines.get("line 1").unwrap();
    assert!((result.areas.get("b").unwrap() - tie[1].p).abs() < 1e-9);
    model.nodes.get_mut("mv").unwrap().area = Some("c".into());
    assert!(matches!(
        model.power_flow(options()),
        Err(ModelError::Invalid(_))
    ));
}

/// The angle reference is a busbar's node, and the generator that holds it is at another one behind a
/// closed switch. With the switch a branch, the generator is the reference all the same, and not the
/// first one there is.
#[test]
fn a_reference_is_held_across_a_kept_switch() {
    let mut model = Model::default();
    for id in ["other", "busbar", "machine", "load"] {
        model.nodes.insert(id, Node::new(110.0));
    }
    model.nodes.get_mut("busbar").unwrap().reference = Some(5.0);
    let coupler = Switch {
        name: None,
        from: "busbar".into(),
        to: "machine".into(),
        open: false,
    };
    model.switches.insert("coupler", coupler);
    model
        .lines
        .insert("a", Line::new("busbar", "load", 1.0, 10.0));
    model
        .lines
        .insert("b", Line::new("other", "load", 1.0, 10.0));
    model.loads.insert("load", Load::new("load", 60.0, 10.0));
    for (id, node, p) in [("first", "other", 20.0), ("second", "machine", 40.0)] {
        let mut g = Generator::new(node, p, 0.0);
        g.voltage = Some(112.0);
        model.generators.insert(id, g);
    }
    let merged = model.power_flow(Default::default()).unwrap();
    let keep = ["coupler"].into_iter().collect();
    let kept = BalancedNetwork::retaining(&model, &keep).unwrap();
    assert_eq!(kept.notes, []);
    let kept = kept.solve(&model, Default::default()).unwrap().flow;
    for (id, v) in merged.voltages.iter() {
        let here = kept.voltages.get(id).unwrap();
        assert!((here.angle - v.angle).abs() < 1e-3, "{id}: {here:?} {v:?}");
    }
    assert!((kept.voltages.get("machine").unwrap().angle - 5.0).abs() < 1e-9);

    // With it open, nothing at the busbar holds it.
    model.switches.get_mut("coupler").unwrap().open = true;
    let open = BalancedNetwork::retaining(&model, &keep).unwrap();
    assert!(
        open.notes
            .iter()
            .any(|n| n.kind == Kind::ReferenceUnheld && n.ids == ["busbar"])
    );
}

/// The angle reference is a node that a machine holds from another one. The machine supplies all the
/// reactive power that takes: at the reference itself there is nothing that could.
///
/// With a generator at the reference too, nothing says how they share it, and the machine feeds in
/// what it is stated to.
#[test]
fn a_machine_holds_the_reference_from_afar() {
    let mut model = Model::default();
    for id in ["machine", "grid"] {
        model.nodes.insert(id, Node::new(110.0));
    }
    model.nodes.get_mut("grid").unwrap().reference = Some(0.0);
    model
        .lines
        .insert("a", Line::new("machine", "grid", 1.0, 10.0));
    model.loads.insert("load", Load::new("grid", 60.0, 25.0));
    let mut g = Generator::new("machine", 60.0, 5.0);
    g.voltage = Some(112.0);
    g.voltage_node = Some("grid".into());
    model.generators.insert("g", g);
    let flow = model.power_flow(Default::default()).unwrap();
    assert!(flow.converged);
    assert!((flow.voltages.get("grid").unwrap().kv - 112.0).abs() < 1e-9);
    let [_, to] = flow.lines.get("a").unwrap();
    assert!((to.q + 25.0).abs() < 0.1, "{to:?}");
    assert!(flow.generators.get("g").unwrap().q > 25.0);

    let mut other = Generator::new("grid", 0.0, 0.0);
    other.voltage = Some(112.0);
    model.generators.insert("other", other);
    let flow = model.power_flow(Default::default()).unwrap();
    assert!(flow.converged);
    assert!(
        flow.notes
            .iter()
            .any(|n| n.kind == Kind::StatedReactive && n.ids == ["g"])
    );
    assert!((flow.generators.get("g").unwrap().q - 5.0).abs() < 1e-6);
}

/// What a batch takes of the network the model keeps until the model changes, and a copy keeps it
/// until the copy changes: neither sees the other's changes.
#[test]
fn a_batch_follows_the_model_and_its_copies() {
    use gridoxide::model::{BatchOptions, Change};

    let alone = |model: &Model| {
        let found = (model.power_flows(&[Change::default()], BatchOptions::default())).unwrap();
        let expected = model.power_flow(options()).unwrap();
        for (j, node) in found.nodes.iter().enumerate() {
            let v = expected.voltages.get(node).unwrap();
            assert!((found.v_pu[j] - v.pu).abs() < 1e-6, "{node}");
        }
        found.v_pu
    };
    let mut model = matpower::to_model(&case("matpower/case14.m")).unwrap();
    let before = alone(&model);

    let mut copy = model.clone();
    let load = copy.loads.ids()[3].clone();
    copy.loads.get_mut(&load).unwrap().p = Power::Balanced(80.0);
    let of_copy = alone(&copy);
    assert!(
        of_copy
            .iter()
            .zip(&before)
            .any(|(a, b)| (a - b).abs() > 1e-4)
    );
    assert_eq!(alone(&model), before);

    let line = model.lines.ids()[2].clone();
    model.lines.get_mut(&line).unwrap().in_service = false.into();
    let after = alone(&model);
    assert!(after.iter().zip(&before).any(|(a, b)| (a - b).abs() > 1e-4));
    assert_eq!(alone(&copy), of_copy);
}

/// Reactive limits hold however the imbalance is shared, and a solve that stops before they do says
/// so.
#[test]
fn reactive_limits_hold_whoever_shares_the_imbalance() {
    use gridoxide::model::{ImbalanceSharing, Kind};
    let (model, _) = gridoxide::load::open(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/benchmark-grids/matpower/case1354pegase.m"
    ))
    .unwrap();
    let solve = |sharing, max_outer_iter: Option<usize>| {
        let mut options = PowerFlowOptions {
            enforce_q_limits: true,
            distribute_slack: model.slack_distribution(sharing).unwrap(),
            ..Default::default()
        };
        options.max_outer_iter = max_outer_iter.unwrap_or(options.max_outer_iter);
        let flow = model.power_flow(options).unwrap();
        assert!(flow.converged);
        let past = (model.generators.iter())
            .filter(|(id, g)| {
                let q = flow.generators.get(id).unwrap().q;
                g.q_max.is_some_and(|max| q > max + 1e-3)
                    || g.q_min.is_some_and(|min| q < min - 1e-3)
            })
            .count();
        let noted = flow
            .notes
            .iter()
            .any(|n| n.kind == Kind::ControlsNotSettled);
        (past, noted)
    };
    for sharing in [
        ImbalanceSharing::Reference,
        ImbalanceSharing::Capability,
        ImbalanceSharing::Equal,
    ] {
        assert_eq!(solve(sharing, None), (0, false), "{sharing:?}");
    }
    let (past, noted) = solve(ImbalanceSharing::Capability, Some(5));
    assert!(past > 0 && noted);
}
