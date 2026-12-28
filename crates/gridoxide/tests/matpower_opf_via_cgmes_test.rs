//! PGLib-OPF cases solved twice: read directly (`matpower::to_model`), and converted to
//! CGMES by cimoxide-import and read back through `cgmes::model`, their costs and angle limits
//! through a `.gridox.json` file.
//!
//! With the ratings read as MVA, both are the same problem, so the optima must agree far closer
//! than PGLib's five digits can say; and both must reach the objectives `BASELINE.md` lists.
//! With the ratings read as currents, which is what CGMES has them be, there is no published
//! value to compare with: there the answer is held to what it claims.

use std::path::{Path, PathBuf};

use gridoxide::cgmes::model::{add_gridox, to_model};
use gridoxide::cgmes::{CgmesTopologyMode, CimDataset, load_profiles};
use gridoxide::gridox_file::GridoxFile;
use gridoxide::matpower::{self, MatpowerCase};
use gridoxide::model::Kind;
use gridoxide::model::Model;
use gridoxide::network::branch_flow::Terminal;
use gridoxide::opf::ac::{
    AcOpf, AcOpfFormulation, AcOpfNetwork, AcOpfOptions, AcOpfResult, RatedQuantity,
};
use gridoxide::opf::dc::{DcGenerator, DcLoad, DcOpf, DcOpfNetwork, DcOpfOptions, DcOpfResult};
use gridoxide::opf::from_model;
use gridoxide::opf::ipm::IpmSolver;
use gridoxide::opf::nlp::NonlinearProblem;
use gridoxide::opf::{OptStatus, Solver};
use gridoxide::powerflow::linear::btheta::dc_branches;
use gridoxide::powerflow::linear::{DcApproximation, DcOptions};
use gridoxide::powerflow::{PowerFlowInit, PowerFlowOptions};

/// PGLib v23.07's DC and AC objectives, from `BASELINE.md`. Infinite where it has none: the
/// DC problem is infeasible within the `__sad` variant's angle limits.
const PUBLISHED: &[(&str, f64, f64)] = &[
    ("pglib_opf_case14_ieee", 2.0515e3, 2.1781e3),
    ("pglib_opf_case14_ieee__api", 4.7976e3, 5.9994e3),
    ("pglib_opf_case14_ieee__sad", f64::INFINITY, 2.7768e3),
    ("pglib_opf_case118_ieee", 9.3101e4, 9.7214e4),
    ("pglib_opf_case118_ieee__api", 2.3129e5, 2.4961e5),
    ("pglib_opf_case118_ieee__sad", f64::INFINITY, 1.0516e5),
    ("pglib_opf_case300_ieee", 5.1785e5, 5.6522e5),
    ("pglib_opf_case300_ieee__api", 6.5984e5, 6.8604e5),
    ("pglib_opf_case300_ieee__sad", 5.2729e5, 5.6570e5),
    ("pglib_opf_case1354_pegase", 1.2182e6, 1.2588e6),
];

fn converted(name: &str) -> (MatpowerCase, CimDataset, GridoxFile) {
    let variant = name.rsplit_once("__").map_or("", |(_, v)| v);
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/benchmark-grids/pglib")
        .join(variant)
        .join(format!("{name}.m"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "{}: {e} — run `git submodule update --init testdata/benchmark-grids`",
            path.display()
        )
    });
    let model = cimimport::matpower(name, &text, &Default::default()).expect("convert");
    // A directory per test: they run at once, and several convert case14.
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("matpower-opf-via-cgmes")
        .join(format!("{name}-{:?}", std::thread::current().id()));
    std::fs::create_dir_all(&dir).expect("create dir");
    let paths: Vec<PathBuf> = model
        .files
        .iter()
        .map(|(file, xml)| {
            let path = dir.join(Path::new(file).file_name().unwrap());
            std::fs::write(&path, xml).expect("write profile");
            path
        })
        .collect();
    let refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    let ds = load_profiles(&refs).expect("decode the converted profiles");
    let case = matpower::parse(&text).unwrap();
    let file = gridox_file(&model);
    assert_eq!(file.costs.len(), case.gens.len());
    (case, ds, file)
}

/// The case's `.gridox.json` with what its conversion left out and no more.
fn unread(converted: &cimimport::Converted) -> GridoxFile {
    GridoxFile {
        models: converted.models.clone(),
        source: Some(serde_json::from_str(&converted.source.to_json("case.m")).unwrap()),
        ..Default::default()
    }
}

/// The case's `.gridox.json`, as it is kept: written, and read back.
fn gridox_file(converted: &cimimport::Converted) -> GridoxFile {
    let mut file = unread(converted);
    matpower::take_from_source(&mut file).unwrap();
    let read = GridoxFile::parse(&file.to_json()).unwrap();
    assert_eq!(read, file);
    read
}

fn model(ds: &CimDataset, costs: &GridoxFile) -> Model {
    let mut model = to_model(ds, CgmesTopologyMode::Auto).unwrap();
    add_gridox(&mut model, ds, costs);
    model
}

/// The AC problem of `model`, its current limits read as `ratings`.
fn network(model: &Model, ratings: RatedQuantity) -> AcOpfNetwork {
    let options = AcOpfOptions::default();
    let mut network = from_model::problem(model, &options).unwrap().network;
    for limit in &mut network.end_limits {
        limit.quantity = ratings;
    }
    network
}

fn ac(network: AcOpfNetwork, formulation: AcOpfFormulation) -> AcOpfResult {
    let options = AcOpfOptions {
        formulation,
        ..Default::default()
    };
    let result = AcOpf::build(network, options).unwrap().solve().unwrap();
    assert_eq!(result.status, OptStatus::Optimal);
    assert!(result.violation < 1e-6, "violation {}", result.violation);
    result
}

/// The DC-OPF of a case read directly, which has no reader of its own: from its AC-OPF.
fn direct_dc(ac: &AcOpfNetwork, use_transformer_ratio: bool) -> DcOpfNetwork {
    let mut p = ac.p_load.clone();
    for (at, y) in &ac.shunts {
        p[*at] += y.re;
    }
    DcOpfNetwork {
        n_buses: ac.n_buses,
        reference: ac.reference,
        branches: dc_branches(
            &ac.lines,
            &ac.transformers,
            DcOptions {
                approximation: DcApproximation::IgnoreG,
                use_transformer_ratio,
            },
        ),
        limits: ac.limits.clone(),
        generators: ac
            .generators
            .iter()
            .map(|g| DcGenerator {
                index: g.index,
                bus: g.bus,
                p_min: g.p_min,
                p_max: g.p_max,
                cost: g.cost.clone(),
            })
            .collect(),
        loads: p
            .into_iter()
            .enumerate()
            .map(|(bus, p)| DcLoad {
                bus,
                p,
                sheddable: true,
            })
            .collect(),
        angle_limits: ac.angle_limits.clone(),
        base_mva: ac.base_mva,
    }
}

/// How far apart two DC answers are: nothing where neither problem has one.
fn dc_gap(a: &DcOpfResult, published: f64) -> f64 {
    match (a.status == OptStatus::Optimal, published.is_finite()) {
        (true, true) => gap(a.objective, published),
        (false, false) => 0.0,
        _ => f64::INFINITY,
    }
}

fn dc(network: DcOpfNetwork) -> DcOpfResult {
    let problem = DcOpf::build(
        network,
        DcOpfOptions {
            allow_shedding: false,
            ..Default::default()
        },
    )
    .unwrap();
    problem.interpret(&IpmSolver::new().solve(problem.problem()).unwrap())
}

fn gap(a: f64, b: f64) -> f64 {
    (a - b) / b
}

#[test]
fn a_converted_case_has_the_optimum_of_the_case() {
    compare(false);
}

/// The 1,354-bus case. Ignored for its time, a minute unoptimised: run with
/// `--release -- --ignored`.
#[test]
#[ignore]
fn the_large_case_has_the_optimum_of_the_case() {
    compare(true);
}

fn compare(large: bool) {
    let mut failed = Vec::new();
    for &(name, published_dc, published_ac) in PUBLISHED
        .iter()
        .filter(|(name, ..)| (*name == "pglib_opf_case1354_pegase") == large)
    {
        let (case, ds, file) = converted(name);
        let through = model(&ds, &file);
        let through_ac = network(&through, RatedQuantity::ApparentPower);
        let through_dc = from_model::dc_problem(&through, DcApproximation::IgnoreG)
            .unwrap()
            .network;
        assert!(through.generators.iter().all(|(_, g)| g.cost.is_some()));
        let direct = matpower::to_model(&case).unwrap();
        let case = network(&direct, RatedQuantity::ApparentPower);
        let direct = ac(case.clone(), AcOpfFormulation::default());
        let result = ac(through_ac, AcOpfFormulation::default());
        let direct_dc_objective = {
            let result = dc(direct_dc(&case, true));
            if result.status == OptStatus::Optimal {
                result.objective
            } else {
                f64::INFINITY
            }
        };
        for (what, gap, agree) in [
            ("AC, direct", gap(result.objective, direct.objective), 1e-9),
            ("AC, published", gap(result.objective, published_ac), 1e-4),
            (
                "DC, direct",
                dc_gap(&dc(through_dc), direct_dc_objective),
                1e-6,
            ),
            // PowerModels, which PGLib's figures are from, leaves tap ratios out of its DC
            // model; gridoxide, as MATPOWER, has them in.
            (
                "DC without ratios, published",
                dc_gap(&dc(direct_dc(&case, false)), published_dc),
                1e-4,
            ),
        ] {
            eprintln!("{name}: {what} {gap:.1e}");
            if gap.abs() > agree {
                failed.push(format!("{name}: {what} {gap:.1e}"));
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

#[test]
fn current_ratings_are_held_in_amperes() {
    for name in ["pglib_opf_case30_ieee", "pglib_opf_case118_ieee"] {
        let (_, ds, file) = converted(name);
        let model = model(&ds, &file);
        let amperes = network(&model, RatedQuantity::Current);
        let result = ac(amperes.clone(), AcOpfFormulation::default());

        // No end carries more than its rating, by its own flow and voltage.
        let mut highest = 0.0f64;
        for l in &amperes.end_limits {
            let (p, q) = match l.terminal {
                Terminal::From => result.flows[l.branch],
                Terminal::To => result.flows_to[l.branch],
            };
            let (from, to) = match l.branch.checked_sub(amperes.lines.len()) {
                None => {
                    let line = &amperes.lines[l.branch];
                    (line.from, line.to)
                }
                Some(k) => {
                    let t = &amperes.transformers[k];
                    (t.from, t.to)
                }
            };
            let bus = if l.terminal == Terminal::From {
                from
            } else {
                to
            };
            let current = p.hypot(q) / amperes.base_mva / result.magnitudes[bus];
            highest = highest.max(current / l.rate);
        }
        assert!(highest < 1.0 + 1e-6, "{name}: {highest}");
        assert!(highest > 1.0 - 1e-4, "{name}: no rating binds ({highest})");
        let reported = result.ratings.iter().map(|r| r.loading).fold(0.0, f64::max);
        assert!((reported - highest).abs() < 1e-9, "{name}");

        // Both formulations are the one problem.
        let branch_flow = ac(amperes.clone(), AcOpfFormulation::BranchFlow);
        assert!(
            gap(branch_flow.objective, result.objective).abs() < 1e-6,
            "{name}: {} and {}",
            branch_flow.objective,
            result.objective
        );

        // It is another problem than the MVA one.
        let in_mva = ac(
            network(&model, RatedQuantity::ApparentPower),
            AcOpfFormulation::default(),
        );
        assert!(
            gap(result.objective, in_mva.objective).abs() > 1e-5,
            "{name}"
        );
    }
}

/// Where every voltage is 1, a current rating and an MVA rating are one limit.
#[test]
fn the_two_readings_of_a_rating_meet_at_nominal_voltage() {
    let (_, ds, file) = converted("pglib_opf_case14_ieee");
    let model = model(&ds, &file);
    let slack = |ratings, volts: f64| {
        let network = network(&model, ratings);
        let (n, limits) = (network.n_buses, network.end_limits.len());
        let model = AcOpf::build(network, AcOpfOptions::default()).unwrap();
        let mut x = model.initial_point();
        for i in 0..n {
            x[i] = 0.01 * (i * 7 % 11) as f64;
            x[n + i] = volts;
        }
        let (value, (_, most)) = (model.constraints(&x), model.constraint_bounds());
        (2 * n..2 * n + limits)
            .map(|r| most[r] - value[r])
            .collect::<Vec<f64>>()
    };
    let apart = |volts| {
        slack(RatedQuantity::Current, volts)
            .iter()
            .zip(slack(RatedQuantity::ApparentPower, volts))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    };
    assert!(apart(1.0) < 1e-12);
    assert!(apart(0.95) > 1e-2);
}

/// The analytic Jacobian and Hessian of a current rating, against central differences.
#[test]
fn the_derivatives_of_a_current_rating_are_its_own() {
    let (_, ds, file) = converted("pglib_opf_case14_ieee");
    let model = model(&ds, &file);
    let network = network(&model, RatedQuantity::Current);
    for formulation in [AcOpfFormulation::BusInjection, AcOpfFormulation::BranchFlow] {
        let model = AcOpf::build(
            network.clone(),
            AcOpfOptions {
                formulation,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(model.has_current_limits());
        let (n, m) = (model.n_vars(), model.n_constraints());
        // Off flat, differently at every variable.
        let x: Vec<f64> = model
            .initial_point()
            .iter()
            .enumerate()
            .map(|(i, v)| v + 0.02 * ((i * 7 % 11) as f64 / 11.0 - 0.4))
            .collect();
        let y: Vec<f64> = (0..m).map(|i| (i * 5 % 13) as f64 / 13.0 - 0.6).collect();
        let dense = |entries: Vec<(usize, usize, f64)>, rows: usize| {
            let mut out = vec![vec![0.0; n]; rows];
            for (r, c, v) in entries {
                out[r][c] += v;
            }
            out
        };
        let jacobian = dense(model.jacobian(&x), m);
        let hessian = dense(model.lagrangian_hessian(&x, &y), n);
        // ∇f − Jᵀy, whose derivative the Hessian is.
        let slope = |x: &[f64]| {
            let mut out = model.gradient(x);
            for (r, c, v) in model.jacobian(x) {
                out[c] -= y[r] * v;
            }
            out
        };
        let h = 1e-6;
        for k in 0..n {
            let moved = |by: f64| {
                let mut x = x.clone();
                x[k] += by;
                x
            };
            let (up, down) = (moved(h), moved(-h));
            let (c_up, c_down) = (model.constraints(&up), model.constraints(&down));
            for r in 0..m {
                let numeric = (c_up[r] - c_down[r]) / (2.0 * h);
                assert!(
                    (numeric - jacobian[r][k]).abs() < 1e-5 * numeric.abs().max(1.0),
                    "{formulation:?} row {r} column {k}: {} and {numeric}",
                    jacobian[r][k]
                );
            }
            let (s_up, s_down) = (slope(&up), slope(&down));
            for r in 0..n {
                let numeric = (s_up[r] - s_down[r]) / (2.0 * h);
                assert!(
                    (numeric - hessian[r][k]).abs() < 1e-4 * numeric.abs().max(1.0),
                    "{formulation:?} Hessian {r},{k}: {} and {numeric}",
                    hessian[r][k]
                );
            }
        }
    }
}

/// A rating's price is what relaxing it saves, in both readings of it.
#[test]
fn the_price_of_a_rating_is_what_more_of_it_saves() {
    let (_, ds, file) = converted("pglib_opf_case30_ieee");
    let model = model(&ds, &file);
    for ratings in [RatedQuantity::Current, RatedQuantity::ApparentPower] {
        let network = network(&model, ratings);
        let result = ac(network.clone(), AcOpfFormulation::default());
        let (k, dearest) = result
            .ratings
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.price.total_cmp(&b.1.price))
            .unwrap();
        assert!(dearest.loading > 1.0 - 1e-5 && dearest.price > 0.0);
        assert_eq!(network.end_limits[k].branch, dearest.branch);
        // A small step either way: the price holds until another limit binds.
        let with = |mva: f64| {
            let mut network = network.clone();
            network.end_limits[k].rate += mva / network.base_mva;
            ac(network, AcOpfFormulation::default()).objective
        };
        let step = 0.02;
        let saved = (with(-step) - with(step)) / (2.0 * step);
        assert!(
            gap(dearest.price, saved).abs() < 1e-4,
            "{ratings:?}: {} priced, {saved} saved",
            dearest.price
        );
        // An end well below its rating is free.
        for end in result.ratings.iter().filter(|r| r.loading < 0.9) {
            assert!(end.price < 1e-3, "{end:?}");
        }
    }
}

/// The file names the model it was made from, and a case without costs still gives its limits.
#[test]
fn the_file_belongs_to_the_converted_model() {
    let (case, ds, file) = converted("pglib_opf_case14_ieee");
    let fit = |file: &GridoxFile| gridoxide::cgmes::gridox::fit(file, &ds).1;
    assert_eq!(file.currency.as_deref(), Some("USD"));
    assert_eq!(fit(&file).same_model, Some(true));
    assert!(fit(&file).missing.is_empty());

    assert_eq!(file.angle_limits.len(), case.branch.len());
    // Nothing is in two places.
    assert_eq!(file.source, None);
}

const TWO: &str = "function mpc = two
mpc.version = '2';
mpc.baseMVA = 100;
mpc.bus = [1 3 0 0 0 0 1 1 0 110 1 1.1 0.9; 2 1 50 10 0 0 1 0.98 -2 220 1 1.1 0.9];
mpc.gen = [1 50 10 99 -99 1 100 1 100 0; 2 0 0 9 -9 1 100 1 10 0];
mpc.branch = [1 2 0.01 0.1 0 100 0 0 1 0 1 -20 30];
";

/// What of a case is not moved stays, and is not lost with what is.
#[test]
fn only_what_is_read_is_moved_out_of_the_source() {
    let of = |gencost: &str| {
        let text = format!("{TWO}mpc.gencost = [{gencost}];\n");
        let converted = cimimport::matpower("two", &text, &Default::default()).unwrap();
        let mut file = unread(&converted);
        let error = matpower::take_from_source(&mut file).err();
        assert_eq!(GridoxFile::parse(&file.to_json()).unwrap(), file);
        // The bus of the higher voltage is the second, where the converter puts end 1.
        let [limit] = &file.angle_limits[..] else {
            panic!("{file:?}");
        };
        assert_eq!((limit.min, limit.max), (Some(-30.0), Some(20.0)));
        (file, error.map(|e| e.to_string()))
    };
    let tables = |file: &GridoxFile| -> Vec<(String, String)> {
        let records = file.source.iter().flat_map(|s| &s.records);
        records.map(|r| (r.table.clone(), r.key.clone())).collect()
    };
    let at = |table: &str, key: &str| (table.to_string(), key.to_string());

    // Starting costs something, and reactive power has costs of its own.
    let active = "2 7 0 2 5 1 0; 2 0 0 2 8 0 0";
    let (file, error) = of(&format!("{active}; 2 0 0 2 1 0 0; 2 0 0 2 2 0 0"));
    assert_eq!((error, file.costs.len()), (None, 2));
    assert_eq!(
        tables(&file),
        [
            at("gencost", "1"),
            at("gencost_q", "1"),
            at("gencost_q", "2")
        ]
    );
    let start = &file.source.as_ref().unwrap().records[0].fields;
    assert_eq!(serde_json::json!(start), serde_json::json!({"STARTUP": 7}));

    // One cost that cannot be read leaves all where they are.
    for (gencost, why) in [
        (
            "2 0 0 4 1 1 5 1; 2 0 0 2 8 0 0 0",
            "row 1: a polynomial cost of degree 3",
        ),
        (
            "2 0 0 2 8 0 0 0; 1 0 0 2 5 0 5 9",
            "row 2: the points' outputs do not rise",
        ),
        ("2 0 0 2 8 0", "another number of rows"),
    ] {
        let (file, error) = of(gencost);
        let error = error.unwrap();
        assert!(error.contains(why), "{gencost}: {error}");
        assert!(file.costs.is_empty() && file.currency.is_none());
        assert_eq!(tables(&file).len(), gencost.split(';').count());
    }
}

#[test]
fn a_model_without_usable_costs_is_refused() {
    let (_, ds, file) = converted("pglib_opf_case14_ieee");
    let mut foreign = file;
    for c in &mut foreign.costs {
        c.machine = format!("{}x", c.machine);
    }
    for file in [GridoxFile::default(), foreign] {
        let error = from_model::solve(&model(&ds, &file), AcOpfOptions::default()).unwrap_err();
        assert!(error.to_string().contains("cost"), "{error}");
    }
}

/// A machine without a cost stays at its SSH's P, and the rest is dispatched around it.
#[test]
fn a_machine_without_a_cost_is_held() {
    let (_, ds, file) = converted("pglib_opf_case14_ieee");
    let all = file;
    let mut costs = all.clone();
    // The smaller of the two that have a range: the others could not meet the demand without
    // the larger.
    let held = costs.costs.remove(1).machine;
    let solve = |costs: &GridoxFile| {
        let result = from_model::solve(&model(&ds, costs), AcOpfOptions::default()).unwrap();
        assert_eq!(result.status, OptStatus::Optimal);
        result
    };
    let result = solve(&costs);
    let p = -ds.entries[&held].get_f64("RotatingMachine.p").unwrap();
    // It regulates voltage, so it is there still, for its Q.
    let output = result.generators.get(&held).unwrap();
    assert!((output.p - p).abs() < 1e-4 && output.q != 0.0);
    assert!((result.notes.iter()).any(|n| n.kind == Kind::NoCost && n.ids == [held.clone()]));
    // Priced, it is dispatched, and for less.
    let priced = model(&ds, &all);
    let cost = priced.generators.get(&held).unwrap().cost.as_ref().unwrap();
    let total = result.cost + cost.evaluate(p);
    assert!(solve(&all).cost <= total * (1.0 + 1e-6));
}

/// An ordinary power flow on the optimal dispatch, its machines at the optimal P and holding the
/// optimal voltages, arrives at the optimum's state and overloads nothing.
#[test]
fn a_power_flow_on_the_optimal_dispatch_overloads_nothing() {
    let (_, ds, file) = converted("pglib_opf_case118_ieee");
    let mut model = model(&ds, &file);
    let optimum = from_model::solve(&model, AcOpfOptions::default()).unwrap();
    assert_eq!(optimum.status, OptStatus::Optimal);
    for (id, output) in optimum.generators.iter() {
        let g = model.generators.get_mut(id).unwrap();
        g.p = output.p.into();
        g.voltage = Some(optimum.voltages.get(&g.node).unwrap().kv);
    }
    let solved = model
        .power_flow(PowerFlowOptions {
            init: PowerFlowInit::Flat,
            tol: 1e-9,
            ..Default::default()
        })
        .unwrap();
    assert!(solved.converged);
    assert_eq!(solved.voltages.len(), optimum.voltages.len());
    for (id, v) in optimum.voltages.iter() {
        assert!((solved.voltages.get(id).unwrap().pu - v.pu).abs() < 1e-6);
    }

    let mut highest = 0.0f64;
    let mut load = |node: &str, p: f64, q: f64, amps: Option<f64>| {
        let Some(amps) = amps else { return };
        let kv = solved.voltages.get(node).unwrap().kv;
        highest = highest.max(p.hypot(q) / (3f64.sqrt() * kv) * 1e3 / amps);
    };
    for (id, l) in model.lines.iter() {
        let [from, to] = solved.lines.get(id).unwrap();
        load(&l.from, from.p, from.q, l.rating_a[0]);
        load(&l.to, to.p, to.q, l.rating_a[1]);
    }
    for (id, t) in model.transformers.iter() {
        let [from, to] = solved.transformers.get(id).unwrap();
        load(&t.from, from.p, from.q, t.rating_a[0]);
        load(&t.to, to.p, to.q, t.rating_a[1]);
    }
    assert!((highest - 1.0).abs() < 1e-5, "{highest}");
}

/// With the ratings as the currents CGMES has, the optima of two readers written apart.
#[test]
fn the_optima_with_current_ratings_are_the_recorded_ones() {
    for (name, cost) in [
        ("pglib_opf_case14_ieee", 2178.080428),
        ("pglib_opf_case14_ieee__api", 5688.572420),
        ("pglib_opf_case14_ieee__sad", 2776.788139),
        ("pglib_opf_case118_ieee", 97043.149042),
        ("pglib_opf_case118_ieee__sad", 105137.023398),
        ("pglib_opf_case300_ieee", 559798.449944),
    ] {
        let (_, ds, file) = converted(name);
        let model = model(&ds, &file);
        let result = from_model::solve(&model, AcOpfOptions::default()).unwrap();
        assert_eq!(result.status, OptStatus::Optimal, "{name}");
        let apart = gap(result.cost, cost);
        assert!(apart.abs() < 1e-7, "{name}: {apart:.1e}");
    }
}
