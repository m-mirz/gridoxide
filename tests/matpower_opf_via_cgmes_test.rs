//! PGLib-OPF cases solved twice: read directly (`matpower::to_model`), and converted to
//! CGMES by cimoxide-import and read back through `cgmes::opf`, their costs and angle limits
//! through a `.gridox.json` file.
//!
//! With the ratings read as MVA, both are the same problem, so the optima must agree far closer
//! than PGLib's five digits can say; and both must reach the objectives `BASELINE.md` lists.
//! With the ratings read as currents, which is what CGMES has them be, there is no published
//! value to compare with: there the answer is held to what it claims.

use std::path::{Path, PathBuf};

use gridoxide::branch_flow::{Terminal, branch_params, bus_voltages, terminal_flow};
use gridoxide::cgmes::opf::{CgmesOpf, CgmesOpfOptions, cgmes_to_opf};
use gridoxide::cgmes::{CimDataset, cgmes_to_network, load_profiles};
use gridoxide::gridox_file::GridoxFile;
use gridoxide::linear::btheta::dc_branches;
use gridoxide::linear::{DcApproximation, DcOptions};
use gridoxide::matpower::{self, MatpowerCase};
use gridoxide::opf::ac::{
    AcOpf, AcOpfFormulation, AcOpfNetwork, AcOpfOptions, AcOpfResult, RatedQuantity,
};
use gridoxide::opf::dc::{DcGenerator, DcLoad, DcOpf, DcOpfNetwork, DcOpfOptions, DcOpfResult};
use gridoxide::opf::ipm::IpmSolver;
use gridoxide::opf::nlp::NonlinearProblem;
use gridoxide::opf::{OptStatus, Solver};
use gridoxide::solver::SolveStatus;
use gridoxide::types::BusType;
use gridoxide::{PowerFlowInit, PowerFlowOptions, TapData};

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

fn converted(name: &str) -> (MatpowerCase, CimDataset) {
    let variant = name.rsplit_once("__").map_or("", |(_, v)| v);
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/benchmark-grids/pglib")
        .join(variant)
        .join(format!("{name}.m"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "{}: {e} — run `git submodule update --init tests/data/benchmark-grids`",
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
    (matpower::parse(&text).unwrap(), ds)
}

/// The case's `.gridox.json`, as it is kept: written, and read back.
fn gridox_file(case: &MatpowerCase, ds: &CimDataset) -> GridoxFile {
    let file = matpower::gridox_file(case, ds).unwrap();
    assert_eq!(file.costs.len(), case.gens.len());
    GridoxFile::parse(&file.to_json()).unwrap()
}

fn opf(ds: &CimDataset, costs: &GridoxFile, ratings: RatedQuantity) -> CgmesOpf {
    cgmes_to_opf(
        ds,
        costs,
        &CgmesOpfOptions {
            ratings,
            ..Default::default()
        },
    )
    .unwrap()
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
        let (case, ds) = converted(name);
        let through = opf(&ds, &gridox_file(&case, &ds), RatedQuantity::ApparentPower);
        assert_eq!(through.report.held, [], "{name}");
        assert_eq!(through.report.unused.len(), {
            let off = case.gens.iter().filter(|g| g[7] <= 0.0).count();
            off + case.branch.iter().filter(|b| b[10] == 0.0).count()
        });
        assert_eq!(through.report.default_voltage_limits, 0, "{name}");

        let model = matpower::to_model(&case).unwrap();
        let case = gridoxide::opf::from_model::problem(&model, &AcOpfOptions::default())
            .unwrap()
            .network;
        let direct = ac(case.clone(), AcOpfFormulation::default());
        let result = ac(through.ac.clone(), AcOpfFormulation::default());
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
                dc_gap(&dc(through.dc.clone()), direct_dc_objective),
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
        let (case, ds) = converted(name);
        let costs = gridox_file(&case, &ds);
        let amperes = opf(&ds, &costs, RatedQuantity::Current);
        let mva = opf(&ds, &costs, RatedQuantity::ApparentPower);
        let result = ac(amperes.ac.clone(), AcOpfFormulation::default());

        // No end carries more than its rating, by its own flow and voltage.
        let mut highest = 0.0f64;
        for l in &amperes.ac.end_limits {
            let (p, q) = match l.terminal {
                Terminal::From => result.flows[l.branch],
                Terminal::To => result.flows_to[l.branch],
            };
            let (from, to) = match l.branch.checked_sub(amperes.ac.lines.len()) {
                None => {
                    let line = &amperes.ac.lines[l.branch];
                    (line.from, line.to)
                }
                Some(k) => {
                    let t = &amperes.ac.transformers[k];
                    (t.from, t.to)
                }
            };
            let bus = if l.terminal == Terminal::From {
                from
            } else {
                to
            };
            let current = p.hypot(q) / amperes.ac.base_mva / result.magnitudes[bus];
            highest = highest.max(current / l.rate);
        }
        assert!(highest < 1.0 + 1e-6, "{name}: {highest}");
        assert!(highest > 1.0 - 1e-4, "{name}: no rating binds ({highest})");
        let reported = result.ratings.iter().map(|r| r.loading).fold(0.0, f64::max);
        assert!((reported - highest).abs() < 1e-9, "{name}");

        // Both formulations are the one problem.
        let branch_flow = ac(amperes.ac.clone(), AcOpfFormulation::BranchFlow);
        assert!(
            gap(branch_flow.objective, result.objective).abs() < 1e-6,
            "{name}: {} and {}",
            branch_flow.objective,
            result.objective
        );

        // It is another problem than the MVA one.
        let in_mva = ac(mva.ac.clone(), AcOpfFormulation::default());
        assert!(
            gap(result.objective, in_mva.objective).abs() > 1e-5,
            "{name}"
        );
    }
}

/// Where every voltage is 1, a current rating and an MVA rating are one limit.
#[test]
fn the_two_readings_of_a_rating_meet_at_nominal_voltage() {
    let (case, ds) = converted("pglib_opf_case14_ieee");
    let costs = gridox_file(&case, &ds);
    let slack = |ratings, volts: f64| {
        let network = opf(&ds, &costs, ratings).ac;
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
    let (case, ds) = converted("pglib_opf_case14_ieee");
    let network = opf(&ds, &gridox_file(&case, &ds), RatedQuantity::Current).ac;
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
    let (case, ds) = converted("pglib_opf_case30_ieee");
    let costs = gridox_file(&case, &ds);
    for ratings in [RatedQuantity::Current, RatedQuantity::ApparentPower] {
        let network = opf(&ds, &costs, ratings).ac;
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
    let (mut case, ds) = converted("pglib_opf_case14_ieee");
    let fit = |file: &GridoxFile| gridoxide::cgmes::gridox::fit(file, &ds).1;
    let file = gridox_file(&case, &ds);
    assert_eq!(file.currency.as_deref(), Some("USD"));
    assert_eq!(fit(&file).same_model, Some(true));
    assert!(fit(&file).missing.is_empty());

    let limits = file.angle_limits;
    assert_eq!(limits.len(), case.branch.len());
    // Another model has none of the generators.
    let error = matpower::gridox_file(&case, &CimDataset::default()).unwrap_err();
    assert!(error.to_string().contains("none of the case's generators"));
    case.gencost = None;
    let file = matpower::gridox_file(&case, &ds).unwrap();
    assert!(file.costs.is_empty() && file.currency.is_none());
    assert_eq!(file.angle_limits, limits);
}

#[test]
fn a_model_without_usable_costs_is_refused() {
    let (case, ds) = converted("pglib_opf_case14_ieee");
    let options = CgmesOpfOptions::default();
    let empty = cgmes_to_opf(&ds, &GridoxFile::default(), &options).unwrap_err();
    assert!(empty.to_string().starts_with("no costs"), "{empty}");
    let mut foreign = gridox_file(&case, &ds);
    for c in &mut foreign.costs {
        c.machine = format!("{}x", c.machine);
    }
    let foreign = cgmes_to_opf(&ds, &foreign, &options).unwrap_err();
    assert!(foreign.to_string().starts_with("no costs"), "{foreign}");
}

/// A machine without a cost stays at its SSH's P, and is listed; the rest is dispatched around it.
#[test]
fn a_machine_without_a_cost_is_held() {
    let (case, ds) = converted("pglib_opf_case14_ieee");
    let mut costs = gridox_file(&case, &ds);
    // The smaller of the two that have a range: the others could not meet the demand without
    // the larger.
    let held = costs.costs.remove(1).machine;
    let opf = opf(&ds, &costs, RatedQuantity::Current);
    assert_eq!(opf.report.held.len(), 1);
    assert_eq!(opf.report.held[0].mrid, held);
    assert_eq!(opf.report.held[0].note, "no cost");
    // It regulates voltage, so it is there still, for its Q.
    let k = opf.generator_ids.iter().position(|id| *id == held).unwrap();
    let result = ac(opf.ac.clone(), AcOpfFormulation::default());
    let p = -ds.entries[&held].get_f64("RotatingMachine.p").unwrap();
    assert!((result.p_gen[k] - p).abs() < 1e-6);
    assert!((opf.scheduled[k].0 - p).abs() < 1e-12);
    // Priced, it is dispatched, and for less.
    let all = gridox_file(&case, &ds);
    let free = cgmes_to_opf(&ds, &all, &CgmesOpfOptions::default()).unwrap();
    let cost = &free.ac.generators[k].cost.clone().unwrap();
    let free = ac(free.ac.clone(), AcOpfFormulation::default());
    let total = result.objective + cost.evaluate(p / opf.ac.base_mva);
    assert!(free.objective <= total * (1.0 + 1e-6));
}

/// An ordinary power flow on the optimal dispatch, its machines at the optimal P and holding the
/// optimal voltages, arrives at the optimum's state and overloads nothing.
#[test]
fn a_power_flow_on_the_optimal_dispatch_overloads_nothing() {
    let (case, ds) = converted("pglib_opf_case118_ieee");
    let opf = opf(&ds, &gridox_file(&case, &ds), RatedQuantity::Current);
    let result = ac(opf.ac.clone(), AcOpfFormulation::default());

    let net = cgmes_to_network(&ds, 100e6).unwrap();
    let base = opf.ac.base_mva;
    let mut buses = net.buses.clone();
    for (i, bus) in buses.iter_mut().enumerate() {
        let at = opf.bus_ids.iter().position(|id| *id == net.bus_ids[i]);
        let at = at.expect("the case is one island");
        assert_eq!(at, i);
        bus.p_spec = -opf.ac.p_load[i];
        bus.q_spec = -opf.ac.q_load[i];
        bus.voltage_mag = 1.0;
        bus.voltage_ang = 0.0;
        if bus.bus_type != BusType::Slack {
            bus.bus_type = BusType::PQ;
        }
    }
    for (k, g) in opf.ac.generators.iter().enumerate() {
        let bus = &mut buses[g.bus];
        bus.p_spec += result.p_gen[k] / base;
        bus.voltage_mag = result.magnitudes[g.bus];
        if bus.bus_type != BusType::Slack {
            bus.bus_type = BusType::PV;
        }
    }
    let solved = gridoxide::run_power_flow(
        buses,
        &net.lines,
        &net.transformers,
        &net.shunts,
        TapData::none(),
        PowerFlowOptions {
            init: PowerFlowInit::Flat,
            tol: 1e-9,
            ..Default::default()
        },
    );
    assert_eq!(solved.stats.status, SolveStatus::Converged);
    for (bus, v) in solved.buses.iter().zip(&result.magnitudes) {
        assert!((bus.voltage_mag - v).abs() < 1e-6);
    }

    let v = bus_voltages(&solved.buses);
    let branches = branch_params(&net.lines, &net.transformers);
    let mut highest = 0.0f64;
    for l in &opf.ac.end_limits {
        let branch = &branches[l.branch];
        let (p, q) = terminal_flow(branch, l.terminal, &v);
        let at = match l.terminal {
            Terminal::From => branch.from,
            Terminal::To => branch.to,
        };
        highest = highest.max(p.hypot(q) / v[at].norm() / l.rate);
    }
    assert!((highest - 1.0).abs() < 1e-5, "{highest}");
}

/// The same cases through [`gridoxide::model::Model`]: with the current ratings CGMES has, the
/// optimum of `cgmes_to_opf`, and with them as the MVA they were, PGLib's.
#[test]
fn a_model_read_from_the_converted_case_has_its_optimum() {
    use gridoxide::cgmes::CgmesTopologyMode;
    use gridoxide::cgmes::model::{add_gridox, to_model};
    use gridoxide::opf::from_model;

    for name in [
        "pglib_opf_case14_ieee",
        "pglib_opf_case14_ieee__api",
        "pglib_opf_case14_ieee__sad",
        "pglib_opf_case118_ieee",
        "pglib_opf_case118_ieee__sad",
        "pglib_opf_case300_ieee",
    ] {
        let (case, ds) = converted(name);
        let file = gridox_file(&case, &ds);
        let mut model = to_model(&ds, CgmesTopologyMode::Auto).unwrap();
        add_gridox(&mut model, &ds, &file);
        let there = ac(
            opf(&ds, &file, RatedQuantity::Current).ac,
            AcOpfFormulation::default(),
        );
        let here = from_model::solve(&model, AcOpfOptions::default()).unwrap();
        assert_eq!(here.status, OptStatus::Optimal, "{name}");
        let apart = gap(here.cost, there.objective);
        assert!(apart.abs() < 1e-7, "{name}: {apart:.1e} from the reader");
        let there = dc(opf(&ds, &file, RatedQuantity::Current).dc);
        let here = dc(from_model::dc_problem(&model, DcApproximation::IgnoreG)
            .unwrap()
            .network);
        let expected = match there.status {
            OptStatus::Optimal => there.objective,
            _ => f64::INFINITY,
        };
        let apart = dc_gap(&here, expected);
        assert!(
            apart.abs() < 1e-7,
            "{name}: {apart:.1e} from the reader's DC"
        );

        let mva = |node: &str, amps: Option<f64>| {
            Some(3f64.sqrt() * amps? * model.nodes.get(node).unwrap().kv / 1e3)
        };
        let tighter =
            |a: Option<f64>, b: Option<f64>| [a, b].into_iter().flatten().reduce(f64::min);
        let mut as_mva = model.clone();
        for (id, l) in model.lines.iter() {
            let line = as_mva.lines.get_mut(id).unwrap();
            line.rating_mva = tighter(mva(&l.from, l.rating_a[0]), mva(&l.to, l.rating_a[1]));
            line.rating_a = [None; 2];
        }
        for (id, t) in model.transformers.iter() {
            let into = as_mva.transformers.get_mut(id).unwrap();
            into.rating_mva = tighter(mva(&t.from, t.rating_a[0]), mva(&t.to, t.rating_a[1]));
            into.rating_a = [None; 2];
        }
        let published = PUBLISHED.iter().find(|c| c.0 == name).unwrap().2;
        let result = from_model::solve(&as_mva, AcOpfOptions::default()).unwrap();
        assert_eq!(result.status, OptStatus::Optimal, "{name}");
        let apart = gap(result.cost, published);
        assert!(apart.abs() < 1e-4, "{name}: {apart:.1e} from PGLib");
    }
}
