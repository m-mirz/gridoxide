//! `gridox`, gridoxide's command line.
//!
//! Its arguments are declared in `args.rs`, which clap parses; each command
//! here takes its own struct of them.

mod args;

use std::fs;
#[cfg(feature = "opf")]
use std::path::PathBuf;

use gridoxide::analysis::ac_sensitivity::{AcSensitivity, Function, Variable};
use gridoxide::network::admittance_matrix;
use gridoxide::network::branch_flow::{Terminal, branch_params, terminal_flow};
use gridoxide::pgm::{PgmInput, pgm_to_buses_and_branches};
use gridoxide::powerflow::PowerFlowOptions;
use gridoxide::powerflow::linear::{
    DcApproximation, DcOptions, DcSensitivity, dc_branches, dc_power_flow,
};
use gridoxide::powerflow::run_power_flow;
use gridoxide::powerflow::solver::SolveStatus;
use gridoxide::shortcircuit::{SequenceValue, VoltageScaling};

fn main() {
    use args::{Command, DynamicsCommand};
    use clap::Parser;

    let code = match args::Cli::parse().command {
        Command::Solve(a) => outcome(run_solve(&a)),
        Command::Estimate(a) => outcome(run_estimate(&a)),
        Command::Dc(a) => outcome(run_dc(&a)),
        Command::Sensitivity(a) => outcome(run_sensitivity(&a)),
        Command::ShortCircuit(a) => outcome(run_short_circuit(&a)),
        Command::Qv(a) => outcome(run_qv_cli(&a)),
        Command::Continuation(a) => outcome(run_continuation_cli(&a)),
        Command::Dynamics(DynamicsCommand::Simulate(a)) => outcome(run_dynamics_cli(&a)),
        Command::Dynamics(DynamicsCommand::Modes(a)) => outcome(run_modes_cli(&a)),
        Command::Opf(a) => outcome(run_opf(&a)),
        Command::Security(a) => verdict(run_security(&a)),
        Command::Rao(a) => verdict(run_rao(&a)),
        Command::CgmesSecurity(a) => verdict(run_cgmes_security(&a).map(Some)),
        Command::Switches(a) => outcome(run_switches(&a)),
        Command::Import(a) => outcome(run_import(&a)),
    };
    std::process::exit(code);
}

/// A command's exit code: 0 when it ran, 1 when it failed. A usage error
/// never gets here; clap exits 2 for it.
fn outcome(result: Result<(), String>) -> i32 {
    match result {
        Ok(()) => 0,
        Err(message) => {
            eprintln!("error: {message}");
            1
        }
    }
}

/// A verdict's exit code, so it can gate a pipeline: 0 secure, 1 not, and 2
/// when it could not tell, be it for a bad input or, as `None`, for limits it
/// could not check. Conflating the last two is how a study silently passes
/// because the CRAC failed to load.
fn verdict(result: Result<Option<bool>, String>) -> i32 {
    match result {
        Ok(Some(true)) => 0,
        Ok(Some(false)) => 1,
        Ok(None) => 2,
        Err(message) => {
            eprintln!("error: {message}");
            2
        }
    }
}

/// What `dc`, `sensitivity`, `qv` and `continuation` read: buses, branches and
/// the shunts beside them, at a base.
struct Grid {
    buses: Vec<gridoxide::network::Bus>,
    lines: Vec<gridoxide::network::Line>,
    transformers: Vec<gridoxide::network::Transformer>,
    shunts: Vec<gridoxide::network::ShuntAdm>,
    s_base_va: f64,
}

/// Reads `path` as a power-grid-model JSON document (`.json`), or as any format
/// `solve` reads. PGM states no base, so `base_mva` (else `pgm_base_va`) sets
/// it, and folds its shunts into the buses; the other formats state their own
/// base, which `base_mva` may not override, and list their shunts apart.
fn read_grid(path: &str, base_mva: Option<f64>, pgm_base_va: f64) -> Result<Grid, String> {
    if is_pgm(path) {
        let s_base_va = base_mva.map_or(pgm_base_va, |m| m * 1e6);
        let raw = fs::read_to_string(path).map_err(|e| format!("reading {path}: {e}"))?;
        let input: PgmInput =
            serde_json::from_str(&raw).map_err(|e| format!("parsing {path}: {e}"))?;
        let (buses, lines, transformers) = pgm_to_buses_and_branches(input, s_base_va, 50.0);
        return Ok(Grid {
            buses,
            lines,
            transformers,
            shunts: Vec::new(),
            s_base_va,
        });
    }
    read_other_grid(path, base_mva)
}

#[cfg(any(
    feature = "ucte",
    feature = "iidm",
    feature = "cgmes",
    feature = "matpower"
))]
fn read_other_grid(path: &str, base_mva: Option<f64>) -> Result<Grid, String> {
    let net = gridoxide::load::load(path)?;
    if base_mva.is_some() {
        return Err(format!(
            "--base-mva sets a PGM document's base; {} states its own ({} MVA)",
            net.format.name(),
            net.s_base_va / 1e6
        ));
    }
    for note in &net.notes {
        println!("note: {note}");
    }
    Ok(Grid {
        buses: net.buses,
        lines: net.lines,
        transformers: net.transformers,
        shunts: net.shunts,
        s_base_va: net.s_base_va,
    })
}

#[cfg(not(any(
    feature = "ucte",
    feature = "iidm",
    feature = "cgmes",
    feature = "matpower"
)))]
fn read_other_grid(path: &str, _: Option<f64>) -> Result<Grid, String> {
    Err(format!(
        "{path}: this build reads only PGM JSON; other formats need an importer feature \
         (`cgmes`, `ucte`, `iidm` or `matpower`)"
    ))
}

/// `value` as an index below `limit`: clap has parsed it, only the network
/// knows how many there are.
fn check_index(value: usize, flag: &str, limit: usize) -> Result<usize, String> {
    if value >= limit {
        return Err(format!("{flag}: {value} is out of range (0..{limit})"));
    }
    Ok(value)
}

/// Whether `path` names a MATPOWER case.
fn is_matpower(path: &str) -> bool {
    path.to_ascii_lowercase().ends_with(".m")
}

/// The CGMES profiles (.xml) in the directory `path`, as one model.
#[cfg(feature = "cgmes")]
fn load_cgmes_directory(path: &str) -> Result<gridoxide::cgmes::CimDataset, String> {
    let mut profiles: Vec<std::path::PathBuf> = fs::read_dir(path)
        .map_err(|e| format!("reading {path}: {e}"))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("xml")))
        .collect();
    profiles.sort();
    let refs: Vec<&std::path::Path> = profiles.iter().map(std::path::PathBuf::as_path).collect();
    gridoxide::cgmes::load_profiles(&refs).map_err(|e| format!("decoding CGMES profiles: {e}"))
}

/// Whether `path` names a power-grid-model document: a `.json` file that is not pandapower's.
fn is_pgm(path: &str) -> bool {
    path.to_ascii_lowercase().ends_with(".json") && !is_converted(path)
}

/// Whether `path` names a file that is read by converting it to CGMES.
fn is_converted(path: &str) -> bool {
    use gridoxide::load::{Format, detect};
    matches!(
        detect(path.as_ref()),
        Some(Format::Psse | Format::Dgs | Format::Pandapower)
    )
}

/// The CGMES model in the directory `path`, or the one the file `path` is converted to, with the
/// notes of the conversion and what CGMES cannot hold of the file.
#[cfg(feature = "cgmes")]
fn cgmes_dataset(
    path: &str,
) -> Result<
    (
        gridoxide::cgmes::CimDataset,
        Vec<gridoxide::model::Note>,
        gridoxide::gridox_file::GridoxFile,
    ),
    String,
> {
    #[cfg(feature = "import")]
    if is_converted(path) {
        let model = gridoxide::load::converted(path.as_ref())?;
        return Ok((model.ds, model.notes, model.file));
    }
    Ok((load_cgmes_directory(path)?, Vec::new(), Default::default()))
}

/// The `.gridox.json` file at `path`, read.
#[cfg(feature = "cgmes")]
fn read_gridox_file(path: &str) -> Result<gridoxide::gridox_file::GridoxFile, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("reading {path}: {e}"))?;
    gridoxide::gridox_file::GridoxFile::parse(&raw).map_err(|e| format!("{path}: {e}"))
}

/// The one `.gridox.json` file in the directory `dir` that `has` the section asked for, `what`,
/// with its path. None or several is an error that says to name one with `flag`.
#[cfg(feature = "cgmes")]
fn find_gridox_file(
    dir: &str,
    what: &str,
    flag: &str,
    has: impl Fn(&gridoxide::gridox_file::GridoxFile) -> bool,
) -> Result<(String, gridoxide::gridox_file::GridoxFile), String> {
    let mut paths: Vec<String> = fs::read_dir(dir)
        .map_err(|e| format!("reading {dir}: {e}"))?
        .filter_map(|e| Some(e.ok()?.path().to_str()?.to_string()))
        .filter(|p| {
            p.to_ascii_lowercase()
                .ends_with(gridoxide::gridox_file::EXTENSION)
        })
        .collect();
    paths.sort();
    let mut found = Vec::new();
    for path in paths {
        let file = read_gridox_file(&path)?;
        if has(&file) {
            found.push((path, file));
        }
    }
    match found.len() {
        0 => Err(format!(
            "{dir} is a CGMES model, which has no place for {what}, and no .gridox.json file in \
             it has any; name one with {flag}"
        )),
        1 => {
            let (path, file) = found.remove(0);
            println!("{what} from {path}");
            Ok((path, file))
        }
        _ => {
            let names: Vec<&str> = found.iter().map(|(p, _)| p.as_str()).collect();
            Err(format!(
                "{} all have {what}; name one with {flag}",
                names.join(", ")
            ))
        }
    }
}

/// Says where `file`, read from `path`, does not fit the model.
#[cfg(feature = "cgmes")]
fn print_gridox_fit(
    path: &str,
    file: &gridoxide::gridox_file::GridoxFile,
    fit: &gridoxide::cgmes::gridox::GridoxFit,
) {
    if fit.same_model == Some(false) {
        eprintln!("note: {path} was made for another model than the one loaded");
    }
    let unknown = file.unknown_sections();
    if !unknown.is_empty() {
        eprintln!("note: {path}: not read: {}", unknown.join(", "));
    }
}

/// The model in `path` with the measurements it is to be estimated from.
fn estimate_model(a: &args::EstimateArgs) -> Result<gridoxide::model::Model, String> {
    if std::path::Path::new(&a.path).is_dir() || is_converted(&a.path) {
        return cgmes_estimate_model(a);
    }
    if is_matpower(&a.path) && a.measurements.is_none() {
        return Err(
            "a MATPOWER case carries no measurements; give them with --measurements <json>".into(),
        );
    }
    let options = gridoxide::load::ReadOptions {
        measurements: a.measurements.as_ref().map(Into::into),
        ..Default::default()
    };
    gridoxide::load::model(&[a.path.as_str().into()], &options)
}

/// The profiles in a directory, with the measurements of a file or of the `.gridox.json` file in it
/// that has some; or a file that is converted to CGMES, with those of a file.
#[cfg(feature = "cgmes")]
fn cgmes_estimate_model(a: &args::EstimateArgs) -> Result<gridoxide::model::Model, String> {
    let path = a.path.as_str();
    let (from, file) = match &a.measurements {
        Some(p) => (p.clone(), gridoxide::load::measurements(p.as_ref())?),
        None if is_converted(path) => {
            return Err(format!(
                "{path} carries no measurements; give them with --measurements <json>"
            ));
        }
        None => find_gridox_file(path, "measurements", "--measurements", |f| {
            !f.measurements.is_empty()
        })?,
    };
    let (ds, notes, _) = cgmes_dataset(path)?;
    let (file, fit) = gridoxide::cgmes::gridox::fit(&file, &ds);
    print_gridox_fit(&from, &file, &fit);
    let buses = gridoxide::load::reported_buses(&ds);
    let mut model =
        gridoxide::cgmes::model::to_model(&ds, buses).map_err(|e| format!("{path}: {e}"))?;
    model.notes.splice(0..0, notes);
    gridoxide::cgmes::measurements::add_measurements(&mut model, &ds, &file.measurements)
        .map_err(|e| format!("{from}: {e}"))?;
    Ok(model)
}

#[cfg(not(feature = "cgmes"))]
fn cgmes_estimate_model(_: &args::EstimateArgs) -> Result<gridoxide::model::Model, String> {
    Err("this build has no CGMES support; rebuild with `cargo build --features cgmes`".into())
}

/// Estimates the state of the grid in `path` and prints it, along with the two
/// analyses that say whether the answer should be trusted.
fn run_estimate(a: &args::EstimateArgs) -> Result<(), String> {
    use gridoxide::model::EstimationOptions;
    use gridoxide::se::nr::SeMethod;

    let mut model = estimate_model(a)?;
    if a.ideal_sources {
        let ids = model.external_grids.ids().to_vec();
        for id in ids {
            let grid = model.external_grids.get_mut(&id).expect("its own id");
            grid.short_circuit_mva = None;
        }
    }
    let mut options = EstimationOptions {
        zero_injection: !a.no_zero_injection,
        partial: a.partial,
        ..Default::default()
    };
    if a.iterative_linear {
        options.solver.method = SeMethod::IterativeLinear;
        // It converges linearly rather than quadratically, so it wants a larger
        // budget for the same tolerance: a cheaper iteration for more of them is
        // the point of it.
        options.solver.max_iter = 100;
    }
    let failed = |e: gridoxide::model::ModelError| format!("{}: {e}", a.path);
    if a.asymmetric {
        let result = model.state_estimation_3ph(&options).map_err(failed)?;
        print_estimate(&model, &result, &options, |v| v.to_vec())
    } else {
        let result = model.state_estimation(&options).map_err(failed)?;
        print_estimate(&model, &result, &options, |v| vec![v])
    }
    .map_err(failed)
}

/// `phases` has the values of each phase of a three-phase result.
fn print_estimate<T: gridoxide::model::PerPhase>(
    model: &gridoxide::model::Model,
    result: &gridoxide::model::StateEstimation<T>,
    options: &gridoxide::model::EstimationOptions,
    phases: impl Fn(T) -> Vec<f64>,
) -> Result<(), gridoxide::model::ModelError> {
    use gridoxide::se::nr::SeStatus;

    const PHASE: [&str; 3] = ["a", "b", "c"];
    let three_phase = T::PHASES == 3;
    // A number alone does not say that it is a node.
    let node = |id: &str, phase: Option<usize>| {
        let phase = phase.map_or(String::new(), |p| format!(" phase {}", PHASE[p]));
        match id.parse::<u64>() {
            Ok(_) => format!("node {id}{phase}"),
            Err(_) => format!("{id}{phase}"),
        }
    };
    for note in model.notes.iter().chain(&result.notes) {
        println!("note: {note}");
    }
    println!(
        "{} node(s) ({}), {} measurement(s), {} value(s) estimated from",
        result.voltages.len(),
        if three_phase {
            "phases a, b and c"
        } else {
            "balanced"
        },
        model.measurements.len(),
        result.residuals.len()
    );
    for (id, why) in result.unused.iter() {
        println!("  {id} is not used: {why}");
    }
    let converged = result.status == SeStatus::Converged;
    match result.status {
        SeStatus::Converged => println!("Converged in {} iteration(s)", result.iterations),
        SeStatus::MaxIterations => {
            println!("Did not converge in {} iteration(s)", result.iterations)
        }
        SeStatus::Singular => println!("The measurements do not determine the state"),
    }
    if converged {
        println!("Objective J(x) = {:.6e}", result.objective);
        println!("\nEstimated voltages:");
        for (id, v) in result.voltages.iter() {
            for (k, (pu, angle)) in phases(v.pu).into_iter().zip(phases(v.angle)).enumerate() {
                let name = node(id, three_phase.then_some(k));
                println!("  {name}: |V| = {pu:.6} p.u., angle = {angle:.6} deg");
            }
        }
        for id in &result.undetermined {
            println!("  {}: not determined", node(id, None));
        }
    }

    let seen = model.observability(three_phase, options.zero_injection)?;
    println!("\nObservability:");
    for u in &seen.undetermined {
        println!(
            "  undetermined: {} ({:?})",
            node(&u.node, u.phase),
            u.quantity
        );
    }
    if seen.current_without_reference {
        println!("  a current's angle is measured, and no voltage's to refer it to");
    } else if seen.undetermined.is_empty() {
        println!("  the measurements determine the state");
    }
    if seen.partial {
        println!("  (too large for the dense rank check; structural analysis only)");
    }

    if let Some(test) = result.chi_squared {
        println!(
            "\nBad data: chi-squared {:.4e} on {} dof, p = {:.4e}",
            test.value, test.degrees_of_freedom, test.p_value
        );
        if test.p_value < 0.05 {
            println!("  REJECTED at 5%: the measurements are not merely noisy");
            let mut suspects: Vec<_> = (result.residuals.iter())
                .filter_map(|r| Some((r.normalized?, r)))
                .collect();
            suspects.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
            for (normalized, r) in suspects.into_iter().take(5) {
                let phase = r
                    .phase
                    .map_or(String::new(), |p| format!(", phase {}", PHASE[p]));
                println!(
                    "  suspect: {} ({:?}{phase}), {:.4} where the estimate has {:.4}, normalized \
                     residual {normalized:.2}",
                    r.measurements.join(" + "),
                    r.kind,
                    r.value,
                    r.value - r.residual
                );
            }
        } else {
            println!("  not rejected at 5%");
        }
    }
    Ok(())
}

/// The model `gridox opf` solves, and the currency of its costs.
#[cfg(feature = "opf")]
fn opf_model(a: &args::OpfArgs) -> Result<(gridoxide::model::Model, String), String> {
    let path = a.network.as_str();
    if std::path::Path::new(path).is_dir() || is_converted(path) {
        return cgmes_opf_model(a);
    }
    for (given, flag) in [
        (a.gridox.is_some(), "--gridox"),
        (a.mva_ratings, "--mva-ratings"),
    ] {
        if given {
            return Err(format!(
                "{flag} is for a CGMES model, a directory of profiles, or a file converted to one; \
                 {path} is neither"
            ));
        }
    }
    if is_matpower(path) {
        if a.data.is_some() {
            return Err(format!(
                "--data is a PGM document's companion; {path} states its own costs and limits"
            ));
        }
        return Ok((matpower_model(path)?, "$".into()));
    }
    // The converter writes `<network>.opf.json` beside the network document.
    let data_path = match &a.data {
        Some(p) => PathBuf::from(p),
        None => PathBuf::from(path).with_extension("opf.json"),
    };
    let network_text = fs::read_to_string(path).map_err(|e| format!("reading {path}: {e}"))?;
    let data_text = fs::read_to_string(&data_path).map_err(|e| {
        format!(
            "reading {}: {e} — pass --data if the companion OPF document is elsewhere",
            data_path.display()
        )
    })?;
    let input: PgmInput =
        serde_json::from_str(&network_text).map_err(|e| format!("parsing {path}: {e}"))?;
    let data = gridoxide::opf::model::OpfData::from_json(&data_text)
        .map_err(|e| format!("parsing {}: {e}", data_path.display()))?;
    let model =
        gridoxide::pgm::opf::to_model(&input, &data, 50.0).map_err(|e| format!("{path}: {e}"))?;
    Ok((model, "$".into()))
}

#[cfg(all(feature = "opf", not(feature = "cgmes")))]
fn cgmes_opf_model(_: &args::OpfArgs) -> Result<(gridoxide::model::Model, String), String> {
    Err("this build reads no CGMES; rebuild with `--features cgmes`".into())
}

/// The profiles in a directory, or a file that is converted to CGMES, with the costs of a
/// `.gridox.json` file.
#[cfg(all(feature = "opf", feature = "cgmes"))]
fn cgmes_opf_model(a: &args::OpfArgs) -> Result<(gridoxide::model::Model, String), String> {
    let path = a.network.as_str();
    let (ds, notes, kept) = cgmes_dataset(path)?;
    let (costs_path, costs) = match &a.gridox {
        Some(p) => (p.clone(), read_gridox_file(p)?),
        None if !kept.costs.is_empty() => (path.to_string(), kept),
        None if is_converted(path) => {
            return Err(format!(
                "{path} has no costs; name a .gridox.json file that has them with --gridox"
            ));
        }
        None => find_gridox_file(path, "costs", "--gridox", |f| !f.costs.is_empty())?,
    };
    let (costs, fit) = gridoxide::cgmes::gridox::fit(&costs, &ds);
    print_gridox_fit(&costs_path, &costs, &fit);
    let buses = gridoxide::load::reported_buses(&ds);
    let mut model =
        gridoxide::cgmes::model::to_model(&ds, buses).map_err(|e| format!("{path}: {e}"))?;
    model.notes.splice(0..0, notes);
    gridoxide::cgmes::model::add_gridox(&mut model, &ds, &costs);
    let currency = costs.currency.unwrap_or_else(|| "currency units".into());
    Ok((model, currency))
}

/// `gridox opf`: the AC optimal power flow, or with `--dc` the DC one.
///
/// Prints what a dispatcher reads off one: what each unit should produce, what
/// it costs, what a marginal megawatt is worth at each bus, and which limits
/// are the reason the answer is not simply "run the cheapest unit". And what
/// was held, assumed or left out: on a model that was not made for an OPF,
/// that is half the answer.
#[cfg(feature = "opf")]
fn run_opf(a: &args::OpfArgs) -> Result<(), String> {
    use gridoxide::model::{Flow, Table};
    use gridoxide::opf::OptStatus;
    use gridoxide::opf::ac::{AcOpf, AcOpfOptions, RatedQuantity};
    use gridoxide::opf::dc::{DcOpf, DcOpfOptions};
    use gridoxide::opf::from_model;

    let path = a.network.as_str();
    let (mut model, currency) = opf_model(a)?;
    // Before the solve: they say why a case without usable costs is refused.
    for note in &model.notes {
        println!("note: {note}");
    }
    let apart = from_model::keep_largest_part(&mut model).map_err(|e| format!("{path}: {e}"))?;
    if let Some(note) = apart {
        println!("note: {note}");
    }

    // What both problems answer. Reactive power and voltages are the AC one's.
    let (notes, cost, how, generators, voltages, prices, binding) = if a.dc {
        // The true series susceptance, not the `1/x` the `dc` command uses; see
        // `DcOpfOptions` for why the two differ.
        let approximation = match a.ignore_r {
            true => gridoxide::powerflow::linear::DcApproximation::IgnoreR,
            false => gridoxide::powerflow::linear::DcApproximation::IgnoreG,
        };
        let mut options = DcOpfOptions {
            allow_shedding: !a.no_shedding,
            ..Default::default()
        };
        if let Some(price) = a.shed_price {
            options.shed_price = price;
        }
        let problem =
            from_model::dc_problem(&model, approximation).map_err(|e| format!("{path}: {e}"))?;
        let opf = DcOpf::build(problem.network, options).map_err(|e| e.to_string())?;
        let result = opf.interpret(&solve_dc_opf(&opf, a.highs)?);
        let result = problem.back.read_dc(&model, &result);
        if result.status != OptStatus::Optimal {
            return Err(format!(
                "no optimal dispatch ({:?}). An infeasible case usually means demand cannot be \
                 served within the limits — try without --no-shedding to see where",
                result.status
            ));
        }
        let mut generators = Table::default();
        for (id, &p) in result.generators.iter() {
            generators.insert(id, Flow { p, q: 0.0 });
        }
        let shed: f64 = result.shed.iter().map(|(_, p)| p).sum();
        let mut how = String::new();
        if shed > 1e-6 {
            how += &format!("load shed: {shed:.3} MW — demand could not be served in full\n");
            for (id, p) in result.shed.iter().filter(|(_, p)| **p > 1e-6) {
                let name = called(
                    "load",
                    id,
                    model.loads.get(id).and_then(|l| l.name.as_ref()),
                );
                how += &format!("  {name}: {p:.3} MW\n");
            }
        }
        (
            result.notes,
            result.cost,
            how,
            generators,
            None,
            result.prices,
            result.binding,
        )
    } else {
        let mut options = AcOpfOptions {
            enforce_limits: !a.no_limits,
            ..Default::default()
        };
        if let Some(n) = a.max_iter {
            options.nlp.max_iterations = n;
        }
        let mut problem =
            from_model::problem(&model, &options).map_err(|e| format!("{path}: {e}"))?;
        if a.mva_ratings {
            for limit in &mut problem.network.end_limits {
                limit.quantity = RatedQuantity::ApparentPower;
            }
        }
        let opf = AcOpf::build(problem.network, options).map_err(|e| e.to_string())?;
        let result = problem
            .back
            .read(&model, &opf.solve().map_err(|e| e.to_string())?);
        if result.status != OptStatus::Optimal {
            return Err(format!(
                "no optimal dispatch ({:?}) after {} iterations, largest constraint violation \
                 {:.3e} pu. Demand may not be servable within the limits: --dc shows how much is \
                 not, and --no-limits whether the ratings are why",
                result.status, result.iterations, result.violation
            ));
        }
        let how = format!(
            "converged in {} iterations, largest constraint violation {:.2e} pu\n\
             this is a local optimum — AC-OPF is nonconvex and no solver certifies more\n",
            result.iterations, result.violation
        );
        let mut prices = Table::default();
        for (id, price) in result.prices.iter() {
            prices.insert(id, price.p);
        }
        (
            result.notes,
            result.cost,
            how,
            result.generators,
            Some(result.voltages),
            prices,
            result.binding,
        )
    };

    let generator = |id: &str| {
        let g = model.generators.get(id).expect("the model's own");
        (called("generator", id, g.name.as_ref()), g)
    };
    let node = |id: &str| called("bus", id, model.nodes.get(id).and_then(|n| n.name.as_ref()));
    for note in &notes {
        println!("note: {note}");
    }
    for (id, _) in generators.iter() {
        let (name, g) = generator(id);
        if g.cost.is_none() && (g.p_min.is_none() || g.p_min != g.p_max) {
            println!("note: held at its schedule, {name}: no cost");
        }
    }
    for (id, g) in model.generators.iter() {
        if g.cost.is_some() && !generators.contains(id) {
            println!(
                "note: not dispatched, {}: not in service, or not connected",
                called("generator", id, g.name.as_ref())
            );
        }
    }
    let demand: f64 = (model.loads.iter().filter(|(_, l)| l.in_service))
        .map(|(_, l)| l.p.total())
        .sum();
    println!(
        "{} bus(es), {} generator(s), {demand:.1} MW of demand",
        prices.len(),
        generators.len(),
    );
    println!("total cost: {cost:.2} {currency}/h");
    // A PGM companion states no schedule.
    let scheduled = || {
        let costs = generators.iter().map(|(id, _)| generator(id).1);
        costs.filter_map(|g| Some((g.cost.as_ref()?, g.p.total())))
    };
    if scheduled().any(|(_, p)| p != 0.0) {
        let cost: f64 = scheduled().map(|(cost, p)| cost.evaluate(p)).sum();
        println!("the schedule's dispatch costs {cost:.2} {currency}/h");
    }
    print!("{how}");

    println!(
        "\ndispatch (MW{}; scheduled):",
        if voltages.is_some() { "; MVAr" } else { "" }
    );
    for (id, output) in generators.iter() {
        let (name, g) = generator(id);
        // A unit at a limit is the interesting one: there something other than
        // price shapes the answer.
        let at = |limit: Option<f64>| limit.is_some_and(|limit| (output.p - limit).abs() < 1e-6);
        let mark = match g.cost.is_some() {
            true if at(g.p_max) => " (at max)",
            true if at(g.p_min) => " (at min)",
            _ => "",
        };
        let q = match voltages.is_some() {
            true => format!(" {:>10.3}", output.q),
            false => String::new(),
        };
        println!(
            "  {name:<24} {:>10.3}{q} {:>10.3}{mark}",
            output.p,
            g.p.total()
        );
    }

    let ends = |values: &mut dyn Iterator<Item = (String, f64)>| {
        let values: Vec<_> = values.collect();
        let by_value = |a: &&(String, f64), b: &&(String, f64)| a.1.total_cmp(&b.1);
        let low = values.iter().min_by(by_value).cloned();
        low.zip(values.iter().max_by(by_value).cloned())
    };
    if let Some(voltages) = &voltages {
        let found = ends(&mut voltages.iter().map(|(id, v)| (node(id), v.pu)));
        if let Some(((low, lo), (high, hi))) = found {
            println!("\nvoltage magnitudes (pu): {lo:.4} at {low} to {hi:.4} at {high}");
        }
    }
    if let Some(((low, lo), (high, hi))) = ends(&mut prices.iter().map(|(id, p)| (node(id), *p))) {
        println!("\nlocational marginal price ({currency}/MWh):");
        if hi - lo < 1e-6 {
            println!("  uniform at {lo:.4} — nothing is congested");
        } else {
            // Of a large grid, the list says less than its ends.
            if prices.len() <= 300 {
                for (id, price) in prices.iter() {
                    println!("  {:<24} {price:>10.4}", node(id));
                }
            }
            println!(
                "  spread: {:.4}, from {lo:.4} at {low} to {hi:.4} at {high}",
                hi - lo
            );
        }
    }

    if binding.is_empty() {
        println!("\nno binding branch limits");
    } else {
        println!("\nbinding branch limits:");
        for b in &binding {
            let id = b.id.as_str();
            let name = (model.lines.get(id).map(|l| &l.name))
                .or_else(|| model.transformers.get(id).map(|t| &t.name))
                .or_else(|| model.transformers3.get(id).map(|t| &t.name));
            println!(
                "  {}: flow {:.3} MW, worth {:.4} {currency}/h per MVA to relieve",
                called("branch", id, name.and_then(Option::as_ref)),
                b.flow,
                b.price
            );
        }
    }
    Ok(())
}

/// What to call an element: by its name, else its id, with its kind where that is a number.
#[cfg(feature = "opf")]
fn called(kind: &str, id: &str, name: Option<&String>) -> String {
    match name {
        Some(name) => name.clone(),
        None if id.parse::<u64>().is_ok() => format!("{kind} {id}"),
        None => id.to_string(),
    }
}

/// Solves a DC-OPF with the built-in interior-point method, or HiGHS.
#[cfg(feature = "opf")]
fn solve_dc_opf(
    opf: &gridoxide::opf::dc::DcOpf,
    highs: bool,
) -> Result<gridoxide::opf::Solution, String> {
    use gridoxide::opf::Solver;

    if highs {
        #[cfg(feature = "opf-highs")]
        {
            let mut solver =
                gridoxide::opf::highs::HighsSolver::new().map_err(|e| e.to_string())?;
            solver.solve(opf.problem()).map_err(|e| e.to_string())
        }
        #[cfg(not(feature = "opf-highs"))]
        {
            Err(
                "--highs needs the `opf-highs` feature, which links a local \
                        HiGHS install (on Debian/Ubuntu, `apt install libhighs-dev`)"
                    .to_string(),
            )
        }
    } else {
        let mut solver = gridoxide::opf::ipm::IpmSolver::new();
        solver.solve(opf.problem()).map_err(|e| e.to_string())
    }
}

#[cfg(all(feature = "opf", feature = "matpower"))]
fn matpower_model(path: &str) -> Result<gridoxide::model::Model, String> {
    gridoxide::load::model(&[path.into()], &Default::default())
}

#[cfg(all(feature = "opf", not(feature = "matpower")))]
fn matpower_model(_: &str) -> Result<gridoxide::model::Model, String> {
    Err("this build reads no MATPOWER; rebuild with `--features matpower`".into())
}

#[cfg(not(feature = "opf"))]
fn run_opf(_: &args::OpfArgs) -> Result<(), String> {
    Err("this build has no OPF solver; rebuild with `cargo build --features opf`".to_string())
}

/// `gridox import` — a case of another format as a CGMES model, with what CGMES cannot hold of it
/// beside the profiles.
#[cfg(feature = "import")]
fn run_import(a: &args::ImportArgs) -> Result<(), String> {
    let path = &a.file;
    let out = std::path::Path::new(&a.out);
    // Profiles of two models in one directory would be read as one.
    if fs::read_dir(out).is_ok_and(|mut files| files.next().is_some()) {
        return Err(format!("{} has files in it", a.out));
    }
    let bytes = fs::read(path).map_err(|e| format!("reading {path}: {e}"))?;
    let added = gridoxide::load::beside(path.as_ref())?;
    let added: Vec<_> = added.iter().map(|(n, b)| (n.as_str(), &b[..])).collect();
    let converted = cimimport::convert_with(path, &bytes, &added, &Default::default())
        .map_err(|e| format!("{path}: {e}"))?;
    let mut files = converted.files;
    let mut notes = converted.notes;
    if !converted.source.is_empty() {
        let path = std::path::Path::new(path);
        let of = path.file_name().unwrap_or_default().to_string_lossy();
        let (file, unread) = gridoxide::gridox_file::GridoxFile::of_conversion(
            converted.models,
            converted.source,
            &of,
        );
        // Without its costs the model is still good, so what is wrong with them is a note.
        if let Some(why) = unread {
            notes.push(format!("No costs are kept but as the case has them: {why}"));
        }
        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        let name = format!("{stem}{}", gridoxide::gridox_file::EXTENSION);
        // The converter's own notes say that it left these out.
        let records = file.source.as_ref().map_or(0, |s| s.records.len());
        let kept: Vec<String> = [
            (file.costs.len(), "cost(s)"),
            (file.angle_limits.len(), "angle limit(s)"),
            (records, "record(s) of what else CGMES cannot hold"),
        ]
        .into_iter()
        .filter(|(count, _)| *count > 0)
        .map(|(count, what)| format!("{count} {what}"))
        .collect();
        notes.push(format!("{} kept in {name}", kept.join(", ")));
        files.push((name, file.to_json()));
    }

    fs::create_dir_all(out).map_err(|e| format!("making {}: {e}", a.out))?;
    for (name, text) in &files {
        let to = out.join(name);
        fs::write(&to, text).map_err(|e| format!("writing {}: {e}", to.display()))?;
        println!("{}", to.display());
    }
    for note in &notes {
        eprintln!("note: {note}");
    }
    Ok(())
}

#[cfg(not(feature = "import"))]
fn run_import(_: &args::ImportArgs) -> Result<(), String> {
    Err("this build has no converters; rebuild with `--features import`".to_string())
}

/// `gridox dynamics simulate` — what the network does over time.
///
/// Everything else this binary offers answers a question about one instant.
/// This one integrates: the machines' rotors and fluxes, their controls, and
/// the network constraint, all as one implicit system.
///
/// The summary is deliberately about *machines* rather than about states. A
/// trajectory has hundreds of columns and almost none of them is the answer to
/// anything; whether each machine stayed in step, how far the frequency went
/// and how deep the voltage dipped are.
#[cfg(feature = "dynamics")]
fn run_dynamics_cli(a: &args::SimulateArgs) -> Result<(), String> {
    use gridoxide::dynamics::{DynamicsOptions, DynamicsStatus, run_dynamics};
    use gridoxide::powerflow::solver::JacobianBackend;

    let (mut system, events, relays) = read_dynamics(&a.document)?
        .build_with_relays()
        .map_err(|e| e.to_string())?;
    let backend = match a.backend {
        args::Backend::Scalar => JacobianBackend::Scalar,
        args::Backend::KluNative => JacobianBackend::KluNative,
    };
    let options = DynamicsOptions {
        end_time: a.stop,
        step: a.step,
        tol: a.tol,
        damping_steps: a.damping,
        events,
        relays,
        backend,
        ..Default::default()
    };

    println!(
        "{} bus(es), {} differential state(s), {} scheduled event(s)",
        system.n_bus(),
        system.n_states(),
        options.events.len()
    );
    // Worth printing: it is the number that says the case was initialized
    // consistently, and a nonzero one invalidates everything after it.
    println!("initial state derivative: {:.2e}", system.max_derivative());

    let started = std::time::Instant::now();
    let report = run_dynamics(&mut system, &options);
    let elapsed = started.elapsed();

    match report.status {
        DynamicsStatus::Completed => {
            println!(
                "\nran to {:.3} s in {} step(s), {} Newton iteration(s), {:.2?}",
                options.end_time, report.steps, report.newton_iterations, elapsed
            );
        }
        DynamicsStatus::NewtonFailed { time } => println!(
            "\nstopped at {time:.4} s: the step did not converge. A smaller --step usually \
             fixes this; an unstable system integrates perfectly well and simply diverges."
        ),
        DynamicsStatus::Singular { time } => println!(
            "\nstopped at {time:.4} s: the Jacobian was singular. An island with no machine \
             and no voltage reference does this."
        ),
        // Only for a run told to stop so, or followed and left: this one is neither.
        DynamicsStatus::LostSynchronism { time } | DynamicsStatus::Stopped { time } => {
            println!("\nstopped at {time:.4} s")
        }
    }
    if let Some(loss) = report.loss_of_synchronism {
        println!(
            "{} fell out of step at {:.4} s",
            system.device_id(loss.unit),
            loss.time
        );
    }
    for warning in &report.warnings {
        println!("warning: {warning}");
    }
    for action in &report.relay_actions {
        println!(
            "relay {} saw its threshold at {:.4} s and acted at {:.4} s: {:?}",
            action.id, action.crossed_at, action.fired_at, action.action
        );
    }

    // Per machine: did it stay in step, and where did its speed go?
    let trajectory = &report.trajectory;
    let machines: Vec<String> = trajectory
        .names
        .iter()
        .filter(|n| n.ends_with(".omega"))
        .map(|n| n.trim_end_matches(".omega").to_string())
        .collect();
    if !machines.is_empty() {
        println!(
            "\n{:<14}  {:>12}  {:>12}  {:>12}",
            "machine", "min speed", "max speed", "swing"
        );
        for id in &machines {
            let omega = trajectory
                .series(&format!("{id}.omega"))
                .unwrap_or_default();
            let delta = trajectory
                .series(&format!("{id}.delta"))
                .unwrap_or_default();
            let (lo, hi) = omega
                .iter()
                .fold((f64::MAX, f64::MIN), |(l, h), w| (l.min(*w), h.max(*w)));
            let swing = delta
                .iter()
                .fold((f64::MAX, f64::MIN), |(l, h), d| (l.min(*d), h.max(*d)));
            println!(
                "{id:<14}  {lo:>12.6}  {hi:>12.6}  {:>11.4} rad",
                swing.1 - swing.0
            );
        }
    }

    let voltages: Vec<&String> = trajectory
        .names
        .iter()
        .filter(|n| n.ends_with(".vmag"))
        .collect();
    if !voltages.is_empty() {
        let mut lowest = (f64::MAX, String::new(), 0.0f64);
        for name in &voltages {
            let series = trajectory.series(name).unwrap_or_default();
            for (k, v) in series.iter().enumerate() {
                if *v < lowest.0 {
                    lowest = (*v, (*name).clone(), trajectory.time[k]);
                }
            }
        }
        println!(
            "\nlowest voltage {:.4} pu at {}, t = {:.4} s",
            lowest.0, lowest.1, lowest.2
        );
    }

    if let Some(out) = &a.csv {
        let filter = a.observe.clone();
        let keep: Vec<usize> = (0..trajectory.names.len())
            .filter(|&k| match &filter {
                None => true,
                Some(pattern) => trajectory.names[k].contains(pattern.as_str()),
            })
            .collect();
        if keep.is_empty() {
            return Err(format!(
                "--observe {:?} matched none of the {} columns",
                filter.unwrap_or_default(),
                trajectory.names.len()
            ));
        }
        let mut text = String::from("time");
        for &k in &keep {
            text.push(',');
            text.push_str(&trajectory.names[k]);
        }
        text.push('\n');
        for (row, t) in trajectory.rows.iter().zip(trajectory.time.iter()) {
            text.push_str(&format!("{t:.6}"));
            for &k in &keep {
                text.push_str(&format!(",{:.9}", row[k]));
            }
            text.push('\n');
        }
        fs::write(&out, text).map_err(|e| format!("writing {out}: {e}"))?;
        println!(
            "wrote {} column(s) x {} row(s) to {out}",
            keep.len(),
            trajectory.rows.len()
        );
    }

    Ok(())
}

#[cfg(not(feature = "dynamics"))]
fn run_dynamics_cli(_: &args::SimulateArgs) -> Result<(), String> {
    Err(
        "this build has no RMS dynamics; rebuild with `cargo build --features dynamics`"
            .to_string(),
    )
}

/// The dynamics document at `a.path`, with the speed-voltage choice the flags
/// make. The document states it; a flag overrides it, because it is a modelling
/// question a reader may want to ask both ways of the same case.
#[cfg(feature = "dynamics")]
fn read_dynamics(
    a: &args::DynamicsDocument,
) -> Result<gridoxide::dynamics::DynamicsDocument, String> {
    let mut document = gridoxide::dynamics::json::read(&a.path).map_err(|e| e.to_string())?;
    if a.speed_voltages {
        document.dynamics.speed_voltages = true;
    }
    if a.no_speed_voltages {
        document.dynamics.speed_voltages = false;
    }
    Ok(document)
}

/// `gridox dynamics modes` asks a different question from a run: not "what
/// happens after this disturbance" but "what dynamic character does this
/// system have at all".
#[cfg(feature = "dynamics")]
fn run_modes_cli(a: &args::ModesArgs) -> Result<(), String> {
    let (mut system, _, _) = read_dynamics(&a.document)?
        .build_with_relays()
        .map_err(|e| e.to_string())?;
    report_modes(&mut system, a)
}

#[cfg(not(feature = "dynamics"))]
fn run_modes_cli(_: &args::ModesArgs) -> Result<(), String> {
    Err(
        "this build has no RMS dynamics; rebuild with `cargo build --features dynamics`"
            .to_string(),
    )
}

/// `gridox dynamics modes` — the modes of the linearized system.
#[cfg(feature = "dynamics")]
fn report_modes(
    system: &mut gridoxide::dynamics::DynamicSystem,
    a: &args::ModesArgs,
) -> Result<(), String> {
    let count = a.count;
    use gridoxide::dynamics::smallsignal::{self, Method, SmallSignalOptions};

    // Naming *where* to look selects the sparse method, whatever the size:
    // asking about one band is a different question from asking for everything,
    // and a caller who asks it should get it answered rather than overruled.
    let aimed = parse_shift(a)?;
    let result = match aimed {
        Some(shift) => {
            let opts = SmallSignalOptions {
                shift,
                count,
                ..SmallSignalOptions::default()
            };
            smallsignal::analyze_near(system, &opts).map_err(|e| e.to_string())?
        }
        None => smallsignal::analyze(system).map_err(|e| e.to_string())?,
    };

    println!(
        "{} mode(s) over {} differential state(s)",
        result.modes.len(),
        result.state_names.len()
    );
    match result.method {
        Method::Dense => println!("every mode, by a dense decomposition of the state matrix"),
        Method::Sparse { shift, restarts } => {
            println!(
                "the {} nearest {:+.4}{:+.4}j ({:.3} Hz) — sparse Arnoldi, {restarts} restart(s). \
                 NOT every mode the system has.",
                result.modes.len(),
                shift.re,
                shift.im,
                shift.im / std::f64::consts::TAU
            );
            if !result.converged {
                println!(
                    "WARNING: not every mode converged — read the residual column before the rest"
                );
            }
        }
    }
    println!();
    println!(
        "{:>26}  {:>9}  {:>10}  {:>9}  {:>9}   participation",
        "eigenvalue", "damping", "freq (Hz)", "tau (s)", "residual"
    );
    for mode in result.modes.iter().take(count) {
        let who: Vec<String> = result
            .participants(mode)
            .into_iter()
            .take(3)
            .map(|(name, p)| format!("{name} {}", percentage(p)))
            .collect();
        let tau = if mode.time_constant.is_finite() {
            format!("{:.3}", mode.time_constant)
        } else {
            "inf".to_string()
        };
        // A mode judged non-oscillatory has a frequency of zero, so its
        // imaginary part is printed as zero too rather than as the `-1e-17` the
        // arithmetic left behind — the two columns should not contradict each
        // other over a rounding artefact.
        let omega = if mode.is_oscillatory() {
            mode.eigenvalue.im
        } else {
            0.0
        };
        println!(
            "{:>+12.5} {:>+12.5}j  {:>9.4}  {:>10.4}  {tau:>9}  {:>9.1e}   {}",
            mode.eigenvalue.re,
            omega,
            mode.damping,
            mode.frequency,
            mode.residual,
            who.join(", ")
        );
        // For an oscillation, *how* the rotors move is the part that separates
        // an inter-area mode from a local one, and participation cannot say it.
        //
        // Printed for one half of a conjugate pair rather than both, since the
        // shapes are conjugates and saying it twice says nothing. Which half is
        // whichever sorts first, so the test is on the sign of the imaginary
        // part of *this* mode against its own twin, not on it being positive.
        if mode.is_oscillatory() && mode.shape.len() > 1 && mode.eigenvalue.im > 0.0 {
            // Sorted by magnitude, because the components that move most are
            // the ones the mode is about. Taking the first four in *state*
            // order instead says nothing on a system with two thousand rotors:
            // every one of them printed `0.00∠…`, since the shape is scaled so
            // the largest is 1 and G0 was not it.
            let mut shape = result.shape(mode);
            shape.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let shape: Vec<String> = shape
                .into_iter()
                .take(4)
                .map(|(name, magnitude, phase)| format!("{name} {magnitude:.2}∠{phase:+.0}°"))
                .collect();
            println!("{:>73}   shape: {}", "", shape.join(", "));
        }
    }

    // Which knob moves the worst mode, when asked. The critical mode only:
    // that is the question a stability study asks, and a sensitivity per mode
    // per parameter is a table nobody reads.
    if a.sensitivity {
        report_sensitivities(system, &result)?;
    }

    let unstable = result.unstable();
    if unstable.is_empty() {
        println!("\nevery mode decays");
    } else {
        println!("\n{} mode(s) GROW rather than decay:", unstable.len());
        for mode in unstable {
            println!(
                "  {:+.5}{:+.5}j at {:.4} Hz — {}",
                mode.eigenvalue.re,
                mode.eigenvalue.im,
                mode.frequency,
                result
                    .participants(mode)
                    .into_iter()
                    .take(2)
                    .map(|(n, p)| format!("{n} {}", percentage(p)))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
    }
    Ok(())
}

/// A participation factor, with enough digits to still say something.
///
/// Whole per cent for anything above one, and two decimals below. An
/// oscillation spread across two thousand machines belongs to each of them at
/// about 0.14%, and rounding that to `0%` reads as *no* participation when the
/// truth is the opposite — that the mode is everyone's.
#[cfg(feature = "dynamics")]
fn percentage(p: f64) -> String {
    if p >= 0.01 {
        format!("{:.0}%", p * 100.0)
    } else {
        format!("{:.2}%", p * 100.0)
    }
}

/// `dynamics modes --sensitivity` — which parameter moves the least-damped mode.
#[cfg(feature = "dynamics")]
fn report_sensitivities(
    system: &mut gridoxide::dynamics::DynamicSystem,
    result: &gridoxide::dynamics::smallsignal::SmallSignal,
) -> Result<(), String> {
    use gridoxide::dynamics::smallsignal;

    let Some(mode) = result.critical().cloned() else {
        return Ok(());
    };
    let parameters = smallsignal::tunable_parameters(system);
    if parameters.is_empty() {
        println!("\nno device carries a parameter a sensitivity can be taken with respect to");
        return Ok(());
    }
    let mut sensitivities =
        smallsignal::sensitivities(system, &mode, &parameters).map_err(|e| e.to_string())?;

    // Ranked by what a study is actually choosing between: how much damping a
    // change buys. Relative to the parameter's own size, since an inertia of
    // 5 s and a damping coefficient of 1 are not comparable per unit.
    sensitivities.sort_by(|a, b| {
        let (x, y) = (a.d_damping * a.value, b.d_damping * b.value);
        y.abs()
            .partial_cmp(&x.abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    println!(
        "\nsensitivity of the least-damped mode ({:+.5}{:+.5}j, ζ = {:.4}):",
        mode.eigenvalue.re, mode.eigenvalue.im, mode.damping
    );
    println!(
        "{:>18}  {:>10}  {:>26}  {:>10}  {:>12}",
        "parameter", "value", "dlambda/dp", "dzeta/dp", "dzeta per 1%"
    );
    for s in sensitivities.iter().take(10) {
        let name = format!(
            "{}.{}",
            device_label(result, s.parameter.device),
            s.parameter.name
        );
        println!(
            "{name:>18}  {:>10.4}  {:>+12.5} {:>+12.5}j  {:>10.3e}  {:>12.3e}",
            s.value,
            s.d_eigenvalue.re,
            s.d_eigenvalue.im,
            s.d_damping,
            s.d_damping * s.value * 0.01,
        );
    }
    Ok(())
}

/// A device's name, taken from the states it owns.
///
/// The state names are `unit.state`, and every state of one device shares the
/// prefix, so the device's own name is recoverable without a second list.
#[cfg(feature = "dynamics")]
fn device_label(result: &gridoxide::dynamics::smallsignal::SmallSignal, device: usize) -> String {
    let mut seen: Vec<&str> = Vec::new();
    for name in &result.state_names {
        let unit = name.split('.').next().unwrap_or(name);
        if !seen.contains(&unit) {
            seen.push(unit);
        }
    }
    seen.get(device)
        .map(|s| (*s).to_string())
        .unwrap_or_else(|| format!("device{device}"))
}

/// Where `dynamics modes` should look, if the caller said.
///
/// `--freq` is the form the question comes in — "the modes near 1 Hz" —
/// and `--near` is the literal complex number for anyone who wants to
/// name it directly. Giving neither means the dense method, which needs no aim
/// because it computes everything.
#[cfg(feature = "dynamics")]
fn parse_shift(a: &args::ModesArgs) -> Result<Option<num_complex::Complex<f64>>, String> {
    use gridoxide::dynamics::smallsignal::SmallSignalOptions;

    // clap has kept --near apart from --freq, and --damping-ratio with it.
    if let Some(near) = a.near {
        return Ok(Some(near));
    }
    match a.freq {
        None => Ok(None),
        Some(hz) if hz <= 0.0 => Err(format!("--freq: expected a positive frequency, got {hz}")),
        Some(hz) => Ok(Some(
            SmallSignalOptions::near_frequency(hz, a.damping_ratio.unwrap_or(0.05)).shift,
        )),
    }
}

/// `gridox qv` — a bus's reactive margin.
fn run_qv_cli(a: &args::QvArgs) -> Result<(), String> {
    use gridoxide::analysis::qv::{QvOptions, QvStatus, qv_curve};

    let Grid {
        buses,
        lines,
        transformers,
        shunts,
        s_base_va,
    } = read_grid(&a.path, a.base_mva, 100e6)?;
    let base_mva = s_base_va / 1e6;
    let n = buses.len();

    let opts = QvOptions {
        pf: PowerFlowOptions {
            max_iter: 60,
            ..Default::default()
        },
        v_max: a.v_max,
        v_min: a.v_min,
        step: a.step,
        refine: !a.no_refine,
    };

    let one = a.bus.map(|i| check_index(i, "--bus", n)).transpose()?;
    let weakest = a.weakest;

    println!(
        "{n} bus(es); sweeping |V| from {:.3} to {:.3} in steps of {:.3}{}",
        opts.v_max,
        opts.v_min,
        opts.step,
        if opts.refine {
            ", minimum interpolated"
        } else {
            ""
        }
    );

    if let Some(bus) = one {
        let curve = qv_curve(&buses, &lines, &transformers, &shunts, bus, opts);
        if let QvStatus::Rejected(why) = &curve.status {
            return Err(format!("bus {bus}: {why:?}"));
        }
        println!(
            "\nbus {bus}: solves at |V| {:.5} in the base case{}",
            curve.base_voltage,
            if curve.already_controlled {
                " — already voltage-controlled, so this moves an existing machine's setpoint \
                 rather than adding a condenser"
            } else {
                ""
            }
        );
        if a.curve {
            println!("\n     |V|      Q needed (MVAr)   iterations");
            for p in &curve.points {
                println!(
                    "  {:7.4}   {:15.2}   {:5}",
                    p.voltage,
                    p.q * base_mva,
                    p.iterations
                );
            }
        }
        if !curve.failed.is_empty() {
            println!(
                "\n  {} setpoint(s) did not converge: {:?}",
                curve.failed.len(),
                curve.failed
            );
        }
        match (&curve.nose, &curve.status) {
            (Some(nose), QvStatus::NoseFound) => {
                println!("\nreactive margin");
                println!(
                    "  {:.2} MVAr, at |V| = {:.5}{}",
                    nose.margin_mvar(base_mva),
                    nose.voltage,
                    if nose.refined { " (interpolated)" } else { "" }
                );
            }
            (Some(bound), QvStatus::NoseNotReached) => {
                println!(
                    "\nthe curve was still falling at |V| = {:.4}, so {:.2} MVAr is a LOWER BOUND \
                     on the margin, not the margin — lower --v-min to find it",
                    bound.voltage,
                    bound.margin_mvar(base_mva)
                );
            }
            _ => println!("\nno curve: {:?}", curve.status),
        }
        return Ok(());
    }

    // The ranking.
    let mut rows: Vec<(f64, usize, f64, bool)> = Vec::new();
    let mut skipped = 0usize;
    for bus in 0..n {
        let curve = qv_curve(&buses, &lines, &transformers, &shunts, bus, opts.clone());
        match (&curve.nose, &curve.status) {
            (Some(nose), QvStatus::NoseFound) => {
                rows.push((nose.margin_pu, bus, nose.voltage, true))
            }
            (Some(bound), QvStatus::NoseNotReached) => {
                rows.push((bound.margin_pu, bus, bound.voltage, false))
            }
            _ => skipped += 1,
        }
    }
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));

    let show = weakest.unwrap_or(10).min(rows.len());
    println!("\nweakest {show} bus(es) by reactive margin:");
    println!("     bus   margin (MVAr)   nose at |V|");
    for (m, bus, v, found) in rows.iter().take(show) {
        println!(
            "  {bus:6}   {:13.2}   {v:11.5}{}",
            m * base_mva,
            if *found {
                ""
            } else {
                "   (lower bound — curve still falling)"
            }
        );
    }
    if skipped > 0 {
        println!("\n  {skipped} bus(es) yielded no curve (slack, or too few converged points)");
    }
    println!(
        "\nthis is a per-bus measure at the base operating point. `gridox continuation` asks \
         the system-wide question, and the two are known not to agree on which bus is weakest."
    );
    Ok(())
}

/// `gridox continuation` — trace the P-V curve to the point of collapse.
fn run_continuation_cli(a: &args::ContinuationArgs) -> Result<(), String> {
    use gridoxide::analysis::continuation::augmented::Parametrization;
    use gridoxide::analysis::continuation::{
        ContinuationOptions, ContinuationStatus, CriticalPointKind, CurveBranch, LoadingDirection,
        QLimitKind, StopCriterion, run_continuation,
    };

    let Grid {
        buses,
        lines,
        transformers,
        shunts,
        s_base_va,
    } = read_grid(&a.path, a.base_mva, 100e6)?;
    let base_mva = s_base_va / 1e6;
    let n = buses.len();

    let indices = |list: &[usize], flag: &str| -> Result<Vec<usize>, String> {
        list.iter().map(|&i| check_index(i, flag, n)).collect()
    };
    let direction = match &a.buses {
        Some(list) => LoadingDirection::scale_buses(&buses, &indices(list, "--buses")?),
        None => LoadingDirection::scale_loads(&buses),
    };
    let direction = match &a.pickup {
        None => direction,
        Some(list) => {
            let mut weights = vec![0.0; n];
            for i in indices(list, "--pickup")? {
                weights[i] = 1.0;
            }
            LoadingDirection::scale_loads_with_pickup(&buses, &weights)
        }
    };

    let parametrization = match a.parametrization {
        // Deliberately `default()` rather than a name repeated here: the choice
        // is a performance cliff (pseudo-arclength's bordering row is dense, and
        // costs ~90x a sparse one at a few thousand buses), so the CLI must not
        // be able to drift away from the library's default.
        None => Parametrization::default(),
        Some(args::Parametrization::Local) => Parametrization::Local,
        Some(args::Parametrization::Natural) => Parametrization::Natural,
        Some(args::Parametrization::Arclength) => Parametrization::PseudoArcLength,
    };
    let target_lambda = a.target_lambda;
    let lower_branch = a.lower_branch;
    let enforce_q_limits = a.enforce_q_limits;

    let opts = ContinuationOptions {
        direction: direction.clone(),
        parametrization,
        stop: StopCriterion {
            target_lambda,
            trace_lower_branch: lower_branch,
        },
        step: a.step,
        max_steps: a.max_steps,
        power_flow: PowerFlowOptions {
            enforce_q_limits,
            tol: a.tol,
            max_iter: a.max_iter,
            ..Default::default()
        },
        base_mva,
        ..Default::default()
    };

    let curve = run_continuation(buses, &lines, &transformers, &shunts, opts);
    if let ContinuationStatus::Rejected(why) = &curve.status {
        return Err(format!("continuation was not attempted: {why:?}"));
    }
    if let ContinuationStatus::BaseCaseFailed(status) = &curve.status {
        return Err(format!(
            "the base case did not converge ({status:?}), so there is no curve to trace from"
        ));
    }
    for warning in &curve.warnings {
        println!("warning: {warning:?}");
    }

    println!(
        "{} point(s) over {} segment(s), {} bordered solve(s); stopped: {:?}",
        curve.points.len(),
        curve.segments,
        curve.solves,
        curve.status
    );
    println!(
        "loading grows along a fixed direction ({:.1} MW per unit lambda) — the limit below \
         is a property of that direction, not of the network alone",
        direction.total_active_load_increase() * base_mva
    );

    if a.curve {
        println!("\n  lambda   arclength   min |V|  at bus   dlambda/dsigma   its  branch");
        for p in &curve.points {
            let (bus, vmin) = p
                .voltage_mag
                .iter()
                .enumerate()
                .filter(|(_, v)| **v > 0.0)
                .min_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, v)| (i, *v))
                .unwrap_or((0, 0.0));
            println!(
                "  {:+7.4}   {:9.4}   {:7.4}  {:6}   {:+14.6}   {:3}  {}",
                p.lambda,
                p.arclength,
                vmin,
                bus,
                p.tangent_lambda,
                p.corrector_iterations,
                if p.branch == CurveBranch::Upper {
                    "upper"
                } else {
                    "lower"
                }
            );
        }
    }

    let events = curve.q_limit_events();
    if !events.is_empty() {
        println!("\nreactive limits reached, in order:");
        for (bus, limit, lambda) in &events {
            println!(
                "  lambda {lambda:.6}: bus {bus} reached q_{} and stopped holding its voltage",
                if *limit == QLimitKind::Max {
                    "max"
                } else {
                    "min"
                }
            );
        }
    }

    match &curve.critical {
        None => {
            println!(
                "\nno collapse point was found — the walk stopped at lambda {:.4} for another \
                 reason (see the status above), so this is a lower bound on the limit, not the \
                 limit",
                curve.points.last().map(|p| p.lambda).unwrap_or(0.0)
            );
        }
        Some(c) => {
            println!("\nloadability limit");
            match c.kind {
                CriticalPointKind::SaddleNode => println!(
                    "  a saddle-node bifurcation: the power-flow Jacobian is singular there"
                ),
                CriticalPointKind::LimitInduced { bus } => println!(
                    "  limit-induced by bus {bus}: the limit is the point that machine \
                     saturates, not a fold"
                ),
            }
            println!(
                "  lambda_max      {:.6}  ({:.4}x the base load)",
                c.lambda_max,
                1.0 + c.lambda_max
            );
            println!(
                "  margin          {:.1} MW  ({:.4} p.u.)",
                c.margin_mw, c.margin_pu
            );
            println!(
                "  load at limit   {:.1} MW (from {:.1} MW)",
                c.p_load_nose_pu * base_mva,
                c.p_load_base_pu * base_mva
            );
            println!("  weakest buses (share of the collapse mode):");
            for w in c.weakest.iter().take(5) {
                println!(
                    "    bus {:5}  {:.3}   |V| = {:.4}",
                    w.bus, w.participation, w.voltage_mag
                );
            }
        }
    }
    Ok(())
}

fn run_sensitivity(a: &args::SensitivityArgs) -> Result<(), String> {
    let Grid {
        buses,
        lines,
        transformers,
        shunts,
        ..
    } = read_grid(&a.path, None, 1e6)?;

    let terminal = match a.terminal {
        args::Terminal::From => Terminal::From,
        args::Terminal::To => Terminal::To,
    };

    // The linearization is only as meaningful as the point it is taken at, so
    // this refuses to differentiate a solve that did not converge rather than
    // printing derivatives of nothing.
    let report = run_power_flow(
        buses,
        gridoxide::powerflow::NetworkView {
            lines: &lines,
            transformers: &transformers,
            shunts: &shunts,
            ..Default::default()
        },
        PowerFlowOptions::default(),
    );
    if report.stats.status != SolveStatus::Converged {
        return Err(format!(
            "the power flow did not converge ({:?}), so there is no operating point to \
             differentiate",
            report.stats.status
        ));
    }
    let buses = report.buses;
    let n_branches = lines.len() + transformers.len();

    let ybus = admittance_matrix(buses.len(), &lines, &transformers, &shunts);
    let sensitivity = AcSensitivity::new(&buses, &ybus, &lines, &transformers)
        .ok_or("the Jacobian is singular at the solved point")?;

    println!(
        "{} bus(es), {} branch(es); differentiated at the converged point ({} iteration(s))",
        buses.len(),
        n_branches,
        report.stats.mismatch_history.len()
    );
    println!(
        "branch indices are lines first ({}), then transformers",
        lines.len()
    );

    let mut did_something = false;

    for (flag, value, make) in [
        (
            "--dp",
            a.dp,
            &Variable::ActiveInjection as &dyn Fn(usize) -> Variable,
        ),
        ("--dq", a.dq, &Variable::ReactiveInjection),
    ] {
        if let Some(raw) = value {
            let bus = check_index(raw, flag, buses.len())?;
            print_forward(&sensitivity, make(bus), terminal, flag, bus, &buses)?;
            did_something = true;
        }
    }
    for (flag, value, make) in [
        (
            "--dk",
            a.dk,
            &Variable::TransformerRatio as &dyn Fn(usize) -> Variable,
        ),
        ("--dalpha", a.dalpha, &Variable::PhaseShift),
    ] {
        if let Some(raw) = value {
            let branch = check_index(raw, flag, n_branches)?;
            print_forward(&sensitivity, make(branch), terminal, flag, branch, &buses)?;
            did_something = true;
        }
    }

    if let Some(raw) = a.watch {
        let branch = check_index(raw, "--watch", n_branches)?;
        let row = sensitivity
            .function_row(Function::BranchActivePower { branch, terminal })
            .ok_or("the adjoint solve is singular")?;

        println!("\nwhat moves the active flow on branch {branch} ({terminal:?} terminal):");
        println!("  by injection (p.u. per p.u.):");
        for bus in 0..buses.len() {
            if row.d_active[bus].abs() < 1e-9 && row.d_reactive[bus].abs() < 1e-9 {
                continue;
            }
            println!(
                "    bus {bus:>4}: dP {:>10.5}, dQ {:>10.5}",
                row.d_active[bus], row.d_reactive[bus]
            );
        }
        let taps: Vec<usize> = (0..n_branches)
            .filter(|&b| row.d_ratio[b].abs() > 1e-9 || row.d_phase[b].abs() > 1e-9)
            .collect();
        if taps.is_empty() {
            println!("  by tap: none (no transformer affects this flow)");
        } else {
            println!("  by tap (p.u. per unit ratio, p.u. per radian):");
            for b in taps {
                println!(
                    "    branch {b:>4}: dk {:>10.5}, dalpha {:>10.5}",
                    row.d_ratio[b], row.d_phase[b]
                );
            }
        }
        did_something = true;
    }

    if !did_something {
        return Err(
            "nothing to do — pass at least one of --dp, --dq, --dk, --dalpha or --watch"
                .to_string(),
        );
    }
    Ok(())
}

/// Prints one forward column: how every branch flow and bus voltage responds to
/// a single variable.
fn print_forward(
    sensitivity: &AcSensitivity,
    variable: Variable,
    terminal: Terminal,
    flag: &str,
    index: usize,
    buses: &[gridoxide::network::Bus],
) -> Result<(), String> {
    let flows = sensitivity
        .branch_response(variable, terminal)
        .ok_or_else(|| format!("{flag} {index}: the solve is singular"))?;
    let state = sensitivity
        .state_response(variable)
        .ok_or_else(|| format!("{flag} {index}: the solve is singular"))?;

    println!("\n{flag} {index}: branch flow response ({terminal:?} terminal, p.u. per unit):");
    for (b, (dp, dq)) in flows.iter().enumerate() {
        if dp.abs() < 1e-9 && dq.abs() < 1e-9 {
            continue;
        }
        println!("  branch {b:>4}: dP {dp:>10.5}, dQ {dq:>10.5}");
    }

    println!("{flag} {index}: bus voltage response:");
    for bus in 0..buses.len() {
        if state.d_theta[bus].abs() < 1e-9 && state.d_vmag[bus].abs() < 1e-9 {
            continue;
        }
        println!(
            "  bus {bus:>4}: d|V| {:>10.5} p.u., dtheta {:>10.5} rad",
            state.d_vmag[bus], state.d_theta[bus]
        );
    }
    Ok(())
}

/// The currents of a short circuit and what feeds it, or the current of one at every node.
fn run_short_circuit(a: &args::ShortCircuitArgs) -> Result<(), String> {
    use args::{FaultKind, FaultMethod, Phase};
    use gridoxide::model::{Fault, IecNetwork, ShortCircuitMethod, ShortCircuitOptions};
    use gridoxide::shortcircuit::{FaultPhase, FaultType};

    let options = ShortCircuitOptions {
        method: match a.method {
            FaultMethod::Iec60909 => ShortCircuitMethod::Iec60909,
            FaultMethod::Sources => ShortCircuitMethod::Sources,
        },
        scaling: match a.scaling {
            args::Scaling::Max => VoltageScaling::Maximum,
            args::Scaling::Min => VoltageScaling::Minimum,
        },
        ..Default::default()
    };
    let kind = a.kind.map(|kind| match kind {
        FaultKind::ThreePhase => FaultType::ThreePhase,
        FaultKind::SinglePhaseToGround => FaultType::SinglePhaseToGround,
        FaultKind::TwoPhase => FaultType::TwoPhase,
        FaultKind::TwoPhaseToGround => FaultType::TwoPhaseToGround,
    });

    let model = gridoxide::load::model(&[a.path.as_str().into()], &Default::default())?;
    let faults = match &a.node {
        Some(node) => vec![Fault {
            phase: a.phase.map(|phase| match phase {
                Phase::A => FaultPhase::A,
                Phase::B => FaultPhase::B,
                Phase::C => FaultPhase::C,
                Phase::Ab => FaultPhase::Ab,
                Phase::Ac => FaultPhase::Ac,
                Phase::Bc => FaultPhase::Bc,
            }),
            r: a.r,
            x: a.x,
            ..Fault::bolted(node, kind.unwrap_or(FaultType::ThreePhase))
        }],
        None if kind.is_none() && is_pgm(&a.path) => {
            let raw = fs::read_to_string(&a.path).map_err(|e| format!("{}: {e}", a.path))?;
            let input = serde_json::from_str(&raw).map_err(|e| format!("{}: {e}", a.path))?;
            gridoxide::pgm::model::faults(&input).map_err(|e| format!("{}: {e}", a.path))?
        }
        None => Vec::new(),
    };
    let iec = options.method == ShortCircuitMethod::Iec60909;
    println!(
        "{}, {}",
        if iec {
            "IEC 60909"
        } else {
            "every external grid behind its own voltage"
        },
        match options.scaling {
            VoltageScaling::Maximum => "c_max (largest current)",
            VoltageScaling::Minimum => "c_min (smallest current)",
        }
    );

    if !iec {
        if faults.is_empty() {
            return Err("the method of sources needs a fault: name its --node".into());
        }
        let result = model
            .short_circuit(&faults, options)
            .map_err(|e| e.to_string())?;
        print_short_circuit(&result);
        return Ok(());
    }
    let network = IecNetwork::new(&model, options.scaling).map_err(|e| e.to_string())?;
    if faults.is_empty() {
        let kind = kind.unwrap_or(FaultType::ThreePhase);
        let currents = network.currents(&model, kind).map_err(|e| e.to_string())?;
        println!("\ninitial short-circuit current at each node (A):");
        for (id, ik) in currents.iter() {
            println!("  {id}: {ik:.2}");
        }
    }
    if faults.len() > 1 {
        println!(
            "note: {} faults, each by itself; --method sources has them at the same time",
            faults.len()
        );
    }
    let results = network
        .solve(&model, &faults, options.breaking_delay)
        .map_err(|e| e.to_string())?;
    for result in &results {
        print_short_circuit(result);
    }
    print_decisions("assumed", &network.assumed);
    print_decisions("left out", &network.left_out);
    Ok(())
}

/// What was decided, with the number of elements it was decided for.
fn print_decisions(what: &str, decisions: &[gridoxide::model::Decision]) {
    let mut count = std::collections::BTreeMap::new();
    for d in decisions {
        *count.entry((d.kind, d.what.as_str())).or_insert(0) += 1;
    }
    if !count.is_empty() {
        println!("\n{what}:");
    }
    for ((kind, why), n) in count {
        println!("  {n} {kind}(s): {why}");
    }
}

fn print_short_circuit(result: &gridoxide::model::ShortCircuit) {
    use num_complex::Complex;
    let row = |what: String, i: &[Complex<f64>; 3]| {
        let [a, b, c] = i.map(|i| i.norm());
        println!("  {what}: a = {a:>12.2}, b = {b:>12.2}, c = {c:>12.2}");
    };

    println!("\nfault currents (A):");
    for f in &result.faults {
        row(format!("at {}", f.fault.node), &f.current);
        println!("    I_k'' = {:.2}, S_k'' = {:.2} MVA", f.ik, f.power_mva);
        if let Some(peak) = f.peak {
            println!("    peak i_p = {peak:.2}");
        }
        if let Some(breaking) = f.breaking {
            println!("    breaking I_b = {breaking:.2}");
        }
    }

    for (what, fed) in [
        ("external grid", &result.external_grids),
        ("generator", &result.generators),
        ("load", &result.loads),
    ] {
        if !fed.is_empty() {
            println!("\nfed by each {what} (A):");
            for (id, i) in fed.iter() {
                row(id.to_string(), i);
            }
        }
    }

    for (what, branches) in [
        ("line", &result.lines),
        ("transformer", &result.transformers),
    ] {
        if !branches.is_empty() {
            println!("\ninto each {what} (A):");
            for (id, [from, to]) in branches.iter() {
                row(format!("{id} from"), from);
                row(format!("{id}   to"), to);
            }
        }
    }
    if !result.transformers3.is_empty() {
        println!("\ninto each three-winding transformer (A):");
        for (id, ends) in result.transformers3.iter() {
            for (k, i) in ends.iter().enumerate() {
                row(format!("{id} winding {}", k + 1), i);
            }
        }
    }
    if !result.shunts.is_empty() {
        println!("\ninto each shunt (A):");
        for (id, i) in result.shunts.iter() {
            row(id.to_string(), i);
        }
    }

    // The sequences show a fault's type: a three-phase one has the positive alone, one clear of earth
    // no zero sequence.
    println!("\nnode voltages to earth and their symmetrical components (p.u.):");
    for (id, v) in result.voltages.iter() {
        let [a, b, c] = v.map(|v| v.norm());
        let s = SequenceValue::from_phase(v);
        println!(
            "  {id}: a = {a:.5}, b = {b:.5}, c = {c:.5}; zero = {:.5}, positive = {:.5}, \
             negative = {:.5}",
            s.zero.norm(),
            s.positive.norm(),
            s.negative.norm()
        );
    }
}

/// Runs a DC power flow over the PGM document at `path` and prints it.
///
/// Reports the same three things the solver produces — angles, branch flows,
/// per-island slack pickup — plus the residual, which on a healthy network is
/// round-off and on an ill-conditioned one is the first sign of it.
fn run_dc(a: &args::DcArgs) -> Result<(), String> {
    let Grid {
        mut buses,
        lines,
        transformers,
        shunts,
        s_base_va,
    } = read_grid(&a.path, None, 1e6)?;

    let approximation = if a.ignore_g {
        DcApproximation::IgnoreG
    } else {
        DcApproximation::IgnoreR
    };
    let opts = DcOptions {
        approximation,
        ..DcOptions::default()
    };

    let n_branches = lines.len() + transformers.len();
    let solution = dc_power_flow(&mut buses, &lines, &transformers, opts);

    println!(
        "{} bus(es), {} branch(es), b = {}",
        buses.len(),
        n_branches,
        match approximation {
            DcApproximation::IgnoreR => "1/x",
            DcApproximation::IgnoreG => "x/(r²+x²)",
        }
    );

    for (i, island) in solution.islands.iter().enumerate() {
        println!(
            "  island {i}: {} bus(es), status = {:?}, slack pickup = {:.6} p.u. ({:.3} MW)",
            island.bus_indices.len(),
            island.status,
            island.slack_pickup,
            island.slack_pickup * s_base_va / 1e6,
        );
    }
    if !solution.negative_reactance_branches.is_empty() {
        println!(
            "  note: {} branch(es) have negative susceptance (series capacitors); B is indefinite",
            solution.negative_reactance_branches.len()
        );
    }
    if !solution.ignored_branches.is_empty() {
        println!(
            "  note: {} branch(es) carry no DC flow (open terminal, self-loop, or no susceptance)",
            solution.ignored_branches.len()
        );
    }
    if !shunts.is_empty() {
        // B-theta has no shunts; MATPOWER's own DC flow would take their
        // conductance as load, which this does not.
        println!(
            "  note: {} shunt(s) ignored, as the DC model has none",
            shunts.len()
        );
    }
    println!("  max residual = {:.3e} p.u.", solution.max_residual);

    println!("\nbus angles:");
    for bus in &buses {
        println!(
            "  Bus {:>4}: {:>10.5} rad = {:>9.4}°",
            bus.idx,
            bus.voltage_ang,
            bus.voltage_ang.to_degrees()
        );
    }

    println!("\nbranch flows (at the from terminal):");
    for (i, p) in solution.branch_p.iter().enumerate() {
        println!(
            "  Branch {i:>4}: {:>12.6} p.u. = {:>10.3} MW",
            p,
            p * s_base_va / 1e6
        );
    }

    let (ptdf, lodf) = (a.ptdf, a.lodf);
    if ptdf.is_none() && lodf.is_none() {
        return Ok(());
    }

    let branches = dc_branches(&lines, &transformers, opts);
    let sensitivity = DcSensitivity::new(&buses, &branches, n_branches)
        .ok_or("the reduced susceptance matrix is singular, so no sensitivities exist")?;

    if let Some(raw) = ptdf {
        let bus = check_index(raw, "--ptdf", buses.len())?;
        match sensitivity.ptdf_column(bus) {
            Some(column) => {
                println!("\nPTDF column for bus {bus} (∂P_branch / ∂P_bus):");
                for (k, v) in column.iter().enumerate() {
                    println!("  Branch {k:>4}: {v:>12.6}");
                }
            }
            None => println!("\nbus {bus} is in an island with no reference, so it has no PTDF"),
        }
    }

    if let Some(raw) = lodf {
        let branch = check_index(raw, "--lodf", n_branches)?;
        match sensitivity.lodf_column(branch) {
            Some(column) => {
                println!("\nLODF column for branch {branch} (fraction of its flow picked up):");
                for (k, v) in column.iter().enumerate() {
                    println!("  Branch {k:>4}: {v:>12.6}");
                }
            }
            None => println!(
                "\nbranch {branch} is radial: removing it islands the network, so no \
                 redistribution factors exist"
            ),
        }
    }

    Ok(())
}

/// `gridox switches <network>... [--open <id>] [--solve]`
///
/// With `--solve` every switch stays a branch instead of joining its nodes, so each has a flow.
fn run_switches(a: &args::SwitchesArgs) -> Result<(), String> {
    use gridoxide::model::BalancedNetwork;

    let paths: Vec<std::path::PathBuf> = a.network.iter().map(Into::into).collect();
    let mut model = gridoxide::load::model(&paths, &Default::default())?;
    for id in &a.open {
        let switch = model.switches.get_mut(id);
        switch
            .ok_or_else(|| format!("--open: there is no switch \"{id}\""))?
            .open = true;
    }
    let open = model.switches.iter().filter(|(_, s)| s.open).count();
    println!(
        "{} switches, {open} of them open, join {} nodes to {} buses",
        model.switches.len(),
        model.nodes.len(),
        gridoxide::model::Topology::new(&model)
            .map_err(|e| e.to_string())?
            .kv
            .len()
    );

    // By place in `Model::switches`. One whose nodes others join as well has no flow of its own.
    let mut flows = vec![None; model.switches.len()];
    if a.solve {
        let all = model.switches.ids().iter().map(String::as_str).collect();
        let network = BalancedNetwork::retaining(&model, &all).map_err(|e| e.to_string())?;
        let solved = (network.solve(&model, Default::default())).map_err(|e| e.to_string())?;
        println!(
            "power flow: {} in {} iteration(s)",
            match solved.flow.converged {
                true => "converged",
                false => "did not converge",
            },
            solved.flow.iterations
        );
        let branches = branch_params(&network.lines, &solved.transformers);
        let v = gridoxide::network::branch_flow::bus_voltages(&solved.buses);
        for (flow, branch) in flows.iter_mut().zip(&network.switch_branch) {
            *flow = branch.map(|k| terminal_flow(&branches[k], Terminal::From, &v));
        }
    }

    print!(
        "\n{:<40} {:<40} {:<40} {:>6}",
        "switch", "from", "to", "state"
    );
    if a.solve {
        print!(" {:>12} {:>12}", "P (MW)", "Q (MVAr)");
    }
    println!();
    for ((id, switch), flow) in model.switches.iter().zip(&flows) {
        let state = if switch.open { "open" } else { "closed" };
        print!("{id:<40} {:<40} {:<40} {state:>6}", switch.from, switch.to);
        match flow {
            Some((p, q)) => print!(" {:>12.3} {:>12.3}", p * model.base_mva, q * model.base_mva),
            None if a.solve => print!(" {:>12} {:>12}", "-", "-"),
            None => {}
        }
        println!();
    }
    Ok(())
}

/// `gridox cgmes-security <profiles>... --contingencies <co>...`
///
/// Returns `Ok(true)` when no limit is violated in a state that solved.
#[cfg(feature = "cgmes")]
fn run_cgmes_security(a: &args::CgmesSecurityArgs) -> Result<bool, String> {
    use gridoxide::cgmes::security::{SarHeader, read_contingencies, scenario_time, to_sar};
    use gridoxide::cgmes::{CgmesTopologyMode, load_profiles, model::to_model};
    use gridoxide::model::{SecurityOptions, Table};
    use std::path::Path;

    let paths: Vec<&Path> = a.profiles.iter().map(Path::new).collect();
    let co: Vec<&Path> = a.contingencies.iter().map(Path::new).collect();
    let mut options = SecurityOptions::default();
    if let Some(sharing) = &a.slack {
        options.sharing = sharing.parse()?;
    }
    let grid = load_profiles(&paths).map_err(|e| e.to_string())?;
    let co = load_profiles(&co).map_err(|e| e.to_string())?;
    let model = to_model(&grid, CgmesTopologyMode::BusBranchFromTp).map_err(|e| e.to_string())?;
    let analysis = model
        .security_analysis(&read_contingencies(&co)?, &Table::default(), options)
        .map_err(|e| e.to_string())?;
    let in_base = analysis
        .violations
        .iter()
        .filter(|v| v.contingency.is_none())
        .count();
    println!(
        "{} contingencies solved, {} stalled, {} of equipment the model lacks; \
         {in_base} violations in the base case, {} after a contingency; \
         {} generators moved past their limits",
        analysis.solved,
        analysis.stalled.len(),
        analysis.absent.len(),
        analysis.violations.len() - in_base,
        analysis.past_limits.len(),
    );
    if let Some(out) = &a.sar {
        // clap requires all four with --sar.
        let required = |value: &Option<String>| value.clone().unwrap_or_default();
        let header = SarHeader {
            title: format!(
                "{}_SAR",
                scenario_time(&grid)?
                    .get(..10)
                    .unwrap_or_default()
                    .replace('-', "")
            ),
            description: "Security analysis by gridoxide.".to_string(),
            publisher: required(&a.publisher),
            is_version_of: required(&a.version_of),
            rights_holder: required(&a.rights_holder),
            generated_at: required(&a.generated_at),
        };
        let xml = to_sar(&analysis, &grid, &co, &header).map_err(|e| e.to_string())?;
        std::fs::write(out, xml).map_err(|e| format!("writing {out}: {e}"))?;
    }
    Ok(analysis.violations.is_empty())
}

#[cfg(not(feature = "cgmes"))]
fn run_cgmes_security(_: &args::CgmesSecurityArgs) -> Result<bool, String> {
    Err("this build has no CGMES support; rebuild with `cargo build --features cgmes`".to_string())
}

/// `gridox security <network> --crac <crac.json> [--json]`
///
/// Returns what [`verdict`] turns into an exit code, so this can gate a
/// pipeline.
#[cfg(feature = "rao")]
fn run_security(a: &args::SecurityArgs) -> Result<Option<bool>, String> {
    use gridoxide::rao::{crac_json, evaluate};

    let path = a.network.as_str();
    let crac_path = &a.crac;
    let as_json = a.json;

    let network = load_case(path)?;
    let text =
        std::fs::read_to_string(&crac_path).map_err(|e| format!("reading {crac_path}: {e}"))?;
    // gridoxide's own companion document first, then OpenRAO's format. Trying
    // ours first means a malformed companion reports its own error rather than
    // the less helpful "document is not a CRAC".
    let (crac, report) = match gridoxide::rao::Crac::from_json(&text) {
        Ok(crac) => (crac, crac_json::CracReport::default()),
        Err(_) => crac_json::parse(&text).map_err(|e| e.to_string())?,
    };

    let resolution = network.resolve(&crac);
    let view = network.network();
    let result = evaluate(&crac, &view, &resolution);

    if as_json {
        println!("{}", security_json(&crac, &result, &resolution));
        return Ok(secure(result.security()));
    }

    for note in &network.notes {
        println!("note: {note}");
    }
    if let Some(version) = &report.version {
        println!("crac format version {version}");
    }
    if !resolution.is_complete() {
        println!(
            "warning: {} element(s) not found in the network: {}",
            resolution.unresolved.len(),
            resolution.unresolved.join(", ")
        );
    }
    print_unassessed(&crac, &result.unassessed());

    for perimeter in &result.perimeters {
        let instant = &crac.instants[perimeter.state.instant].id;
        let contingency = perimeter
            .state
            .contingency
            .map(|c| crac.contingencies[c].id.as_str())
            .unwrap_or("base case");
        let severed = if perimeter.severed {
            "  [not screenable; re-solved]"
        } else {
            ""
        };
        println!(
            "\n{instant} / {contingency}: {} monitored, worst margin {:.1} MW{severed}",
            perimeter.cnecs.len(),
            perimeter.min_margin().unwrap_or(f64::NAN)
        );
        for violation in perimeter.violations() {
            println!(
                "  OVERLOAD {:<28} flow {:>9.1}  limit {:>9.1}  by {:>8.1} MW",
                crac.flow_cnecs[violation.cnec].id,
                violation.flow_mw,
                violation.limit_mw,
                -violation.margin_mw
            );
        }
    }

    let violations = result.violations().count();
    println!(
        "\n{}: {violations} overload(s) across {} perimeter(s)",
        security_name(result.security()),
        result.perimeters.len()
    );
    Ok(secure(result.security()))
}

/// Whether the limits hold, `None` where that could not be determined.
#[cfg(feature = "rao")]
fn secure(security: gridoxide::rao::Security) -> Option<bool> {
    use gridoxide::rao::Security;
    match security {
        Security::Secure => Some(true),
        Security::Insecure => Some(false),
        Security::Undetermined => None,
    }
}

#[cfg(feature = "rao")]
fn security_name(security: gridoxide::rao::Security) -> &'static str {
    match secure(security) {
        Some(true) => "SECURE",
        Some(false) => "INSECURE",
        None => "UNDETERMINED",
    }
}

/// `null` where the security could not be determined.
#[cfg(feature = "rao")]
fn security_value(security: gridoxide::rao::Security) -> &'static str {
    match secure(security) {
        Some(true) => "true",
        Some(false) => "false",
        None => "null",
    }
}

#[cfg(feature = "rao")]
fn print_unassessed(crac: &gridoxide::rao::Crac, unassessed: &gridoxide::rao::Unassessed) {
    let warn = |what: &str, ids: Vec<&str>| {
        if !ids.is_empty() {
            println!("warning: {} {what}: {}", ids.len(), ids.join(", "));
        }
    };
    let contingency = |c: &usize| crac.contingencies[*c].id.as_str();
    warn(
        "CNEC(s) skipped for want of their element",
        (unassessed.cnecs.iter())
            .map(|&c| crac.flow_cnecs[c].id.as_str())
            .collect(),
    );
    warn(
        "contingency(ies) not simulated in full, for elements that are not branches of the network",
        unassessed.contingencies.iter().map(contingency).collect(),
    );
    for state in &unassessed.diverged {
        println!(
            "warning: the power flow did not converge: {} / {}",
            crac.instants[state.instant].id,
            state.contingency.as_ref().map_or("base case", contingency)
        );
    }
}

/// `{"cnecs": […], "contingencies": […], "diverged": […]}`, by their ids.
#[cfg(feature = "rao")]
fn unassessed_json(crac: &gridoxide::rao::Crac, unassessed: &gridoxide::rao::Unassessed) -> String {
    let contingency = |c: &usize| crac.contingencies[*c].id.as_str();
    let diverged: Vec<_> = (unassessed.diverged.iter())
        .map(|s| {
            serde_json::json!({
                "instant": crac.instants[s.instant].id,
                "contingency": s.contingency.as_ref().map(contingency),
            })
        })
        .collect();
    serde_json::json!({
        "cnecs": (unassessed.cnecs.iter())
            .map(|&c| crac.flow_cnecs[c].id.as_str())
            .collect::<Vec<_>>(),
        "contingencies": unassessed.contingencies.iter().map(contingency).collect::<Vec<_>>(),
        "diverged": diverged,
    })
    .to_string()
}

/// The network at `path` for a security analysis: a CGMES model by the buses other programs report.
#[cfg(feature = "rao")]
fn load_case(path: &str) -> Result<gridoxide::rao::Case, String> {
    let (model, _) = gridoxide::load::open(path)?;
    gridoxide::rao::Case::new(&model).map_err(|e| e.to_string())
}

#[cfg(feature = "rao")]
fn security_json(
    crac: &gridoxide::rao::Crac,
    result: &gridoxide::rao::SecurityResult,
    resolution: &gridoxide::rao::Resolution,
) -> String {
    let mut perimeters = String::new();
    for (i, p) in result.perimeters.iter().enumerate() {
        if i > 0 {
            perimeters.push(',');
        }
        let mut cnecs = String::new();
        for (j, c) in p.cnecs.iter().enumerate() {
            if j > 0 {
                cnecs.push(',');
            }
            cnecs.push_str(&format!(
                "\n    {{\"cnec\": {:?}, \"flow_mw\": {}, \"limit_mw\": {}, \"upper_mw\": {}, \
                 \"lower_mw\": {}, \"margin_mw\": {}, \"margin_a\": {}}}",
                crac.flow_cnecs[c.cnec].id,
                c.flow_mw,
                c.limit_mw,
                // A one-sided CNEC has an infinite bound, which is not JSON.
                // `null` says "no bound" where `Infinity` would say nothing at
                // all, and both beat emitting a document no parser accepts.
                json_number(c.upper_mw),
                json_number(c.lower_mw),
                c.margin_mw,
                c.margin_a
            ));
        }
        perimeters.push_str(&format!(
            "\n  {{\"instant\": {:?}, \"contingency\": {}, \"severed\": {}, \"cnecs\": [{cnecs}]}}",
            crac.instants[p.state.instant].id,
            match p.state.contingency {
                Some(c) => format!("{:?}", crac.contingencies[c].id),
                None => "null".to_string(),
            },
            p.severed
        ));
    }
    format!(
        "{{\n \"secure\": {},\n \"min_margin_mw\": {},\n \"unresolved\": {},\n \"skipped_cnecs\": {},\n \"unassessed\": {},\n \"perimeters\": [{perimeters}\n ]\n}}",
        security_value(result.security()),
        result
            .min_margin()
            .map(|m| m.to_string())
            .unwrap_or("null".into()),
        resolution.unresolved.len(),
        result.skipped.len(),
        unassessed_json(crac, &result.unassessed())
    )
}

#[cfg(not(feature = "rao"))]
fn run_security(_: &args::SecurityArgs) -> Result<Option<bool>, String> {
    Err("security needs the `rao` feature; rebuild with `--features rao`".to_string())
}

/// Counts by name, in a stable order — a `HashMap`'s iteration order is
/// unspecified, and a warning list that reorders between runs is a diff nobody
/// can read.
#[cfg(feature = "rao")]
fn sorted_counts(counts: &std::collections::HashMap<String, usize>) -> Vec<(&String, &usize)> {
    let mut out: Vec<(&String, &usize)> = counts.iter().collect();
    out.sort();
    out
}

/// `gridox rao <network> --crac <crac.json> [--parameters p.json] [--depth N] [--json]`
///
/// Each state the CRAC defines is optimized independently: the actions
/// available there are searched, and the range actions re-optimized under each
/// candidate. States are *not* chained — a curative perimeter here is solved as
/// if the preventive one had done nothing, which is the multi-perimeter work
/// still to come. The output says so rather than leaving it to be assumed.
#[cfg(feature = "rao")]
fn run_rao(a: &args::RaoArgs) -> Result<Option<bool>, String> {
    use gridoxide::opf::ipm::IpmSolver;
    use gridoxide::rao::{SearchOptions, crac_json};

    let path = a.network.as_str();
    let crac_path = &a.crac;
    let depth_given = a.depth.is_some();
    let depth = a.depth.unwrap_or(2);
    let parameters_path = a.parameters.clone();
    let as_json = a.json;
    let validate_ac = a.validate_ac;

    let network = load_case(path)?;
    let text =
        std::fs::read_to_string(&crac_path).map_err(|e| format!("reading {crac_path}: {e}"))?;
    // The reader's report travels with the CRAC. Dropping it — which this used
    // to do, with `?.0` — means a remedial action the reader could not resolve
    // is simply absent from the optimization while every margin still looks
    // right, which is the one failure mode a study cannot detect from its own
    // output.
    let (crac, report) = match gridoxide::rao::Crac::from_json(&text) {
        Ok(crac) => (crac, crac_json::CracReport::default()),
        Err(_) => crac_json::parse(&text).map_err(|e| e.to_string())?,
    };

    let resolution = network.resolve(&crac);
    let view = network.network();
    // The reference states a run's configuration as a `RaoParameters` document,
    // and every scenario in the vendored corpus names one. Without it the only
    // reachable run was max-min-margin, DC, no MNECs, no second preventive —
    // a fraction of what the gate validates.
    //
    // `--depth` still wins where it is given, because a flag the user typed
    // should beat a file they pointed at.
    let options = match parameters_path {
        Some(path) => {
            let text =
                std::fs::read_to_string(&path).map_err(|e| format!("reading {path}: {e}"))?;
            let mut options = gridoxide::rao::parameters::from_json(&text);
            if depth_given {
                options.max_depth = depth;
            }
            options
        }
        None => SearchOptions {
            max_depth: depth,
            ..Default::default()
        },
    };

    // A cost objective's LP is one violation column per CNEC priced against
    // movement, and an interior-point method reports `Unbounded` on it — so a
    // `MIN_COST` run needs a simplex or MIP
    // backend. Say so rather than answering by margin without a word.
    let costly = options.linear.objective_kind.costly().is_some();
    #[cfg(feature = "opf-highs")]
    let mut highs = costly
        .then(|| gridoxide::opf::highs::HighsSolver::new().ok())
        .flatten();
    let mut ipm = IpmSolver::new();
    #[cfg(feature = "opf-highs")]
    let have_mip = highs.is_some();
    #[cfg(not(feature = "opf-highs"))]
    let have_mip = false;
    #[cfg(feature = "opf-highs")]
    let solver: &mut dyn gridoxide::opf::Solver = match highs.as_mut() {
        Some(h) => h,
        None => &mut ipm,
    };
    #[cfg(not(feature = "opf-highs"))]
    let solver: &mut dyn gridoxide::opf::Solver = &mut ipm;
    if costly && !have_mip && !as_json {
        println!(
            "warning: the configuration asks for MIN_COST, which needs a MIP backend; \
             without one this run answers by margin"
        );
    }

    let plan = gridoxide::rao::run(&crac, &view, &resolution, solver, &options);

    // The search ran on DC. Asking AC whether it agrees is a separate stage
    // that never changes the plan — it only decides whether to believe it.
    let validation = validate_ac.then(|| {
        use gridoxide::rao::evaluate::AcOptions;
        use gridoxide::rao::validate::{ValidationOptions, validate};
        let options = ValidationOptions {
            ac: AcOptions {
                shunts: &network.shunts,
                ..Default::default()
            },
            ..Default::default()
        };
        validate(&crac, &view, &resolution, &plan, &options)
    });

    let security = with_validation(plan.security(), validation.as_ref());

    if as_json {
        println!("{}", rao_json(&crac, &plan, security, validation.as_ref()));
        return Ok(secure(security));
    }

    if let Some(version) = &report.version {
        println!("crac format version {version}");
    }
    // What the reader could not use. Reported for the same reason
    // `resolution.unresolved` is: a remedial action that never reached the
    // search leaves every margin looking exactly as trustworthy as it would if
    // the action had been considered and declined.
    if !report.dropped_actions.is_empty() {
        println!(
            "warning: {} remedial action(s) dropped by the reader: {}",
            report.dropped_actions.len(),
            report.dropped_actions.join(", ")
        );
    }
    for (name, count) in sorted_counts(&report.unknown_actions) {
        println!("warning: {count} unreadable elementary action(s) of kind `{name}`");
    }
    for (name, count) in sorted_counts(&report.unknown_usage_rules) {
        println!("warning: {count} unreadable usage rule(s) of kind `{name}`");
    }
    // Counted, not modelled — the same boundary the reference draws, which
    // checks them in a separate monitoring pass. Stated so a CRAC that leans on
    // them is not read as fully optimized.
    if report.angle_cnecs + report.voltage_cnecs > 0 {
        println!(
            "note: {} angle and {} voltage CNEC(s) are counted, not optimized",
            report.angle_cnecs, report.voltage_cnecs
        );
    }
    if !resolution.is_complete() {
        println!(
            "warning: {} element(s) not found in the network: {}",
            resolution.unresolved.len(),
            resolution.unresolved.join(", ")
        );
    }
    print_unassessed(&crac, &plan.unassessed);
    if !plan.pulled_forward.is_empty() {
        // This changes the answer rather than just organising the work, so it
        // is reported rather than left to be inferred from the perimeter list.
        println!(
            "note: {} curative CNEC(s) have no curative action and are secured preventively",
            plan.pulled_forward.len()
        );
    }

    println!(
        "\npreventive perimeter ({} state(s)): {:.1} -> {:.1} MW ({:+.1}), {} leaf/leaves",
        plan.preventive.states.len(),
        plan.preventive.initial_margin_mw,
        plan.preventive.final_margin_mw,
        plan.preventive.improvement(),
        plan.preventive.leaves
    );
    print_actions(&crac, &plan.preventive);

    for scenario in &plan.scenarios {
        for perimeter in &scenario.perimeters {
            let instant = perimeter
                .states
                .first()
                .map(|s| crac.instants[s.instant].id.as_str())
                .unwrap_or("?");
            println!(
                "\n{} after {}: {:.1} -> {:.1} MW ({:+.1}), {} leaf/leaves",
                instant,
                crac.contingencies[scenario.contingency].id,
                perimeter.initial_margin_mw,
                perimeter.final_margin_mw,
                perimeter.improvement(),
                perimeter.leaves
            );
            print_actions(&crac, perimeter);
        }
    }

    if let Some(validation) = &validation {
        print_validation(&crac, validation);
    }
    println!(
        "\n{}: worst margin {:.1} MW (was {:.1})",
        security_name(security),
        plan.final_margin_mw,
        plan.initial_margin_mw
    );
    Ok(secure(security))
}

/// A plan's security once AC has been asked too: it can take back that the
/// plan is secure, and never grants it.
#[cfg(feature = "rao")]
fn with_validation(
    security: gridoxide::rao::Security,
    validation: Option<&gridoxide::rao::Validation>,
) -> gridoxide::rao::Security {
    use gridoxide::rao::{Security, Verdict};
    let mut rejected = validation.into_iter().flat_map(|v| v.rejected()).peekable();
    if security == Security::Insecure || rejected.peek().is_none() {
        return security;
    }
    if rejected.all(|p| p.verdict == Verdict::Diverged) {
        Security::Undetermined
    } else {
        Security::Insecure
    }
}

#[cfg(feature = "rao")]
fn print_validation(crac: &gridoxide::rao::Crac, validation: &gridoxide::rao::Validation) {
    use gridoxide::rao::validate::Verdict;
    println!(
        "\nAC re-validation: worst margin {:.1} MW",
        validation.ac_margin_mw
    );
    for p in &validation.perimeters {
        let instant = p
            .states
            .first()
            .map(|s| crac.instants[s.instant].id.as_str())
            .unwrap_or("?");
        let verdict = match &p.verdict {
            Verdict::Accepted => "ok".to_string(),
            Verdict::Diverged => "DIVERGED".to_string(),
            Verdict::Insecure { margin_mw } => format!("INSECURE ({margin_mw:.1} MW)"),
            Verdict::Regressed { by_mw } => format!("REGRESSED ({by_mw:.1} MW)"),
        };
        println!(
            "  {instant:<12} dc {:>8.1} MW   ac {:>8.1} MW   {verdict}",
            p.dc_margin_mw, p.ac_margin_mw
        );
    }
    if !validation.is_accepted() {
        println!("\nREJECTED: the AC check does not support the plan");
    }
}

/// A finite float, or `null` for an infinity JSON cannot represent.
#[cfg(feature = "rao")]
fn json_number(value: f64) -> String {
    if value.is_finite() {
        value.to_string()
    } else {
        "null".to_string()
    }
}

#[cfg(feature = "rao")]
fn print_actions(crac: &gridoxide::rao::Crac, perimeter: &gridoxide::rao::PerimeterPlan) {
    for &action in &perimeter.network_actions {
        println!("  APPLY  {}", crac.network_actions[action].id);
    }
    for setpoint in perimeter.setpoints.iter().filter(|s| s.moved()) {
        match setpoint.tap {
            Some(tap) => println!(
                "  SET    {} to tap {tap} ({:.3} deg, was {:.3})",
                crac.range_actions[setpoint.action].id, setpoint.value, setpoint.initial
            ),
            None => println!(
                "  SET    {} to {:.1} MW (was {:.1})",
                crac.range_actions[setpoint.action].id, setpoint.value, setpoint.initial
            ),
        }
    }
    if perimeter.network_actions.is_empty() && !perimeter.setpoints.iter().any(|s| s.moved()) {
        println!("  (nothing available helps)");
    }
}

#[cfg(feature = "rao")]
fn rao_json(
    crac: &gridoxide::rao::Crac,
    plan: &gridoxide::rao::Plan,
    security: gridoxide::rao::Security,
    validation: Option<&gridoxide::rao::validate::Validation>,
) -> String {
    let one = |perimeter: &gridoxide::rao::PerimeterPlan, contingency: Option<usize>| -> String {
        let actions: Vec<String> = perimeter
            .network_actions
            .iter()
            .map(|&a| format!("{:?}", crac.network_actions[a].id))
            .collect();
        let setpoints: Vec<String> = perimeter
            .setpoints
            .iter()
            .filter(|s| s.moved())
            .map(|s| {
                format!(
                    "{{\"action\": {:?}, \"value\": {}, \"tap\": {}}}",
                    crac.range_actions[s.action].id,
                    s.value,
                    s.tap.map(|t| t.to_string()).unwrap_or("null".into())
                )
            })
            .collect();
        let instants: Vec<String> = perimeter
            .states
            .iter()
            .map(|s| format!("{:?}", crac.instants[s.instant].id))
            .collect();
        format!(
            "{{\"instants\": [{}], \"contingency\": {}, \"initial_margin_mw\": {},              \"final_margin_mw\": {}, \"leaves\": {}, \"network_actions\": [{}],              \"setpoints\": [{}]}}",
            instants.join(", "),
            match contingency {
                Some(c) => format!("{:?}", crac.contingencies[c].id),
                None => "null".to_string(),
            },
            json_number(perimeter.initial_margin_mw),
            json_number(perimeter.final_margin_mw),
            perimeter.leaves,
            actions.join(", "),
            setpoints.join(", ")
        )
    };

    let mut body = vec![format!("\n  {}", one(&plan.preventive, None))];
    for scenario in &plan.scenarios {
        for perimeter in &scenario.perimeters {
            body.push(format!(
                "\n  {}",
                one(perimeter, Some(scenario.contingency))
            ));
        }
    }
    // Absent unless asked for, rather than present and null: a consumer that
    // never passed `--validate-ac` should not have to distinguish "AC said
    // nothing" from "AC was never run".
    let ac = match validation {
        None => String::new(),
        Some(v) => {
            use gridoxide::rao::validate::Verdict;
            let rows: Vec<String> = v
                .perimeters
                .iter()
                .map(|p| {
                    let verdict = match &p.verdict {
                        Verdict::Accepted => "accepted".to_string(),
                        Verdict::Diverged => "diverged".to_string(),
                        Verdict::Insecure { .. } => "insecure".to_string(),
                        Verdict::Regressed { .. } => "regressed".to_string(),
                    };
                    format!(
                        "\n   {{\"instants\": [{}], \"dc_margin_mw\": {}, \"ac_margin_mw\": {}, \"verdict\": {:?}}}",
                        p.states
                            .iter()
                            .map(|s| format!("{:?}", crac.instants[s.instant].id))
                            .collect::<Vec<_>>()
                            .join(", "),
                        json_number(p.dc_margin_mw),
                        json_number(p.ac_margin_mw),
                        verdict
                    )
                })
                .collect();
            format!(
                ",\n \"ac_validation\": {{\"accepted\": {}, \"ac_margin_mw\": {}, \"perimeters\": [{}\n  ]}}",
                v.is_accepted(),
                json_number(v.ac_margin_mw),
                rows.join(",")
            )
        }
    };

    format!(
        "{{\n \"secure\": {},\n \"initial_margin_mw\": {},\n \"final_margin_mw\": {},\n          \"pulled_forward\": {},\n \"unassessed\": {},\n \"perimeters\": [{}\n ]{}\n}}",
        security_value(security),
        json_number(plan.initial_margin_mw),
        json_number(plan.final_margin_mw),
        plan.pulled_forward.len(),
        unassessed_json(crac, &plan.unassessed),
        body.join(","),
        ac
    )
}

#[cfg(not(feature = "rao"))]
fn run_rao(_: &args::RaoArgs) -> Result<Option<bool>, String> {
    Err("rao needs the `rao` feature; rebuild with `--features rao`".to_string())
}

// ---------------------------------------------------------------------------
// `gridox solve`
// ---------------------------------------------------------------------------

#[cfg(any(
    feature = "ucte",
    feature = "iidm",
    feature = "cgmes",
    feature = "matpower"
))]
fn run_solve(a: &args::SolveArgs) -> Result<(), String> {
    use gridoxide::powerflow::outerloop::ControllerOutcome;
    use gridoxide::powerflow::solver::SolveStatus;

    let path = a.network.as_str();
    let settings = gridoxide::load::SolveSettings {
        control_taps: a.control_taps,
        enforce_q_limits: a.enforce_q_limits,
        distribute_slack: a.distribute_slack,
        area_interchange: a.area_interchange,
        control_remote_voltage: a.control_remote_voltage,
        tol: a.tol,
        max_iter: a.max_iter,
        max_outer: a.max_outer,
        max_tap_shift: a.max_tap_shift as i32,
    };
    settings.check()?;
    let dispatch = a.dispatch;

    let net = gridoxide::load::load(path)?;
    for note in &net.notes {
        println!("note: {note}");
    }
    let area_names = &net.areas;
    let report = net.solve(&settings)?;

    println!(
        "\n{} bus(es), {} line(s), {} transformer(s); {} tap table(s), {} regulating control(s)",
        net.buses.len(),
        net.lines.len(),
        net.transformers.len(),
        net.tap_tables,
        net.regulation.len()
    );

    // Real networks come with a long tail of de-energized one-bus islands —
    // Svedala alone has 78 — so the interesting ones are listed and the rest
    // counted. A `NoReferenceBus` island is a reported verdict, not a failure.
    use gridoxide::powerflow::solver::IslandStatus;
    let mut trivial = 0usize;
    let mut trivial_buses = 0usize;
    for (i, island) in report.islands.iter().enumerate() {
        if island.status == IslandStatus::NoReferenceBus && island.bus_indices.len() <= 2 {
            trivial += 1;
            trivial_buses += island.bus_indices.len();
            continue;
        }
        println!(
            "  island {i}: {} bus(es), {:?}",
            island.bus_indices.len(),
            island.status
        );
    }
    if trivial > 0 {
        println!("  ... and {trivial} de-energized island(s) covering {trivial_buses} bus(es)");
    }

    if dispatch {
        if net.machines.is_empty() {
            println!(
                "\n--dispatch: no machine holds a voltage in this network, so there is nothing to \
                 attribute"
            );
        } else {
            let ybus =
                admittance_matrix(net.buses.len(), &net.lines, &net.transformers, &net.shunts);
            let split = gridoxide::analysis::dispatch::allocate(
                &net.machines,
                &net.nonregulating_q,
                &report.buses,
                &ybus,
            );

            let base_mva = net.s_base_va / 1e6;
            let shared: Vec<_> = split.iter().filter(|b| b.machines.len() > 1).collect();
            let unattributed: Vec<_> = split
                .iter()
                .filter(|b| b.unattributed.abs() > 1e-6)
                .collect();
            println!(
                "\nreactive dispatch: {} machine(s) over {} regulated bus(es), {} of them held \
                 by more than one",
                net.machines.len(),
                split.len(),
                shared.len()
            );

            for bd in shared.iter().take(12) {
                println!(
                    "  bus {:<6} {:>9.2} MVAr over {} machine(s), split by {:?}",
                    bd.bus,
                    bd.attributed * base_mva,
                    bd.machines.len(),
                    bd.basis
                );
                for m in &bd.machines {
                    println!(
                        "      {:<40} {:>9.2} MVAr  ({:.0}% of the bus){}",
                        m.id,
                        m.q * base_mva,
                        m.share * 100.0,
                        if m.at_limit { "  at its own limit" } else { "" }
                    );
                }
            }
            if shared.len() > 12 {
                println!("  ... and {} more shared bus(es)", shared.len() - 12);
            }

            // Worth surfacing rather than hiding: the solve put the bus outside
            // what its own machines can produce. See
            // `dispatch::BusDispatch::unattributed`.
            if !unattributed.is_empty() {
                let total: f64 = unattributed.iter().map(|b| b.unattributed.abs()).sum();
                println!(
                    "\n  {} bus(es) need {:.2} MVAr their own machines cannot produce: nothing \
                     limits the one with the angle reference, nor any without --enforce-q-limits",
                    unattributed.len(),
                    total * base_mva
                );
                for bd in unattributed.iter().take(5) {
                    println!(
                        "      bus {:<6} short by {:>8.2} MVAr",
                        bd.bus,
                        bd.unattributed * base_mva
                    );
                }
            }
        }
    }

    if let Some(outer) = report.outer.as_ref() {
        if let Some(r) = outer.report.as_ref() {
            println!(
                "\nouter loops: {} re-solve(s) over {} inner solve(s), converged = {}{}",
                r.total_iterations,
                r.solves,
                r.converged,
                if r.budget_exhausted {
                    " (budget exhausted)"
                } else {
                    ""
                }
            );
            for l in &r.loops {
                println!(
                    "  {:<26} {:>3} iteration(s)  {:?}",
                    l.name, l.iterations, l.status
                );
            }
        }
        if !outer.remote.is_empty() {
            println!(
                "\nremote voltage control: {} machine(s)",
                outer.remote.len()
            );
            for r in &outer.remote {
                println!(
                    "  {:<40} bus {} holds bus {}: reached {:.5} against {:.5} in {} move(s), {:?}",
                    r.machine,
                    r.controller_bus,
                    r.controlled_bus,
                    r.reached,
                    r.target,
                    r.moves,
                    r.outcome
                );
            }
            // The network solved is not quite the one handed over, which is
            // worth saying rather than leaving to be noticed.
            for (bus, from, to) in &outer.retyped {
                println!(
                    "  bus {bus} re-typed {from:?} -> {to:?} to put the control on the machine"
                );
            }
        }
        if !outer.q_limit_switches.is_empty() {
            println!(
                "\n{} bus(es) switched PV -> PQ on their reactive limit: {:?}",
                outer.q_limit_switches.len(),
                outer.q_limit_switches
            );
        }
        if let Some(s) = outer.slack.as_ref() {
            let total: f64 = s.shift.iter().sum();
            println!(
                "\nslack distribution: {:.3} MW moved over {} pass(es), converged = {}",
                total * net.s_base_va / 1e6,
                s.outer_iterations,
                s.converged
            );
            for (island, why) in &s.undistributed {
                println!("  island {island} left on a single slack: {why}");
            }
        }
        if let Some(a) = outer.area.as_ref() {
            println!(
                "\narea interchange over {} pass(es), converged = {}:",
                a.outer_iterations, a.converged
            );
            for (i, name) in area_names.iter().enumerate() {
                let dependent = a.dependent.contains(&i);
                println!(
                    "  {:<20} {:>10.3} MW exported, {:>8.3} MW off schedule{}",
                    name,
                    a.interchange.get(i).copied().unwrap_or(0.0) * net.s_base_va / 1e6,
                    a.residual.get(i).copied().unwrap_or(0.0) * net.s_base_va / 1e6,
                    if dependent {
                        "  (dependent: takes the residual)"
                    } else {
                        ""
                    }
                );
            }
            for (area, why) in &a.unbalanced {
                match area_names.get(*area) {
                    Some(name) => println!("  {name}: {why}"),
                    None => println!("  {why}"),
                }
            }
        }
        if !outer.taps.is_empty() {
            println!("\ntap controllers:");
            for c in &outer.taps {
                let moved = c.final_position - c.initial_position;
                println!(
                    "  {:<40} {:>4} -> {:>4} ({moved:+})  {:?}",
                    c.id, c.initial_position, c.final_position, c.outcome
                );
            }
            let settled = outer
                .taps
                .iter()
                .filter(|c| c.outcome == ControllerOutcome::InDeadband)
                .count();
            println!("  {settled} of {} inside their deadbands", outer.taps.len());
        }
    }

    // The five buses furthest from nominal, which is where a reader looks
    // first and what the labels were loaded for.
    let mut extremes: Vec<(usize, f64)> = report
        .buses
        .iter()
        .enumerate()
        .map(|(i, b)| (i, net.of_nominal(b)))
        .filter(|(_, v)| *v > 0.0)
        .collect();
    extremes.sort_by(|a, b| (b.1 - 1.0).abs().total_cmp(&(a.1 - 1.0).abs()));
    if !extremes.is_empty() {
        println!("\nfurthest from nominal:");
        for (i, v) in extremes.iter().take(5) {
            let label = net.labels.get(*i).map(String::as_str).unwrap_or("");
            println!("  {label:<24} {v:.5} pu");
        }
    }

    match report.stats.status {
        SolveStatus::Converged => Ok(()),
        other => Err(format!("power flow did not converge: {other:?}")),
    }
}

#[cfg(not(any(
    feature = "ucte",
    feature = "iidm",
    feature = "cgmes",
    feature = "matpower"
)))]
fn run_solve(_: &args::SolveArgs) -> Result<(), String> {
    Err(
        "solve needs an importer feature (`cgmes`, `ucte`, `iidm` or `matpower`); \
         rebuild with `--features cgmes`"
            .to_string(),
    )
}
