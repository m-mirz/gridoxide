//! `gridox`, gridoxide's command line.
//!
//! Its arguments are declared in `args.rs`, which clap parses; each command
//! here takes its own struct of them.

mod args;

use std::fs;
#[cfg(feature = "opf")]
use std::path::PathBuf;

use gridoxide::PowerFlowOptions;
use gridoxide::ac_sensitivity::{AcSensitivity, Function, Variable};
use gridoxide::branch_flow::Terminal;
use gridoxide::linear::{DcApproximation, DcOptions, DcSensitivity, dc_branches, dc_power_flow};
use gridoxide::network::{build_ybus, stamp_shunts};
use gridoxide::pgm::shortcircuit::short_circuit_from_pgm;
use gridoxide::pgm::{PgmInput, pgm_to_buses_and_branches};
use gridoxide::run_power_flow;
use gridoxide::se::bad_data::{self, Candidates};
use gridoxide::se::constraints::Constraints;
use gridoxide::se::jacobian::StateLayout;
use gridoxide::se::nr::{SeMethod, SeOptions, SeStatus, estimate, linear_start};
use gridoxide::se::observability;
use gridoxide::shortcircuit::{SequenceValue, ShortCircuitOptions, VoltageScaling};
use gridoxide::solver::SolveStatus;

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
        Command::CgmesSecurity(a) => verdict(run_cgmes_security(&a)),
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
/// when it could not tell. Conflating the last two is how a study silently
/// passes because the CRAC failed to load.
fn verdict(result: Result<bool, String>) -> i32 {
    match result {
        Ok(true) => 0,
        Ok(false) => 1,
        Err(message) => {
            eprintln!("error: {message}");
            2
        }
    }
}

/// What `dc`, `sensitivity`, `qv` and `continuation` read: buses, branches and
/// the shunts beside them, at a base.
struct Grid {
    buses: Vec<gridoxide::types::Bus>,
    lines: Vec<gridoxide::types::Line>,
    transformers: Vec<gridoxide::types::Transformer>,
    shunts: Vec<gridoxide::network::ShuntAdm>,
    s_base_va: f64,
}

/// Reads `path` as a power-grid-model JSON document (`.json`), or as any format
/// `solve` reads. PGM states no base, so `base_mva` (else `pgm_base_va`) sets
/// it, and folds its shunts into the buses; the other formats state their own
/// base, which `base_mva` may not override, and list their shunts apart.
fn read_grid(path: &str, base_mva: Option<f64>, pgm_base_va: f64) -> Result<Grid, String> {
    if path.to_ascii_lowercase().ends_with(".json") {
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

/// A PGM document's state-estimation case: its sensors on its network.
fn pgm_se_case(
    path: &str,
    phases: usize,
    ideal_sources: bool,
) -> Result<gridoxide::se::case::SeCase, String> {
    let s_base_va = 1e6;
    let raw = fs::read_to_string(path).map_err(|e| format!("reading {path}: {e}"))?;
    let input: PgmInput = serde_json::from_str(&raw).map_err(|e| format!("parsing {path}: {e}"))?;
    if phases == 3 {
        if ideal_sources {
            return Err(
                "--ideal-sources is symmetric only: the phase domain models every \
                        source with its impedance"
                    .into(),
            );
        }
        gridoxide::pgm::se::se_case_from_pgm_3ph(&input, s_base_va, 50.0)
    } else {
        let sources = if ideal_sources {
            gridoxide::pgm::SourceModel::Ideal
        } else {
            gridoxide::pgm::SourceModel::Impedance
        };
        gridoxide::pgm::se::se_case_from_pgm_with(&input, s_base_va, 50.0, sources)
    }
    .map_err(|e| format!("{path}: {e}"))
}

/// A MATPOWER case's state-estimation case: the measurements at
/// `measurements_path` on the network as `runpf` sees it.
///
/// The JSON is grid-bench's measurement set: an object with `measurements`, or
/// the list alone. A flow names its branch by its 0-based row; where it also
/// names the row's `from_bus` and `to_bus`, they are checked against the case,
/// so a set written for another case is refused rather than read onto this one.
#[cfg(feature = "matpower")]
fn matpower_se_case(
    path: &str,
    measurements_path: &str,
) -> Result<gridoxide::se::case::SeCase, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("reading {path}: {e}"))?;
    let case = gridoxide::matpower::parse(&text).map_err(|e| format!("{path}: {e}"))?;
    let net = gridoxide::matpower::to_network(&case).map_err(|e| format!("{path}: {e}"))?;
    let file = read_measurement_file(measurements_path)?;
    let measurements = gridoxide::matpower::case_measurements(&case, &file)
        .map_err(|e| format!("{measurements_path}: {e}"))?;
    gridoxide::matpower::se_case(&net, &measurements).map_err(|e| format!("{path}: {e}"))
}

/// A measurement file ([`gridoxide::measurement_file`]), read.
#[cfg(feature = "matpower")]
fn read_measurement_file(
    path: &str,
) -> Result<Vec<gridoxide::measurement_file::FileMeasurement>, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("reading {path}: {e}"))?;
    gridoxide::measurement_file::parse(&raw).map_err(|e| format!("{path}: {e}"))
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

/// A CGMES model's state-estimation case: the measurements at `measurements_path`, or those of
/// the `.gridox.json` file beside the profiles, placed by node and terminal mRID on the profiles
/// in the directory `path`, with each bus's name.
#[cfg(feature = "cgmes")]
fn cgmes_se_case(
    path: &str,
    measurements_path: Option<&str>,
) -> Result<(gridoxide::se::case::SeCase, Vec<String>), String> {
    use gridoxide::cgmes::{cgmes_to_network, gridox, se};
    use gridoxide::gridox_file::GridoxFile;

    let ds = load_cgmes_directory(path)?;
    let s_base_va = 100e6;
    let net = cgmes_to_network(&ds, s_base_va).map_err(|e| format!("{path}: {e}"))?;
    let (measurements_path, file) = match measurements_path {
        Some(p) => {
            let raw = fs::read_to_string(p).map_err(|e| format!("reading {p}: {e}"))?;
            let file = if serde_json::from_str(&raw).is_ok_and(|doc| GridoxFile::is_one(&doc)) {
                GridoxFile::parse(&raw).map_err(|e| format!("{p}: {e}"))?
            } else {
                GridoxFile {
                    measurements: gridoxide::measurement_file::parse_file(&raw)
                        .map_err(|e| format!("{p}: {e}"))?,
                    ..Default::default()
                }
            };
            (p.to_string(), file)
        }
        None => find_gridox_file(path, "measurements", "--measurements", |f| {
            !f.measurements.is_empty()
        })?,
    };
    let (file, fit) = gridox::fit(&file, &ds);
    print_gridox_fit(&measurements_path, &file, &fit);
    let file = file.measurements;
    let mut measurements =
        se::measurements(&file.meters).map_err(|e| format!("{measurements_path}: {e}"))?;
    // Readings of the model's own Analogs, placed by its OP profile.
    if !file.readings.is_empty() {
        let op =
            gridoxide::cgmes::analogs::op_meters(&ds, &net).map_err(|e| format!("{path}: {e}"))?;
        for s in &op.skipped {
            eprintln!("note: Analog {} skipped: {}", s.analog, s.why);
        }
        measurements.extend(
            gridoxide::cgmes::analogs::read(&op, &file.readings)
                .map_err(|e| format!("{measurements_path}: {e}"))?,
        );
    }
    let case = se::se_case(&net, s_base_va, &measurements)
        .map_err(|e| format!("{measurements_path}: {e}"))?;
    Ok((case, net.bus_ids))
}

#[cfg(not(feature = "cgmes"))]
fn cgmes_se_case(
    _: &str,
    _: Option<&str>,
) -> Result<(gridoxide::se::case::SeCase, Vec<String>), String> {
    Err("this build has no CGMES support; rebuild with `cargo build --features cgmes`".to_string())
}

#[cfg(not(feature = "matpower"))]
fn matpower_se_case(_: &str, _: &str) -> Result<gridoxide::se::case::SeCase, String> {
    Err("this build reads no MATPOWER; rebuild with `--features matpower`".into())
}

/// Estimates the state of the grid in `path` and prints it, along with the two
/// analyses that say whether the answer should be trusted.
fn run_estimate(a: &args::EstimateArgs) -> Result<(), String> {
    use gridoxide::se::case::{PHASE_NAMES, SeCase};

    let path = a.path.as_str();
    let method = if a.iterative_linear {
        SeMethod::IterativeLinear
    } else {
        SeMethod::NewtonRaphson
    };
    let phases = if a.asymmetric { 3 } else { 1 };

    let is_cgmes = std::path::Path::new(path).is_dir();
    // A CGMES bus has a name, its TopologicalNode's mRID; the others are numbered.
    let mut names: Option<Vec<String>> = None;
    let mut case = if is_cgmes {
        if a.asymmetric || a.ideal_sources {
            return Err(
                "--asymmetric and --ideal-sources model power-grid-model's components; \
                 a CGMES model is read symmetric, its sources as machines"
                    .into(),
            );
        }
        let (case, bus_ids) = cgmes_se_case(path, a.measurements.as_deref())?;
        names = Some(bus_ids);
        case
    } else if is_matpower(path) {
        if a.asymmetric || a.ideal_sources {
            return Err(
                "--asymmetric and --ideal-sources model power-grid-model's components; \
                 a MATPOWER case has neither phases nor sources"
                    .into(),
            );
        }
        let measurements = a.measurements.as_deref().ok_or(
            "a MATPOWER case carries no measurements; give them with --measurements <json>",
        )?;
        matpower_se_case(path, measurements)?
    } else {
        if a.measurements.is_some() {
            return Err(format!(
                "--measurements is for a MATPOWER case or a CGMES model; {path} carries its \
                 own sensors"
            ));
        }
        pgm_se_case(path, phases, a.ideal_sources)?
    };
    if a.no_zero_injection {
        case.drop_zero_injection();
    }

    let nodes = case.nodes();
    let n_physical = case.phases * nodes.len();
    let SeCase {
        network: se_net,
        mut buses,
        measurements,
        ..
    } = case;

    linear_start(&mut buses, &se_net, &measurements);
    // The linearized method converges linearly rather than quadratically, so it
    // wants a larger budget for the same tolerance — that trade, a cheaper
    // iteration for more of them, is the point of it.
    let max_iter = match method {
        SeMethod::IterativeLinear => 100,
        SeMethod::NewtonRaphson => 20,
    };
    let report = estimate(
        &measurements,
        &mut buses,
        &se_net,
        &SeOptions {
            method,
            max_iter,
            ..SeOptions::default()
        },
    );

    println!(
        "{} bus(es) ({}), {} measurement(s) after aggregation",
        buses.len(),
        if phases == 3 {
            "phase domain, three per node"
        } else {
            "symmetric, one per node"
        },
        measurements.len()
    );
    match report.status {
        SeStatus::Converged => {
            println!("Converged in {} iteration(s)", report.iterations)
        }
        SeStatus::MaxIterations => println!(
            "Did not converge in {} iteration(s); last step {:.3e}",
            report.iterations, report.last_step
        ),
        SeStatus::Singular => println!(
            "Gain matrix is singular after {} iteration(s) — see the observability \
             report below",
            report.iterations
        ),
    }
    println!("Objective J(x) = {:.6e}", report.objective);

    println!("\nEstimated voltages:");
    for (id, idx) in &nodes {
        for phase in 0..phases {
            // A node owns one bus symmetrically and three in the phase domain,
            // laid out `3*node + phase`, which is the same arithmetic every
            // functional in the model uses.
            let bus = phases * idx + phase;
            let label = if phases == 3 {
                format!("node {id} phase {}", PHASE_NAMES[phase])
            } else if let Some(name) = names.as_ref().and_then(|n| n.get(*idx)) {
                format!("node {name}")
            } else {
                format!("node {id}")
            };
            println!(
                "  {label}: |V| = {:.6} p.u., angle = {:.6} deg",
                buses[bus].voltage_mag,
                buses[bus].voltage_ang.to_degrees()
            );
        }
    }

    let layout = StateLayout::new(&buses, &measurements, &se_net);
    // The same constraints the estimator itself enforces — a state a
    // zero-injection constraint determines is observable, and reporting it
    // otherwise would send the user hunting for a sensor they do not need.
    let obs = observability::analyze(
        &measurements,
        &buses,
        &se_net,
        &layout,
        &Constraints::new(&se_net),
    );
    println!(
        "\nObservability: rank {} of {} unknown(s)",
        obs.rank, obs.n_unknowns
    );
    if obs.skipped_numerical {
        println!("  (too large for the dense rank check; structural analysis only)");
    }
    // Buses beyond the physical count are gridoxide's own synthesized ones — a
    // virtual slack bus per source, a star point per three-winding transformer
    // — and are expected to be unobservable when the source's own power is
    // unmeasured. Saying which is which avoids a false alarm. In the phase
    // domain the physical count is three per node, for the same reason.

    // The two lists overlap by design — a structurally unmeasured column is
    // also rank-deficient — so they are merged before printing rather than
    // reported twice.
    let mut undetermined: Vec<_> = obs
        .unobservable
        .iter()
        .chain(&obs.structurally_unmeasured)
        .copied()
        .collect();
    undetermined.sort_by_key(|u| (u.bus, format!("{:?}", u.quantity)));
    undetermined.dedup();
    for unknown in undetermined {
        let kind = if unknown.bus >= n_physical {
            "synthesized"
        } else {
            "physical"
        };
        let where_ = if phases == 3 && unknown.bus < n_physical {
            format!(
                "bus {} (node index {}, phase {})",
                unknown.bus,
                unknown.bus / 3,
                PHASE_NAMES[unknown.bus % 3]
            )
        } else if let Some(name) = names.as_ref().and_then(|n| n.get(unknown.bus)) {
            format!("bus {} ({name})", unknown.bus)
        } else {
            format!("bus {}", unknown.bus)
        };
        println!("  undetermined: {kind} {where_} ({:?})", unknown.quantity);
    }
    if obs.is_observable() {
        println!("  fully observable");
    }

    let constraints = Constraints::new(&se_net);
    let bad = bad_data::analyze(
        &measurements,
        &report.residuals,
        &buses,
        &se_net,
        &layout,
        &constraints,
        Candidates::default(),
    );
    println!(
        "\nBad data: chi-squared {:.4e} on {} dof, p = {:.4e}",
        bad.chi_squared, bad.degrees_of_freedom, bad.p_value
    );
    if bad.rejects_at(0.05) {
        println!("  REJECTED at 5%: the measurements are not merely noisy");
        for suspect in bad.suspects.iter().take(5) {
            let m = &measurements[suspect.measurement];
            println!(
                "  suspect: measurement {} ({:?} on {:?}), normalized residual {:.2}",
                suspect.measurement, m.kind, m.target, suspect.normalized_residual
            );
        }
    } else {
        println!("  not rejected at 5%");
    }

    Ok(())
}

/// `gridox opf`: the AC problem ([`run_ac_opf`]) unless `--dc`, and with it a
/// DC optimal power flow over the PGM document at `path` and its companion OPF
/// document.
///
/// Prints what a dispatcher reads off one: what each unit should produce, what
/// it costs, what a marginal megawatt is worth at each bus, and which limits
/// are the reason the answer is not simply "run the cheapest unit".
#[cfg(feature = "opf")]
fn run_opf(a: &args::OpfArgs) -> Result<(), String> {
    if std::path::Path::new(&a.network).is_dir() {
        return run_cgmes_opf(a);
    }
    for (given, flag) in [
        (a.gridox.is_some(), "--gridox"),
        (a.mva_ratings, "--mva-ratings"),
    ] {
        if given {
            return Err(format!(
                "{flag} is for a CGMES model, a directory of profiles; {} is not one",
                a.network
            ));
        }
    }
    if !a.dc {
        return run_ac_opf(a);
    }
    if is_matpower(&a.network) {
        return Err(
            "the DC OPF reads a PGM JSON document and its companion; a MATPOWER case is \
             solved as AC, as `runopf` does (drop --dc)"
                .into(),
        );
    }
    let path = a.network.as_str();
    use gridoxide::opf::OptStatus;
    use gridoxide::opf::dc::{DcOpf, DcOpfOptions};
    use gridoxide::opf::model::OpfData;

    // The converter writes `<network>.opf.json` beside the network document,
    // so defaulting to that makes the common case a single argument.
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
    let data = OpfData::from_json(&data_text)
        .map_err(|e| format!("parsing {}: {e}", data_path.display()))?;

    let mut options = DcOpfOptions {
        allow_shedding: !a.no_shedding,
        ..Default::default()
    };
    if let Some(price) = a.shed_price {
        options.shed_price = price;
    }

    // DC-OPF defaults to the true series susceptance rather than the `1/x`
    // the `dc` command uses; see `DcOpfOptions` for why the two differ.
    let approximation = if a.ignore_r {
        gridoxide::linear::DcApproximation::IgnoreR
    } else {
        gridoxide::linear::DcApproximation::IgnoreG
    };
    let network = gridoxide::pgm::opf::dc_opf_network_from_pgm(input, &data, 50.0, approximation)
        .map_err(|e| e.to_string())?;
    let n_buses = network.n_buses;
    let generators = network.generators.clone();
    let total_load: f64 = network.loads.iter().map(|l| l.p).sum::<f64>() * network.base_mva;

    let opf = DcOpf::build(network, options).map_err(|e| e.to_string())?;

    // The in-house interior-point method is the default because it needs no
    // system install; `--highs` reaches the reference backend where one is
    // available. The two are cross-checked in `tests/opf_cross_test.rs`, so
    // this is a choice about dependencies rather than about the answer.
    let solution = solve_dc_opf(&opf, a.highs)?;
    let result = opf.interpret(&solution);

    if result.status != OptStatus::Optimal {
        return Err(format!(
            "no optimal dispatch ({:?}). An infeasible case usually means demand cannot be \
             served within the limits — try without --no-shedding to see where",
            result.status
        ));
    }

    println!(
        "{n_buses} bus(es), {} generator(s), {:.1} MW of demand",
        generators.len(),
        total_load
    );
    println!("total cost: {:.2} $/h", result.objective);

    println!("\ndispatch (MW):");
    for (g, generator) in generators.iter().enumerate() {
        let p = result.dispatch[g];
        // A unit at a limit is the interesting one — it is where the answer is
        // being shaped by something other than price.
        let at = if (p - generator.p_max * opf.network().base_mva).abs() < 1e-6 {
            " (at max)"
        } else if (p - generator.p_min * opf.network().base_mva).abs() < 1e-6 {
            " (at min)"
        } else {
            ""
        };
        println!("  generator {:>4}: {:>10.3}{at}", generator.index, p);
    }

    println!("\nlocational marginal price ($/MWh):");
    let min = result.lmp.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = result.lmp.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if (max - min).abs() < 1e-9 {
        println!("  uniform at {min:.4} — nothing is congested");
    } else {
        for (bus, price) in result.lmp.iter().enumerate() {
            println!("  bus {bus:>4}: {price:>10.4}");
        }
        println!("  spread: {:.4} (the congestion)", max - min);
    }

    if result.binding.is_empty() {
        println!("\nno binding branch limits");
    } else {
        println!("\nbinding branch limits:");
        for b in &result.binding {
            println!(
                "  branch {:>4}: flow {:>10.3} of {:>9.3} MW, worth {:>9.4} $/MWh to relieve",
                b.branch,
                b.flow,
                b.rate,
                b.price.abs()
            );
        }
    }

    let shed: f64 = result.shed.iter().sum();
    if shed > 1e-6 {
        println!("\nload shed: {shed:.3} MW — demand could not be served in full");
        for (d, amount) in result.shed.iter().enumerate() {
            if *amount > 1e-6 {
                println!("  load {d:>4}: {amount:>10.3} MW");
            }
        }
    }

    Ok(())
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

#[cfg(all(feature = "opf", not(feature = "cgmes")))]
fn run_cgmes_opf(_: &args::OpfArgs) -> Result<(), String> {
    Err("this build reads no CGMES; rebuild with `--features cgmes`".into())
}

/// Optimal power flow over the CGMES profiles in a directory, with the costs
/// of a `.gridox.json` file: AC, or DC with --dc.
///
/// Names things as the model does, and lists what the import held or assumed:
/// on a model that was not made for an OPF, that is half the answer.
#[cfg(all(feature = "opf", feature = "cgmes"))]
fn run_cgmes_opf(a: &args::OpfArgs) -> Result<(), String> {
    use gridoxide::cgmes::opf::{CgmesOpfOptions, OpfNote, cgmes_to_opf};
    use gridoxide::opf::OptStatus;
    use gridoxide::opf::ac::{AcOpf, AcOpfOptions, RatedQuantity};
    use gridoxide::opf::dc::{DcOpf, DcOpfOptions};

    let path = a.network.as_str();
    let (costs_path, costs) = match &a.gridox {
        Some(p) => (p.clone(), read_gridox_file(p)?),
        None => find_gridox_file(path, "costs", "--gridox", |f| !f.costs.is_empty())?,
    };
    let ds = load_cgmes_directory(path)?;
    let (costs, fit) = gridoxide::cgmes::gridox::fit(&costs, &ds);
    print_gridox_fit(&costs_path, &costs, &fit);
    let mut options = CgmesOpfOptions::default();
    if a.mva_ratings {
        options.ratings = RatedQuantity::ApparentPower;
    }
    if a.ignore_r {
        options.dc_approximation = gridoxide::linear::DcApproximation::IgnoreR;
    }
    let case = cgmes_to_opf(&ds, &costs, &options).map_err(|e| format!("{path}: {e}"))?;

    let name = |mrid: &str| -> String {
        ds.entries
            .get(mrid)
            .and_then(|e| e.get_str("IdentifiedObject.name"))
            .unwrap_or(mrid)
            .to_string()
    };
    let currency = costs.currency.as_deref().unwrap_or("currency units");
    let base = case.ac.base_mva;
    println!(
        "{} bus(es), {} generator(s), {:.1} MW of demand",
        case.ac.n_buses,
        case.ac.generators.len(),
        case.ac.p_load.iter().sum::<f64>() * base
    );
    let report = &case.report;
    let list = |what: &str, notes: &[OpfNote]| {
        for n in notes {
            println!("note: {what} {}: {}", name(&n.mrid), n.note);
        }
    };
    list("held at its schedule,", &report.held);
    list("assumed for", &report.assumed);
    list("not used, the entry of", &report.unused);
    if report.default_voltage_limits > 0 {
        println!(
            "note: {} bus(es) without voltage limits: {} to {} pu",
            report.default_voltage_limits, options.default_v_min, options.default_v_max
        );
    }
    if report.unrated_branches > 0 {
        println!(
            "note: {} branch(es) without a rating",
            report.unrated_branches
        );
    }
    if report.left_out_buses > 0 {
        println!(
            "note: {} bus(es) outside the largest island left out, {:.1} MW of load on them",
            report.left_out_buses, report.left_out_load_mw
        );
    }

    // What both problems answer: per generator P and any Q, the prices, what binds.
    let (objective, p, q, prices, binding) = if a.dc {
        let mut dc_options = DcOpfOptions {
            allow_shedding: !a.no_shedding,
            ..Default::default()
        };
        if let Some(price) = a.shed_price {
            dc_options.shed_price = price;
        }
        let opf = DcOpf::build(case.dc.clone(), dc_options).map_err(|e| e.to_string())?;
        let result = opf.interpret(&solve_dc_opf(&opf, a.highs)?);
        if result.status != OptStatus::Optimal {
            return Err(format!("no optimal dispatch ({:?})", result.status));
        }
        let shed: f64 = result.shed.iter().sum();
        if shed > 1e-6 {
            println!("load shed: {shed:.3} MW — demand could not be served in full");
        }
        let binding: Vec<_> = result
            .binding
            .iter()
            .map(|b| (b.branch, b.price.abs()))
            .collect();
        (result.objective, result.dispatch, None, result.lmp, binding)
    } else {
        let mut ac_options = AcOpfOptions {
            enforce_limits: !a.no_limits,
            ..Default::default()
        };
        if let Some(n) = a.max_iter {
            ac_options.nlp.max_iterations = n;
        }
        let opf = AcOpf::build(case.ac.clone(), ac_options).map_err(|e| e.to_string())?;
        let result = opf.solve().map_err(|e| e.to_string())?;
        if result.status != OptStatus::Optimal {
            return Err(format!(
                "no optimal dispatch ({:?}), largest constraint violation {:.3e} pu. Demand may \
                 not be servable within the limits: --dc shows how much is not, and --no-limits \
                 whether the ratings are why",
                result.status, result.violation
            ));
        }
        let binding: Vec<_> = result
            .ratings
            .iter()
            .filter(|r| r.loading > 1.0 - 1e-4)
            .map(|r| (r.branch, r.price))
            .collect();
        (
            result.objective,
            result.p_gen,
            Some(result.q_gen),
            result.lmp_p,
            binding,
        )
    };

    println!("total cost: {objective:.2} {currency}/h");
    println!(
        "the schedule's dispatch costs {:.2} {currency}/h",
        case.scheduled_cost()
    );
    println!("\ndispatch (MW; scheduled; MVAr):");
    for (k, mrid) in case.generator_ids.iter().enumerate() {
        let q = q
            .as_ref()
            .map_or(String::new(), |q| format!(" {:>10.3}", q[k]));
        println!(
            "  {:<24} {:>10.3} {:>10.3}{q}",
            name(mrid),
            p[k],
            case.scheduled[k].0
        );
    }
    let extreme = |worst: fn(&f64, &f64) -> std::cmp::Ordering| {
        prices
            .iter()
            .enumerate()
            .max_by(|a, b| worst(a.1, b.1))
            .map(|(i, price)| (name(&case.bus_ids[i]), *price))
            .unwrap_or_default()
    };
    let (dear, cheap) = (extreme(f64::total_cmp), extreme(|a, b| b.total_cmp(a)));
    println!(
        "\nlocational marginal price ({currency}/MWh): {:.4} at {} to {:.4} at {}",
        cheap.1, cheap.0, dear.1, dear.0
    );
    if binding.is_empty() {
        println!("\nno binding branch limits");
    } else {
        println!("\nbinding branch limits:");
        for (branch, price) in binding {
            println!(
                "  {}: worth {price:.4} {currency}/h per MVA to relieve",
                name(&case.branch_ids[branch])
            );
        }
    }
    Ok(())
}

/// AC optimal power flow.
///
/// Prints the same things the DC form does plus what only AC has: voltage
/// magnitudes, reactive dispatch, and the reactive price. The reported
/// constraint violation is not decoration — on a nonconvex problem an
/// objective at an infeasible point is not an answer, so the two belong
/// together.
#[cfg(feature = "opf")]
fn run_ac_opf(a: &args::OpfArgs) -> Result<(), String> {
    let path = a.network.as_str();
    use gridoxide::opf::OptStatus;
    use gridoxide::opf::ac::{AcOpf, AcOpfOptions};
    use gridoxide::opf::model::OpfData;

    let mut options = AcOpfOptions {
        enforce_limits: !a.no_limits,
        ..AcOpfOptions::default()
    };
    if let Some(n) = a.max_iter {
        options.nlp.max_iterations = n;
    }

    // What to call bus `i` of the OPF: MATPOWER's bus number, else its index.
    let (network, bus_numbers) = if is_matpower(path) {
        if a.data.is_some() {
            return Err(format!(
                "--data is a PGM document's companion; {path} states its own costs and limits"
            ));
        }
        let (network, numbers, notes) = matpower_ac_opf(path)?;
        for note in &notes {
            println!("note: {note}");
        }
        (network, Some(numbers))
    } else {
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
        let data = OpfData::from_json(&data_text)
            .map_err(|e| format!("parsing {}: {e}", data_path.display()))?;
        let network = gridoxide::pgm::opf::ac_opf_network_from_pgm(input, &data, 50.0, &options)
            .map_err(|e| e.to_string())?;
        (network, None)
    };
    let bus_label = |i: usize| match &bus_numbers {
        Some(numbers) => numbers[i].to_string(),
        None => i.to_string(),
    };
    let n_buses = network.n_buses;
    let demand: f64 = network.p_load.iter().sum::<f64>() * network.base_mva;
    let opf = AcOpf::build(network, options).map_err(|e| e.to_string())?;
    let result = opf.solve().map_err(|e| e.to_string())?;

    if result.status != OptStatus::Optimal {
        return Err(format!(
            "no optimal dispatch ({:?}), largest constraint violation {:.3e} pu. AC-OPF is \
             nonconvex, so this means the method could not find a first-order point from \
             its starting guess — not that none exists",
            result.status, result.violation
        ));
    }

    let network = opf.network();
    println!(
        "{n_buses} bus(es), {} generator(s), {:.1} MW of demand",
        network.generators.len(),
        demand
    );
    println!("total cost: {:.2} $/h", result.objective);
    println!(
        "converged in {} iterations, largest constraint violation {:.2e} pu",
        result.iterations, result.violation
    );
    // Said plainly, because it is the difference between this and the DC form.
    println!("this is a local optimum — AC-OPF is nonconvex and no solver certifies more");

    println!("\ndispatch (MW, MVAr):");
    for (k, unit) in network.generators.iter().enumerate() {
        println!(
            "  generator {:>4}: P {:>10.3}   Q {:>10.3}",
            unit.index, result.p_gen[k], result.q_gen[k]
        );
    }

    println!("\nvoltage magnitudes (pu):");
    let lowest = result
        .magnitudes
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, v)| (i, *v));
    let highest = result
        .magnitudes
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, v)| (i, *v));
    if let (Some((lo_bus, lo)), Some((hi_bus, hi))) = (lowest, highest) {
        println!("  lowest  bus {:>4}: {lo:.4}", bus_label(lo_bus));
        println!("  highest bus {:>4}: {hi:.4}", bus_label(hi_bus));
    }

    println!("\nlocational marginal price ($/MWh):");
    let min = result.lmp_p.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = result
        .lmp_p
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    if (max - min).abs() < 1e-6 {
        println!("  uniform at {min:.4} — nothing is congested");
    } else {
        for (bus, price) in result.lmp_p.iter().enumerate() {
            println!("  bus {:>4}: {price:>10.4}", bus_label(bus));
        }
        println!("  spread: {:.4} (the congestion)", max - min);
    }

    let base = network.base_mva;
    let mut loaded: Vec<(usize, f64, f64)> = Vec::new();
    for (flat, rate) in network.limits.iter() {
        let Some(rate) = rate else { continue };
        let Some(&(p, q)) = result.flows.get(*flat) else {
            continue;
        };
        let apparent = (p * p + q * q).sqrt() / base;
        if apparent > 0.99 * rate {
            loaded.push((*flat, apparent * base, rate * base));
        }
    }
    loaded.sort_by(|a, b| (b.1 / b.2).total_cmp(&(a.1 / a.2)));
    if loaded.is_empty() {
        println!("\nno branch above 99% of its rating");
    } else {
        println!("\nbranches at or near their rating:");
        for (branch, flow, rate) in loaded {
            println!(
                "  branch {branch:>4}: |S| {flow:>10.3} of {rate:>9.3} MVA ({:.1}%)",
                flow / rate * 100.0
            );
        }
    }

    Ok(())
}

/// The AC-OPF `runopf` solves on the MATPOWER case at `path`, with each OPF
/// bus's MATPOWER number and what the conversion decided.
#[cfg(all(feature = "opf", feature = "matpower"))]
fn matpower_ac_opf(
    path: &str,
) -> Result<(gridoxide::opf::ac::AcOpfNetwork, Vec<u64>, Vec<String>), String> {
    let text = fs::read_to_string(path).map_err(|e| format!("reading {path}: {e}"))?;
    let case = gridoxide::matpower::parse(&text).map_err(|e| format!("{path}: {e}"))?;
    let opf = gridoxide::matpower::ac_opf_network(&case).map_err(|e| format!("{path}: {e}"))?;
    Ok((opf.network, opf.bus_numbers, opf.notes))
}

#[cfg(all(feature = "opf", not(feature = "matpower")))]
fn matpower_ac_opf(
    _: &str,
) -> Result<(gridoxide::opf::ac::AcOpfNetwork, Vec<u64>, Vec<String>), String> {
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
    let converted = cimimport::convert(path, &bytes, &cimimport::Options::default())
        .map_err(|e| format!("{path}: {e}"))?;
    let mut files = converted.files;
    let mut notes = converted.notes;
    if cimimport::Format::of(path) == Some(cimimport::Format::Matpower) {
        // Without its costs the model is still good, so what is wrong with them is a note.
        match beside_the_model(&String::from_utf8_lossy(&bytes), &files) {
            Ok(file) if file.costs.is_empty() && file.angle_limits.is_empty() => {}
            Ok(file) => {
                let stem = std::path::Path::new(path)
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy();
                let name = format!("{stem}{}", gridoxide::gridox_file::EXTENSION);
                // The converter's own notes say that it left these out.
                notes.push(format!(
                    "{} cost(s) and {} angle limit(s) kept in {name}",
                    file.costs.len(),
                    file.angle_limits.len()
                ));
                files.push((name, file.to_json()));
            }
            Err(e) => notes.push(format!("No costs or angle limits are kept: {e}")),
        }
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

/// The `.gridox.json` file of the MATPOWER case `text`, converted to `files`.
#[cfg(feature = "import")]
fn beside_the_model(
    text: &str,
    files: &[(String, String)],
) -> Result<gridoxide::gridox_file::GridoxFile, String> {
    let mut model = gridoxide::cgmes::CimDataset::default();
    for (name, xml) in files {
        let profile = gridoxide::cgmes::CimDataset::decode_str(xml)
            .map_err(|e| format!("decoding the converted {name}: {e}"))?;
        model.merge(profile);
    }
    gridoxide::matpower::parse(text)
        .and_then(|case| gridoxide::matpower::gridox_file(&case, &model))
        .map_err(|e| e.to_string())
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
    use gridoxide::solver::JacobianBackend;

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
    use gridoxide::qv::{QvOptions, QvStatus, qv_curve};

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
    use gridoxide::continuation::augmented::Parametrization;
    use gridoxide::continuation::{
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
        &lines,
        &transformers,
        &shunts,
        gridoxide::TapData::none(),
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

    let ybus = {
        let mut y = build_ybus(buses.len(), &lines, &transformers);
        stamp_shunts(&mut y, &shunts);
        y.finish()
    };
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
    buses: &[gridoxide::types::Bus],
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

/// Runs an IEC 60909 short-circuit calculation over the PGM document at `path`.
///
/// Prints what a protection study actually reads off: what each fault draws,
/// what each source contributes to it, what the branches and shunts between
/// them carry, and how far the voltage collapses across the rest of the
/// network while it does.
fn run_short_circuit(a: &args::ShortCircuitArgs) -> Result<(), String> {
    let path = a.path.as_str();
    let s_base_va = 1e6;
    let raw = fs::read_to_string(path).map_err(|e| format!("reading {path}: {e}"))?;
    let input: PgmInput = serde_json::from_str(&raw).map_err(|e| format!("parsing {path}: {e}"))?;

    let scaling = match a.scaling {
        args::Scaling::Max => VoltageScaling::Maximum,
        args::Scaling::Min => VoltageScaling::Minimum,
    };
    let opts = ShortCircuitOptions { scaling };

    let (net, report) =
        short_circuit_from_pgm(&input, s_base_va, 50.0, opts).map_err(|e| format!("{e}"))?;

    if report.faults.is_empty() {
        println!(
            "note: this document declares no active `fault`, so what follows is the \
             pre-fault state under the scaled source voltages"
        );
    }

    println!(
        "{} node(s), {} fault(s), {} source(s), voltage scaling = {}",
        net.n_nodes,
        report.faults.len(),
        report.sources.len(),
        match scaling {
            VoltageScaling::Maximum => "c_max (largest current)",
            VoltageScaling::Minimum => "c_min (smallest current)",
        }
    );

    // Node ids, not gridoxide's indices: a fault is reported against the
    // document the user wrote.
    let mut by_index: Vec<(u64, usize)> =
        net.node_idx.iter().map(|(&id, &idx)| (id, idx)).collect();
    by_index.sort();

    if !report.faults.is_empty() {
        println!("\nfault currents (A):");
        for fault in &report.faults {
            println!(
                "  fault {:>6}: a = {:>12.2}, b = {:>12.2}, c = {:>12.2}",
                fault.id, fault.i_f[0], fault.i_f[1], fault.i_f[2]
            );
        }
    }

    println!("\nsource contributions (A):");
    for source in &report.sources {
        println!(
            "  source {:>5}: a = {:>12.2}, b = {:>12.2}, c = {:>12.2}",
            source.id, source.i[0], source.i[1], source.i[2]
        );
    }

    // Terminal currents, both ends: what the branch nearest a fault carries is
    // what protection has to clear, and the two ends differ by whatever the
    // branch's own shunt draws.
    if !report.branches.is_empty() {
        println!("\nbranch currents (A):");
        // By document id, as the node table is: the report's own order is
        // lines, then transformers, then links, which is gridoxide's business
        // rather than the reader's.
        let mut by_id: Vec<_> = report.branches.iter().collect();
        by_id.sort_by_key(|b| b.id);
        for branch in by_id {
            let mark = if branch.energized { ' ' } else { '*' };
            println!(
                "  branch {:>5}{mark} from: a = {:>12.2}, b = {:>12.2}, c = {:>12.2}",
                branch.id, branch.i_from[0], branch.i_from[1], branch.i_from[2]
            );
            println!(
                "  branch {:>5}{mark}   to: a = {:>12.2}, b = {:>12.2}, c = {:>12.2}",
                branch.id, branch.i_to[0], branch.i_to[1], branch.i_to[2]
            );
        }
        if report.branches.iter().any(|b| !b.energized) {
            println!("  (* = de-energized)");
        }
    }

    if !report.shunts.is_empty() {
        println!("\nshunt currents (A):");
        for shunt in &report.shunts {
            println!(
                "  shunt {:>6}: a = {:>12.2}, b = {:>12.2}, c = {:>12.2}",
                shunt.id, shunt.i[0], shunt.i[1], shunt.i[2]
            );
        }
    }

    println!("\nnode voltages (p.u.):");
    for (id, idx) in &by_index {
        let node = &report.nodes[*idx];
        let mark = if node.energized { ' ' } else { '*' };
        println!(
            "  node {:>6}{mark}: a = {:>8.5}, b = {:>8.5}, c = {:>8.5}",
            id, node.u_pu[0], node.u_pu[1], node.u_pu[2]
        );
    }
    if report.nodes.iter().any(|n| !n.energized) {
        println!("  (* = de-energized: no path to any source, pinned at zero)");
    }

    // The sequence view, which is where a fault type's signature is legible:
    // a three-phase fault is pure positive sequence, a two-phase fault clear
    // of ground has no zero-sequence component at all, and anything involving
    // ground has one.
    println!("\nsymmetrical components of node voltage (p.u.):");
    for (id, idx) in &by_index {
        let s = SequenceValue::from_phase(&report.u_bus[*idx]);
        println!(
            "  node {:>6}: zero = {:>8.5}, positive = {:>8.5}, negative = {:>8.5}",
            id,
            s.zero.norm(),
            s.positive.norm(),
            s.negative.norm()
        );
    }

    Ok(())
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

/// Lists a CGMES model's switching devices, and optionally solves with them
/// retained as real elements.
///
/// This is the one command that reads a CGMES model at all — every other mode
/// takes power-grid-model JSON. It exists because a switch is only visible in
/// the node-breaker view, and that view is what `--retain` selects.
#[cfg(feature = "cgmes")]
fn run_switches(a: &args::SwitchesArgs) -> Result<(), String> {
    use gridoxide::cgmes::{cgmes_node_breaker_to_buses_and_branches, load_profiles};
    use gridoxide::switches::SwitchTreatment;
    use gridoxide::topology::{RetentionPolicy, SwitchIdx};

    let paths = &a.profiles;
    let (policy, retain) = match a.retain {
        args::Retain::MergeAll => (RetentionPolicy::MergeAll, "none"),
        args::Retain::BusbarAdjacent => {
            (RetentionPolicy::RetainAdjacentToBusbar, "busbar_adjacent")
        }
        args::Retain::All => (RetentionPolicy::RetainAll, "all"),
    };
    let open = a.open.clone();
    let solve = a.solve;

    let path_refs: Vec<&std::path::Path> = paths
        .iter()
        .map(|p| std::path::Path::new(p.as_str()))
        .collect();
    let ds = load_profiles(&path_refs).map_err(|e| format!("decoding CGMES profiles: {e}"))?;
    let mut net =
        cgmes_node_breaker_to_buses_and_branches(&ds, 100e6, &policy, SwitchTreatment::Regularize)
            .map_err(|e| format!("converting CGMES model: {e}"))?;

    if let Some(wanted) = &open {
        let target = net
            .view
            .retained()
            .iter()
            .map(|r| r.switch)
            .find(|s| &net.switch_label(*s) == wanted || s.0.to_string() == *wanted)
            .ok_or_else(|| {
                format!("--open: no retained switch matches {wanted:?} (try --retain all)")
            })?;
        if !net.set_switch_open(target, true) {
            return Err(format!(
                "--open: switch {wanted} is degenerate, so its position is moot"
            ));
        }
        println!("opened {}\n", net.switch_label(target));
    }

    println!(
        "{} bus(es) from {} connectivity node(s); retain = {retain}",
        net.buses.len(),
        net.view.n_nodes()
    );
    let stamped = net.switch_branches();
    let degenerate = gridoxide::switches::degenerate_switches(&net.view).len();
    println!(
        "{} switch(es) in the model, {} retained, {stamped_len} stamped as branches{}",
        net.topology.switches.len(),
        net.view.retained().len(),
        if degenerate > 0 {
            format!(" ({degenerate} degenerate — both ends already one bus)")
        } else {
            String::new()
        },
        stamped_len = stamped.len(),
    );

    let flows = if solve {
        let mut ybus = build_ybus(net.buses.len(), &net.lines, &net.transformers);
        stamp_shunts(&mut ybus, &net.shunts);
        let report = gridoxide::run_power_flow_analysis_from_ybus(net.buses.clone(), ybus);
        println!(
            "\npower flow: {:?} in {} iteration(s)",
            report.stats.status,
            report.stats.iterations()
        );
        let v = gridoxide::branch_flow::bus_voltages(&report.buses);
        Some(
            stamped
                .iter()
                .map(|(s, _)| net.switch_flow(*s, &v).unwrap_or((0.0, 0.0)))
                .collect::<Vec<_>>(),
        )
    } else {
        None
    };

    println!();
    print!(
        "{:<40} {:<28} {:>6} {:>6} {:>7} {:>7}",
        "mrid", "kind", "bus", "bus", "state", "branch"
    );
    if flows.is_some() {
        print!(" {:>12}", "P (MW)");
    }
    println!();
    for (n, (switch, branch)) in stamped.iter().enumerate() {
        let r = net
            .view
            .retained()
            .iter()
            .find(|r| r.switch == *switch)
            .expect("stamped");
        print!(
            "{:<40} {:<28} {:>6} {:>6} {:>7} {:>7}",
            net.switch_label(*switch),
            net.switch_kind(*switch)
                .map(|k| format!("{k:?}"))
                .unwrap_or_default(),
            r.buses[0].0,
            r.buses[1].0,
            if net.is_switch_open(*switch).unwrap_or(false) {
                "open"
            } else {
                "closed"
            },
            branch,
        );
        if let Some(flows) = &flows {
            print!(" {:>12.3}", flows[n].0 * 100.0);
        }
        println!();
    }

    let _ = SwitchIdx(0);
    Ok(())
}

#[cfg(not(feature = "cgmes"))]
fn run_switches(_: &args::SwitchesArgs) -> Result<(), String> {
    Err("this build has no CGMES support; rebuild with `cargo build --features cgmes`".to_string())
}

/// `gridox cgmes-security <profiles>... --contingencies <co>...`
///
/// Returns `Ok(true)` when no limit is violated in a state that solved.
#[cfg(feature = "cgmes")]
fn run_cgmes_security(a: &args::CgmesSecurityArgs) -> Result<bool, String> {
    use gridoxide::cgmes::load_profiles;
    use gridoxide::security_analysis::{SarHeader, SecurityOptions, run};
    use std::path::Path;

    let paths: Vec<&Path> = a.profiles.iter().map(Path::new).collect();
    let co: Vec<&Path> = a.contingencies.iter().map(Path::new).collect();
    let mut options = SecurityOptions::default();
    if let Some(sharing) = &a.slack {
        options.sharing = sharing.parse()?;
    }
    let mut grid = load_profiles(&paths).map_err(|e| e.to_string())?;
    let contingencies = load_profiles(&co).map_err(|e| e.to_string())?;
    let analysis = run(&mut grid, &contingencies, &options)?;
    let in_base = analysis
        .violations
        .iter()
        .filter(|v| v.contingency.is_none())
        .count();
    println!(
        "{} contingencies solved, {} stalled, {} naming equipment the model lacks; \
         {in_base} violations in the base case, {} after a contingency; \
         {} machines shared past their limits",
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
                analysis
                    .scenario_time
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
        let xml = analysis.to_sar(&header).map_err(|e| e.to_string())?;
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
/// Returns `Ok(true)` when every margin is non-negative. The caller turns that
/// into an exit code, so this can gate a pipeline: a secure network exits 0, an
/// insecure one exits 1, and a *broken invocation* exits 2. Conflating the last
/// two is how a study silently passes because the CRAC failed to load.
#[cfg(all(feature = "rao", any(feature = "ucte", feature = "iidm")))]
fn run_security(a: &args::SecurityArgs) -> Result<bool, String> {
    use gridoxide::rao::{Network, Resolution, crac_json, evaluate};

    let path = a.network.as_str();
    let crac_path = &a.crac;
    let as_json = a.json;

    let network = load_network_for_security(path)?;
    let text =
        std::fs::read_to_string(&crac_path).map_err(|e| format!("reading {crac_path}: {e}"))?;
    // gridoxide's own companion document first, then OpenRAO's format. Trying
    // ours first means a malformed companion reports its own error rather than
    // the less helpful "document is not a CRAC".
    let (crac, report) = match gridoxide::rao::Crac::from_json(&text) {
        Ok(crac) => (crac, crac_json::CracReport::default()),
        Err(_) => crac_json::parse(&text).map_err(|e| e.to_string())?,
    };

    let resolution = Resolution::with_bus_aliases(
        &crac,
        &network.branch_ids,
        &network.bus_ids,
        &network.bus_aliases,
    );
    let view = Network {
        generation: &network.generation,
        buses: &network.buses,
        lines: &network.lines,
        transformers: &network.transformers,
        branch_ids: &network.branch_ids,
        bus_ids: &network.bus_ids,
        initially_open: &network.initially_open,
        bus_countries: &network.bus_countries,
        shunts: &network.shunts,
        tap_changers: &network.tap_changers,
        switches: &network.switches,
        base_mva: network.base_mva,
    };
    let result = evaluate(&crac, &view, &resolution);

    if as_json {
        println!("{}", security_json(&crac, &result, &resolution));
        return Ok(result.is_secure());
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
    if !result.skipped.is_empty() {
        println!(
            "warning: {} CNEC(s) skipped for want of their element",
            result.skipped.len()
        );
    }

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
        if result.is_secure() {
            "SECURE"
        } else {
            "INSECURE"
        },
        result.perimeters.len()
    );
    Ok(result.is_secure())
}

/// The subset of an import `run_security` needs, so the two importers can be
/// handled without a trait.
#[cfg(all(feature = "rao", any(feature = "ucte", feature = "iidm")))]
struct SecurityNetwork {
    buses: Vec<gridoxide::types::Bus>,
    lines: Vec<gridoxide::types::Line>,
    transformers: Vec<gridoxide::types::Transformer>,
    branch_ids: Vec<String>,
    /// Bus labels, so a redispatch's generators and loads resolve.
    bus_ids: Vec<String>,
    /// Other names those buses answer to, as `(name, bus)`. Only CGMES has any:
    /// its skeleton merges galvanically-joined `TopologicalNode`s, so one bus
    /// can carry several mRIDs and a CRAC may name whichever its author had.
    /// Empty for every other importer, where a bus has exactly one name.
    bus_aliases: Vec<(String, usize)>,
    /// Branches the file says are out of service.
    initially_open: Vec<usize>,
    /// ISO country per bus, for the search's "skip actions far from the most
    /// limiting element" filter. Empty when the importer does not state them.
    bus_countries: Vec<Option<String>>,
    /// Tap changers, so a CRAC that omits its own tap table still works.
    tap_changers: Vec<Option<gridoxide::types::TapChanger>>,
    /// Branches that are switches; only UCTE's couplers so far.
    switches: Vec<usize>,
    /// Shunt admittances. Only the AC re-validation stage reads them; the DC
    /// search has no use for them.
    shunts: Vec<gridoxide::network::ShuntAdm>,
    /// Per-bus generation, per-unit and positive. Empty where the importer does
    /// not retain it, which leaves a distributed slack weighting by net
    /// injection instead.
    generation: Vec<f64>,
    base_mva: f64,
    notes: Vec<String>,
}

#[cfg(all(feature = "rao", any(feature = "ucte", feature = "iidm")))]
fn load_network_for_security(path: &str) -> Result<SecurityNetwork, String> {
    let lower = path.to_ascii_lowercase();
    // CGMES first, because it is the one input that is not a single file: a
    // model is a set of profiles, and `path` names either the directory holding
    // them or one profile whose siblings are the rest — the same convention
    // `run_solve` uses, and how a conformity configuration is laid out on disk.
    // Checked before the `.xml` arm below, which would otherwise claim a lone
    // CGMES profile and hand it to the IIDM reader.
    #[cfg(feature = "cgmes")]
    if std::path::Path::new(path).is_dir() || is_cgmes_profile(path) {
        return load_cgmes_for_security(path);
    }
    #[cfg(feature = "iidm")]
    if lower.ends_with(".xiidm") || lower.ends_with(".xml") {
        let n = gridoxide::iidm::read(path).map_err(|e| e.to_string())?;
        return Ok(SecurityNetwork {
            // One name per bus in this format; nothing to alias.
            bus_aliases: Vec::new(),
            buses: n.buses,
            lines: n.lines,
            transformers: n.transformers,
            branch_ids: n.branch_ids,
            bus_ids: n.bus_labels,
            // The IIDM importer does not retain per-generator set-points as a
            // per-bus total, so a distributed slack falls back to weighting by
            // net injection here.
            generation: Vec::new(),
            // The IIDM importer omits disconnected branches rather than keeping
            // them openable, so there is nothing to seed here yet.
            initially_open: Vec::new(),
            // IIDM states countries on substations, which `iidm.rs` skips, so
            // the filter that reads this stays off for IIDM networks.
            bus_countries: Vec::new(),
            tap_changers: n.tap_changers,
            switches: Vec::new(),
            shunts: n.shunts,
            base_mva: n.base_mva,
            notes: n.notes,
        });
    }
    #[cfg(feature = "ucte")]
    if lower.ends_with(".uct") || lower.ends_with(".ucte") {
        let n = gridoxide::ucte::read(path).map_err(|e| e.to_string())?;
        return Ok(SecurityNetwork {
            // One name per bus in this format; nothing to alias.
            bus_aliases: Vec::new(),
            buses: n.buses,
            lines: n.lines,
            transformers: n.transformers,
            branch_ids: n.branch_ids,
            bus_ids: n.node_codes,
            initially_open: n.initially_open,
            bus_countries: n.bus_countries,
            tap_changers: n.tap_changers,
            switches: n.switches,
            shunts: n.shunts,
            generation: n.generation,
            base_mva: n.base_mva,
            notes: n.notes,
        });
    }
    Err(format!(
        "cannot tell what `{path}` is; expected a .uct, a .xiidm, or a directory of CGMES profiles"
    ))
}

/// Whether `path` looks like one file out of a CGMES profile set.
///
/// An `.xml` file is either a CGMES profile or an IIDM export, and the two are
/// told apart by content rather than by name — a CGMES profile declares the CIM
/// namespace in its first few hundred bytes, an IIDM document declares
/// `http://www.powsybl.org/schema/iidm`.
#[cfg(all(
    feature = "rao",
    feature = "cgmes",
    any(feature = "ucte", feature = "iidm")
))]
fn is_cgmes_profile(path: &str) -> bool {
    if !path.to_ascii_lowercase().ends_with(".xml") {
        return false;
    }
    let Ok(text) = std::fs::read_to_string(path) else {
        return false;
    };
    let head = &text[..text.len().min(4096)];
    head.contains("iec.ch/TC57") && !head.contains("powsybl.org/schema/iidm")
}

/// A CGMES model: the profiles beside `path`, converted and named.
#[cfg(all(
    feature = "rao",
    feature = "cgmes",
    any(feature = "ucte", feature = "iidm")
))]
fn load_cgmes_for_security(path: &str) -> Result<SecurityNetwork, String> {
    let dir = std::path::Path::new(path);
    let dir = if dir.is_dir() {
        dir.to_path_buf()
    } else {
        dir.parent().unwrap_or(dir).to_path_buf()
    };
    let mut profiles: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
        .map_err(|e| format!("reading {}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "xml"))
        .collect();
    profiles.sort();
    if profiles.is_empty() {
        return Err(format!("no CGMES profile .xml files in {}", dir.display()));
    }
    let refs: Vec<&std::path::Path> = profiles.iter().map(|p| p.as_path()).collect();
    let ds = gridoxide::cgmes::load_profiles(&refs).map_err(|e| e.to_string())?;
    let s_base_va = 100e6;
    let n = gridoxide::cgmes::cgmes_to_network(&ds, s_base_va).map_err(|e| e.to_string())?;
    let notes = vec![format!(
        "{} CGMES profile file(s); {} bus(es), {} line(s), {} transformer(s), {} tap table(s)",
        profiles.len(),
        n.buses.len(),
        n.lines.len(),
        n.transformers.len(),
        n.tap_changers.iter().filter(|c| c.is_some()).count(),
    )];
    Ok(SecurityNetwork {
        buses: n.buses,
        lines: n.lines,
        transformers: n.transformers,
        branch_ids: n.branch_ids,
        bus_aliases: n.bus_aliases,
        bus_ids: n.bus_ids,
        // The CGMES converter folds a disconnected branch into a shunt-only
        // self-loop rather than keeping it openable, so there is nothing to
        // seed here — the same position `iidm.rs` is in.
        initially_open: Vec::new(),
        // CGMES states geography on `GeographicalRegion`, which the converter
        // does not resolve onto buses, so the filter that reads this stays off.
        bus_countries: Vec::new(),
        tap_changers: n.tap_changers,
        switches: Vec::new(),
        shunts: n.shunts,
        generation: n.generation,
        base_mva: s_base_va / 1e6,
        notes,
    })
}

#[cfg(all(feature = "rao", any(feature = "ucte", feature = "iidm")))]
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
        "{{\n \"secure\": {},\n \"min_margin_mw\": {},\n \"unresolved\": {},\n \"skipped_cnecs\": {},\n \"perimeters\": [{perimeters}\n ]\n}}",
        result.is_secure(),
        result
            .min_margin()
            .map(|m| m.to_string())
            .unwrap_or("null".into()),
        resolution.unresolved.len(),
        result.skipped.len()
    )
}

#[cfg(not(all(feature = "rao", any(feature = "ucte", feature = "iidm"))))]
fn run_security(_: &args::SecurityArgs) -> Result<bool, String> {
    Err(
        "security needs the `rao` feature and an importer (`ucte` or `iidm`); \
         rebuild with `--features rao,ucte`"
            .to_string(),
    )
}

/// Counts by name, in a stable order — a `HashMap`'s iteration order is
/// unspecified, and a warning list that reorders between runs is a diff nobody
/// can read.
#[cfg(all(feature = "rao", any(feature = "ucte", feature = "iidm")))]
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
#[cfg(all(feature = "rao", any(feature = "ucte", feature = "iidm")))]
fn run_rao(a: &args::RaoArgs) -> Result<bool, String> {
    use gridoxide::opf::ipm::IpmSolver;
    use gridoxide::rao::{Network, Resolution, SearchOptions, crac_json};

    let path = a.network.as_str();
    let crac_path = &a.crac;
    let depth_given = a.depth.is_some();
    let depth = a.depth.unwrap_or(2);
    let parameters_path = a.parameters.clone();
    let as_json = a.json;
    let validate_ac = a.validate_ac;

    let network = load_network_for_security(path)?;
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

    let resolution = Resolution::with_bus_aliases(
        &crac,
        &network.branch_ids,
        &network.bus_ids,
        &network.bus_aliases,
    );
    let view = Network {
        generation: &network.generation,
        buses: &network.buses,
        lines: &network.lines,
        transformers: &network.transformers,
        branch_ids: &network.branch_ids,
        bus_ids: &network.bus_ids,
        initially_open: &network.initially_open,
        bus_countries: &network.bus_countries,
        shunts: &network.shunts,
        tap_changers: &network.tap_changers,
        switches: &network.switches,
        base_mva: network.base_mva,
    };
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

    if as_json {
        println!("{}", rao_json(&crac, &plan, validation.as_ref()));
        return Ok(plan.is_secure() && validation.as_ref().is_none_or(|v| v.is_accepted()));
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

    println!(
        "\n{}: worst margin {:.1} MW (was {:.1})",
        if plan.is_secure() {
            "SECURE"
        } else {
            "INSECURE"
        },
        plan.final_margin_mw,
        plan.initial_margin_mw
    );

    let Some(validation) = validation else {
        return Ok(plan.is_secure());
    };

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
    Ok(plan.is_secure() && validation.is_accepted())
}

/// A finite float, or `null` for an infinity JSON cannot represent.
#[cfg(all(feature = "rao", any(feature = "ucte", feature = "iidm")))]
fn json_number(value: f64) -> String {
    if value.is_finite() {
        value.to_string()
    } else {
        "null".to_string()
    }
}

#[cfg(all(feature = "rao", any(feature = "ucte", feature = "iidm")))]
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

#[cfg(all(feature = "rao", any(feature = "ucte", feature = "iidm")))]
fn rao_json(
    crac: &gridoxide::rao::Crac,
    plan: &gridoxide::rao::Plan,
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
            perimeter.initial_margin_mw,
            perimeter.final_margin_mw,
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
                        p.dc_margin_mw,
                        p.ac_margin_mw,
                        verdict
                    )
                })
                .collect();
            format!(
                ",\n \"ac_validation\": {{\"accepted\": {}, \"ac_margin_mw\": {}, \"perimeters\": [{}\n  ]}}",
                v.is_accepted(),
                v.ac_margin_mw,
                rows.join(",")
            )
        }
    };

    format!(
        "{{\n \"secure\": {},\n \"initial_margin_mw\": {},\n \"final_margin_mw\": {},\n          \"pulled_forward\": {},\n \"perimeters\": [{}\n ]{}\n}}",
        plan.is_secure(),
        plan.initial_margin_mw,
        plan.final_margin_mw,
        plan.pulled_forward.len(),
        body.join(","),
        ac
    )
}

#[cfg(not(all(feature = "rao", any(feature = "ucte", feature = "iidm"))))]
fn run_rao(_: &args::RaoArgs) -> Result<bool, String> {
    Err(
        "rao needs the `rao` feature and an importer (`ucte` or `iidm`); \
         rebuild with `--features rao,ucte`"
            .to_string(),
    )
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
    use gridoxide::outerloop::ControllerOutcome;
    use gridoxide::solver::SolveStatus;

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
    let area_names = &net.areas.1;
    let report = net.solve(&settings)?;

    println!(
        "\n{} bus(es), {} line(s), {} transformer(s); {} tap table(s), {} regulating control(s)",
        net.buses.len(),
        net.lines.len(),
        net.transformers.len(),
        net.tap_changers.iter().filter(|c| c.is_some()).count(),
        net.regulation.len()
    );

    // Real networks come with a long tail of de-energized one-bus islands —
    // Svedala alone has 78 — so the interesting ones are listed and the rest
    // counted. A `NoReferenceBus` island is a reported verdict, not a failure.
    use gridoxide::solver::IslandStatus;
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
                "\n--dispatch: this format states no per-machine reactive capability, so there \
                 is nothing to attribute (only CGMES does)"
            );
        } else {
            let mut y =
                gridoxide::network::build_ybus(net.buses.len(), &net.lines, &net.transformers);
            gridoxide::network::stamp_shunts(&mut y, &net.shunts);
            let ybus = y.finish();
            let split = gridoxide::dispatch::allocate(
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

            // Worth surfacing rather than hiding: it means the solve put the
            // bus outside what its own machines can produce, which happens
            // because the reactive-limit clamp bounds the bus's *net* injection
            // while the limits describe the machines' own capability. See
            // `dispatch::BusDispatch::unattributed`.
            if !unattributed.is_empty() {
                let total: f64 = unattributed.iter().map(|b| b.unattributed.abs()).sum();
                println!(
                    "\n  {} bus(es) need {:.2} MVAr their own machines cannot produce — a \
                     reactive load shares the bus, so the machine saturates before the bus's \
                     net injection reaches its bound",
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
                let dependent = a.dependent == Some(i);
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
        .map(|(i, b)| (i, b.voltage_mag))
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
