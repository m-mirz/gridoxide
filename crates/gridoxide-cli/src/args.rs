//! `gridox`'s arguments, as clap parses them.
//!
//! What a subcommand accepts is declared here and nowhere else: an unknown
//! flag, a flag of another mode, a missing value or one that does not parse is
//! a usage error (exit 2) before anything runs. Checks that need the network
//! (an index in range) or explain a modelling choice stay with the command.
//!
//! A subcommand whose feature this build lacks still parses, and its command
//! says which feature it needs.

use clap::{ArgGroup, Args, Parser, Subcommand, ValueEnum};

#[derive(Parser)]
#[command(
    name = "gridox",
    version,
    about = "gridoxide's command line: power flow, state estimation, short circuit, OPF, \
             security analysis and remedial actions",
    arg_required_else_help = true
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand)]
pub enum Command {
    Solve(SolveArgs),
    Estimate(EstimateArgs),
    Dc(DcArgs),
    Sensitivity(SensitivityArgs),
    ShortCircuit(ShortCircuitArgs),
    Qv(QvArgs),
    Continuation(ContinuationArgs),
    #[command(subcommand)]
    Dynamics(DynamicsCommand),
    Opf(OpfArgs),
    Security(SecurityArgs),
    Rao(RaoArgs),
    CgmesSecurity(CgmesSecurityArgs),
    Switches(SwitchesArgs),
    Import(ImportArgs),
}

/// Convert a MATPOWER, UCTE-DEF, PSS/E, PowerFactory, IIDM or pandapower file to
/// a CGMES model.
///
/// Writes the EQ, SSH and TP profiles, and SV from a file with a state. What
/// CGMES has no place for goes beside them into a `.gridox.json` file: a
/// MATPOWER case's costs and limits on angle differences, where `gridox opf`
/// finds them, and the rest as the source has it. Converting a case again gives
/// its objects the same mRIDs. The other commands read these files as they are,
/// without a conversion before. Needs the `import` feature.
#[derive(Args)]
pub struct ImportArgs {
    /// The file to convert: .m, .uct, .raw, .rawx, .dgs, .xiidm, .jiidm or
    /// pandapower's .json
    pub file: String,
    /// The directory to write the model to; made if missing, and refused if it
    /// has files in it
    #[arg(long, value_name = "DIR")]
    pub out: String,
}

/// Run an AC power flow, optionally with the outer loops that make a control a
/// control rather than a constant.
///
/// On-load tap changers holding a voltage or a flow, generators respecting
/// their reactive limits, and the system imbalance shared across generators
/// instead of dumped on one slack. All compose; without any of them this is an
/// ordinary Newton solve.
///
/// The network may be CGMES (a directory, or the profile .xml files), UCTE-DEF
/// (.uct), IIDM (.xiidm), MATPOWER (.m), PSS/E (.raw, .rawx),
/// PowerFactory (.dgs) or pandapower (.json). Needs the matching importer feature.
#[derive(Args)]
pub struct SolveArgs {
    /// The network: a CGMES directory or profile, .uct, .xiidm, .m, .raw, .rawx, .dgs or
    /// pandapower's .json
    pub network: String,
    /// Let on-load tap changers hold their voltage or flow
    #[arg(long)]
    pub control_taps: bool,
    /// Switch a generator to fixed Q at its reactive limit
    #[arg(long)]
    pub enforce_q_limits: bool,
    /// Attribute each voltage-controlled bus's reactive power to the machines
    /// holding it, and name any machine at its own limit while the bus is not.
    /// CGMES only: no other format states per-machine reactive capability
    #[arg(long)]
    pub dispatch: bool,
    /// Share the system imbalance across generators instead of the slack
    #[arg(long)]
    pub distribute_slack: bool,
    /// Hold each control area's net export at what the file says it agreed
    /// to. Generalizes --distribute-slack. CGMES and IIDM state areas and
    /// what they agreed to, UCTE only the areas, its countries: they are held at zero
    #[arg(long)]
    pub area_interchange: bool,
    /// Move a machine that regulates a bus other than its own onto that
    /// machine; without it the reactive power appears at the bus being held.
    /// It changes answers, which is why it is opt-in. CGMES only
    #[arg(long)]
    pub control_remote_voltage: bool,
    /// Newton mismatch tolerance, per-unit
    #[arg(long, value_name = "T", default_value = "1e-8")]
    pub tol: f64,
    /// Newton iterations per solve
    #[arg(long, value_name = "N", default_value_t = 30)]
    pub max_iter: usize,
    /// Outer-loop rounds
    #[arg(long, value_name = "N", default_value_t = 200)]
    pub max_outer: usize,
    /// Tap steps a changer may move per round
    #[arg(long, value_name = "N", default_value_t = 3)]
    pub max_tap_shift: usize,
}

/// Run state estimation over a network and its measurements.
///
/// A PGM JSON document carries its own voltage, power or current sensors. A
/// MATPOWER case (.m), a CGMES model (a directory of profiles) or a file
/// converted to one (.raw, .rawx, .dgs, pandapower's .json) carries no measured
/// values, so its measurements come from --measurements, or for a CGMES model from the `.gridox.json` file in the directory that has some.
/// Newton-Raphson by default; --iterative-linear selects the faster, less exact
/// linearized method.
#[derive(Args)]
pub struct EstimateArgs {
    /// A PGM JSON document with sensors, a MATPOWER case (.m), or a directory
    /// of CGMES profiles (EQ, SSH, TP), or a .raw, .rawx, .dgs or
    /// pandapower .json file
    pub path: String,
    /// A MATPOWER case's or CGMES model's measurements: for the model a
    /// `.gridox.json` file, or for either the list alone, as JSON:
    /// `{"measurements": [{"kind", <place>, "value", "sigma"}]}`. On a MATPOWER
    /// case "vm" | "p_inj" | "q_inj" at "bus": <BUS_I>, "p_from" | "q_from" |
    /// "p_to" | "q_to" at "branch_row": <0-based row>; on a CGMES model "vm" |
    /// "v_kv" | "p_inj" | "q_inj" at "node": <TopologicalNode mRID>, "p_flow" |
    /// "q_flow" at "terminal": <Terminal mRID>. |V| in p.u. (or kV), powers in
    /// MW and MVAr, injections positive into the network, flows positive into
    /// the branch
    #[arg(long, value_name = "JSON")]
    pub measurements: Option<String>,
    /// Use the linearized method instead of Newton-Raphson
    #[arg(long)]
    pub iterative_linear: bool,
    /// Estimate phases a, b and c, each from its own readings where a
    /// measurement has them. It needs the lines' and transformers' zero
    /// sequence
    #[arg(long)]
    pub asymmetric: bool,
    /// Drop the constraint holding each bus with no load, generator, converter
    /// or external grid at zero injection: it then injects whatever its
    /// measurements say, and one without any is unobservable
    #[arg(long)]
    pub no_zero_injection: bool,
    /// Where the measurements do not determine the whole state, estimate the
    /// part that they do
    #[arg(long)]
    pub partial: bool,
    /// Make each external grid's node the slack, with no impedance behind it
    #[arg(long)]
    pub ideal_sources: bool,
}

/// Run a DC (Bθ) power flow.
///
/// Prints bus angles, branch flows and per-island slack pickup. Bus and branch
/// arguments are gridoxide's own 0-based indices, as the tables print them.
/// Shunts are left out, as the DC model has none.
#[derive(Args)]
pub struct DcArgs {
    /// The network: PGM or pandapower JSON (.json), .m, .uct, .xiidm, .raw, .rawx, .dgs or CGMES
    pub path: String,
    /// Use b = x/(r²+x²) instead of the default b = 1/x
    #[arg(long)]
    pub ignore_g: bool,
    /// Also print the PTDF column of this bus
    #[arg(long, value_name = "BUS")]
    pub ptdf: Option<usize>,
    /// Also print the LODF column of this branch
    #[arg(long, value_name = "BRANCH")]
    pub lodf: Option<usize>,
}

/// Solve an AC power flow and differentiate it.
///
/// --dp/--dq/--dk/--dalpha each pick one variable and print how every branch
/// flow and bus voltage responds to it. --watch picks one branch instead and
/// prints the reverse: what every injection and every tap would do to its flow.
/// At least one is needed. Branches are lines first, then transformers.
#[derive(Args)]
#[command(group(
    ArgGroup::new("question")
        .required(true)
        .multiple(true)
        .args(["dp", "dq", "dk", "dalpha", "watch"])
))]
pub struct SensitivityArgs {
    /// The network: PGM or pandapower JSON (.json), .m, .uct, .xiidm, .raw, .rawx, .dgs or CGMES
    pub path: String,
    /// Active injection at this bus
    #[arg(long, value_name = "BUS")]
    pub dp: Option<usize>,
    /// Reactive injection at this bus
    #[arg(long, value_name = "BUS")]
    pub dq: Option<usize>,
    /// Ratio of this transformer branch
    #[arg(long, value_name = "BRANCH")]
    pub dk: Option<usize>,
    /// Phase-shift angle of this transformer branch
    #[arg(long, value_name = "BRANCH")]
    pub dalpha: Option<usize>,
    /// What would move this branch's active flow
    #[arg(long, value_name = "BRANCH")]
    pub watch: Option<usize>,
    /// The branch end whose flow is meant
    #[arg(long, value_enum, default_value_t = Terminal::From)]
    pub terminal: Terminal,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Terminal {
    From,
    To,
}

/// Short-circuit currents: of a fault at a node, with what feeds it, or at every node.
///
/// The faults are the one at `--node`, or else those of a power-grid-model document. Without either,
/// it prints the initial short-circuit current of a fault at each node.
#[derive(Args)]
pub struct ShortCircuitArgs {
    /// The network: PGM or pandapower JSON (.json), .m, .raw, .rawx, .dgs or CGMES
    pub path: String,
    /// The faulted node's id
    #[arg(long, value_name = "ID")]
    pub node: Option<String>,
    /// The kind of fault [default: three-phase]
    #[arg(long = "type", value_enum, value_name = "TYPE")]
    pub kind: Option<FaultKind>,
    /// The faulted phase or phases [default: a, or bc of a two-phase fault]
    #[arg(long, value_enum, requires = "node")]
    pub phase: Option<Phase>,
    /// The fault's own resistance, ohm
    #[arg(
        long,
        default_value_t = 0.0,
        requires = "node",
        allow_negative_numbers = true
    )]
    pub r: f64,
    /// The fault's own reactance, ohm
    #[arg(
        long,
        default_value_t = 0.0,
        requires = "node",
        allow_negative_numbers = true
    )]
    pub x: f64,
    /// How the sources drive the fault
    #[arg(long, value_enum, default_value_t = FaultMethod::Iec60909)]
    pub method: FaultMethod,
    /// The voltage factor c: max for the largest current, min for the
    /// sensitivity study
    #[arg(long, value_enum, default_value_t = Scaling::Max)]
    pub scaling: Scaling,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum FaultKind {
    ThreePhase,
    SinglePhaseToGround,
    TwoPhase,
    TwoPhaseToGround,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Phase {
    A,
    B,
    C,
    Ab,
    Ac,
    Bc,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum FaultMethod {
    /// IEC 60909's equivalent voltage source, for one fault at a time
    Iec60909,
    /// Every external grid behind its own voltage, all faults at the same time
    Sources,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Scaling {
    #[value(alias = "maximum")]
    Max,
    #[value(alias = "minimum")]
    Min,
}

/// Trace a bus's Q-V curve, for its reactive margin.
///
/// How much reactive support holding the bus at a given voltage takes, and how
/// much margin there is before no setpoint is reachable. The minimum of the curve is the reactive margin, in MVAr. Complements
/// `continuation`, which asks how much further the whole system can be loaded;
/// the two measure related but different things and are known not to agree on
/// which bus is weakest.
#[derive(Args)]
pub struct QvArgs {
    /// The network: PGM or pandapower JSON (.json), .m, .uct, .xiidm, .raw, .rawx, .dgs or CGMES
    pub path: String,
    /// Trace this bus and print its curve
    #[arg(long, value_name = "BUS", conflicts_with = "weakest")]
    pub bus: Option<usize>,
    /// Rank buses by margin and print the n weakest
    #[arg(long, value_name = "N")]
    pub weakest: Option<usize>,
    /// Top of the sweep, per-unit
    #[arg(long, value_name = "V", default_value_t = 1.10)]
    pub v_max: f64,
    /// Bottom of the sweep, per-unit
    #[arg(long, value_name = "V", default_value_t = 0.40)]
    pub v_min: f64,
    /// Sweep step, per-unit
    #[arg(long, value_name = "S", default_value_t = 0.01)]
    pub step: f64,
    /// Report the sampled minimum instead of interpolating it
    #[arg(long)]
    pub no_refine: bool,
    /// A PGM document's system base, MVA (default 100); other formats state
    /// their own
    #[arg(long, value_name = "M")]
    pub base_mva: Option<f64>,
    /// Print the curve's points
    #[arg(long)]
    pub curve: bool,
}

/// Trace the P-V curve to the point of voltage collapse.
///
/// How much further the network can be loaded, which bus gives way first, and
/// where each generator runs out of reactive capability on the way. The answer
/// is a property of the direction loading grows in: the default grows every
/// net consumer at constant power factor and leaves the slack to pick it up.
#[derive(Args)]
pub struct ContinuationArgs {
    /// The network: PGM or pandapower JSON (.json), .m, .uct, .xiidm, .raw, .rawx, .dgs or CGMES
    pub path: String,
    /// Stop at this loading
    #[arg(long, value_name = "LAMBDA", conflicts_with = "lower_branch")]
    pub target_lambda: Option<f64>,
    /// Walk past the nose and back down the lower branch
    #[arg(long)]
    pub lower_branch: bool,
    /// Continuation step
    #[arg(long, value_name = "S", default_value_t = 0.1)]
    pub step: f64,
    /// Most steps to take
    #[arg(long, value_name = "N", default_value_t = 200)]
    pub max_steps: usize,
    /// Respect reactive limits. Usually what decides where the nose is; the
    /// lambda each machine saturates at is located, not rounded to a step
    #[arg(long)]
    pub enforce_q_limits: bool,
    /// The curve's parametrization (default: the library's)
    #[arg(long, value_enum)]
    pub parametrization: Option<Parametrization>,
    /// Share the pickup over these buses instead of the slack
    #[arg(long, value_name = "I,J,K", value_delimiter = ',')]
    pub pickup: Option<Vec<usize>>,
    /// Stress only these buses
    #[arg(long, value_name = "I,J,K", value_delimiter = ',')]
    pub buses: Option<Vec<usize>>,
    /// A PGM document's system base, MVA (default 100); other formats state
    /// their own
    #[arg(long, value_name = "M")]
    pub base_mva: Option<f64>,
    /// Corrector tolerance
    #[arg(long, value_name = "T", default_value = "1e-8")]
    pub tol: f64,
    /// Corrector iterations per step
    #[arg(long, value_name = "N", default_value_t = 30)]
    pub max_iter: usize,
    /// Print every point of the walk
    #[arg(long)]
    pub curve: bool,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Parametrization {
    Local,
    Natural,
    Arclength,
}

/// RMS dynamics over a gridoxide JSON document with a `dynamics` section.
#[derive(Subcommand)]
pub enum DynamicsCommand {
    Simulate(SimulateArgs),
    Modes(ModesArgs),
}

/// The document and how to read it, for both dynamics commands.
#[derive(Args)]
pub struct DynamicsDocument {
    /// A gridoxide JSON document with a `dynamics` section
    pub path: String,
    /// Carry rotor speed on the machines' speed-voltage terms and write their
    /// swing equations in torque, as Dynawo and Sauer & Pai do. Overrides the
    /// document. Worth 0.6% of terminal power at a 0.9% speed deviation
    #[arg(long, conflicts_with = "no_speed_voltages")]
    pub speed_voltages: bool,
    /// The omega ≈ 1 assumption the phasor formulation and the closed-form
    /// gates rest on. Overrides the document
    #[arg(long)]
    pub no_speed_voltages: bool,
}

/// Run an RMS (phasor-domain) simulation: what the network does over time
/// after a disturbance.
///
/// The document carries the machines, their exciters, governors and
/// stabilizers, and the faults, trips and load steps to apply. Everything
/// starts from a solved power flow, and every device is initialized so that
/// nothing moves until the first event does. Prints how each machine fared
/// and what the voltages did.
#[derive(Args)]
pub struct SimulateArgs {
    #[command(flatten)]
    pub document: DynamicsDocument,
    /// End time, s
    #[arg(long, value_name = "T", default_value_t = 10.0)]
    pub stop: f64,
    /// Time step, s
    #[arg(long, value_name = "H", default_value_t = 0.005)]
    pub step: f64,
    /// Newton tolerance per step
    #[arg(long, value_name = "T", default_value = "1e-9")]
    pub tol: f64,
    /// Backward-Euler steps after each event, damping the switch
    #[arg(long, value_name = "N", default_value_t = 2)]
    pub damping: usize,
    /// The network solver
    #[arg(long, value_enum, default_value_t = Backend::KluNative)]
    pub backend: Backend,
    /// Write the whole trajectory to this CSV file
    #[arg(long, value_name = "OUT")]
    pub csv: Option<String>,
    /// Write only the columns whose names contain this
    #[arg(long, value_name = "SUBSTRING", requires = "csv")]
    pub observe: Option<String>,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Backend {
    Scalar,
    KluNative,
}

/// Report the least-damped modes of the linearized system: which oscillations
/// exist, how fast each decays, and which machines take part.
///
/// Answers what no single run can, and is the only reliable way to find a
/// negatively damped mode. Below two thousand states this computes every mode;
/// past that, a sparse method computes only those nearest a point, named with
/// --freq (and --damping-ratio) or --near. Naming one selects the sparse method
/// at any size, which is how to ask about one band of a large system.
#[derive(Args)]
pub struct ModesArgs {
    #[command(flatten)]
    pub document: DynamicsDocument,
    /// How many modes to report
    #[arg(long, value_name = "N")]
    pub count: usize,
    /// Aim the sparse method at this frequency, Hz
    #[arg(long, value_name = "HZ", conflicts_with = "near")]
    pub freq: Option<f64>,
    /// How far off the axis to aim, as a damping ratio (default 0.05)
    #[arg(long, value_name = "ZETA", requires = "freq")]
    pub damping_ratio: Option<f64>,
    /// Aim the sparse method at this point of the complex plane
    #[arg(long, value_name = "RE,IM", value_parser = parse_complex, allow_hyphen_values = true)]
    pub near: Option<num_complex::Complex<f64>>,
    /// For the least-damped mode, how far it moves per unit of each machine
    /// parameter the equilibrium does not depend on
    #[arg(long)]
    pub sensitivity: bool,
}

fn parse_complex(raw: &str) -> Result<num_complex::Complex<f64>, String> {
    let (re, im) = raw
        .split_once(',')
        .ok_or_else(|| format!("expected <re>,<im>, got {raw:?}"))?;
    let part = |s: &str| {
        s.trim()
            .parse::<f64>()
            .map_err(|_| format!("{s:?} is not a number"))
    };
    Ok(num_complex::Complex::new(part(re)?, part(im)?))
}

/// Run an optimal power flow: least-cost dispatch subject to generator limits
/// and branch ratings.
///
/// Prints the dispatch, locational marginal prices and whatever binds. AC, as
/// `solve` is and as `runopf` is: real voltages, reactive power and losses,
/// generator P and Q together. Nonconvex, so the answer is a local optimum.
/// --dc solves the convex DC problem instead, as `rundcopf` does.
///
/// For a PGM JSON document, costs and limits come from a companion document, by
/// default <network>.opf.json, the pair `gridoxide-matpower` writes. A MATPOWER
/// case (.m) states its own, in `gencost` and its limit columns, and is solved
/// as `runopf` would. CGMES has no place for costs, so for a directory of
/// profiles they come from a `.gridox.json` file: the one in the directory that
/// has costs, or the one --gridox names. Needs the `opf` feature.
#[derive(Args)]
pub struct OpfArgs {
    /// A PGM JSON document, a MATPOWER case (.m) or a directory of CGMES
    /// profiles
    pub network: String,
    /// The `.gridox.json` file with what the machines of a CGMES model cost, by
    /// mRID, and any limits on angle differences
    #[arg(long, value_name = "GRIDOX.JSON", conflicts_with = "data")]
    pub gridox: Option<String>,
    /// Hold a CGMES model's current limits as the MVA they carry at nominal
    /// voltage, as a MATPOWER case has its ratings, not as currents
    #[arg(long, conflicts_with = "dc")]
    pub mva_ratings: bool,
    /// The companion OPF document of a PGM JSON document
    #[arg(long, value_name = "OPF.JSON")]
    pub data: Option<String>,
    /// Solve the DC problem: active power on b-theta, with load shedding and
    /// the locational marginal prices that follow from it
    #[arg(long)]
    pub dc: bool,
    /// Forbid load shedding (with --dc)
    #[arg(long, requires = "dc")]
    pub no_shedding: bool,
    /// Price of shed load, $/MWh (with --dc)
    #[arg(long, value_name = "PRICE", requires = "dc")]
    pub shed_price: Option<f64>,
    /// Use b = 1/x instead of b = x/(r²+x²), the opposite default from `dc`,
    /// on purpose: each matches its own field's reference tools (with --dc)
    #[arg(long, requires = "dc")]
    pub ignore_r: bool,
    /// Solve with HiGHS instead of the built-in interior-point method; needs
    /// the `opf-highs` feature (with --dc)
    #[arg(long, requires = "dc")]
    pub highs: bool,
    /// Drop branch ratings (not with --dc)
    #[arg(long, conflicts_with = "dc")]
    pub no_limits: bool,
    /// Cap the interior-point iterations (not with --dc)
    #[arg(long, value_name = "N", conflicts_with = "dc")]
    pub max_iter: Option<usize>,
}

/// Assess a network against a CRAC: which critical elements are overloaded,
/// in which state, and by how much.
///
/// The network may be UCTE-DEF (.uct), IIDM (.xiidm), PSS/E (.raw, .rawx),
/// PowerFactory (.dgs), pandapower (.json) or CGMES; the CRAC
/// OpenRAO JSON or gridoxide's own <network>.rao.json. Exits 0 when every
/// margin is non-negative, 1 when any is not, 2 when it could not tell, as with an
/// element the network does not have.
#[derive(Args)]
pub struct SecurityArgs {
    /// The network
    pub network: String,
    /// The CRAC
    #[arg(long, value_name = "CRAC.JSON")]
    pub crac: String,
    /// Print JSON
    #[arg(long)]
    pub json: bool,
}

/// Optimize remedial actions against a CRAC, and report what to do in each
/// state.
///
/// Searches over the network actions the CRAC permits, re-optimizing the range
/// actions at every candidate. Exits 0 when every perimeter ends secure, 1 when one does not, 2 when it
/// could not tell.
#[derive(Args)]
pub struct RaoArgs {
    /// The network: .uct, .xiidm, .raw, .rawx, .dgs, pandapower's .json or CGMES
    pub network: String,
    /// The CRAC
    #[arg(long, value_name = "CRAC.JSON")]
    pub crac: String,
    /// OpenRAO's RaoParameters document: objective (MIN_COST included), flow
    /// model, MNECs, second preventive and search thresholds
    #[arg(long, value_name = "P.JSON")]
    pub parameters: Option<String>,
    /// How many network actions may be stacked (default 2); wins over
    /// --parameters
    #[arg(long, value_name = "N")]
    pub depth: Option<usize>,
    /// Score and give the final verdict on AC flows
    #[arg(long)]
    pub validate_ac: bool,
    /// Print JSON
    #[arg(long)]
    pub json: bool,
}

/// Security analysis of a CGMES model over the contingencies of its CO files.
///
/// The base case and each contingency, current limits monitored, optionally
/// written as a SAR. Exits 0 when no limit is violated, 1 when one is, 2 when it could not tell.
/// Needs the `cgmes` feature.
#[derive(Args)]
pub struct CgmesSecurityArgs {
    /// The model's profiles
    #[arg(required = true, value_name = "PROFILES")]
    pub profiles: Vec<String>,
    /// The CO profiles
    #[arg(long, value_name = "CO", num_args = 1.., required = true)]
    pub contingencies: Vec<String>,
    /// How machines share the imbalance: capability (by maxOperatingP, the
    /// default), reference or equal
    #[arg(long, value_name = "SHARING")]
    pub slack: Option<String>,
    /// Write the results as a SAR
    #[arg(
        long,
        value_name = "OUT.XML",
        requires_all = ["publisher", "version_of", "rights_holder", "generated_at"]
    )]
    pub sar: Option<String>,
    /// The SAR's publisher
    #[arg(long, value_name = "IRI", requires = "sar")]
    pub publisher: Option<String>,
    /// What the SAR is a version of
    #[arg(long, value_name = "IRI", requires = "sar")]
    pub version_of: Option<String>,
    /// The SAR's rights holder
    #[arg(long, value_name = "NAME", requires = "sar")]
    pub rights_holder: Option<String>,
    /// When the SAR was generated
    #[arg(long, value_name = "TIME", requires = "sar")]
    pub generated_at: Option<String>,
}

/// List a grid's switches: what they join, whether they are open and, with
/// `--solve`, the power through each.
#[derive(Args)]
pub struct SwitchesArgs {
    /// The grid: a directory of CGMES profiles or the profiles themselves, or a file of another format
    #[arg(required = true, value_name = "NETWORK")]
    pub network: Vec<String>,
    /// Open this switch first. May be repeated
    #[arg(long, value_name = "ID")]
    pub open: Vec<String>,
    /// Run a power flow and report what flows through each
    #[arg(long)]
    pub solve: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn the_definitions_are_consistent() {
        Cli::command().debug_assert();
    }
}
