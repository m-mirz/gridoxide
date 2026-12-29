//! The balanced AC power flow of numbered buses in per unit, by one call: [`run_power_flow`].
//!
//! [`Model::power_flow`](crate::model::Model::power_flow) is the same for a grid as its equipment.

pub mod batch;
pub mod jacobian;
pub mod linear;
pub mod outerloop;
pub mod scenario;
pub mod solver;

use crate::network::{Bus, BusType, Line, RegulatingMachine, TapChanger, Transformer};
use crate::network::{ShuntAdm, YBusSparse, admittance_matrix, linear_initial_guess};
use crate::powerflow::linear::btheta::{DcIslandStatus, DcSolution, dc_power_flow};
use crate::powerflow::linear::impedance::{LinearIslandStatus, LinearReport, linear_power_flow};
use crate::powerflow::solver::{
    IslandReport, IslandStatus, JacobianBackend, PersistentSolver, SolveStats, SolveStatus,
};

/// Which method [`run_power_flow`] uses.
///
/// The two linear methods are genuinely different algorithms, not two
/// spellings of one — see `docs/src/powerflow/dc.md` and
/// `linear_impedance.md`. Both are direct solves, so neither consults
/// [`PowerFlowOptions::tol`] or `max_iter`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PowerFlowMethod {
    /// The full nonlinear solve. Everything else in this crate's history.
    #[default]
    NewtonRaphson,
    /// Real Bθ: active power only, `|V| = 1`, resistance discarded. One
    /// factorization, no iterations. See
    /// [`crate::powerflow::linear::btheta::dc_power_flow`].
    Dc,
    /// Complex constant-admittance: every load replaced by the admittance
    /// drawing its rated power at `|V| = 1`. Mathematically
    /// power-grid-model's `CalculationMethod.linear`. See
    /// [`crate::powerflow::linear::impedance::linear_power_flow`].
    LinearImpedance,
}

/// Where [`PowerFlowMethod::NewtonRaphson`] starts from. Ignored by the
/// direct methods, which have no starting point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PowerFlowInit {
    /// `|V| = 1`, `θ = 0`, untouched.
    Flat,
    /// One constant-admittance solve, via `network::linear_initial_guess`.
    ///
    /// The default because it is power-grid-model's only robustness mechanism,
    /// needed where weak sources meet large transformer phase shifts and
    /// flat-start Newton diverges.
    #[default]
    LinearImpedance,
    /// One DC solve, seeding angles and **only** angles — bus types,
    /// injections and magnitudes are all restored afterwards, since
    /// `linear::btheta::dc_power_flow` is a solver rather than an
    /// initializer and would otherwise pre-empt Newton's own classification
    /// pass. DC has no magnitude information to offer in any case, beyond the
    /// flat `|V| = 1` it assumes. This is powsybl's
    /// `DcValueVoltageInitializer`.
    ///
    /// It is not the weaker one. Measured on the
    /// committed PGM fixtures
    /// (`crates/gridoxide/tests/power_flow_methods_test.rs::both_warm_starts_rescue_a_case_flat_start_cannot_solve`):
    /// on `distribution-case`, where a flat start does *not* converge inside
    /// 20 iterations, DC init converges in 5 against `LinearImpedance`'s 4.
    /// Both rescue the case; neither dominates.
    ///
    /// The one thing DC init cannot do is supply voltage magnitudes — it has
    /// none to give beyond the flat 1 p.u. it assumes — so on networks whose
    /// magnitudes stray far from nominal, `LinearImpedance` starts with
    /// strictly more information.
    Dc,
}

/// Everything [`run_power_flow`] needs to know.
///
/// A caller with a Y-bus of its own, as that of three phases, drives
/// [`PersistentSolver`] instead.
#[derive(Clone, Debug)]
pub struct PowerFlowOptions {
    /// Convergence tolerance on the maximum P/Q mismatch. Newton only.
    pub tol: f64,
    /// Newton only.
    pub max_iter: usize,
    /// Which sparse-LU backend solves the Jacobian. Newton only: the direct
    /// methods each own their factorization type.
    pub backend: JacobianBackend,
    pub method: PowerFlowMethod,
    pub init: PowerFlowInit,
    /// Adds [`outerloop::ReactiveLimits`] to the outer-loop list.
    pub enforce_q_limits: bool,
    /// Adds [`outerloop::DistributedSlack`] to the outer-loop list,
    /// innermost, with these participation weights.
    ///
    /// Mutually exclusive with [`area_interchange`](Self::area_interchange),
    /// which subsumes it — configuring both would move the same schedules
    /// twice, and `run_power_flow` refuses rather than doing so.
    pub distribute_slack: Option<outerloop::SlackDistribution>,
    /// Adds [`outerloop::AreaInterchange`] in distributed slack's place,
    /// holding each control area's net export at its scheduled value.
    pub area_interchange: Option<outerloop::AreaDefinition>,
    /// Adds [`outerloop::PhaseControl`] and
    /// [`outerloop::TransformerVoltageControl`], outermost. Needs an
    /// importer that retained tap tables and regulating controls; with none,
    /// both loops are stable on their first check and cost one call each.
    pub control_taps: bool,
    /// Adds [`outerloop::RemoteVoltageControl`] to the loop list, for
    /// machines that regulate a bus other than their own.
    ///
    /// Off by default, and the default is *wrong* rather than merely
    /// conservative: without it a remote machine's reactive power appears at the
    /// bus it holds instead of at the machine, so the reactive flow between them
    /// is missing. It is opt-in because turning it on changes answers, and
    /// because it needs network data only CGMES supplies — see
    /// [`NetworkView::machines`].
    pub control_remote_voltage: bool,
    /// Positions a tap controller may move in one outer pass. The sensitivity
    /// is exact only at the converged state, so a large step overshoots;
    /// capping trades passes for stability.
    pub tap_max_shift: i32,
    /// Cap on total outer-loop re-solves across every configured loop.
    ///
    /// The loops take turns, and each may need several solves every time: sharing the imbalance
    /// takes some seven to ten, again after each time machines reach a reactive limit. A solve that
    /// uses this up ends with the later loops not heard, their limits and targets not held.
    pub max_outer_iter: usize,
    /// Susceptance choice and transformer-ratio handling for
    /// [`PowerFlowMethod::Dc`] and for [`PowerFlowInit::Dc`].
    pub dc: crate::powerflow::linear::DcOptions,
}

impl Default for PowerFlowOptions {
    fn default() -> Self {
        Self {
            tol: 1e-6,
            max_iter: 20,
            backend: JacobianBackend::default(),
            method: PowerFlowMethod::default(),
            init: PowerFlowInit::default(),
            enforce_q_limits: false,
            distribute_slack: None,
            area_interchange: None,
            control_taps: false,
            control_remote_voltage: false,
            tap_max_shift: 3,
            max_outer_iter: 200,
            dc: crate::powerflow::linear::DcOptions::default(),
        }
    }
}

/// Result of a full power-flow analysis: the solved (or placeholder, for
/// unreferenced islands) buses, plus a per-connected-component breakdown of
/// how each one was resolved — see [`IslandReport`]/
/// [`IslandStatus`].
#[derive(Debug)]
pub struct PowerFlowReport {
    pub buses: Vec<Bus>,
    /// Newton-Raphson's per-component breakdown. **Empty** for the two direct
    /// methods, which report through [`dc`](Self::dc) and
    /// [`linear`](Self::linear) instead.
    ///
    /// This is not laziness. `IslandStatus::MaxIterationsReached` cannot
    /// happen without iterations, and `IslandStatus::AmbiguousReferenceBus`
    /// means "over-determined, the answer may satisfy neither reference" —
    /// which is true of AC and false of DC, where two references leave the
    /// system perfectly well posed. Mapping onto this vocabulary would state
    /// things about a DC solve that are not so.
    pub islands: Vec<IslandReport>,
    /// Iteration count and per-iteration convergence trace. The solver
    /// itself prints nothing (see [`SolveStats`]); `crates/gridoxide-cli/src/main.rs`
    /// reconstructs the progress output from this.
    ///
    /// For the direct methods this carries only a status — `Converged` or
    /// `Singular` — with an empty history, since they take no iterations.
    pub stats: SolveStats,
    /// Populated only by [`PowerFlowMethod::Dc`]: per-branch active flows,
    /// per-island slack pickup, and the solve's residual.
    pub dc: Option<DcSolution>,
    /// Populated only by [`PowerFlowMethod::LinearImpedance`].
    pub linear: Option<LinearReport>,
    /// What the outer loops did, when any were configured. `None` for a plain
    /// Newton solve and for the two direct methods.
    pub outer: Option<OuterLoopOutcome>,
}

impl PowerFlowReport {
    /// Whether the solve met its tolerance.
    pub fn converged(&self) -> bool {
        self.stats.status == solver::SolveStatus::Converged
    }

    /// Newton's iterations, of all passes where outer loops made several.
    pub fn iterations(&self) -> usize {
        (self.outer.as_ref().and_then(|o| o.report.as_ref()))
            .map_or(self.stats.iterations(), |r| r.newton_iterations)
    }
}

/// What connects the buses of a network, with the controls that may act on it. The buses come apart
/// from it, as a solve changes them.
///
/// A control does nothing unless [`PowerFlowOptions`] asks for it, and an option for one does
/// nothing if it is not here.
#[derive(Clone, Copy, Debug, Default)]
pub struct NetworkView<'a> {
    pub lines: &'a [Line],
    pub transformers: &'a [Transformer],
    pub shunts: &'a [ShuntAdm],
    /// By place in `transformers`, or empty.
    pub changers: &'a [Option<TapChanger>],
    /// What tap changers are to hold.
    pub regulation: &'a [outerloop::TapRegulation],
    /// The machines that hold a voltage, for those that hold the one of another bus.
    pub machines: &'a [RegulatingMachine],
}

impl NetworkView<'_> {
    /// The admittance matrix between `buses` buses.
    pub fn ybus(&self, buses: usize) -> YBusSparse {
        admittance_matrix(buses, self.lines, self.transformers, self.shunts)
    }
}

/// The outer loops' side of a solve, gathered so a caller need not downcast
/// [`outerloop::OuterLoop`] trait objects to read their reports.
#[derive(Clone, Debug, Default)]
pub struct OuterLoopOutcome {
    /// Per-loop iteration counts and final statuses.
    pub report: Option<outerloop::OuterLoopReport>,
    /// Buses switched `PV → PQ`, in switch order. Empty unless
    /// [`PowerFlowOptions::enforce_q_limits`].
    pub q_limit_switches: Vec<usize>,
    /// Populated when [`PowerFlowOptions::distribute_slack`] was set.
    pub slack: Option<outerloop::SlackDistributionReport>,
    /// Populated when [`PowerFlowOptions::area_interchange`] was set.
    pub area: Option<outerloop::AreaInterchangeReport>,
    /// Populated when [`PowerFlowOptions::control_taps`] was set:
    /// the voltage controllers, then the phase controllers.
    pub taps: Vec<outerloop::ControllerReport>,
    /// Populated when [`PowerFlowOptions::control_remote_voltage`] was
    /// set: what each remotely-regulating machine reached, and how.
    pub remote: Vec<outerloop::RemoteControlReport>,
    /// Buses this run re-typed to move a control onto the machine holding it,
    /// as `(bus, from, to)`. Worth reporting: the network solved is not quite
    /// the one handed over.
    pub retyped: Vec<(usize, BusType, BusType)>,
    /// The transformers as the loops left them — tap positions moved. Empty
    /// unless a tap loop ran, since nothing else changes a transformer.
    pub transformers: Vec<Transformer>,
    /// The tap changers as the loops left them, parallel to `transformers`.
    pub changers: Vec<Option<TapChanger>>,
}

impl PowerFlowReport {
    /// Whether Newton's method ended in every island with a supply.
    pub(crate) fn settled(&self) -> bool {
        let failed = [IslandStatus::Singular, IslandStatus::MaxIterationsReached];
        self.islands.iter().all(|i| !failed.contains(&i.status))
    }

    /// The shape every method-specific constructor starts from.
    fn empty(buses: Vec<Bus>, status: SolveStatus) -> Self {
        Self {
            buses,
            islands: Vec::new(),
            stats: SolveStats {
                status,
                mismatch_history: Vec::new(),
            },
            dc: None,
            linear: None,
            outer: None,
        }
    }
}

/// Runs a power flow by the method named in `opts`.
///
/// Takes the branches rather than a finished Y-bus because
/// [`PowerFlowMethod::Dc`] is formulated per branch — it needs each branch's
/// own `x` and `tap`, which a Y-bus has already summed away — and never
/// builds one at all.
pub fn run_power_flow(
    mut buses: Vec<Bus>,
    network: NetworkView<'_>,
    opts: PowerFlowOptions,
) -> PowerFlowReport {
    match opts.method {
        PowerFlowMethod::Dc => {
            crate::powerflow::linear::shunts_as_load(&mut buses, network.shunts);
            let solution = dc_power_flow(&mut buses, network.lines, network.transformers, opts.dc);
            let status = if solution
                .islands
                .iter()
                .any(|i| i.status == DcIslandStatus::Singular)
            {
                SolveStatus::Singular
            } else {
                SolveStatus::Converged
            };
            let mut report = PowerFlowReport::empty(buses, status);
            report.dc = Some(solution);
            report
        }
        PowerFlowMethod::LinearImpedance => {
            let ybus = network.ybus(buses.len());
            let solution = linear_power_flow(&mut buses, &ybus);
            let status = if solution
                .islands
                .iter()
                .any(|i| i.status == LinearIslandStatus::Singular)
            {
                SolveStatus::Singular
            } else {
                SolveStatus::Converged
            };
            let mut report = PowerFlowReport::empty(buses, status);
            report.linear = Some(solution);
            report
        }
        PowerFlowMethod::NewtonRaphson => {
            let ybus = network.ybus(buses.len());
            initialize_newton(&mut buses, network, &ybus, opts.init, opts.dc);

            let mut solver = PersistentSolver::new(opts.backend);
            newton_with_loops(&mut solver, buses, network, &ybus, opts)
        }
    }
}

/// Sets Newton's starting point in `buses`, as [`run_power_flow`] does
/// before its first iteration.
///
/// Public so that a caller driving [`PersistentSolver`] itself — the Python
/// bindings, which keep one solver per model — starts from the same point
/// `run_power_flow` would for the same [`PowerFlowInit`]. `ybus` must be the
/// network's finished admittance matrix (shunts stamped); `dc` is read only
/// for [`PowerFlowInit::Dc`].
pub fn initialize_newton(
    buses: &mut [Bus],
    network: NetworkView<'_>,
    ybus: &YBusSparse,
    init: PowerFlowInit,
    dc: crate::powerflow::linear::DcOptions,
) {
    match init {
        PowerFlowInit::Flat => {}
        PowerFlowInit::LinearImpedance => linear_initial_guess(buses, ybus),
        // Seed angles and *only* angles.
        //
        // `dc_power_flow` is a solver, not an initializer: it also
        // normalizes PQ magnitudes to its own |V| = 1 assumption, and
        // it runs `network::mark_unreferenced_islands`, which rewrites
        // a sourceless island's buses to `Slack` with zero injection.
        // Both are right for a DC solve and wrong here — Newton has
        // its own classification pass, and letting the initializer
        // pre-empt it changes the island statuses that pass reports
        // (a sourceless island comes back `AmbiguousReferenceBus`, or
        // for a single bus, silently `Converged`). See
        // `network::linear_initial_guess`, which states the same
        // invariant for the other initializer.
        //
        // So everything but `voltage_ang` is restored afterwards.
        PowerFlowInit::Dc => {
            let saved: Vec<(BusType, f64, f64, f64)> = buses
                .iter()
                .map(|b| (b.bus_type, b.p_spec, b.q_spec, b.voltage_mag))
                .collect();
            dc_power_flow(buses, network.lines, network.transformers, dc);
            for (bus, (bus_type, p_spec, q_spec, voltage_mag)) in buses.iter_mut().zip(saved) {
                bus.bus_type = bus_type;
                bus.p_spec = p_spec;
                bus.q_spec = q_spec;
                bus.voltage_mag = voltage_mag;
            }
        }
    }
}

/// The Newton branch of [`run_power_flow`]: assemble the configured outer
/// loops, run them to a fixed point, and gather their reports.
///
/// With no loop configured this is one ordinary
/// [`PersistentSolver::solve_with_stats`] call and the report's `outer` field
/// stays `None` — the path every existing caller takes, unchanged in what it
/// computes.
///
/// `ybus` is that of the branches and shunts, and `solver` may have solved it before.
pub(crate) fn newton_with_loops(
    solver: &mut PersistentSolver,
    mut buses: Vec<Bus>,
    network: NetworkView<'_>,
    ybus: &YBusSparse,
    opts: PowerFlowOptions,
) -> PowerFlowReport {
    let wants_taps =
        opts.control_taps && !network.changers.is_empty() && !network.regulation.is_empty();
    let wants_remote =
        opts.control_remote_voltage && network.machines.iter().any(|m| m.at_bus != m.controls_bus);
    if !opts.enforce_q_limits
        && opts.distribute_slack.is_none()
        && opts.area_interchange.is_none()
        && !wants_taps
        && !wants_remote
    {
        let (islands, stats) = solver.solve_with_stats(&mut buses, ybus, opts.tol, opts.max_iter);
        return PowerFlowReport {
            islands,
            stats,
            ..PowerFlowReport::empty(buses, SolveStatus::Converged)
        };
    }

    // Both would move the same schedules, so this is a caller mistake rather
    // than a combination to resolve. Refusing beats picking one silently.
    assert!(
        !(opts.distribute_slack.is_some() && opts.area_interchange.is_some()),
        "distribute_slack and area_interchange cannot both be set: area interchange subsumes \
         distributed slack (one area with a zero target *is* distributed slack), so running both \
         would dispatch the same generators twice"
    );

    // Owned copies, because a tap loop mutates them and the caller handed over
    // shared slices. Returned on the report so the moved positions are not
    // lost — a tap position is an answer here, not an input.
    let mut ybus = ybus.clone();
    let mut transformers = network.transformers.to_vec();
    let mut changers = network.changers.to_vec();

    let mut slack = opts
        .distribute_slack
        .clone()
        .map(outerloop::DistributedSlack::new);
    let mut area = opts
        .area_interchange
        .clone()
        .map(outerloop::AreaInterchange::new);
    let mut qlim = opts.enforce_q_limits.then(outerloop::ReactiveLimits::new);
    let mut remote_loop =
        wants_remote.then(|| outerloop::RemoteVoltageControl::new(network.machines));
    let mut phase =
        wants_taps.then(|| outerloop::PhaseControl::new().max_tap_shift(opts.tap_max_shift));
    let mut voltage = wants_taps
        .then(|| outerloop::TransformerVoltageControl::new().max_tap_shift(opts.tap_max_shift));

    let (islands, report) = {
        let mut ctx = outerloop::SolveContext::new(&mut buses, &mut ybus)
            .with_branches(network.lines, &mut transformers, network.shunts)
            .with_taps(&mut changers, network.regulation);

        // Innermost first: the active-power balance, then reactive limits,
        // then the tap controls. Area interchange stands in distributed
        // slack's place rather than beside it — it generalizes it, and running
        // both would move the same schedules twice.
        let mut list: Vec<&mut dyn outerloop::OuterLoop> = Vec::new();
        // Innermost of all: a remote controller decides *where* the reactive
        // power is produced, which every loop after it reads. Running it inside
        // reactive limits also means a machine that saturates is seen by
        // `ReactiveLimits` as the `PV` bus it now is, rather than as a bus it
        // was never connected to.
        if let Some(l) = remote_loop.as_mut() {
            list.push(l);
        }
        if let Some(l) = area.as_mut() {
            list.push(l);
        }
        if let Some(l) = slack.as_mut() {
            list.push(l);
        }
        if let Some(l) = qlim.as_mut() {
            list.push(l);
        }
        if let Some(l) = phase.as_mut() {
            list.push(l);
        }
        if let Some(l) = voltage.as_mut() {
            list.push(l);
        }
        outerloop::solve_with_loops_on(
            solver,
            &mut ctx,
            opts.tol,
            opts.max_iter,
            &mut list,
            opts.max_outer_iter,
        )
    };

    let mut outcome = OuterLoopOutcome {
        report: Some(report),
        q_limit_switches: qlim
            .as_ref()
            .map(|l| l.switches().to_vec())
            .unwrap_or_default(),
        slack: slack.map(outerloop::DistributedSlack::into_report),
        area: area.map(outerloop::AreaInterchange::into_report),
        taps: Vec::new(),
        remote: remote_loop
            .as_ref()
            .map(|l| l.report_against(&buses))
            .unwrap_or_default(),
        retyped: remote_loop
            .as_ref()
            .map(|l| l.retyped().to_vec())
            .unwrap_or_default(),
        transformers: Vec::new(),
        changers: Vec::new(),
    };
    if let Some(l) = voltage.as_ref() {
        outcome
            .taps
            .extend(l.report(network.regulation, &changers).controllers);
    }
    if let Some(l) = phase.as_ref() {
        outcome
            .taps
            .extend(l.report(network.regulation, &changers).controllers);
    }
    if wants_taps {
        outcome.transformers = transformers;
        outcome.changers = changers;
    }

    // The outer loops solve several times, so there is no one status but that of the islands.
    let any = |status| islands.iter().any(|i| i.status == status);
    let status = if any(IslandStatus::Singular) {
        SolveStatus::Singular
    } else if any(IslandStatus::MaxIterationsReached) {
        SolveStatus::MaxIterationsReached
    } else {
        SolveStatus::Converged
    };
    PowerFlowReport {
        islands,
        outer: Some(outcome),
        ..PowerFlowReport::empty(buses, status)
    }
}
