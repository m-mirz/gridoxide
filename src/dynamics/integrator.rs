//! The time step: an implicit one-step rule with a Newton solve per step, and
//! the event schedule that interrupts it.
//!
//! # The rule, and why there are two of them
//!
//! The trapezoidal rule is the default. It is second-order and A-stable, which
//! is what a stiff phasor-domain DAE wants, and it is what every production
//! RMS simulator uses between events.
//!
//! It is **not** L-stable. Its amplification factor tends to `−1` rather than
//! `0` as `h·λ → −∞`, so a step change excites the fastest mode of the system
//! into a numerical oscillation that alternates sign and decays only as slowly
//! as the physical mode does. On a fault application — the one thing an RMS
//! run exists to simulate — that shows up as a visible ringing on the voltages
//! that is entirely an artifact of the integrator.
//!
//! The standard remedy is cheap: take a couple of **backward Euler** steps
//! immediately after each discontinuity, then return to trapezoidal. Backward
//! Euler is L-stable, so it annihilates the mode in one step; it is only
//! first-order, but a handful of steps out of a run of thousands cost nothing
//! measurable. [`DynamicsOptions::damping_steps`](super::DynamicsOptions::damping_steps)
//! is that count.
//!
//! A classical machine's swing gives it nothing to damp: ringing needs a mode
//! fast enough for `h·λ` to be large, and a swing of order 1 Hz is resolved
//! comfortably by a 5 ms step. It matters for exciters and governors, whose
//! time constants of 20–50 ms are exactly where it starts to.
//! `tests/dynamics_events_test.rs` checks that it does not *distort* the
//! answer on a classical case.
//!
//! Both rules are the same residual with different coefficients — see
//! [`dae`](super::dae) — so nothing here branches on which is active beyond
//! choosing `(a, b)`.
//!
//! # The Newton solve
//!
//! One Newton per step over the whole vector `z = [x; v_re, v_im]`,
//! differential and algebraic together. There is no inner iteration between a
//! device solver and a network solver, so there is no interface error to
//! converge away and no per-step lag between the two halves.
//!
//! The Jacobian's *pattern* is fixed for the lifetime of a topology, and every
//! event in [`events`](super::events) preserves it, so `LinearSolver` analyzes
//! **once for the whole run** — a fault, a clearing and a trip are all numeric
//! refactorizations against the same symbolic factorization.
//!
//! # An event, mechanically
//!
//! The step is truncated to land exactly on the event time. Then the change is
//! applied, the Y-bus reassembled, and the algebraic block re-solved **with
//! every differential state held fixed** — which is done by taking an ordinary
//! step with `h·a = 0`, making each differential row read `x₁ − x₀ = 0` and
//! pinning `x` exactly while leaving the algebraic rows untouched. One
//! assembly, one code path, no separate pattern for the sub-block.
//!
//! Both the pre-event and post-event points are recorded, at the same time
//! value, so the discontinuity is visible in the trajectory rather than
//! smoothed away by whoever plots it.

use std::borrow::BorrowMut;

use num_complex::Complex;

use crate::lu::{LuBackend, SparseLu};

use super::dae::residual;
use super::events::{DynamicsWarning, Event, EventError, EventKind, RelayAction, Watch};
use super::models::ModelJacobian;
use super::watch::{LossOfSynchronism, Recording, Watcher};
use super::{DynamicSystem, DynamicsOptions, DynamicsReport, DynamicsStatus, Trajectory};

/// Coefficients `(a, b)` of `x₁ − x₀ − h(a·f₁ + b·f₀) = 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rule {
    Trapezoidal,
    BackwardEuler,
}

impl Rule {
    pub fn coefficients(self) -> (f64, f64) {
        match self {
            Rule::Trapezoidal => (0.5, 0.5),
            Rule::BackwardEuler => (1.0, 0.0),
        }
    }
}

/// What one step did, so the caller can distinguish "the network came apart"
/// from "the step was too big".
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StepOutcome {
    Converged { iterations: usize },
    NotConverged,
    Singular,
}

/// Per-run buffers, allocated once so a step allocates nothing.
struct Workspace {
    scratch: Vec<ModelJacobian>,
    values: Vec<f64>,
    f_scratch: Vec<f64>,
    res: Vec<f64>,
    rhs: Vec<f64>,
    newton_iterations: usize,
}

impl Workspace {
    fn new(system: &DynamicSystem) -> Self {
        let layout = system.pattern.layout();
        Self {
            scratch: (0..layout.n_devices())
                .map(|d| ModelJacobian::zeros(layout.dev_len[d]))
                .collect(),
            values: Vec::with_capacity(system.pattern.nnz()),
            f_scratch: vec![0.0; layout.n_diff],
            res: vec![0.0; layout.n()],
            rhs: vec![0.0; layout.n()],
            newton_iterations: 0,
        }
    }
}

/// One implicit solve of `x₁ − x₀ − h(a·f₁ + b·f₀) = 0` together with the
/// network constraint.
///
/// With `ha = hb = 0` and `pin_states` set this is the algebraic re-solve an
/// event needs: the differential rows collapse to `x₁ − x₀ = 0`, whose
/// Jacobian block is the identity and whose residual is already zero, so `Δx`
/// is exactly zero *in exact arithmetic*.
///
/// It is not exactly zero in floating point. The matrix is block lower
/// triangular — `[I, 0; −∂I/∂x, Y − ∂I/∂V]` — so forward substitution would
/// give zero, but no backend does forward substitution in that order: each
/// applies its own fill-reducing permutation and partial pivoting, and
/// roundoff leaks across the block boundary. Measured at ~1e-10 rad on a
/// faulted network, whose conditioning the large fault admittance dominates.
///
/// Small, but wrong in kind and cumulative over a run with many events: a
/// rotor angle is *defined* to be continuous across a discontinuity, so
/// `pin_states` enforces that rather than approximating it. This costs
/// nothing and removes the leak entirely.
#[allow(clippy::too_many_arguments)]
fn newton(
    system: &DynamicSystem,
    solver: &mut SparseLu,
    ws: &mut Workspace,
    x_prev: &[f64],
    f0: &[f64],
    x: &mut [f64],
    v: &mut [Complex<f64>],
    ha: f64,
    hb: f64,
    pin_states: bool,
    tol: f64,
    max_newton: usize,
) -> StepOutcome {
    let pattern = &system.pattern;
    let layout = pattern.layout();
    let n = layout.n();

    for iteration in 1..=max_newton {
        residual(
            pattern,
            &system.models,
            x_prev,
            f0,
            x,
            v,
            &system.v_fixed,
            ha,
            hb,
            &system.ybus,
            &mut ws.f_scratch,
            &mut ws.res,
        );
        let norm = ws.res.iter().fold(0.0f64, |m, r| m.max(r.abs()));
        if norm < tol {
            return StepOutcome::Converged {
                iterations: iteration - 1,
            };
        }

        pattern.fill(
            &system.models,
            x,
            v,
            ha,
            &system.ybus,
            &mut ws.scratch,
            &mut ws.values,
        );
        for k in 0..n {
            ws.rhs[k] = -ws.res[k];
        }

        // Analyzed lazily, against real values: `KluNative` and `Klu` factor
        // numerically inside `new` and would refuse a placeholder pattern. Once
        // built it serves the whole run — every event preserves the sparsity.
        if !solver.is_analyzed() && !solver.analyze(n, &pattern.to_triplets(&ws.values)) {
            return StepOutcome::Singular;
        }
        let Some(dz) = solver.factor_and_solve_values(&ws.values, &ws.rhs) else {
            return StepOutcome::Singular;
        };

        if !pin_states {
            for i in 0..layout.n_diff {
                x[i] += dz[i];
            }
        }
        for i in 0..layout.n_bus {
            v[i] += Complex::new(dz[layout.v_re(i)], dz[layout.v_im(i)]);
        }
        ws.newton_iterations += 1;
    }
    StepOutcome::NotConverged
}

/// Applies one event to the system, leaving the Y-bus to be reassembled by the
/// caller once every event at this instant has been applied.
fn apply(system: &mut DynamicSystem, kind: EventKind) -> Result<(), EventError> {
    let n_bus = system.v0.len();
    let n_branch = system.outaged.len();
    if let Some(bus) = kind.bus().filter(|&b| b >= n_bus) {
        return Err(EventError::BusOutOfRange { bus, n_bus });
    }
    match kind {
        EventKind::BusFault { bus, y } => system.fault_y[bus] = y,
        EventKind::ClearFault { bus } => system.fault_y[bus] = Complex::new(0.0, 0.0),
        EventKind::BranchTrip { branch } | EventKind::BranchClose { branch } => {
            if branch >= n_branch {
                return Err(EventError::BranchOutOfRange { branch, n_branch });
            }
            system.outaged[branch] = matches!(kind, EventKind::BranchTrip { .. });
        }
        EventKind::UnitTrip { unit } | EventKind::UnitClose { unit } => {
            let n_unit = system.models.len();
            if unit >= n_unit {
                return Err(EventError::UnitOutOfRange { unit, n_unit });
            }
            system.models[unit].set_connected(matches!(kind, EventKind::UnitClose { .. }));
        }
        EventKind::LoadStep { bus, ds } => {
            let v_sq = system.v_fixed[bus].norm_sqr();
            if v_sq != 0.0 {
                system.load_y[bus] += -ds.conj() / v_sq;
            }
        }
    }
    Ok(())
}

/// The whole run in one call: a [`Simulation`] that keeps everything, advanced to its end.
pub fn integrate(system: &mut DynamicSystem, opts: &DynamicsOptions) -> DynamicsReport {
    let mut simulation = Simulation::new(system, opts.clone()).keep_trajectory();
    while simulation.advance(usize::MAX) {}
    simulation.finish().1
}

/// A relay whose condition holds, waiting out its delay. The crossing time is *located* rather
/// than rounded to a step boundary, because the delay is measured from it.
struct Pending {
    relay: usize,
    crossed_at: f64,
    fires_at: f64,
}

/// A run that can be followed: advanced a number of steps at a time, looked at in between, and
/// left before its end.
///
/// How it is cut into calls of [`advance`](Self::advance) changes nothing: the results are the
/// same to the last bit. That is not so of calling [`integrate`] on a system repeatedly, where
/// each call begins a new run, with its own damping steps, clock and relays.
///
/// `S` is the system, owned or as `&mut`. [`finish`](Self::finish) leaves it at the last point.
pub struct Simulation<S: BorrowMut<DynamicSystem>> {
    system: S,
    opts: DynamicsOptions,
    solver: SparseLu,
    ws: Workspace,
    /// The last accepted point.
    t: f64,
    x: Vec<f64>,
    v: Vec<Complex<f64>>,
    /// The start of the step being taken, and the derivatives there.
    x_prev: Vec<f64>,
    v_prev: Vec<Complex<f64>>,
    f0: Vec<f64>,
    /// `opts.events`, by time.
    events: Vec<Event>,
    next_event: usize,
    pending: Vec<Pending>,
    /// Per relay, whether it has acted for good, or names nothing.
    spent: Vec<bool>,
    /// Whether each relay's condition held at the last accepted point.
    ///
    /// Remembered rather than recomputed from the step's own start, because a condition can
    /// begin holding **at an event** — a fault collapses a voltage within the instant — and
    /// then both ends of the following step are already inside the trip region, so a step-local
    /// comparison would see no crossing at all and the relay would never fire.
    holding: Vec<bool>,
    /// The state the run started from, which an angle excursion is measured against.
    reference: Vec<f64>,
    damping_left: usize,
    /// Tolerance for "this step landed on that event". Tied to the step size rather than
    /// absolute, and only ever compared against times the loop snapped exactly, so it never has
    /// to absorb accumulated drift.
    eps: f64,
    started: bool,
    status: Option<DynamicsStatus>,
    steps: usize,
    events_applied: usize,
    warnings: Vec<DynamicsWarning>,
    relay_actions: Vec<RelayAction>,
    trajectory: Option<Trajectory>,
    recordings: Vec<Recording>,
    watcher: Watcher,
}

impl<S: BorrowMut<DynamicSystem>> Simulation<S> {
    /// A run of `system` from its current state, which keeps nothing but what it reports. See
    /// [`record`](Self::record) and [`keep_trajectory`](Self::keep_trajectory).
    pub fn new(system: S, opts: DynamicsOptions) -> Self {
        let sys: &DynamicSystem = system.borrow();
        let mut events = opts.events.clone();
        events.sort_by(|a, b| {
            a.time
                .partial_cmp(&b.time)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let (x, v) = (sys.x0.clone(), sys.v0.clone());

        let mut warnings = Vec::new();
        let mut holding = vec![false; opts.relays.len()];
        let mut spent = vec![false; opts.relays.len()];
        for (i, relay) in opts.relays.iter().enumerate() {
            match sys.watched(relay.watch, &x, &v, &x) {
                Some(value) => holding[i] = relay.trigger.holds(value),
                None => {
                    warnings.push(DynamicsWarning::RelayDropped {
                        id: relay.id.clone(),
                        detail: format!("{:?} names nothing that exists", relay.watch),
                    });
                    spent[i] = true;
                }
            }
        }

        Self {
            solver: SparseLu::new(opts.backend.lu_backend()),
            ws: Workspace::new(sys),
            t: 0.0,
            x_prev: x.clone(),
            v_prev: v.clone(),
            f0: vec![0.0; x.len()],
            events,
            next_event: 0,
            pending: Vec::new(),
            spent,
            holding,
            reference: x.clone(),
            // Starting the run counts as a discontinuity. The initial point is an equilibrium
            // so this costs nothing, and it means a run that *begins* with an event is damped
            // exactly as one that meets an event later is.
            damping_left: opts.damping_steps,
            eps: opts.step * 1e-9,
            started: false,
            status: None,
            steps: 0,
            events_applied: 0,
            warnings,
            relay_actions: Vec::new(),
            trajectory: None,
            recordings: Vec::new(),
            watcher: Watcher::new(sys),
            x,
            v,
            system,
            opts,
        }
    }

    /// Keeps every state and every bus at every step, for the report's
    /// [`trajectory`](DynamicsReport::trajectory). On a large network that is hundreds of
    /// megabytes; [`record`](Self::record) keeps what is asked for.
    pub fn keep_trajectory(mut self) -> Self {
        let names = self.system.borrow().observable_names();
        self.trajectory = Some(Trajectory::new(names));
        self
    }

    /// Adds a recording. Several may be kept, at intervals of their own: the few machines at
    /// every step, say, and the many buses at the rate of a film.
    pub fn record(mut self, recording: Recording) -> Self {
        self.recordings.push(recording);
        self
    }

    /// The time reached, seconds.
    pub fn time(&self) -> f64 {
        self.t
    }

    /// How the run ended, or `None` while there is more of it.
    pub fn status(&self) -> Option<DynamicsStatus> {
        self.status
    }

    /// What was recorded so far, in the order of [`record`](Self::record).
    pub fn recordings(&self) -> &[Recording] {
        &self.recordings
    }

    /// The first machine to fall out of step, once one has.
    pub fn loss_of_synchronism(&self) -> Option<LossOfSynchronism> {
        self.watcher.loss
    }

    /// Takes at most `steps` steps. Returns whether there is more of the run.
    pub fn advance(&mut self, steps: usize) -> bool {
        if !self.started {
            self.started = true;
            self.status = self.start().err();
        }
        for _ in 0..steps {
            if self.status.is_some() {
                break;
            }
            self.status = if self.t < self.opts.end_time - self.eps {
                self.step().err()
            } else {
                Some(DynamicsStatus::Completed)
            };
        }
        // A run whose last step was just taken is over, without being asked again.
        if self.status.is_none() && self.t >= self.opts.end_time - self.eps {
            self.status = Some(DynamicsStatus::Completed);
        }
        self.status.is_none()
    }

    /// Ends the run where it is and gives back the system, at the last point, with the report.
    /// Left early, its status is [`DynamicsStatus::Stopped`].
    pub fn finish(mut self) -> (S, DynamicsReport) {
        let system: &mut DynamicSystem = self.system.borrow_mut();
        system.x0 = self.x;
        system.v0 = self.v;
        let report = DynamicsReport {
            trajectory: self.trajectory.unwrap_or_default(),
            recordings: self.recordings,
            status: self
                .status
                .unwrap_or(DynamicsStatus::Stopped { time: self.t }),
            loss_of_synchronism: self.watcher.loss,
            steps: self.steps,
            newton_iterations: self.ws.newton_iterations,
            events_applied: self.events_applied,
            warnings: self.warnings,
            relay_actions: self.relay_actions,
        };
        (self.system, report)
    }

    /// The first point, and anything scheduled at or before it.
    fn start(&mut self) -> Result<(), DynamicsStatus> {
        self.keep(true);
        if self.fire()? {
            self.damping_left = self.opts.damping_steps;
        }
        self.check_step()
    }

    /// Keeps the current point; `always`, in every recording whatever its interval.
    fn keep(&mut self, always: bool) {
        let system: &DynamicSystem = self.system.borrow();
        self.watcher.look(self.t, &self.x);
        if let Some(trajectory) = &mut self.trajectory {
            trajectory.push(self.t, &self.x, &self.v);
        }
        for recording in &mut self.recordings {
            self.watcher
                .record(recording, always, self.t, system, &self.x, &self.v);
        }
    }

    /// Ends a run that is to stop when a machine falls out of step, if one has.
    fn check_step(&self) -> Result<(), DynamicsStatus> {
        match self.watcher.loss {
            Some(loss) if self.opts.stop_out_of_step => {
                Err(DynamicsStatus::LostSynchronism { time: loss.time })
            }
            _ => Ok(()),
        }
    }

    /// One step of arbitrary size from the saved start. Used for the step itself, and again —
    /// at trial sizes — to locate a relay's crossing inside it.
    fn attempt(&mut self, size: f64, (a, b): (f64, f64)) -> StepOutcome {
        let system: &DynamicSystem = self.system.borrow();
        self.v.copy_from_slice(&self.v_prev);
        // Explicit-Euler predictor for the differential half; the algebraic half starts where
        // it was, which already solves the constraint at the previous point.
        for i in 0..self.x.len() {
            self.x[i] = self.x_prev[i] + size * self.f0[i];
        }
        newton(
            system,
            &mut self.solver,
            &mut self.ws,
            &self.x_prev,
            &self.f0,
            &mut self.x,
            &mut self.v,
            size * a,
            size * b,
            false,
            self.opts.tol,
            self.opts.max_newton,
        )
    }

    /// After something was switched: the network put together again and solved with the
    /// differential states held, since they do not jump and the algebraic ones do.
    fn resettle(&mut self) -> Result<(), DynamicsStatus> {
        self.system.borrow_mut().reassemble();
        let system: &DynamicSystem = self.system.borrow();
        self.watcher.find_islands(system);
        system.latch(&self.x, &self.v);
        let held = self.x.clone();
        let zero = vec![0.0; held.len()];
        let outcome = newton(
            system,
            &mut self.solver,
            &mut self.ws,
            &held,
            &zero,
            &mut self.x,
            &mut self.v,
            0.0,
            0.0,
            true,
            self.opts.tol,
            self.opts.max_newton,
        );
        let time = self.t;
        match outcome {
            StepOutcome::Converged { .. } => {}
            StepOutcome::NotConverged => return Err(DynamicsStatus::NewtonFailed { time }),
            StepOutcome::Singular => return Err(DynamicsStatus::Singular { time }),
        }
        self.keep(true);

        let system: &DynamicSystem = self.system.borrow();
        for buses in system.dead_islands() {
            let warning = DynamicsWarning::DeadIsland { buses, time };
            if !self.warnings.contains(&warning) {
                self.warnings.push(warning);
            }
        }
        Ok(())
    }

    /// Whether an event is scheduled at the current time.
    fn event_due(&self) -> bool {
        self.events
            .get(self.next_event)
            .is_some_and(|e| e.time <= self.t + self.eps)
    }

    /// Applies every event due. Returns whether any was.
    fn fire(&mut self) -> Result<bool, DynamicsStatus> {
        let mut any = false;
        while self.event_due() {
            let event = self.events[self.next_event];
            self.next_event += 1;
            match apply(self.system.borrow_mut(), event.kind) {
                Ok(()) => {
                    any = true;
                    self.events_applied += 1;
                }
                Err(error) => self.warnings.push(DynamicsWarning::Skipped {
                    time: event.time,
                    error,
                }),
            }
        }
        if any {
            self.resettle()?;
        }
        Ok(any)
    }

    /// The next instant the run must land on exactly, if it is within a step of `h`: a
    /// scheduled event, or a relay whose delay expires. Both are times by the time they get
    /// here — locating a relay's *crossing* is what turned its trigger into one.
    fn next_stop(&self, mut h: f64) -> (f64, Option<f64>) {
        let mut snap = None;
        let scheduled = self.events.get(self.next_event).map(|e| e.time);
        for stop in scheduled
            .into_iter()
            .chain(self.pending.iter().map(|p| p.fires_at))
        {
            let dt = stop - self.t;
            if dt > self.eps && dt < h {
                h = dt;
                snap = Some(stop);
            }
        }
        (h, snap)
    }

    /// One step, and the events and relays at its end.
    fn step(&mut self) -> Result<(), DynamicsStatus> {
        let (mut h, mut snap) = self.next_stop(self.opts.step.min(self.opts.end_time - self.t));
        let rule = if self.damping_left > 0 {
            Rule::BackwardEuler
        } else {
            Rule::Trapezoidal
        };
        let coefficients = rule.coefficients();

        let system: &DynamicSystem = self.system.borrow();
        // Which limits hold, for this whole step. Fixing the active set here is what keeps the
        // step's residual smooth; see `DynamicSystem::latch`.
        system.latch(&self.x, &self.v);
        // Derivatives at the start of the step. Trapezoidal needs them; backward Euler
        // multiplies them by zero, and computing them anyway keeps one code path.
        system.derivatives_at(&self.x, &self.v, &mut self.f0);
        self.x_prev.copy_from_slice(&self.x);
        self.v_prev.copy_from_slice(&self.v);

        let time = self.t + h;
        match self.attempt(h, coefficients) {
            StepOutcome::Converged { .. } => {}
            StepOutcome::NotConverged => {
                return Err(self.back(DynamicsStatus::NewtonFailed { time }));
            }
            StepOutcome::Singular => return Err(self.back(DynamicsStatus::Singular { time })),
        }
        if let Some(theta) = self.locate_crossing(h, coefficients) {
            h *= theta;
            snap = None;
            if !matches!(self.attempt(h, coefficients), StepOutcome::Converged { .. }) {
                let time = self.t + h;
                return Err(self.back(DynamicsStatus::NewtonFailed { time }));
            }
        }

        // Non-windup limits hold a state at its boundary; the step that crosses one can still
        // carry it past, so it goes back before anything reads it.
        let system: &DynamicSystem = self.system.borrow();
        system.project(&mut self.x);

        // Snapped rather than accumulated, so an event time is hit exactly however many steps
        // preceded it.
        self.t = snap.unwrap_or(self.t + h);
        self.steps += 1;
        self.damping_left = self.damping_left.saturating_sub(1);
        let eps = self.eps;
        let stops = self.event_due()
            || self.pending.iter().any(|p| p.fires_at <= self.t + eps)
            || self.t >= self.opts.end_time - eps;
        self.keep(stops);

        if self.fire()? {
            self.damping_left = self.opts.damping_steps;
        }
        self.arm_relays();
        self.fire_relays()?;
        self.check_step()
    }

    /// Puts a step that failed back to where it began, so that the run ends at a point that
    /// was accepted.
    fn back(&mut self, status: DynamicsStatus) -> DynamicsStatus {
        self.x.copy_from_slice(&self.x_prev);
        self.v.copy_from_slice(&self.v_prev);
        status
    }

    /// Whether any relay's condition begins holding inside the step of `h` just attempted, and
    /// at which fraction of it.
    ///
    /// If so, the step is *shortened onto the crossing* rather than accepted past it — the delay
    /// is measured from that instant, so rounding it to a step boundary would be rounding the
    /// trip time.
    fn locate_crossing(&mut self, h: f64, coefficients: (f64, f64)) -> Option<f64> {
        let mut first: Option<f64> = None;
        for i in 0..self.opts.relays.len() {
            if self.spent[i] || self.holding[i] || self.pending.iter().any(|p| p.relay == i) {
                continue;
            }
            let (watch, trigger) = (self.opts.relays[i].watch, self.opts.relays[i].trigger);
            let before = self.watched(watch, &self.x_prev, &self.v_prev);
            let after = self.watched(watch, &self.x, &self.v);
            if !trigger.holds(after) || trigger.holds(before) {
                continue;
            }
            // Illinois on the step fraction: the same locator `continuation` uses to find a
            // Q-limit along its curve.
            let mut bracket = crate::analysis::roots::Illinois {
                lo: 0.0,
                hi: 1.0,
                f_lo: trigger.residual(before),
                f_hi: trigger.residual(after),
            };
            for _ in 0..24 {
                if bracket.width() * h < 1e-9 {
                    break;
                }
                let theta = bracket.next();
                let outcome = self.attempt(theta * h, coefficients);
                if !matches!(outcome, StepOutcome::Converged { .. }) {
                    break;
                }
                let value = self.watched(watch, &self.x, &self.v);
                bracket.update(theta, trigger.residual(value));
            }
            let theta = bracket.hi.clamp(1e-9, 1.0);
            if first.is_none_or(|best| theta < best) {
                first = Some(theta);
            }
        }
        first
    }

    fn watched(&self, watch: Watch, x: &[f64], v: &[Complex<f64>]) -> f64 {
        let system: &DynamicSystem = self.system.borrow();
        system.watched(watch, x, v, &self.reference).unwrap_or(0.0)
    }

    /// One pass, after everything that could move a watched quantity has moved. A condition
    /// that has just begun to hold starts its relay's delay — at the located crossing when the
    /// step was shortened onto one, and at the event's own instant when an event caused it.
    fn arm_relays(&mut self) {
        for (i, relay) in self.opts.relays.iter().enumerate() {
            if self.spent[i] {
                continue;
            }
            let system: &DynamicSystem = self.system.borrow();
            let Some(value) = system.watched(relay.watch, &self.x, &self.v, &self.reference) else {
                continue;
            };
            let now = relay.trigger.holds(value);
            if now && !self.holding[i] && !self.pending.iter().any(|p| p.relay == i) {
                self.pending.push(Pending {
                    relay: i,
                    crossed_at: self.t,
                    fires_at: self.t + relay.delay,
                });
            }
            self.holding[i] = now;
        }
        // A relay whose condition stops holding **resets and forgets**. That is the difference
        // between a relay and a stopwatch, and it is what makes a fault cleared in time not trip
        // anything.
        let holding = &self.holding;
        self.pending.retain(|p| holding[p.relay]);
    }

    /// Anything whose delay has elapsed acts now.
    fn fire_relays(&mut self) -> Result<(), DynamicsStatus> {
        let now = self.t + self.eps;
        let (due, waiting): (Vec<Pending>, Vec<Pending>) = std::mem::take(&mut self.pending)
            .into_iter()
            .partition(|p| p.fires_at <= now);
        self.pending = waiting;
        for p in due {
            let relay = &self.opts.relays[p.relay];
            let (id, action, repeating) = (relay.id.clone(), relay.action, relay.repeating);
            match apply(self.system.borrow_mut(), action) {
                Ok(()) => {
                    self.resettle()?;
                    self.relay_actions.push(RelayAction {
                        id,
                        crossed_at: p.crossed_at,
                        fired_at: self.t,
                        action,
                    });
                    self.damping_left = self.opts.damping_steps;
                }
                Err(error) => self.warnings.push(DynamicsWarning::Skipped {
                    time: self.t,
                    error,
                }),
            }
            if !repeating {
                self.spent[p.relay] = true;
            }
        }
        Ok(())
    }
}

/// Solves the algebraic constraint alone, holding every differential state
/// fixed, and stores the result.
///
/// The same operation an event performs, exposed for a caller that has written
/// through [`DynamicSystem::state_mut`](super::DynamicSystem::state_mut) and
/// needs the network brought back into agreement with the new state.
pub fn solve_algebraic(
    system: &mut DynamicSystem,
    backend: LuBackend,
    tol: f64,
    max_newton: usize,
) -> StepOutcome {
    let mut solver = SparseLu::new(backend);
    let mut ws = Workspace::new(system);
    let x_prev = system.x0.clone();
    let mut x = system.x0.clone();
    let mut v = system.v0.clone();
    let zero = vec![0.0; x.len()];

    let outcome = newton(
        system,
        &mut solver,
        &mut ws,
        &x_prev,
        &zero,
        &mut x,
        &mut v,
        0.0,
        0.0,
        true,
        tol,
        max_newton,
    );
    if matches!(outcome, StepOutcome::Converged { .. }) {
        system.x0 = x;
        system.v0 = v;
    }
    outcome
}
