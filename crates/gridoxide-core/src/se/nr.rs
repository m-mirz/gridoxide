//! Weighted-least-squares state estimation by Gauss-Newton.
//!
//! Minimizes `J(x) = ½·(z − h(x))ᵀ W (z − h(x))` by repeatedly solving the
//! normal equations
//!
//! ```text
//! G Δx = HᵀW r,      G = HᵀWH,      r = z − h(x)
//! ```
//!
//! and applying `Δx` to the state. `G` is square and symmetric, so every
//! [`LinearSolver`](gridoxide_sparse::sparse::LinearSolver) backend gridoxide already has
//! for power flow works here unchanged — see [`super::jacobian`] for why that
//! shaped the whole design.
//!
//! # How this differs from the power-flow Newton loop
//!
//! `solver::newton_raphson_cached` drives a *mismatch* to zero: there is an
//! exact solution and it converges onto it. Gauss-Newton has no such target —
//! the measurements are inconsistent by construction, so `r` stays nonzero at
//! the optimum. Convergence is therefore tested on the size of the *step*,
//! not the residual. A converged estimate with a large `J(x)` is not a failure
//! to converge; it means the measurements disagree with each other, which is
//! what bad-data detection is for.

use crate::network::Bus;
use crate::powerflow::solver::JacobianBackend;
use crate::se::measurement::Measurement;
use gridoxide_sparse::lu::SparseLu;

use super::constraints::Constraints;
use super::jacobian::{StateLayout, gain_and_rhs, mask_untouched, measurement_jacobian_with};
use super::{MeasurementModel, SeNetwork, measurement_functions_with};

/// How the estimate finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeStatus {
    /// The step fell below the tolerance.
    Converged,
    /// `max_iter` was reached with the step still above tolerance.
    MaxIterations,
    /// The gain matrix could not be factorized. With WLS this usually means the
    /// system is unobservable — too few independent measurements to pin down
    /// every state variable — rather than a numerical accident.
    ///
    /// [`observability::analyze`](super::observability::analyze) turns this into
    /// a diagnosis, naming the buses and quantities the measurements leave
    /// undetermined. It is not run automatically because it densifies the gain
    /// matrix, which is affordable for a deliberate analysis pass and not for
    /// every solve.
    Singular,
}

/// Which algorithm to estimate with.
///
/// Both minimize the same weighted-least-squares objective and, on a
/// well-conditioned problem, reach the same state — power-grid-model's fixtures
/// accept either method against one expected answer, and gridoxide's tests
/// check that they agree.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SeMethod {
    /// Gauss-Newton on the nonlinear problem. Slower per iteration — a fresh
    /// Jacobian and factorization each time — and the more accurate of the two.
    #[default]
    NewtonRaphson,
    /// Linearize the measurements into currents, factorize once, iterate on the
    /// right-hand side alone. Faster, at the cost of the approximations
    /// [`super::iterative`] documents.
    IterativeLinear,
}

/// Options for a single estimate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeOptions {
    /// Convergence threshold on the largest element of `Δx`.
    pub tol: f64,
    pub max_iter: usize,
    pub backend: JacobianBackend,
    /// Which algorithm to use. The backend applies only to
    /// [`SeMethod::NewtonRaphson`]; the iterative-linear method solves a
    /// complex system and has a single path.
    pub method: SeMethod,
}

impl Default for SeOptions {
    fn default() -> Self {
        Self {
            tol: 1e-8,
            max_iter: 20,
            backend: JacobianBackend::default(),
            method: SeMethod::default(),
        }
    }
}

/// The outcome of an estimate.
#[derive(Clone, Debug)]
pub struct SeReport {
    pub status: SeStatus,
    pub iterations: usize,
    /// `J(x) = ½·rᵀWr` at the final state — the quantity being minimized, and
    /// the statistic bad-data detection's chi-squared test is built on.
    pub objective: f64,
    /// Largest `Δx` element of the final step, for diagnosing a run that hit
    /// `max_iter`.
    pub last_step: f64,
    /// Final residuals `z − h(x)`, one per measurement in input order.
    pub residuals: Vec<f64>,
    /// Buses whose magnitude or angle no measurement constrains at all.
    ///
    /// These are held at their starting value rather than estimated — an
    /// unknown nothing observes cannot be recovered, and moving it would be
    /// inventing information. In practice they are usually the virtual slack
    /// buses gridoxide synthesizes per source: power-grid-model has no such bus
    /// in its state space, so a network it considers fully observable can still
    /// leave gridoxide with surplus unknowns whenever the source's own power is
    /// unmeasured.
    ///
    /// This is *structural* detection only — an all-zero column. A column that
    /// is nonzero but linearly dependent on others is just as unobservable and
    /// is not caught here; that is numerical observability analysis.
    pub unconstrained: Vec<usize>,
}

/// A starting state: every magnitude at 1 p.u. and every angle at zero, with
/// voltage-magnitude measurements applied where they exist.
///
/// The flat start is the standard choice, and seeding it with the voltage
/// measurements costs nothing and starts the buses that *are* measured much
/// closer to their answer. power-grid-model does the same
/// (`se-algorithms.md`'s initialization step).
///
/// Note this leaves every angle at zero, which is wrong by 30° per `clock` step
/// across a phase-shifting transformer — see [`linear_start`], which is the
/// better default wherever a [`SeNetwork`] is available.
pub fn flat_start(buses: &mut [Bus], measurements: &[Measurement]) {
    for b in buses.iter_mut() {
        b.voltage_mag = 1.0;
        b.voltage_ang = 0.0;
    }
    apply_measured_magnitudes(buses, measurements);
}

/// The states a network can be started from, before a measurement is read: they depend on the
/// network and its schedule alone, and take two factorizations. [`linear_start`] applies the
/// voltage-magnitude measurements on top and takes the one that fits best.
///
/// Prefer this to [`flat_start`] wherever a [`SeNetwork`] is at hand. A flat
/// start puts every angle at zero, which is a poor description of any network
/// containing a phase-shifting transformer: a `clock` of 11 offsets one side by
/// 30° (0.52 rad) before any load flows at all. Gauss-Newton started half a
/// radian away from the answer does not merely take longer — on
/// `three_winding_transformer` it converges to a *different* stationary point,
/// reporting an objective of 2.4e2 where the true optimum is 4e-11, with the
/// source node at 0.21 p.u. against its own sensor reading of 1.00.
///
/// [`linear_initial_guess`](crate::network::linear_initial_guess) is the fix
/// gridoxide already had: it solves the linear network with loads as constant
/// admittances, so each transformer's complex tap ratio propagates its phase
/// shift exactly. On a state-estimation document, where `p_specified` is
/// normally unset, it degenerates to a no-load solve — which still carries every
/// phase shift, which is the part that matters here. It is also safe by
/// construction: a singular linear system leaves the flat state untouched rather
/// than failing.
///
/// Where nothing shifts a phase it can be worse than flat, so the flat state
/// (sources kept, see below) is a candidate too, and each is tried with and
/// without the measured magnitudes applied. The start is the candidate with
/// the lowest objective among those with a plausible voltage profile.
///
/// power-grid-model reaches the same place differently, carrying a per-bus
/// `phase_shift` in its math topology and initializing its voltages with it.
#[derive(Clone)]
pub struct StartStates {
    linear: Vec<Bus>,
    dc: Vec<Bus>,
    flat: Vec<Bus>,
}

impl StartStates {
    pub fn new(buses: &[Bus], net: &SeNetwork) -> Self {
        // Reset the *unknowns* only. `linear_initial_guess` solves for the PQ buses
        // while reading every other bus's voltage as a fixed boundary condition, so
        // flattening those first would be discarding the very thing it solves
        // against.
        //
        // It matters twice over. A source's `u_ref` is not generally 1 p.u., and
        // flattening it degrades the guess by exactly that offset. And in the phase
        // domain it is fatal rather than merely lossy: a virtual slack bus carries
        // its phase's own 0/−120/+120 angle, which is the *only* thing distinguishing
        // the three phases before any load flows. Flatten it and the guess comes back
        // with all three phases at one angle — a balanced-collapsed state that
        // Gauss-Newton does not recover from, and which looks like a modelling bug
        // rather than a starting one.
        let mut flat = buses.to_vec();
        for b in flat.iter_mut() {
            if !matches!(b.bus_type, crate::network::BusType::Slack) {
                b.voltage_mag = 1.0;
                b.voltage_ang = 0.0;
            }
        }
        let mut linear = flat.clone();
        crate::network::linear_initial_guess(&mut linear, &net.ybus);

        // Where neither is plausible and the flat state is far, the DC state is a
        // third: the schedule's angles over the Y-bus's susceptances, at 1 p.u.
        // It is always plausible, and on the part of case9241pegase that a scarce
        // set determines Gauss-Newton converges from it in six steps, where from
        // the flat state, 30° away, it stalls.
        let mut dc = flat.clone();
        dc_angles(&mut dc, net);
        Self { linear, dc, flat }
    }

    /// The plausible starting states, best fit first: the linear solve, the DC
    /// state and the flat one, each with and without the measured magnitudes.
    /// `model` is the measurements' own.
    fn ranked(
        &self,
        net: &SeNetwork,
        measurements: &[Measurement],
        model: &MeasurementModel,
    ) -> Vec<Vec<Bus>> {
        // The linear solve is the right start where transformers shift phases and
        // can be a poor one elsewhere: on case118 (MATPOWER's, through the PGM
        // converter, whose loads carry their power-flow `p_specified`) it starts
        // Gauss-Newton at |V| = 0.67 p.u., from where it diverges on a noisy
        // measurement set it solves in five steps from flat.
        //
        // Measured magnitudes can spoil a start too. Where only some buses are
        // metered (generators, on a SCADA-like set), each metered bus sits at its
        // reading beside unmetered neighbours, and across a small or negative
        // impedance that is a large reactive flow: case3120sp's noisy set diverges
        // from the flat state with them and converges in five steps without.
        //
        // So each of the two is a candidate with and without them, and the start
        // is whichever plausible one the measurements fit best, for the price of
        // evaluating `h` four times. Plausible means every energized magnitude
        // within `PLAUSIBLE_MAGNITUDE`: the objective alone favours a collapsed
        // profile, whose small powers fit injection readings well. case9241pegase's
        // linear solve puts 8,872 buses below 0.5 p.u. (some at 0.02) and has the
        // lowest objective of the four, and Gauss-Newton crawls from it with steps
        // in the hundreds. The flat state is always a candidate.
        let [linear, dc, flat] = [&self.linear, &self.dc, &self.flat].map(Vec::clone);
        let mut measured = [linear.clone(), dc.clone(), flat.clone()];
        for candidate in &mut measured {
            apply_measured_magnitudes(candidate, measurements);
        }
        let [linear_measured, dc_measured, flat_measured] = measured;
        let candidates = [
            linear_measured,
            linear,
            dc_measured,
            dc,
            flat_measured,
            flat,
        ];
        let last = candidates.len() - 1;
        let mut ranked: Vec<(f64, Vec<Bus>)> = Vec::new();
        for (k, mut candidate) in candidates.into_iter().enumerate() {
            // A de-energized bus is reported at exactly zero, which is both
            // power-grid-model's convention for `energized: 0` and what
            // `network::mark_unreferenced_islands` already does on the power-flow
            // side. Nothing determines these buses, so `mask_untouched` pins them
            // wherever the start leaves them — which makes the start the answer,
            // and zero the only defensible one.
            for (b, &live) in candidate.iter_mut().zip(&net.energized) {
                if !live {
                    b.voltage_mag = 0.0;
                    b.voltage_ang = 0.0;
                }
            }
            let plausible = candidate
                .iter()
                .zip(&net.energized)
                .all(|(b, &live)| !live || PLAUSIBLE_MAGNITUDE.contains(&b.voltage_mag));
            if !plausible && k != last {
                continue;
            }
            let same = |other: &Vec<Bus>| {
                other
                    .iter()
                    .zip(&candidate)
                    .all(|(a, b)| a.voltage_mag == b.voltage_mag && a.voltage_ang == b.voltage_ang)
            };
            if ranked.iter().any(|(_, c)| same(c)) {
                continue;
            }
            let h = measurement_functions_with(measurements, &candidate, model);
            let residuals: Vec<f64> = measurements
                .iter()
                .zip(&h)
                .map(|(m, &hi)| m.value - hi)
                .collect();
            // A NaN objective ranks last.
            let j = objective(measurements, &residuals);
            ranked.push((if j.is_nan() { f64::INFINITY } else { j }, candidate));
        }
        // Stable: an earlier candidate keeps a tie.
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        ranked.into_iter().map(|(_, c)| c).collect()
    }
}

/// The plausible starting states, best fit first: see [`StartStates`].
pub fn starts(buses: &[Bus], net: &SeNetwork, measurements: &[Measurement]) -> Vec<Vec<Bus>> {
    let model = MeasurementModel::new(measurements, net);
    StartStates::new(buses, net).ranked(net, measurements, &model)
}

/// Sets `buses` to the best start [`starts`] finds: the plausible candidate the
/// measurements fit best.
pub fn linear_start(buses: &mut [Bus], net: &SeNetwork, measurements: &[Measurement]) {
    let start = starts(buses, net, measurements)
        .into_iter()
        .next()
        .expect("the flat state is always a candidate");
    for (b, s) in buses.iter_mut().zip(start) {
        b.voltage_mag = s.voltage_mag;
        b.voltage_ang = s.voltage_ang;
    }
}

/// [`estimate`] from each of [`starts`] in turn until one converges: the
/// candidate the measurements fit best is not always one Gauss-Newton
/// converges from. On the part of case9241pegase a scarce set determines, the
/// linear solve fits best and stalls, and the DC state converges. Where none
/// converges, the run that ended with the lowest objective. Costs nothing
/// where the first start converges.
pub fn estimate_from_starts(
    measurements: &[Measurement],
    buses: &mut [Bus],
    net: &SeNetwork,
    options: &SeOptions,
) -> SeReport {
    from_starts(starts(buses, net, measurements), buses, |trial| {
        estimate(measurements, trial, net, options)
    })
}

/// Runs `estimate` from each of `starts` until one converges, and leaves the state it, or the best
/// of those that did not, ended in.
fn from_starts(
    starts: Vec<Vec<Bus>>,
    buses: &mut [Bus],
    mut estimate: impl FnMut(&mut [Bus]) -> SeReport,
) -> SeReport {
    let mut best: Option<(SeReport, Vec<Bus>)> = None;
    for mut trial in starts {
        let report = estimate(&mut trial);
        let done = report.status == SeStatus::Converged;
        if done
            || best
                .as_ref()
                .is_none_or(|(b, _)| report.objective < b.objective || b.objective.is_nan())
        {
            best = Some((report, trial));
        }
        if done {
            break;
        }
    }
    let (report, state) = best.expect("the flat state is always a candidate");
    buses.clone_from_slice(&state);
    report
}

/// Angles from the DC power flow of the schedule: `B θ = P`, with `B` the
/// Y-bus's series susceptances, every slack's angle held, and a whisker on the
/// diagonal for an island without one (which then stays near zero). Left as
/// they are if the system cannot be factorized.
fn dc_angles(buses: &mut [Bus], net: &SeNetwork) {
    use crate::network::BusType;
    let n = buses.len();
    let fixed = |i: usize| {
        matches!(buses[i].bus_type, BusType::Slack)
            || !net.energized.get(i).copied().unwrap_or(true)
    };
    let mut triplets = Vec::new();
    let mut rhs: Vec<f64> = buses.iter().map(|b| b.p_spec).collect();
    let mut diagonal = vec![0.0f64; n];
    for i in 0..n {
        if fixed(i) {
            continue;
        }
        for &(j, y) in net.ybus.row(i) {
            if j == i {
                continue;
            }
            let b = -y.im;
            diagonal[i] += b;
            if fixed(j) {
                rhs[i] += b * buses[j].voltage_ang;
            } else {
                triplets.push((i, j, -b));
            }
        }
    }
    let largest = diagonal.iter().fold(1.0f64, |a, &d| a.max(d.abs()));
    for i in 0..n {
        if fixed(i) {
            triplets.push((i, i, 1.0));
            rhs[i] = buses[i].voltage_ang;
        } else {
            triplets.push((i, i, diagonal[i] + 1e-9 * largest));
        }
    }
    let Some(angles) =
        gridoxide_sparse::sparse::RealFactorization::new(n, &triplets).and_then(|f| f.solve(&rhs))
    else {
        return;
    };
    if angles.iter().all(|a| a.is_finite()) {
        for (b, a) in buses.iter_mut().zip(angles) {
            b.voltage_ang = a;
        }
    }
}

/// The magnitudes, per unit, a starting state has to keep every energized bus
/// within to be a candidate in [`linear_start`]; wide enough for any operating
/// state, narrow enough to rule out a collapsed one.
const PLAUSIBLE_MAGNITUDE: std::ops::RangeInclusive<f64> = 0.5..=1.5;

/// Overwrites each bus's magnitude with a directly measured one where it exists.
///
/// Shared by [`flat_start`] and [`linear_start`]. A measured magnitude is
/// usually a better starting value than either produces on its own, but not
/// where only some buses are metered; [`linear_start`] tries both.
fn apply_measured_magnitudes(buses: &mut [Bus], measurements: &[Measurement]) {
    for m in measurements {
        if let (
            crate::se::measurement::MeasurementKind::VoltageMagnitude,
            crate::se::measurement::Target::Bus(bus),
        ) = (m.kind, m.target)
        {
            if m.value.is_finite() && m.value > 0.0 {
                buses[bus].voltage_mag = m.value;
            }
        }
    }
}

fn estimate_with(
    measurements: &[Measurement],
    buses: &mut [Bus],
    net: &SeNetwork,
    layout: &StateLayout,
    constraints: &Constraints,
    model: &MeasurementModel,
    options: &SeOptions,
    lu: &mut SparseLu,
) -> SeReport {
    let mut residuals = Vec::new();
    let mut last_step = f64::INFINITY;
    let mut last_unconstrained = Vec::new();

    for iteration in 1..=options.max_iter {
        let h = measurement_functions_with(measurements, buses, model);
        residuals = measurements
            .iter()
            .zip(&h)
            .map(|(m, &hi)| m.value - hi)
            .collect();

        let rows = measurement_jacobian_with(measurements, buses, layout, model);
        let (mut triplets, rhs, _) = gain_and_rhs(&rows, measurements, &residuals);

        let n = layout.n_unknowns();
        let mut rhs = rhs;
        rhs.resize(n, 0.0);

        // Zero-injection buses enter as hard constraints rather than as
        // heavily-weighted pseudo-measurements; see `se::constraints` for why
        // that matters for conditioning.
        let (c_values, c_rows) = constraints.evaluate(buses, net, layout);

        let mut pinned = vec![false; n];
        for column in mask_untouched(&mut triplets, &mut rhs, &[&rows, &c_rows], n) {
            pinned[column] = true;
        }
        let unconstrained: Vec<usize> = (0..buses.len())
            .filter(|&b| pinned[layout.vmag(b)] || layout.theta(b).is_some_and(|c| pinned[c]))
            .collect();

        let (triplets, rhs) = super::constraints::augment(triplets, rhs, n, &c_values, &c_rows);
        let n_aug = n + constraints.len();

        // The gain matrix's sparsity pattern is fixed for a topology and a
        // measurement set, so the symbolic factorization is built once and
        // reused across iterations — the same property `PersistentSolver`
        // relies on for power flow.
        if !lu.is_analyzed() && !lu.analyze(n_aug, &triplets) {
            return SeReport {
                status: SeStatus::Singular,
                iterations: iteration,
                objective: objective(measurements, &residuals),
                last_step,
                residuals,
                unconstrained,
            };
        }
        let Some(mut dx) = lu.factor_and_solve(&triplets, &rhs) else {
            return SeReport {
                status: SeStatus::Singular,
                iterations: iteration,
                objective: objective(measurements, &residuals),
                last_step,
                residuals,
                unconstrained,
            };
        };

        // A long step is checked before it is taken: Gauss-Newton's full step
        // overshoots where the measurements determine a direction only weakly,
        // as on an observable part of a scarcely measured case300, which
        // from the start every full set converges from runs off to |V| in the
        // tens of thousands. The step is halved while the merit, the objective
        // plus the constraints' violation, grows; where no shorter step helps,
        // the gain matrix is damped, Levenberg-Marquardt's way, until one
        // does. Short steps, the whole of a well-measured run's quadratic
        // phase, are taken unchecked.
        let mut full = dx[..n].iter().fold(0.0f64, |a, &b| a.max(b.abs()));
        let alpha = if full > LONG_STEP {
            let merit_now = merit(measurements, &residuals, &c_values);
            let start: Vec<(f64, f64)> = buses
                .iter()
                .map(|b| (b.voltage_ang, b.voltage_mag))
                .collect();
            let merit_at = |buses: &mut [Bus], dx: &[f64], alpha: f64| {
                step(buses, &start, layout, dx, alpha);
                let h = measurement_functions_with(measurements, buses, model);
                let r: Vec<f64> = measurements
                    .iter()
                    .zip(&h)
                    .map(|(m, &hi)| m.value - hi)
                    .collect();
                let (c, _) = constraints.evaluate(buses, net, layout);
                merit(measurements, &r, &c)
            };
            let mut accepted = None;
            let mut alpha = 1.0;
            for _ in 0..=HALVINGS {
                if merit_at(buses, &dx, alpha) < merit_now {
                    accepted = Some(alpha);
                    break;
                }
                alpha /= 2.0;
            }
            if accepted.is_none() {
                // G + μ·diag(G), added to the diagonal entries the pattern
                // already has (the first of each unknown's column), since the
                // factorization's pattern is fixed.
                let mut first = vec![usize::MAX; n];
                let mut diagonal = vec![0.0f64; n];
                for (k, &(i, j, v)) in triplets.iter().enumerate() {
                    if i == j && i < n {
                        diagonal[i] += v;
                        if first[i] == usize::MAX {
                            first[i] = k;
                        }
                    }
                }
                let mut mu = DAMPING_START;
                while mu <= DAMPING_END {
                    let mut damped = triplets.clone();
                    for c in 0..n {
                        if first[c] != usize::MAX {
                            damped[first[c]].2 += mu * diagonal[c].abs();
                        }
                    }
                    if let Some(d) = lu.factor_and_solve(&damped, &rhs)
                        && merit_at(buses, &d, 1.0) < merit_now
                    {
                        full = d[..n].iter().fold(0.0f64, |a, &b| a.max(b.abs()));
                        dx = d;
                        accepted = Some(1.0);
                        break;
                    }
                    mu *= 10.0;
                }
            }
            // Nothing helps: the full step, as without the check.
            let alpha = accepted.unwrap_or(1.0);
            step(buses, &start, layout, &dx, alpha);
            alpha
        } else {
            for bus in 0..layout.n_buses {
                if let Some(col) = layout.theta(bus) {
                    buses[bus].voltage_ang += dx[col];
                }
                buses[bus].voltage_mag += dx[layout.vmag(bus)];
            }
            1.0
        };

        last_unconstrained = unconstrained.clone();
        // Only the leading `n` entries are the state step; the tail holds the
        // Lagrange multipliers, which say how hard each constraint is pulling
        // and must not be mistaken for a lack of convergence.
        last_step = alpha * full;
        if last_step < options.tol {
            // Recompute residuals at the state actually returned, so the
            // reported objective describes the answer rather than the
            // second-to-last iterate.
            let h = measurement_functions_with(measurements, buses, model);
            let residuals: Vec<f64> = measurements
                .iter()
                .zip(&h)
                .map(|(m, &hi)| m.value - hi)
                .collect();
            return SeReport {
                status: SeStatus::Converged,
                iterations: iteration,
                objective: objective(measurements, &residuals),
                last_step,
                residuals,
                unconstrained,
            };
        }
    }

    SeReport {
        status: SeStatus::MaxIterations,
        iterations: options.max_iter,
        objective: objective(measurements, &residuals),
        last_step,
        residuals,
        unconstrained: last_unconstrained,
    }
}

/// The largest state change, per unit or radian, taken without checking that
/// it helps: about 3°, or 5 % of a magnitude.
const LONG_STEP: f64 = 0.05;

/// How many times a long step may be halved.
const HALVINGS: usize = 10;

/// The damping tried where halving does not help, relative to each unknown's
/// own diagonal, a decade at a time.
const DAMPING_START: f64 = 1e-3;
const DAMPING_END: f64 = 1e3;

/// Weight of a constraint's violation in the merit, as if it were measured to
/// within 1e-4 per unit.
const CONSTRAINT_WEIGHT: f64 = 1e8;

/// `x = x₀ + α·Δx`, from the state `start` (angle, magnitude per bus).
fn step(buses: &mut [Bus], start: &[(f64, f64)], layout: &StateLayout, dx: &[f64], alpha: f64) {
    for bus in 0..layout.n_buses {
        let (angle, magnitude) = start[bus];
        buses[bus].voltage_ang = match layout.theta(bus) {
            Some(col) => angle + alpha * dx[col],
            None => angle,
        };
        buses[bus].voltage_mag = magnitude + alpha * dx[layout.vmag(bus)];
    }
}

/// The objective plus the constraints' violation: what a step has to reduce.
fn merit(measurements: &[Measurement], residuals: &[f64], constraints: &[f64]) -> f64 {
    objective(measurements, residuals)
        + CONSTRAINT_WEIGHT * constraints.iter().map(|c| c * c).sum::<f64>()
}

/// `J(x) = ½·rᵀWr`, skipping zero-weight (infinite-sigma) rows.
fn objective(measurements: &[Measurement], residuals: &[f64]) -> f64 {
    measurements
        .iter()
        .zip(residuals)
        .filter(|(m, _)| m.weight().is_finite() && m.weight() != 0.0)
        .map(|(m, &r)| m.weight() * r * r)
        .sum::<f64>()
        / 2.0
}

/// A reusable estimator that keeps its factorization between solves.
///
/// [`estimate`] is the one-shot entry point: it builds the state layout, the
/// constraint set and the solver's symbolic factorization, uses them once, and
/// throws all three away. For a single estimate that is the whole cost of doing
/// business; for a sequence of them — a time series, a scenario sweep, a live
/// feed refreshing the same telemetry — it is repeated work, and measurably so.
/// Power flow solved the identical problem with
/// [`PersistentSolver`](crate::powerflow::solver::PersistentSolver); this is its
/// counterpart.
///
/// # When a cached factorization stays valid
///
/// Four things are cached — the state layout, the constraint set, each
/// measurement's resolved [`MeasurementModel`], and one
/// symbolic factorization — and all four hold under the same condition, which is
/// what makes it one condition to state rather than four.
///
/// The gain matrix's sparsity pattern depends on the topology *and* on the
/// measurement set's structure — which quantities are measured where — but not
/// on their values. So this stays valid while:
///
/// - the network is unchanged, and
/// - the same measurements exist, on the same targets, in the same order.
///
/// New readings on the existing sensors are the case this is built for and need
/// no reset. Sigmas may change too: a weight scales `G`'s values, never its
/// pattern. Adding, removing or reordering a measurement does invalidate it, as
/// does anything that changes whether an angle is measured at all — that flips
/// whether a reference is pinned, and with it the number of unknowns. Call
/// [`reset`](Self::reset) then.
///
/// Nothing here detects a stale cache. The same is true of `PersistentSolver`,
/// and for the same reason: the check would cost as much as the work it saves.
pub struct PersistentEstimator {
    options: SeOptions,
    layout: Option<StateLayout>,
    constraints: Option<Constraints>,
    /// Each measurement's target resolved to a current functional, valid under
    /// exactly this struct's own stated condition.
    model: Option<MeasurementModel>,
    lu: SparseLu,
}

impl PersistentEstimator {
    pub fn new(options: SeOptions) -> Self {
        let lu = SparseLu::new(options.backend.lu_backend());
        Self {
            options,
            layout: None,
            constraints: None,
            model: None,
            lu,
        }
    }

    /// Discards every cached artifact. Call after changing the network or the
    /// structure of the measurement set.
    pub fn reset(&mut self) {
        self.layout = None;
        self.constraints = None;
        self.model = None;
        self.lu.reset();
    }

    /// [`estimate_from_starts`], reusing whatever this estimator already holds, with the network's
    /// `states` made before.
    ///
    /// A kept factorization has the pivots of other values. Whether an estimate converges must not
    /// depend on them, so a start it does not converge from is tried again without.
    pub fn estimate_from_starts(
        &mut self,
        measurements: &[Measurement],
        buses: &mut [Bus],
        net: &SeNetwork,
        states: &StartStates,
    ) -> SeReport {
        let model = (self.model).get_or_insert_with(|| MeasurementModel::new(measurements, net));
        let starts = states.ranked(net, measurements, model);
        from_starts(starts, buses, |trial| {
            let start = self.lu.is_analyzed().then(|| trial.to_vec());
            let mut report = self.estimate(measurements, trial, net);
            if let Some(start) = start.filter(|_| report.status != SeStatus::Converged) {
                self.lu.reset();
                trial.clone_from_slice(&start);
                report = self.estimate(measurements, trial, net);
            }
            if report.status != SeStatus::Converged {
                self.lu.reset();
            }
            report
        })
    }

    /// Estimates, reusing whatever this estimator already holds.
    ///
    /// The iterative-linear method has nothing to reuse *between* calls — it
    /// factorizes once per call already, and its matrix depends on the starting
    /// magnitudes, which move — so it delegates to the one-shot path. The
    /// saving here is Newton-Raphson's, which is also the slower method and so
    /// the one that wanted it.
    pub fn estimate(
        &mut self,
        measurements: &[Measurement],
        buses: &mut [Bus],
        net: &SeNetwork,
    ) -> SeReport {
        if self.options.method == SeMethod::IterativeLinear {
            return super::iterative::estimate(measurements, buses, net, &self.options);
        }

        if self.layout.is_none() {
            self.layout = Some(StateLayout::new(buses, measurements, net));
        }
        if self.constraints.is_none() {
            self.constraints = Some(Constraints::new(net));
        }
        if self.model.is_none() {
            self.model = Some(MeasurementModel::new(measurements, net));
        }
        let layout = self.layout.as_ref().expect("just populated");
        let constraints = self.constraints.as_ref().expect("just populated");
        let model = self.model.as_ref().expect("just populated");

        estimate_with(
            measurements,
            buses,
            net,
            layout,
            constraints,
            model,
            &self.options,
            &mut self.lu,
        )
    }
}

/// Runs weighted-least-squares state estimation, updating `buses` in place.
///
/// `buses` supplies the starting state; use [`flat_start`] for the standard
/// one. The estimate covers every bus, including the virtual slack buses
/// gridoxide synthesizes for sources — in state estimation a source's voltage
/// is an unknown like any other, not a boundary condition.
pub fn estimate(
    measurements: &[Measurement],
    buses: &mut [Bus],
    net: &SeNetwork,
    options: &SeOptions,
) -> SeReport {
    if options.method == SeMethod::IterativeLinear {
        return super::iterative::estimate(measurements, buses, net, options);
    }
    let layout = StateLayout::new(buses, measurements, net);
    let constraints = Constraints::new(net);
    let model = MeasurementModel::new(measurements, net);
    estimate_with(
        measurements,
        buses,
        net,
        &layout,
        &constraints,
        &model,
        options,
        &mut SparseLu::new(options.backend.lu_backend()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::se::measurement::{MeasurementKind, Target};
    use crate::se::measurement_functions;

    fn m(kind: MeasurementKind, target: Target, value: f64, sigma: f64) -> Measurement {
        Measurement {
            kind,
            target,
            value,
            sigma,
        }
    }

    /// With enough consistent measurements, the estimate should reproduce the
    /// state they were generated from.
    ///
    /// The measurements here are *exact* readings taken from a known state, so
    /// a correct estimator has to drive the residuals to zero — which makes
    /// this a test of the whole loop (h, H, gain assembly, update) rather than
    /// of any one piece.
    #[test]
    fn recovers_the_state_its_measurements_came_from() {
        let (net, truth) = crate::se::tests::two_bus_net();
        let layout = StateLayout::new(&truth, &[], &net);

        // Read every quantity off the true state, noise-free.
        let h_targets = vec![
            (MeasurementKind::VoltageMagnitude, Target::Bus(0)),
            (MeasurementKind::VoltageMagnitude, Target::Bus(1)),
            (MeasurementKind::ActivePower, Target::Bus(1)),
            (MeasurementKind::ReactivePower, Target::Bus(1)),
            (
                MeasurementKind::ActivePower,
                Target::BranchTerminal {
                    branch: 0,
                    terminal: crate::network::branch_flow::Terminal::From,
                },
            ),
            (
                MeasurementKind::ReactivePower,
                Target::BranchTerminal {
                    branch: 0,
                    terminal: crate::network::branch_flow::Terminal::From,
                },
            ),
        ];
        let probe: Vec<Measurement> = h_targets
            .iter()
            .map(|&(kind, target)| m(kind, target, 0.0, 1.0))
            .collect();
        let exact = measurement_functions(&probe, &truth, &net);
        let measurements: Vec<Measurement> = probe
            .iter()
            .zip(&exact)
            .map(|(p, &v)| Measurement { value: v, ..*p })
            .collect();

        let mut buses = truth.clone();
        flat_start(&mut buses, &measurements);
        let report = estimate(&measurements, &mut buses, &net, &SeOptions::default());

        assert_eq!(report.status, SeStatus::Converged, "report={report:?}");
        assert!(report.objective < 1e-16, "objective={}", report.objective);
        for (i, (got, want)) in buses.iter().zip(&truth).enumerate() {
            assert!(
                (got.voltage_mag - want.voltage_mag).abs() < 1e-8,
                "bus {i} magnitude: {} vs {}",
                got.voltage_mag,
                want.voltage_mag
            );
            // Angles are only determined up to the reference, which is pinned.
            let reference = layout
                .angle_ref
                .expect("no angle measurements here, so one is pinned");
            let d_ang = (got.voltage_ang - want.voltage_ang)
                - (buses[reference].voltage_ang - truth[reference].voltage_ang);
            assert!(d_ang.abs() < 1e-8, "bus {i} angle off by {d_ang}");
        }
    }

    /// Measurements that leave state variables untouched do not sink the whole
    /// estimate: the unobservable unknowns are pinned and named, and the rest
    /// is solved.
    ///
    /// A single voltage magnitude cannot determine four unknowns, and the naive
    /// result is a singular gain matrix. Reporting that as an outright failure
    /// would be needlessly destructive — the one thing that *is* measured is
    /// perfectly well determined — so the untouched columns are masked out and
    /// listed in `unconstrained` instead. Note this is structural detection
    /// only; a column that is present but linearly dependent still surfaces as
    /// [`SeStatus::Singular`], which numerical observability analysis diagnoses.
    #[test]
    fn unobservable_unknowns_are_pinned_and_reported() {
        let (net, truth) = crate::se::tests::two_bus_net();
        let measurements = vec![m(
            MeasurementKind::VoltageMagnitude,
            Target::Bus(0),
            1.03,
            0.01,
        )];
        let mut buses = truth.clone();
        flat_start(&mut buses, &measurements);
        let report = estimate(&measurements, &mut buses, &net, &SeOptions::default());

        assert_eq!(report.status, SeStatus::Converged, "report={report:?}");
        // Three of the four unknowns are untouched: the other bus's magnitude
        // and both angles bar the pinned reference.
        assert!(
            !report.unconstrained.is_empty(),
            "a single measurement cannot constrain the whole state: {report:?}"
        );
        // The measured quantity is still recovered exactly.
        assert!(
            (buses[0].voltage_mag - 1.03).abs() < 1e-9,
            "got {}",
            buses[0].voltage_mag
        );
        // And the unconstrained ones kept their starting value rather than
        // drifting somewhere arbitrary.
        assert!(
            (buses[1].voltage_mag - 1.0).abs() < 1e-12,
            "got {}",
            buses[1].voltage_mag
        );
    }

    /// A reused estimator must produce exactly what a fresh one does.
    ///
    /// The whole premise of caching is that the second solve is the same
    /// computation with less setup, so anything else is a bug rather than a
    /// tradeoff. Checked bit-for-bit, not approximately.
    #[test]
    fn reuse_reproduces_a_fresh_estimate_exactly() {
        let (net, truth) = crate::se::tests::two_bus_net();
        let probe = vec![
            m(MeasurementKind::VoltageMagnitude, Target::Bus(0), 0.0, 0.01),
            m(MeasurementKind::VoltageMagnitude, Target::Bus(1), 0.0, 0.01),
            m(MeasurementKind::ActivePower, Target::Bus(1), 0.0, 0.01),
            m(MeasurementKind::ReactivePower, Target::Bus(1), 0.0, 0.01),
        ];
        let exact = measurement_functions(&probe, &truth, &net);
        let measurements: Vec<Measurement> = probe
            .iter()
            .zip(&exact)
            .map(|(p, &v)| Measurement { value: v, ..*p })
            .collect();

        let mut fresh = truth.clone();
        flat_start(&mut fresh, &measurements);
        let one_shot = estimate(&measurements, &mut fresh, &net, &SeOptions::default());

        let mut persistent = PersistentEstimator::new(SeOptions::default());
        let mut reused = Vec::new();
        for _ in 0..3 {
            let mut buses = truth.clone();
            flat_start(&mut buses, &measurements);
            let report = persistent.estimate(&measurements, &mut buses, &net);
            reused.push((report, buses));
        }

        for (i, (report, buses)) in reused.iter().enumerate() {
            assert_eq!(report.status, one_shot.status, "solve {i} status");
            assert_eq!(
                report.iterations, one_shot.iterations,
                "solve {i} iterations"
            );
            for (bus, (got, want)) in buses.iter().zip(&fresh).enumerate() {
                assert_eq!(
                    got.voltage_mag, want.voltage_mag,
                    "solve {i} bus {bus}: reuse changed the answer"
                );
                assert_eq!(
                    got.voltage_ang, want.voltage_ang,
                    "solve {i} bus {bus} angle"
                );
            }
        }
    }

    /// New readings on the same sensors are the case the cache is built for:
    /// values may move freely, only the *structure* has to hold still.
    #[test]
    fn reuse_tracks_changed_measurement_values() {
        let (net, truth) = crate::se::tests::two_bus_net();
        let probe = vec![
            m(MeasurementKind::VoltageMagnitude, Target::Bus(0), 0.0, 0.01),
            m(MeasurementKind::VoltageMagnitude, Target::Bus(1), 0.0, 0.01),
            m(MeasurementKind::ActivePower, Target::Bus(1), 0.0, 0.01),
            m(MeasurementKind::ReactivePower, Target::Bus(1), 0.0, 0.01),
        ];
        let exact = measurement_functions(&probe, &truth, &net);
        let first: Vec<Measurement> = probe
            .iter()
            .zip(&exact)
            .map(|(p, &v)| Measurement { value: v, ..*p })
            .collect();
        // A different operating point, same sensors.
        let second: Vec<Measurement> = first
            .iter()
            .map(|m| Measurement {
                value: m.value * 0.98,
                ..*m
            })
            .collect();

        let mut persistent = PersistentEstimator::new(SeOptions::default());
        let mut a = truth.clone();
        flat_start(&mut a, &first);
        persistent.estimate(&first, &mut a, &net);

        let mut b = truth.clone();
        flat_start(&mut b, &second);
        persistent.estimate(&second, &mut b, &net);

        // Against a fresh estimator on the second set.
        let mut reference = truth.clone();
        flat_start(&mut reference, &second);
        estimate(&second, &mut reference, &net, &SeOptions::default());

        for (bus, (got, want)) in b.iter().zip(&reference).enumerate() {
            assert!(
                (got.voltage_mag - want.voltage_mag).abs() < 1e-12,
                "bus {bus}: cached run gave {} against {}",
                got.voltage_mag,
                want.voltage_mag
            );
        }
        assert!(
            (a[1].voltage_mag - b[1].voltage_mag).abs() > 1e-6,
            "the two measurement sets should give visibly different answers, \
             or this test proves nothing"
        );
    }

    /// A noisy measurement set still converges; the leftover objective is the
    /// disagreement, not a convergence failure. Asserting both is what
    /// distinguishes "converged with imperfect data" from "did not converge".
    #[test]
    fn converges_with_inconsistent_measurements() {
        let (net, truth) = crate::se::tests::two_bus_net();
        let probe = vec![
            m(MeasurementKind::VoltageMagnitude, Target::Bus(0), 0.0, 0.01),
            m(MeasurementKind::VoltageMagnitude, Target::Bus(1), 0.0, 0.01),
            m(MeasurementKind::ActivePower, Target::Bus(1), 0.0, 0.01),
            m(MeasurementKind::ReactivePower, Target::Bus(1), 0.0, 0.01),
            m(
                MeasurementKind::ActivePower,
                Target::BranchTerminal {
                    branch: 0,
                    terminal: crate::network::branch_flow::Terminal::From,
                },
                0.0,
                0.01,
            ),
        ];
        let exact = measurement_functions(&probe, &truth, &net);
        // Perturb each reading by a different amount, so no state explains them all.
        let measurements: Vec<Measurement> = probe
            .iter()
            .zip(&exact)
            .enumerate()
            .map(|(i, (p, &v))| Measurement {
                value: v + 0.002 * (i as f64 - 2.0),
                ..*p
            })
            .collect();

        let mut buses = truth.clone();
        flat_start(&mut buses, &measurements);
        let report = estimate(&measurements, &mut buses, &net, &SeOptions::default());

        assert_eq!(report.status, SeStatus::Converged, "report={report:?}");
        assert!(
            report.objective > 0.0,
            "inconsistent data should leave residual disagreement"
        );
        assert!(report.last_step < SeOptions::default().tol);
    }
}
