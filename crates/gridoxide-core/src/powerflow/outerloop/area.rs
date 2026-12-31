//! Area interchange control: holding each control area's net export at its
//! scheduled value.
//!
//! [`DistributedSlack`](super::DistributedSlack) drives one number to one
//! target — the slack's output to its own schedule. Interconnected systems
//! schedule more than that: each control area agrees a **net position** with
//! its neighbours, and the area's generators are dispatched to meet it. An
//! area importing 300 MW when it agreed to import 200 has every tie-line flow
//! around it wrong, for the same reason a single slack absorbing an unscheduled
//! few hundred megawatts does.
//!
//! # The formulation
//!
//! An area's **interchange** is the active power leaving it across its own
//! boundary branches, measured at its own side of each:
//!
//! \\[ X_a = \sum_{b \in \partial a} P_b^{(a\text{-side})} \\]
//!
//! and its mismatch is that against the schedule. The knob is the same one
//! distributed slack uses: the participating generators' `p_spec`.
//!
//! # One area's position is dependent, and it has to be
//!
//! The targets are **not independent**. Each area's side of a tie line is
//! measured at its own terminal, *into* the branch, so both ends of a tie
//! contribute positively and their sum is what the tie dissipates:
//!
//! \\[ \sum_a X_a = +\ell_{\text{tie}} \\]
//!
//! — a quantity nobody knows before the solve. (The sign is easy to get
//! backwards: it is not that one area's export is the other's import, because
//! the loss falls between them and belongs to neither.) Targets that sum to zero, which
//! is what a set of agreed net positions looks like, are therefore unachievable
//! by exactly the tie losses. Counting it out: the knobs are each area's
//! aggregate participant schedule, \\(N\\) of them; the conditions wanted are
//! \\(N\\) interchange targets plus the slack on its own schedule, \\(N+1\\).
//! Over-determined by one, always.
//!
//! So **the area holding the slack is the dependent one**: its own target is
//! not enforced, and its condition is that the slack produces its schedule
//! instead. Every other area's position is met exactly, and the slack's area
//! absorbs the tie losses — which is what a real interconnection does, and what
//! makes one area's position a residual rather than an agreement.
//!
//! The count holds for each island by itself: DC links carry power between
//! islands, but neither angle nor losses, so every island has a slack, and one
//! area that depends. An area with the slack of one island and a part in another
//! balances the first with its generators there.
//! [`AreaInterchangeReport::dependent`] names these areas, and their
//! [`residual`](AreaInterchangeReport::residual) entries report how far their
//! nominal targets were missed, so the number is visible rather than implied.
//!
//! # Deriving the sign, which is the rest of the difficulty
//!
//! For an area that is not the slack's, an export above target means it should
//! generate less, so the mismatch \\(X_a - X_a^{target}\\) is **subtracted**
//! from the participants by weight.
//!
//! For the slack's area, write \\(\delta_s\\) for the slack's excess over its
//! own schedule. Its participants must take that excess up — exactly
//! [`DistributedSlack`](super::DistributedSlack)'s move — so the quantity
//! subtracted is \\(-\delta_s\\).
//!
//! Worth checking the degenerate case, because it is also a test
//! (`area_interchange_with_one_area_is_distributed_slack`): one area covering
//! the whole network *is* the slack's area, so the only condition is
//! \\(-\delta_s\\), and the loop becomes distributed slack exactly. Area
//! interchange **generalizes** it rather than sitting beside it, which is why
//! powsybl-open-loadflow's own `AcAreaInterchangeControlOuterLoop` constructs a
//! `DistributedSlackOuterLoop` as its no-area fallback and why the two must not
//! both be configured.

use crate::network::branch_flow::{Terminal, branch_params, bus_voltages, terminal_flow};
use crate::network::{Bus, BusType};
use crate::network::{effective_injection, power_injections};

use super::{Invalidates, OuterLoop, OuterLoopContext, OuterLoopStatus};

/// Which buses belong to which control area, what each area is scheduled to
/// export, and who adjusts to get there.
#[derive(Clone, Debug)]
pub struct AreaDefinition {
    /// Area index per bus, indexed by [`Bus::idx`]. `None` means the bus is in
    /// no area — its injections are nobody's to schedule, and any branch it
    /// shares with an area counts as that area's boundary.
    pub of_bus: Vec<Option<usize>>,
    /// Scheduled net export per area, per-unit. **Positive is exporting**, the
    /// sign convention ENTSO-E net positions use.
    pub targets: Vec<f64>,
    /// Participation weight per bus. Normalized **within each area**, so only
    /// relative magnitudes matter and raw megawatt headroom can be passed.
    pub factors: Vec<f64>,
    /// Convergence tolerance on an area's remaining mismatch, per-unit.
    pub tolerance: f64,
    /// Cap on outer passes.
    pub max_outer_iter: usize,
}

impl AreaDefinition {
    /// Every generator bus — `Slack` and `PV` — participates equally within its
    /// own area, with every area scheduled for zero net export.
    ///
    /// A zero target is rarely what a real schedule says, but it is the
    /// meaningful default: it asks each area to serve its own load, which is
    /// the reading of "no interchange agreed".
    pub fn uniform(buses: &[Bus], of_bus: Vec<Option<usize>>, n_areas: usize) -> Self {
        let factors = buses
            .iter()
            .map(|b| match b.bus_type {
                BusType::Slack | BusType::PV => 1.0,
                BusType::PQ => 0.0,
            })
            .collect();
        Self {
            of_bus,
            targets: vec![0.0; n_areas],
            factors,
            tolerance: 1e-8,
            max_outer_iter: 30,
        }
    }

    /// Weighted by each bus's own scheduled generation, whatever its bus type.
    ///
    /// # Why this differs from [`uniform`](Self::uniform), and from distributed slack
    ///
    /// [`SlackDistribution::uniform`](super::SlackDistribution::uniform)
    /// participates `Slack` and `PV` buses only, on the grounds that a positive
    /// injection at a `PQ` bus is a fixed schedule rather than a machine under
    /// governor control. That reasoning is about **frequency** response, and it
    /// is right: a machine not on governor control does not pick up imbalance.
    ///
    /// A net position is not frequency response. It is met by **redispatch** —
    /// a scheduling action over the hour — and a generator held at a fixed
    /// active set-point is precisely the machine an operator redispatches.
    /// Excluding it makes whole areas uncontrollable: in
    /// `two_area_case.xiidm`, both of AREA2's generators are
    /// `voltageRegulatorOn="false"` and so arrive as `PQ` buses, leaving that
    /// area with no participant at all under `uniform` and its −400 MW
    /// schedule unreachable.
    ///
    /// So this weights by `p_spec.max(0.0)` at every bus. An area whose
    /// generation is all at fixed set-points is dispatchable; a load bus, with
    /// no positive injection, still is not.
    pub fn by_generation(buses: &[Bus], of_bus: Vec<Option<usize>>, n_areas: usize) -> Self {
        let factors = buses.iter().map(|b| b.p_spec.max(0.0)).collect();
        Self {
            of_bus,
            targets: vec![0.0; n_areas],
            factors,
            tolerance: 1e-8,
            max_outer_iter: 30,
        }
    }

    fn n_areas(&self) -> usize {
        self.targets.len()
    }
}

/// What [`AreaInterchange`] did.
#[derive(Clone, Debug, Default)]
pub struct AreaInterchangeReport {
    /// Per area, its measured net export at exit, per-unit.
    pub interchange: Vec<f64>,
    /// Per area, how far its interchange is from its target at exit. The
    /// entry of a [`dependent`](Self::dependent) area is a *reported* residual
    /// rather than a driven one — see the module docs.
    pub residual: Vec<f64>,
    /// The areas holding an island's slack, whose own targets are not enforced
    /// because each island is over-determined by one. An island whose slack is
    /// in no area has none, in which case nothing drives the slack to its
    /// schedule and [`unbalanced`](Self::unbalanced) says so.
    pub dependent: Vec<usize>,
    /// Per bus, how much its active schedule moved, per-unit.
    pub shift: Vec<f64>,
    pub outer_iterations: usize,
    /// False if the pass cap was hit with an area still off its schedule, or
    /// if an inner solve stopped converging.
    pub converged: bool,
    /// Areas left alone, and why — no participating generator, or a boundary
    /// this network does not have.
    pub unbalanced: Vec<(usize, &'static str)>,
}

/// Drives every area's net export to its scheduled value, and the slack to its
/// own schedule, by moving the participating generators.
///
/// Reports [`Invalidates::Nothing`] for the same reason
/// [`DistributedSlack`](super::DistributedSlack) does: only `p_spec` moves, so
/// bus types, `n_unknowns` and the Jacobian's sparsity pattern all hold, and
/// the solver keeps its symbolic factorization across the whole loop.
///
/// **Do not configure this alongside `DistributedSlack`.** It subsumes it (see
/// the module docs), and running both would move the same schedules twice.
#[derive(Clone, Debug)]
pub struct AreaInterchange {
    areas: AreaDefinition,
    report: AreaInterchangeReport,
    exhausted: bool,
    /// Passes since the loop last settled.
    passes: usize,
    /// What those passes showed. Another loop's changes in between are not an answer to a step.
    response: Option<Response>,
}

/// What is driven to zero, and the buses that do it with their share.
struct Driven {
    weights: Vec<(usize, f64)>,
    off: f64,
}

/// How far each of the driven quantities moves with what the participants feed in, found from the
/// steps taken: Broyden's method.
///
/// A megawatt more in an area is about a megawatt more exported, and that is the first guess. The
/// losses make it more or less, in the neighbours' areas as well, and on a heavily loaded grid by a
/// third and more. Steps that leave it out overshoot, each area answering the others' last one, and
/// settle in dozens of passes or not at all.
#[derive(Clone, Debug, Default)]
struct Response {
    /// By quantity, what each one's participants are to feed in more for it to rise by one.
    inverse: Vec<Vec<f64>>,
    /// The last step, and what was off before it.
    last: Option<(Vec<f64>, Vec<f64>)>,
}

impl Response {
    /// What each quantity's participants are to feed in more, where the quantities are `off`.
    fn step(&mut self, off: Vec<f64>) -> Vec<f64> {
        let n = off.len();
        let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(a, b)| a * b).sum() };
        match self.last.take() {
            Some((step, before)) if step.len() == n => {
                let change: Vec<f64> = off.iter().zip(&before).map(|(a, b)| a - b).collect();
                let expected: Vec<f64> = self.inverse.iter().map(|r| dot(r, &change)).collect();
                let along = dot(&step, &expected);
                // A step that seems to have done next to nothing, or the opposite, says nothing
                // of use.
                if along > 0.1 * dot(&step, &step) {
                    let row: Vec<f64> = (0..n)
                        .map(|j| (0..n).map(|i| step[i] * self.inverse[i][j]).sum())
                        .collect();
                    for i in 0..n {
                        let missed = (step[i] - expected[i]) / along;
                        for j in 0..n {
                            self.inverse[i][j] += missed * row[j];
                        }
                    }
                }
            }
            _ => {
                self.inverse = (0..n)
                    .map(|i| (0..n).map(|j| f64::from(i == j)).collect())
                    .collect();
            }
        }
        let step: Vec<f64> = self.inverse.iter().map(|r| -dot(r, &off)).collect();
        self.last = Some((step.clone(), off));
        step
    }
}

impl AreaInterchange {
    pub fn new(areas: AreaDefinition) -> Self {
        Self {
            areas,
            report: AreaInterchangeReport::default(),
            exhausted: false,
            passes: 0,
            response: None,
        }
    }

    pub fn report(&self) -> &AreaInterchangeReport {
        &self.report
    }

    pub fn into_report(self) -> AreaInterchangeReport {
        self.report
    }

    /// Each area's net export at the current state, measured at the area's own
    /// side of every boundary branch.
    ///
    /// Public because it is useful on its own: "what is this area actually
    /// exchanging" is a question worth asking of a solved network without
    /// running a control loop over it.
    pub fn measure(
        buses: &[Bus],
        lines: &[crate::network::Line],
        transformers: &[crate::network::Transformer],
        of_bus: &[Option<usize>],
        n_areas: usize,
    ) -> Vec<f64> {
        let params = branch_params(lines, transformers);
        let v = bus_voltages(buses);
        let mut interchange = vec![0.0; n_areas];
        for bp in &params {
            let (a_from, a_to) = (of_bus[bp.from], of_bus[bp.to]);
            if a_from == a_to {
                // Internal to one area, or outside every area. Either way it
                // crosses no boundary.
                continue;
            }
            // Each side's own terminal flow is the power leaving that side's
            // area into the branch. Taking each independently — rather than one
            // and its negation — is what makes losses on the tie line itself
            // land on neither area, which is the convention a net position
            // uses.
            if let Some(a) = a_from {
                interchange[a] += terminal_flow(bp, Terminal::From, &v).0;
            }
            if let Some(a) = a_to {
                interchange[a] += terminal_flow(bp, Terminal::To, &v).0;
            }
        }
        interchange
    }
}

impl OuterLoop for AreaInterchange {
    fn name(&self) -> &'static str {
        "AreaInterchange"
    }

    fn invalidates(&self) -> Invalidates {
        Invalidates::Nothing
    }

    fn initialize(&mut self, ctx: &mut OuterLoopContext<'_, '_>) {
        let n = ctx.net.buses.len();
        assert_eq!(
            self.areas.of_bus.len(),
            n,
            "area assignment must carry one entry per bus"
        );
        assert_eq!(
            self.areas.factors.len(),
            n,
            "participation factors must carry one weight per bus"
        );
        self.report.shift = vec![0.0; n];
        self.report.interchange = vec![0.0; self.areas.n_areas()];
    }

    fn check(&mut self, ctx: &mut OuterLoopContext<'_, '_>) -> OuterLoopStatus {
        if self.exhausted {
            // Of this turn only: what another loop changes next is to be shared out again.
            self.exhausted = false;
            self.passes = 0;
            self.response = None;
            return OuterLoopStatus::Stable;
        }
        if ctx.net.lines.is_empty() && ctx.net.transformers.is_empty() {
            return OuterLoopStatus::Failed(
                "area interchange needs the branch lists; build the SolveContext with \
                 `with_branches`"
                    .into(),
            );
        }
        self.report.outer_iterations += 1;
        self.passes += 1;

        let n_areas = self.areas.n_areas();
        let interchange = Self::measure(
            ctx.net.buses,
            ctx.net.lines,
            ctx.net.transformers,
            &self.areas.of_bus,
            n_areas,
        );

        let mut unbalanced = Vec::new();
        let mut driven: Vec<Driven> = Vec::new();
        // `off` is to be driven to zero by the participants among `members`.
        let mut drive = |area: usize, members: &mut dyn Iterator<Item = usize>, off: f64| {
            let mut weights: Vec<(usize, f64)> = members
                .filter(|&i| self.areas.of_bus[i] == Some(area) && self.areas.factors[i] > 0.0)
                .map(|i| (i, self.areas.factors[i]))
                .collect();
            let total: f64 = weights.iter().map(|(_, w)| w).sum();
            if total > 0.0 {
                weights.iter_mut().for_each(|(_, w)| *w /= total);
                driven.push(Driven { weights, off });
            } else if off.abs() > self.areas.tolerance {
                unbalanced.push((area, "no participating generator in this area"));
            }
        };

        // The slack's excess over its own schedule, taken up by the area it
        // sits in, on the slack's island: a generator on another one cannot. powsybl
        // attributes it the same way; a slack outside every area has nowhere to
        // put it, and is reported rather than ignored.
        let (p_calc, _) = power_injections(ctx.net.buses, ctx.net.ybus);
        let mut dependent: Vec<usize> = Vec::new();
        let mut homeless_slack = false;
        for island in ctx.islands {
            let [slack] = island.slack_indices.as_slice() else {
                continue;
            };
            let delta = p_calc[*slack] - effective_injection(&ctx.net.buses[*slack]).0;
            match self.areas.of_bus[*slack] {
                Some(a) => {
                    if !dependent.contains(&a) {
                        dependent.push(a);
                    }
                    drive(a, &mut island.bus_indices.iter().copied(), -delta);
                }
                None => homeless_slack = homeless_slack || delta.abs() > self.areas.tolerance,
            }
        }

        // The reported residual is always the same quantity — how far an area's
        // position is from what was asked — whether or not the loop drives it.
        let residual: Vec<f64> = (interchange.iter().zip(&self.areas.targets))
            .map(|(got, target)| got - target)
            .collect();
        for (a, off) in residual.iter().enumerate() {
            if !dependent.contains(&a) {
                drive(a, &mut (0..self.areas.of_bus.len()), *off);
            }
        }
        if homeless_slack {
            unbalanced.push((
                usize::MAX,
                "the slack is in no area; nothing drives it to its schedule",
            ));
        }

        self.report.dependent = dependent;
        self.report.interchange = interchange;
        self.report.residual = residual;
        self.report.unbalanced = unbalanced;

        let off: Vec<f64> = driven.iter().map(|d| d.off).collect();
        let worst = off.iter().fold(0.0f64, |worst, off| worst.max(off.abs()));
        if worst <= self.areas.tolerance {
            self.report.converged = true;
            self.passes = 0;
            self.response = None;
            return OuterLoopStatus::Stable;
        }

        self.report.converged = false;
        let response = self.response.get_or_insert_with(Response::default);
        for (d, amount) in driven.iter().zip(response.step(off)) {
            for &(i, weight) in &d.weights {
                ctx.net.buses[i].p_spec += weight * amount;
                self.report.shift[i] += weight * amount;
            }
        }

        // The cap is spent on this redistribution: re-solve once more so the
        // returned state matches the final schedules, then accept it.
        if self.passes >= self.areas.max_outer_iter.max(1) {
            self.exhausted = true;
        }
        OuterLoopStatus::Unstable
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two areas that answer each other's steps by more than their own: taken a megawatt for a
    /// megawatt, each step overshoots by more than the last.
    #[test]
    fn steps_learn_how_the_areas_answer_each_other() {
        let rises = [[1.35, 0.8], [0.7, 1.3]];
        let after = |fed: &[f64]| -> Vec<f64> {
            (rises.iter().zip([1.4, -8.6]))
                .map(|(by, off)| off + by[0] * fed[0] + by[1] * fed[1])
                .collect()
        };
        let worst = |off: &[f64]| off.iter().fold(0.0f64, |m, x| m.max(x.abs()));

        let mut fixed = vec![0.0; 2];
        let mut fed = vec![0.0; 2];
        let mut response = Response::default();
        for _ in 0..8 {
            let off = after(&fixed);
            fixed.iter_mut().zip(off).for_each(|(f, off)| *f -= off);
            let step = response.step(after(&fed));
            fed.iter_mut().zip(step).for_each(|(f, step)| *f += step);
        }
        assert!(worst(&after(&fixed)) > 1.0);
        assert!(worst(&after(&fed)) < 1e-6, "{:?}", after(&fed));
    }
}
