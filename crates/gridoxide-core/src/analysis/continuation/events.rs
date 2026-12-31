//! Discrete events along the curve, and locating them exactly.
//!
//! # Why the outer-loop driver is not reused
//!
//! [`outerloop::solve_with_loops`](crate::powerflow::outerloop::solve_with_loops) drives
//! `PersistentSolver::solve`, an ordinary `n × n` Newton at fixed injections; it
//! cannot solve the bordered system at all. More to the point, its fixed-point
//! driver flips a bus the moment a step overshoots a limit — which is precisely
//! the imprecision event location exists to remove, and would make this module
//! dead code.
//!
//! So the corrector runs with bus types **frozen**, and this module finds the λ
//! at which a machine actually saturates. What it does *not* do is re-implement
//! the switching rule:
//! [`ReactiveLimits::check`](crate::powerflow::outerloop::ReactiveLimits) remains the only
//! code in the crate that flips a bus type and writes `q_spec = limit`, and it
//! is called once, at the located crossing. There is no duplicated rule to drift
//! and no double counting, because it is called nowhere else during a step.
//!
//! The two dispatch loops are handled differently again — see
//! [`LoadingDirection::scale_loads_with_pickup`](super::direction::LoadingDirection::scale_loads_with_pickup)
//! for why they are folded into the direction analytically instead.

use crate::network::{Bus, BusType};

// Moved to `roots` so dynamics can locate its events without depending on
// continuation; re-exported so this path keeps working.
pub use crate::analysis::roots::Illinois;

/// Which limit a generator ran into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QLimitKind {
    Max,
    Min,
}

/// Something discrete that happened at a particular λ.
#[derive(Clone, Debug, PartialEq)]
pub enum ContinuationEvent {
    /// A `PV` bus reached a reactive limit and was switched to `PQ`, pinned at
    /// that limit. `lambda` is the located crossing, not the step that
    /// straddled it.
    QLimit {
        bus: usize,
        limit: QLimitKind,
        lambda: f64,
        iterations: usize,
    },
    /// A bus switched to `PQ` at a limit is at the voltage it held again, and
    /// was switched back to `PV`: its machine is off the limit from here on.
    HeldAgain { bus: usize, lambda: f64 },
    /// The safety net fired: an accepted point violated a limit the locator did
    /// not bracket. The switch is applied anyway, so the curve stays
    /// outer-loop-consistent, but the λ is the step's, not the true crossing.
    MissedQLimit { bus: usize, lambda: f64 },
    /// A corrector failed and the step was halved.
    StepRejected { lambda: f64, step: f64 },
}

/// The reactive-limit event function at every bus that is still `PV`.
///
/// Positive means violated, so the earliest crossing of the running maximum is
/// the first machine to saturate. Buses with infinite limits — which is what
/// every importer writes when the source document states none — never
/// contribute.
pub(crate) fn q_violations(buses: &[Bus], q_calc: &[f64]) -> Vec<(usize, f64)> {
    buses
        .iter()
        .filter(|b| b.bus_type == BusType::PV)
        .filter_map(|b| {
            let q = q_calc[b.idx];
            let over = q - b.q_max;
            let under = b.q_min - q;
            let e = over.max(under);
            e.is_finite().then_some((b.idx, e))
        })
        .collect()
}

/// How far past its set-point, per unit, a voltage is before it is held again. At
/// the limit itself the voltage is still at the set-point: without a band the
/// event would be there too, and no crossing after it bracketed.
const DEAD_BAND: f64 = 1e-6;

/// A bus that a reactive limit took the voltage from, which it takes again where
/// that comes back to what it held.
///
/// A machine at its lowest output leaves the voltage above its set-point. As the
/// load grows the voltage sinks to it, and the machine has all its range to hold
/// it there. Left at the limit it would let the voltage sag, and the margin come
/// out too small. The crossing is located like that of a limit, so the state is
/// continuous across the switch: what makes the reverse switch oscillate in
/// [`ReactiveLimits`](crate::powerflow::outerloop::ReactiveLimits), a jump of the
/// state from one solve to the next, is not there.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Released {
    pub bus: usize,
    /// The voltage it held.
    pub voltage: f64,
    /// Which limit it is at.
    pub limit: QLimitKind,
}

impl Released {
    /// Positive where the machine would hold the voltage again.
    pub fn event(&self, buses: &[Bus]) -> f64 {
        let v = buses[self.bus].voltage_mag;
        let past = match self.limit {
            QLimitKind::Min => self.voltage - v,
            QLimitKind::Max => v - self.voltage,
        };
        past - DEAD_BAND
    }
}

/// The largest event value over every still-`PV` bus and every one that may
/// hold its voltage again: the scalar the locator brackets, so the *earliest*
/// crossing along the step is the one found.
pub(crate) fn worst_violation(buses: &[Bus], q_calc: &[f64], released: &[Released]) -> f64 {
    q_violations(buses, q_calc)
        .into_iter()
        .map(|(_, e)| e)
        .chain(released.iter().map(|r| r.event(buses)))
        .fold(f64::NEG_INFINITY, f64::max)
}
