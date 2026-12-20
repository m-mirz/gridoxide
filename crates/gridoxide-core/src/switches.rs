//! What a switch is in the solvers' equations, where it stays a branch instead of making its two
//! nodes one bus: a branch of a very small reactance.
//!
//! Everything then works on it unchanged: it has a flow, and a column in the sensitivities. It is a
//! [`Transformer`](crate::types::Transformer), as that has a status at each terminal: both 1 when it
//! is closed and both 0 when it is open. The admittance matrix keeps the entries of an open one, as
//! zeros, so operating a switch changes values and not the sparsity pattern. A solver that keeps its
//! symbolic factorization must be told of the new values, with
//! [`PersistentSolver::invalidate_admittances`](crate::solver::PersistentSolver::invalidate_admittances).
//!
//! The number of them does not harm the solution: `docs/src/cgmes/node_breaker.md` has real grids
//! with every switch kept. [`constrained`](crate::constrained) is the exact alternative.

use num_complex::Complex;

use crate::topology::ideal_connection_z;

/// The reactance of a closed switch, per unit: as stiff as
/// [`IDEAL_CONNECTION_Y`](crate::topology::IDEAL_CONNECTION_Y).
///
/// Purely reactive, with the usual sign. That constant has a positive imaginary part, taken from
/// power-grid-model, which is a negative reactance and turns a DC flow around.
pub fn switch_reactance() -> f64 {
    ideal_connection_z()
}

/// The series admittance of a closed switch: `1/(j·x)`.
pub fn switch_admittance() -> Complex<f64> {
    Complex::new(1.0, 0.0) / Complex::new(0.0, switch_reactance())
}
