//! What one power flow of a model leaves for the next.

use std::sync::Arc;

use super::balanced::BalancedNetwork;
use crate::network::{YBusSparse, build_ybus, stamp_shunts};
use crate::solver::{JacobianBackend, PersistentSolver};

/// The admittance matrix and the solver, with its factorizations, of the network solved last.
#[derive(Default)]
pub(super) struct Reuse {
    last: Option<(Arc<BalancedNetwork>, YBusSparse)>,
    solver: Option<(JacobianBackend, PersistentSolver)>,
}

pub(super) fn ybus_of(network: &BalancedNetwork) -> YBusSparse {
    let mut ybus = build_ybus(network.buses.len(), &network.lines, &network.transformers);
    stamp_shunts(&mut ybus, &network.shunts);
    ybus.finish()
}

impl Reuse {
    /// The matrix of `network`, and a solver for it.
    ///
    /// What is kept of the solver is found by comparing the networks, not by what changed in the
    /// model: the same branches leave everything valid, and the same pattern of the matrix the
    /// symbolic factorizations.
    pub fn prepare(
        &mut self,
        network: &Arc<BalancedNetwork>,
        backend: JacobianBackend,
    ) -> (&YBusSparse, &mut PersistentSolver) {
        let (of, solver) = self
            .solver
            .get_or_insert_with(|| (backend, PersistentSolver::new(backend)));
        if *of != backend {
            (*of, *solver) = (backend, PersistentSolver::new(backend));
        }
        let ybus = match self.last.take() {
            Some((last, ybus)) if same(&last, network) => ybus,
            last => {
                let ybus = ybus_of(network);
                match last.is_some_and(|(_, old)| old.same_pattern(&ybus)) {
                    true => solver.invalidate_admittances(),
                    false => solver.reset(),
                }
                ybus
            }
        };
        let (_, ybus) = self.last.insert((network.clone(), ybus));
        (ybus, solver)
    }
}

/// Whether two networks have the same admittance matrix.
fn same(a: &Arc<BalancedNetwork>, b: &Arc<BalancedNetwork>) -> bool {
    Arc::ptr_eq(a, b)
        || (a.buses.len() == b.buses.len()
            && a.lines == b.lines
            && a.transformers == b.transformers
            && a.shunts == b.shunts)
}
