//! `Model.dc_power_flow`: the DC power flow of a model and its sensitivity factors, by id.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyString;

use super::Float64Buffer;
use super::model::analysis_error;
use crate::model::DcPowerFlow;

/// The ids of what goes out: one id, or a list of them.
fn out(ids: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    if ids.is_instance_of::<PyString>() {
        return Ok(vec![ids.extract()?]);
    }
    ids.try_iter()?.map(|id| id?.extract()).collect()
}

fn refs(ids: &[String]) -> Vec<&str> {
    ids.iter().map(String::as_str).collect()
}

/// The workers of `contingencies`, with their number: a model and its DC power flows share them, as
/// starting them takes longer than the outages of a small grid.
pub(super) type Workers = Arc<Mutex<Option<(usize, Arc<rayon::ThreadPool>)>>>;

fn workers(kept: &Workers, threads: usize) -> PyResult<Arc<rayon::ThreadPool>> {
    let mut kept = kept.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, pool)) = kept.as_ref().filter(|(n, _)| *n == threads) {
        return Ok(pool.clone());
    }
    let built = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let pool = Arc::new(built);
    *kept = Some((threads, pool.clone()));
    Ok(pool)
}

/// A model's DC power flow, with the factorization of its susceptance matrix kept: each
/// sensitivity factor and outage is one solve against it. `Model.dc_power_flow()` makes one.
///
/// What is per branch is a list in the order of `branches`, and what is per node one in the order
/// of `nodes`, the nodes with supply. A leg of a three-winding transformer is the branch
/// `"{id} winding {w}"`, `w` from 0. Power is in MW, positive into a branch at its `from` end, and
/// angles are in degrees.
///
/// It is of the model as it was when made: a later change does not reach it.
#[pyclass(frozen, module = "gridoxide", name = "ModelDcPowerFlow")]
pub struct PyDcPowerFlow {
    inner: DcPowerFlow,
    workers: Workers,
}

impl PyDcPowerFlow {
    pub(super) fn new(inner: DcPowerFlow, workers: Workers) -> Self {
        Self { inner, workers }
    }
}

#[pymethods]
impl PyDcPowerFlow {
    /// The branches, in the order of what is per branch.
    #[getter]
    fn branches(&self) -> Vec<String> {
        self.inner.branches().to_vec()
    }

    /// The nodes with supply, in the order of what is per node.
    #[getter]
    fn nodes(&self) -> Vec<String> {
        self.inner.nodes().to_vec()
    }

    /// The flow into each branch at its `from` end, MW.
    #[getter]
    fn flows(&self) -> Vec<f64> {
        self.inner.flows().to_vec()
    }

    /// Each node's voltage angle, degrees.
    #[getter]
    fn angles(&self) -> Vec<f64> {
        self.inner.angles()
    }

    /// What the angle reference takes up in each part of the grid that has one, MW: the rest of
    /// that part's injections, as there are no losses.
    #[getter]
    fn slack_pickup(&self) -> Vec<f64> {
        self.inner.slack_pickup().to_vec()
    }

    /// The largest difference between what a bus feeds in and what flows out of it, MW: round-off
    /// on a sound grid.
    #[getter]
    fn max_residual(&self) -> f64 {
        self.inner.max_residual()
    }

    /// How much more each branch carries per MW fed in at `node` and taken up by the angle
    /// reference. `None` for a node in a part of the grid that is no more than its reference.
    fn ptdf_column(&self, node: &str) -> PyResult<Option<Vec<f64>>> {
        self.inner.ptdf_column(node).map_err(analysis_error)
    }

    /// How much more `branch` carries per MW fed in at each node: one solve, where the columns of
    /// all nodes take one each. `None` for a branch that carries no DC flow.
    fn ptdf_row(&self, branch: &str) -> PyResult<Option<Vec<f64>>> {
        self.inner.ptdf_row(branch).map_err(analysis_error)
    }

    /// The share of `branch`'s flow that each branch takes on when it goes out, `-1` for itself.
    /// `None` if its going out cuts the grid apart.
    fn lodf_column(&self, branch: &str) -> PyResult<Option<Vec<f64>>> {
        self.inner.lodf_column(branch).map_err(analysis_error)
    }

    /// Whether taking out `out`, a branch or a list of them, cuts the grid apart.
    fn separates(&self, out: &Bound<'_, PyAny>) -> PyResult<bool> {
        let ids = self::out(out)?;
        self.inner.separates(&refs(&ids)).map_err(analysis_error)
    }

    /// The flows after `out`, a branch or a list of them, goes out together, MW, from `before`
    /// or the DC power flow's own. `None` if that cuts the grid apart, or a branch is named twice.
    ///
    /// Several at once are not one after the other: each changes where the others' flow goes.
    #[pyo3(signature = (out, before=None))]
    fn outage_flows(
        &self,
        out: &Bound<'_, PyAny>,
        before: Option<Vec<f64>>,
    ) -> PyResult<Option<Vec<f64>>> {
        let ids = self::out(out)?;
        (self.inner)
            .outage_flows(&refs(&ids), before.as_deref())
            .map_err(analysis_error)
    }

    /// How much more each branch carries, MW, for `injections`, a dict of node id to what it feeds
    /// in more, MW. Within each part of the grid the angle reference takes up what does not add up
    /// to zero.
    fn flow_changes(&self, injections: HashMap<String, f64>) -> PyResult<Vec<f64>> {
        let injections: Vec<(&str, f64)> =
            injections.iter().map(|(n, p)| (n.as_str(), *p)).collect();
        self.inner.flow_changes(&injections).map_err(analysis_error)
    }

    /// Each branch of `branches` out on its own: `(angles, flows, solved)`, the nodes' angles and
    /// the branches' flows after it, and whether there is a state after it at all. One that cuts
    /// the grid apart has none, and its rows are NaN.
    ///
    /// The first two are read-only float64 buffers, one outage after another, which
    /// `numpy.frombuffer(flows).reshape(len(branches), -1)` reads without a copy.
    ///
    /// The outages run in parallel on `threads` workers, by default one per core, one solve each.
    #[pyo3(signature = (branches, threads=None))]
    fn contingencies(
        &self,
        py: Python<'_>,
        branches: Vec<String>,
        threads: Option<usize>,
    ) -> PyResult<(Float64Buffer, Float64Buffer, Vec<bool>)> {
        let ids = refs(&branches);
        let found = py.detach(|| -> PyResult<_> {
            let run = || self.inner.contingencies(&ids);
            Ok(match threads {
                Some(threads) => workers(&self.workers, threads.max(1))?.install(run),
                None => run(),
            })
        })?;
        let found = found.map_err(analysis_error)?;
        Ok((
            Float64Buffer::new(found.angles),
            Float64Buffer::new(found.flows),
            found.solved,
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "ModelDcPowerFlow(nodes={}, branches={})",
            self.inner.nodes().len(),
            self.inner.branches().len()
        )
    }
}
