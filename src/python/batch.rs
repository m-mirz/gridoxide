//! `Model.power_flows`: many power flows of one model, each with changes of its own, by id.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

use super::Float64Buffer;
use crate::model::{Change, PowerFlows};
use crate::powerflow::solver::SolveStatus;

/// A scenario as `Model.power_flows` takes it: a dict of `loads`, `generators` and `out`.
pub(super) fn change(scenario: &Bound<'_, PyAny>) -> PyResult<Change> {
    let scenario = scenario.cast::<PyDict>().map_err(|_| {
        PyValueError::new_err("a scenario is a dict of \"loads\", \"generators\" and \"out\"")
    })?;
    let mut change = Change::default();
    for (key, value) in scenario.iter() {
        match key.extract::<String>()?.as_str() {
            "loads" => {
                for (id, pq) in value.cast::<PyDict>()?.iter() {
                    let (p, q): (f64, f64) = pq.extract().map_err(|_| {
                        PyValueError::new_err("a load's change is its (p, q), MW and MVAr")
                    })?;
                    change.loads.push((id.extract()?, p, q));
                }
            }
            "generators" => {
                for (id, p) in value.cast::<PyDict>()?.iter() {
                    change.generators.push((id.extract()?, p.extract()?));
                }
            }
            "out" if value.is_instance_of::<PyString>() => {
                return Err(PyValueError::new_err(
                    "out takes several ids: out=[\"...\"] for one",
                ));
            }
            "out" => change.out = value.extract()?,
            other => {
                return Err(PyValueError::new_err(format!(
                    "a scenario has \"loads\", \"generators\" and \"out\", not \"{other}\""
                )));
            }
        }
    }
    Ok(change)
}

/// What `Model.power_flows` found: per scenario, a row per node with supply.
#[pyclass(frozen, get_all, module = "gridoxide", name = "ModelPowerFlows")]
pub struct PyPowerFlows {
    /// The nodes with supply in the model as it is, in the order of each row.
    nodes: Vec<String>,
    /// Each node's voltage, per unit of its nominal one: a read-only float64 buffer, one scenario
    /// after another, which `numpy.frombuffer(v_pu).reshape(len(scenarios), -1)` reads without a
    /// copy. Zero where a scenario cuts the node off from every source.
    v_pu: Py<Float64Buffer>,
    /// As `v_pu`, each node's angle, degrees.
    angle: Py<Float64Buffer>,
    /// Per scenario: `"converged"`, `"max_iterations"` or `"singular"`. One that does not converge
    /// is a result, not an error.
    status: Vec<&'static str>,
    /// Per scenario, Newton's iterations.
    iterations: Vec<usize>,
}

impl PyPowerFlows {
    pub(super) fn new(py: Python<'_>, found: PowerFlows) -> PyResult<Self> {
        Ok(Self {
            nodes: found.nodes,
            v_pu: Py::new(py, Float64Buffer::new(found.v_pu))?,
            angle: Py::new(py, Float64Buffer::new(found.angles))?,
            status: (found.status.iter())
                .map(|s| match s {
                    SolveStatus::Converged => "converged",
                    SolveStatus::MaxIterationsReached => "max_iterations",
                    SolveStatus::Singular => "singular",
                })
                .collect(),
            iterations: found.iterations,
        })
    }
}

#[pymethods]
impl PyPowerFlows {
    fn __len__(&self) -> usize {
        self.status.len()
    }

    fn __repr__(&self) -> String {
        let converged = self.status.iter().filter(|s| **s == "converged").count();
        format!(
            "ModelPowerFlows(scenarios={}, converged={converged}, nodes={})",
            self.status.len(),
            self.nodes.len()
        )
    }
}
