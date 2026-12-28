//! `Model.power_flows`: many power flows of one model, each with changes of its own, by id.

use std::sync::Arc;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::{PyDict, PyString};

use super::Float64Buffer;
use crate::model::{BatchOptions, Change, Model, ModelError, PowerFlows, Sweep};
use crate::powerflow::solver::SolveStatus;

/// The ids at each place of the scenario read last. Scenarios are mostly made with the same strings
/// in the same order, and a string that is the very object of last time needs neither reading nor a
/// copy of its own, which would take longer than all else here.
#[derive(Default)]
struct Ids<'py>(Vec<(Bound<'py, PyAny>, Arc<str>)>);

impl<'py> Ids<'py> {
    fn at(&mut self, k: usize, id: Bound<'py, PyAny>) -> PyResult<Arc<str>> {
        if let Some((_, known)) = self.0.get(k).filter(|(last, _)| last.is(&id)) {
            return Ok(known.clone());
        }
        let new: Arc<str> = Arc::from(&*id.extract::<PyBackedStr>()?);
        self.0.truncate(k);
        self.0.push((id, new.clone()));
        Ok(new)
    }
}

/// A scenario as `Model.power_flows` takes it: a dict of `loads`, `generators` and `out`.
fn change<'py>(
    scenario: &Bound<'py, PyAny>,
    loads: &mut Ids<'py>,
    generators: &mut Ids<'py>,
) -> PyResult<Change> {
    let scenario = scenario.cast::<PyDict>().map_err(|_| {
        PyValueError::new_err("a scenario is a dict of \"loads\", \"generators\" and \"out\"")
    })?;
    let mut change = Change::default();
    for (key, value) in scenario.iter() {
        match key.extract::<String>()?.as_str() {
            "loads" => {
                let value = value.cast::<PyDict>()?;
                change.loads.reserve(value.len());
                for (k, (id, pq)) in value.iter().enumerate() {
                    let (p, q): (f64, f64) = pq.extract().map_err(|_| {
                        PyValueError::new_err("a load's change is its (p, q), MW and MVAr")
                    })?;
                    change.loads.push((loads.at(k, id)?, p, q));
                }
            }
            "generators" => {
                let value = value.cast::<PyDict>()?;
                change.generators.reserve(value.len());
                for (k, (id, p)) in value.iter().enumerate() {
                    (change.generators).push((generators.at(k, id)?, p.extract()?));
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

/// The scenarios as `Model.power_flows` takes them: any iterable of dicts.
fn changes(scenarios: &Bound<'_, PyAny>) -> PyResult<Vec<Change>> {
    let (mut loads, mut generators) = (Ids::default(), Ids::default());
    (scenarios.try_iter()?)
        .map(|s| change(&s?, &mut loads, &mut generators))
        .collect()
}

/// The scenarios of a batch, in either form Python gives them.
pub(super) enum Scenarios {
    /// An iterable of dicts, one per scenario.
    Changes(Vec<Change>),
    /// One dict of arrays for all.
    Sweep(Sweep),
}

impl Scenarios {
    /// Reads them. Everything is copied, so solving them needs no lock of Python's.
    pub(super) fn read(scenarios: &Bound<'_, PyAny>) -> PyResult<Self> {
        match scenarios.cast::<PyDict>() {
            Ok(arrays) => sweep(arrays).map(Self::Sweep),
            Err(_) => changes(scenarios).map(Self::Changes),
        }
    }

    pub(super) fn solve(
        &self,
        model: &Model,
        options: BatchOptions,
    ) -> Result<PowerFlows, ModelError> {
        match self {
            Self::Changes(changes) => model.power_flows(changes, options),
            Self::Sweep(sweep) => model.power_flow_sweep(sweep, options),
        }
    }

    /// As the solvers take them, for a session with an input of its own.
    #[cfg(feature = "gpu")]
    pub(super) fn of(
        &self,
        input: &crate::model::BatchInput,
        model: &Model,
    ) -> Result<Vec<crate::powerflow::scenario::Scenario>, ModelError> {
        match self {
            Self::Changes(changes) => input.scenarios(model, changes),
            Self::Sweep(sweep) => input.sweep(model, sweep),
        }
    }
}

/// A sweep as `Model.power_flows` takes it: `{"loads": (ids, p, q), "generators": (ids, p)}`.
fn sweep(arrays: &Bound<'_, PyDict>) -> PyResult<Sweep> {
    let mut sweep = Sweep::default();
    let mut scenarios = None;
    let mut matrix = |what: &str, ids: usize, values: &Bound<'_, PyAny>| -> PyResult<Vec<f64>> {
        let buffer = PyBuffer::<f64>::get(values)
            .map_err(|_| PyValueError::new_err(format!("{what} is not a float64 array")))?;
        let &[rows, columns] = buffer.shape() else {
            return Err(PyValueError::new_err(format!(
                "{what} has {} dimensions, not a row per scenario and a column per id",
                buffer.dimensions()
            )));
        };
        if columns != ids {
            return Err(PyValueError::new_err(format!(
                "{what} has {columns} columns for {ids} ids"
            )));
        }
        if *scenarios.get_or_insert(rows) != rows {
            return Err(PyValueError::new_err(format!(
                "{what} has {rows} rows, and an array before it another number of scenarios"
            )));
        }
        buffer.to_vec(values.py())
    };
    let ids = |of: &Bound<'_, PyAny>| -> PyResult<Vec<String>> {
        of.try_iter()?.map(|id| id?.extract()).collect()
    };
    for (key, value) in arrays.iter() {
        match key.extract::<String>()?.as_str() {
            "loads" => {
                let (of, p, q): (Bound<'_, PyAny>, Bound<'_, PyAny>, Bound<'_, PyAny>) =
                    value.extract().map_err(|_| {
                        PyValueError::new_err("the loads of a sweep are (ids, p, q), MW and MVAr")
                    })?;
                sweep.loads = ids(&of)?;
                sweep.load_p = matrix("the loads' p", sweep.loads.len(), &p)?;
                sweep.load_q = matrix("the loads' q", sweep.loads.len(), &q)?;
            }
            "generators" => {
                let (of, p): (Bound<'_, PyAny>, Bound<'_, PyAny>) =
                    value.extract().map_err(|_| {
                        PyValueError::new_err("the generators of a sweep are (ids, p), MW")
                    })?;
                sweep.generators = ids(&of)?;
                sweep.generator_p = matrix("the generators' p", sweep.generators.len(), &p)?;
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "a sweep has \"loads\" and \"generators\", not \"{other}\": branches out are \
                     given in a dict per scenario"
                )));
            }
        }
    }
    sweep.scenarios = scenarios.unwrap_or(0);
    Ok(sweep)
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
    /// Per scenario, Newton's iterations: mismatch evaluations, one per step and the one that
    /// ended it.
    iterations: Vec<usize>,
    /// Per scenario, the largest mismatch where it ended, per unit.
    max_mismatch: Vec<f64>,
}

impl PyPowerFlows {
    pub(super) fn new(py: Python<'_>, found: PowerFlows) -> PyResult<Self> {
        let status = found.status.iter().map(|&s| status(s)).collect();
        Self::from_parts(
            py,
            found.nodes,
            (found.v_pu, found.angles),
            status,
            found.iterations,
            found.max_mismatch,
        )
    }

    pub(super) fn from_parts(
        py: Python<'_>,
        nodes: Vec<String>,
        (v_pu, angle): (Vec<f64>, Vec<f64>),
        status: Vec<&'static str>,
        iterations: Vec<usize>,
        max_mismatch: Vec<f64>,
    ) -> PyResult<Self> {
        Ok(Self {
            nodes,
            v_pu: Py::new(py, Float64Buffer::new(v_pu))?,
            angle: Py::new(py, Float64Buffer::new(angle))?,
            status,
            iterations,
            max_mismatch,
        })
    }
}

/// How Python names a solve's end.
pub(super) fn status(status: SolveStatus) -> &'static str {
    match status {
        SolveStatus::Converged => "converged",
        SolveStatus::MaxIterationsReached => "max_iterations",
        SolveStatus::Singular => "singular",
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
