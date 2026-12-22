//! State estimation of a [`Model`](crate::model::Model) from Python.

use std::sync::Arc;

use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use serde_json::Value;

use super::model::{Made, Phased, analysis_error, by_id, flow, flows, from_py, voltage};
use super::parse_backend;
use crate::model::{
    EstimationOptions, LazyEstimation, Measurement, Model, Observability, PerPhase, Residual,
    StateEstimation, Table,
};
use crate::se::measurement::MeasurementKind;
use crate::se::nr::{SeMethod, SeStatus};
use crate::se::observability::Quantity;

pub(super) fn options(
    method: &str,
    zero_injection: bool,
    tol: Option<f64>,
    max_iter: Option<usize>,
    backend: &str,
) -> PyResult<EstimationOptions> {
    let mut options = EstimationOptions {
        zero_injection,
        ..Default::default()
    };
    options.solver.backend = parse_backend(backend)?;
    options.solver.method = match method {
        "newton_raphson" => SeMethod::NewtonRaphson,
        "iterative_linear" => {
            // Each of its steps is cheaper and gains less.
            options.solver.max_iter = 100;
            SeMethod::IterativeLinear
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown method '{other}', expected 'newton_raphson' or 'iterative_linear'"
            )));
        }
    };
    options.solver.tol = tol.unwrap_or(options.solver.tol);
    options.solver.max_iter = max_iter.unwrap_or(options.solver.max_iter);
    Ok(options)
}

/// The model's measurements with what each scenario changes: by id the new fields, or `None` for a
/// reading that is missing.
pub(super) fn scenarios(
    model: &Model,
    scenarios: &Bound<'_, PyAny>,
) -> PyResult<Vec<Table<Measurement>>> {
    let one = |changes: Bound<'_, PyAny>| {
        let mut table = model.measurements.clone();
        for item in changes.cast::<PyDict>()?.items() {
            let (id, fields): (String, Bound<'_, PyAny>) = item.extract()?;
            let Some(old) = model.measurements.get(&id) else {
                return Err(PyKeyError::new_err(format!(
                    "there is no measurement \"{id}\""
                )));
            };
            if fields.is_none() {
                table.remove(&id);
                continue;
            }
            let refused =
                |why: String| PyValueError::new_err(format!("measurement \"{id}\": {why}"));
            let mut value = serde_json::to_value(old).map_err(|e| refused(e.to_string()))?;
            let Value::Object(new) = from_py(&fields)? else {
                return Err(refused("its changes are a dict of fields, or None".into()));
            };
            for (name, v) in new {
                match value.get_mut(&name) {
                    Some(field) => *field = v,
                    None => return Err(refused(format!("it has no \"{name}\""))),
                }
            }
            table.insert(
                &id,
                serde_json::from_value(value).map_err(|e| refused(e.to_string()))?,
            );
        }
        Ok(table)
    };
    scenarios.try_iter()?.map(|s| one(s?)).collect()
}

/// How a measured value compares with the estimate, in kV, degrees, A, MW or MVAr.
///
/// Several meters of one quantity are one value, weighted by their certainty, and those of all the
/// equipment at a bus are one sum, positive where it feeds in.
#[pyclass(frozen, get_all, module = "gridoxide", name = "ModelResidual")]
pub struct PyResidual {
    /// The ids of what the value was made from.
    measurements: Vec<String>,
    /// `"voltage"`, `"angle"`, `"p"`, `"q"`, or `"current_real"` and `"current_imag"` for the two
    /// parts of a current.
    quantity: &'static str,
    /// 0, 1 or 2 for a, b or c in a three-phase estimate, else `None`.
    phase: Option<usize>,
    value: f64,
    sigma: f64,
    /// The value less the estimate.
    residual: f64,
    /// By the standard deviation the residual has if nothing is wrong; above 3 is suspicious. Only
    /// of the values that fit worst, and `None` of the others.
    normalized: Option<f64>,
}

#[pymethods]
impl PyResidual {
    fn __repr__(&self) -> String {
        format!(
            "<{} of {}: {:.6} ± {:.6}, off by {:.6}>",
            self.quantity,
            self.measurements.join(", "),
            self.value,
            self.sigma,
            self.residual
        )
    }
}

impl From<Residual> for PyResidual {
    fn from(r: Residual) -> Self {
        Self {
            measurements: r.measurements,
            quantity: match r.kind {
                MeasurementKind::VoltageMagnitude => "voltage",
                MeasurementKind::VoltageAngle => "angle",
                MeasurementKind::ActivePower => "p",
                MeasurementKind::ReactivePower => "q",
                MeasurementKind::CurrentReal => "current_real",
                MeasurementKind::CurrentImag => "current_imag",
            },
            phase: r.phase,
            value: r.value,
            sigma: r.sigma,
            residual: r.residual,
            normalized: r.normalized,
        }
    }
}

/// An estimated state, by the ids of the model. A value is a float, or of a three-phase estimate a
/// tuple of phases a, b and c.
#[pyclass(frozen, get_all, module = "gridoxide", name = "ModelStateEstimation")]
pub struct PyStateEstimation {
    /// Only in a batch can it be false; what follows is then where the solver stopped and not a state.
    converged: bool,
    iterations: usize,
    /// Half the sum of the squared residuals, each by its sigma.
    objective: f64,
    /// Node id to voltage, per unit of its nominal one.
    v_pu: Made<PyDict>,
    /// Node id to voltage, kV line to line; of a phase, its voltage to ground times √3.
    v_kv: Made<PyDict>,
    /// Node id to voltage angle, degrees.
    angle: Made<PyDict>,
    /// Node id to `(p, q)`: what everything at its bus feeds in, but for shunts.
    injections: Made<PyDict>,
    /// Id to `((p, q), (p, q))`: MW and MVAr into it at `from` and at `to`.
    lines: Made<PyDict>,
    transformers: Made<PyDict>,
    /// Three-winding transformers, with three ends.
    transformers3: Made<PyDict>,
    /// Of the switches that are measured.
    switches: Made<PyDict>,
    residuals: Made<PyList>,
    /// `(value, degrees_of_freedom, p_value)` of the test whether the measurements differ by no more
    /// than their uncertainty: the p-value is how likely a value this large is if so. `None` in a
    /// batch.
    chi_squared: Made<PyAny>,
    /// The nodes whose voltage is not known: nothing measures it, or a partial estimate found that the
    /// measurements do not determine it. What depends on it is not in the dicts above.
    undetermined: Made<PyList>,
    /// Measurement id to why it has no influence.
    unused: Made<PyDict>,
    /// What was decided for the model where it left something open.
    notes: Made<PyList>,
}

#[pymethods]
impl PyStateEstimation {
    /// The residuals that have a normalized one, worst first.
    fn suspects(&self, py: Python<'_>) -> PyResult<Py<PyList>> {
        let mut of = Vec::new();
        for r in self.residuals.get(py)?.bind(py) {
            let r = r.cast_into::<PyResidual>()?;
            if let Some(normalized) = r.get().normalized {
                of.push((normalized.abs(), r));
            }
        }
        of.sort_by(|a, b| b.0.total_cmp(&a.0));
        Ok(PyList::new(py, of.into_iter().map(|(_, r)| r))?.unbind())
    }
}

impl PyStateEstimation {
    pub(super) fn new<T: Phased + PerPhase>(r: LazyEstimation<T>) -> Self {
        let r = Arc::new(r);
        /// `make` of the whole estimate.
        fn of<T: Phased + PerPhase, M>(
            r: &Arc<LazyEstimation<T>>,
            make: impl Fn(Python<'_>, &StateEstimation<T>) -> PyResult<Py<M>> + Send + Sync + 'static,
        ) -> Made<M> {
            Made::of(r, move |py, r| make(py, r.state()))
        }
        Self {
            converged: r.status == SeStatus::Converged,
            iterations: r.iterations,
            objective: r.objective,
            v_pu: of(&r, |py, r| voltage(py, &r.voltages, |v| v.pu)),
            v_kv: of(&r, |py, r| voltage(py, &r.voltages, |v| v.kv)),
            angle: of(&r, |py, r| voltage(py, &r.voltages, |v| v.angle)),
            injections: of(&r, |py, r| by_id(py, &r.injections, flow)),
            lines: of(&r, |py, r| flows(py, &r.lines)),
            transformers: of(&r, |py, r| flows(py, &r.transformers)),
            transformers3: of(&r, |py, r| flows(py, &r.transformers3)),
            switches: of(&r, |py, r| flows(py, &r.switches)),
            residuals: of(&r, |py, r| {
                let each: Vec<_> = (r.residuals.iter())
                    .map(|r| Py::new(py, PyResidual::from(r.clone())))
                    .collect::<PyResult<_>>()?;
                Ok(PyList::new(py, each)?.unbind())
            }),
            chi_squared: of(&r, |py, r| {
                let test = (r.chi_squared).map(|c| (c.value, c.degrees_of_freedom, c.p_value));
                Ok(test.into_pyobject(py)?.into_any().unbind())
            }),
            undetermined: of(&r, |py, r| Ok(PyList::new(py, &r.undetermined)?.unbind())),
            unused: of(&r, |py, r| {
                by_id(py, &r.unused, |py, why| {
                    Ok(why.into_pyobject(py)?.into_any())
                })
            }),
            notes: of(&r, |py, r| {
                Ok(PyList::new(py, super::model::notes(&r.notes))?.unbind())
            }),
        }
    }

    pub(super) fn converged<T: Phased + PerPhase>(
        r: Result<LazyEstimation<T>, crate::model::ModelError>,
    ) -> PyResult<Self> {
        let r = r.map_err(analysis_error)?;
        match r.status {
            SeStatus::Converged => Ok(Self::new(r)),
            SeStatus::MaxIterations => Err(PyRuntimeError::new_err(format!(
                "the state estimation did not converge in {} iterations",
                r.iterations
            ))),
            SeStatus::Singular => Err(PyRuntimeError::new_err(
                "the measurements do not determine the state; observability() has what is \
                 missing, and partial=True estimates the rest",
            )),
        }
    }
}

/// What the measurements of a model leave open.
#[pyclass(frozen, get_all, module = "gridoxide", name = "ModelObservability")]
pub struct PyObservability {
    /// `(node, phase, "angle" or "magnitude")`. The phase is `None` for a balanced estimate. Of
    /// several that depend on each other it is one of them.
    undetermined: Vec<(String, Option<usize>, &'static str)>,
    /// Whether the grid was too large for more than looking for what no measurement depends on.
    partial: bool,
    /// A current's angle is measured on the scale of the voltages', and no voltage's is.
    current_without_reference: bool,
}

#[pymethods]
impl PyObservability {
    /// Whether the measurements determine the state.
    #[getter]
    fn observable(&self) -> bool {
        self.undetermined.is_empty() && !self.current_without_reference
    }
}

impl From<Observability> for PyObservability {
    fn from(o: Observability) -> Self {
        let name = |q| match q {
            Quantity::Angle => "angle",
            Quantity::Magnitude => "magnitude",
        };
        Self {
            undetermined: (o.undetermined.into_iter())
                .map(|u| (u.node, u.phase, name(u.quantity)))
                .collect(),
            partial: o.partial,
            current_without_reference: o.current_without_reference,
        }
    }
}
