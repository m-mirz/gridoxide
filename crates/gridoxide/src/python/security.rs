//! Security analysis of a [`Model`] from Python.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

use super::model::analysis_error;
use crate::model::{
    BranchEnd, Contingency, EndFlow, Limit, Model, SecurityAnalysis, SecurityOptions, Table,
};

pub(super) fn options(
    sharing: &str,
    enforce_q_limits: bool,
    tol: Option<f64>,
    max_iter: Option<usize>,
) -> PyResult<SecurityOptions> {
    let default = SecurityOptions::default();
    Ok(SecurityOptions {
        sharing: sharing.parse().map_err(PyValueError::new_err)?,
        enforce_q_limits,
        tol: tol.unwrap_or(default.tol),
        max_iter: max_iter.unwrap_or(default.max_iter),
    })
}

/// Id to the ids of what goes out of service.
pub(super) fn contingencies(dict: &Bound<'_, PyDict>) -> PyResult<Table<Contingency>> {
    let mut table = Table::default();
    for (id, out) in dict {
        let id: String = id.extract()?;
        if out.is_instance_of::<PyString>() {
            return Err(PyValueError::new_err(format!(
                "contingency \"{id}\" takes a list of ids: [\"...\"] for one"
            )));
        }
        let out = (out.try_iter()?)
            .map(|id| id?.extract())
            .collect::<PyResult<_>>()?;
        table.insert(id, Contingency { name: None, out });
    }
    Ok(table)
}

/// What [`Model::security_analysis`] found.
#[pyclass(frozen, module = "gridoxide", name = "ModelSecurityAnalysis")]
pub struct PySecurityAnalysis {
    inner: SecurityAnalysis,
}

impl PySecurityAnalysis {
    pub(super) fn solve(
        model: &Model,
        contingencies: Option<Table<Contingency>>,
        options: SecurityOptions,
    ) -> PyResult<Self> {
        let contingencies = contingencies.unwrap_or_else(|| model.single_outages());
        let inner = model.security_analysis(&contingencies, &Table::default(), options);
        Ok(Self {
            inner: inner.map_err(analysis_error)?,
        })
    }
}

fn end(at: &BranchEnd) -> (String, usize) {
    (at.branch.clone(), at.end)
}

fn set_flow(dict: &Bound<'_, PyDict>, flow: &EndFlow) -> PyResult<()> {
    dict.set_item("p", flow.p)?;
    dict.set_item("q", flow.q)?;
    dict.set_item("amps", flow.amps)
}

#[pymethods]
impl PySecurityAnalysis {
    /// How many contingencies were solved.
    #[getter]
    fn solved(&self) -> usize {
        self.inner.solved
    }

    /// The contingencies that did not converge.
    #[getter]
    fn stalled(&self) -> Vec<String> {
        self.inner.stalled.clone()
    }

    /// The contingencies of equipment the model does not have, which were not solved.
    #[getter]
    fn absent(&self) -> Vec<String> {
        self.inner.absent.clone()
    }

    /// Each limit exceeded, as a dict: the `contingency`, `None` for the base case; the `branch` and
    /// its `end`, from 0; the `kind` of limit, `"permanent"` or `"temporary"` in A or `"power"` in
    /// MVA, its value `limit` and, if temporary, its `duration` in seconds; the flow into the branch,
    /// `p` in MW, `q` in MVAr and `amps`; and `percent` of the limit.
    #[getter]
    fn violations(&self, py: Python<'_>) -> PyResult<Vec<Py<PyDict>>> {
        (self.inner.violations.iter())
            .map(|v| {
                let dict = PyDict::new(py);
                dict.set_item("contingency", v.contingency.as_deref())?;
                dict.set_item("branch", &v.at.branch)?;
                dict.set_item("end", v.at.end)?;
                let (kind, value, duration) = match v.limit {
                    Limit::Current(amps) => ("permanent", amps, None),
                    Limit::Temporary(limit) => ("temporary", limit.amps, limit.duration),
                    Limit::Power(mva) => ("power", mva, None),
                };
                dict.set_item("kind", kind)?;
                dict.set_item("limit", value)?;
                dict.set_item("duration", duration)?;
                set_flow(&dict, &v.flow)?;
                dict.set_item("percent", v.percent())?;
                Ok(dict.unbind())
            })
            .collect()
    }

    /// `(branch, end)` to a dict of its flow in the base case: `p`, `q` and `amps`.
    #[getter]
    fn base_flows(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let found = PyDict::new(py);
        for (at, flow) in &self.inner.base_flows {
            let dict = PyDict::new(py);
            set_flow(&dict, flow)?;
            found.set_item(end(at), dict)?;
        }
        Ok(found.unbind())
    }

    /// `(branch, end)`, of one with a limit, to its highest flow after any one contingency: a dict
    /// of that `contingency`, `p`, `q` and `amps`.
    #[getter]
    fn worst_flows(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let found = PyDict::new(py);
        for (at, worst) in &self.inner.worst {
            let dict = PyDict::new(py);
            dict.set_item("contingency", &worst.contingency)?;
            set_flow(&dict, &worst.flow)?;
            found.set_item(end(at), dict)?;
        }
        Ok(found.unbind())
    }

    /// The generators that balancing the grid moved past one of their limits, as
    /// `(contingency, generator, p, limit)`, MW.
    #[getter]
    fn past_limits(&self) -> Vec<(Option<String>, String, f64, f64)> {
        (self.inner.past_limits.iter())
            .map(|g| (g.contingency.clone(), g.generator.clone(), g.p, g.limit))
            .collect()
    }

    /// The result as a dataset of CGMES's `SecurityAnalysisResult` (SAR) profile, as text.
    /// `profiles` are the files the model was read from, and `contingency_files` the CO files.
    #[cfg(feature = "cgmes")]
    #[pyo3(signature = (profiles, contingency_files, *, publisher, is_version_of, rights_holder, generated_at, title, description))]
    #[allow(clippy::too_many_arguments)]
    fn to_sar(
        &self,
        profiles: Vec<std::path::PathBuf>,
        contingency_files: Vec<std::path::PathBuf>,
        publisher: String,
        is_version_of: String,
        rights_holder: String,
        generated_at: String,
        title: String,
        description: String,
    ) -> PyResult<String> {
        let header = crate::cgmes::security::SarHeader {
            title,
            description,
            publisher,
            is_version_of,
            rights_holder,
            generated_at,
        };
        let (grid, contingencies) = (decode(&profiles)?, decode(&contingency_files)?);
        crate::cgmes::security::to_sar(&self.inner, &grid, &contingencies, &header)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

#[cfg(feature = "cgmes")]
fn decode(paths: &[std::path::PathBuf]) -> PyResult<crate::cgmes::CimDataset> {
    let paths: Vec<&std::path::Path> = paths.iter().map(|p| p.as_path()).collect();
    crate::cgmes::load_profiles(&paths)
        .map_err(|e| PyValueError::new_err(format!("decoding CGMES profiles: {e}")))
}

/// The contingencies of CGMES's Contingency (CO) files, for `Model.security_analysis`: each mRID to
/// the mRIDs of the equipment it takes out of service.
#[cfg(feature = "cgmes")]
#[pyfunction]
pub(super) fn read_contingencies(
    py: Python<'_>,
    paths: Vec<std::path::PathBuf>,
) -> PyResult<Py<PyDict>> {
    let found = crate::cgmes::security::read_contingencies(&decode(&paths)?)
        .map_err(PyValueError::new_err)?;
    let dict = PyDict::new(py);
    for (id, contingency) in found.iter() {
        dict.set_item(id, &contingency.out)?;
    }
    Ok(dict.unbind())
}
