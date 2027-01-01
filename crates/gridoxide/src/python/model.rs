//! `gridoxide.Model`: the [`Model`](crate::model::Model) to load, change and analyse from Python.
//!
//! An element's fields go through its serde form, so that a field is there in Python as soon as the
//! equipment has it, and a wrong name or type is refused by the same rules as in a document.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};

use num_complex::Complex;
use pyo3::exceptions::{PyAttributeError, PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{
    PyBool, PyComplex, PyDict, PyList, PyMapping, PyMappingProxy, PyString, PyTuple,
};
use serde_json::Value;

use super::ac_sensitivity::PyAcSensitivity;
use super::arrays::PyArrays;
use super::batch::{self, PyPowerFlows};
use super::dc_power_flow::{PyDcPowerFlow, Workers};
use super::estimation::{self, PyObservability, PyStateEstimation};
use super::security::{self, PySecurityAnalysis};
use crate::model::{
    ConverterFlow, Fault, Flow, IecNetwork, LazyEstimation, LazyPowerFlow, Model, ModelError, Node,
    PerPhase, PowerFlow, ShortCircuit, ShortCircuitMethod, ShortCircuitOptions, StateEstimation,
    Table, TapResult, Voltage,
};
use crate::model::{ImbalanceSharing, Island, RemoteVoltage};
use crate::powerflow::PowerFlowOptions;
use crate::powerflow::outerloop::{ControllerOutcome, RemoteOutcome};
use crate::powerflow::solver::IslandStatus;
use crate::powerflow::{PowerFlowInit, PowerFlowMethod};
use crate::shortcircuit::{FaultType, VoltageScaling};

type Shared = Arc<Mutex<Model>>;

fn lock(model: &Shared) -> MutexGuard<'_, Model> {
    // Elements are replaced whole, so a panic under the lock leaves the model usable.
    model.lock().unwrap_or_else(|e| e.into_inner())
}

/// The model's tables, by the attribute they are in Python.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Nodes,
    Switches,
    Lines,
    Transformers,
    Transformers3,
    Loads,
    Generators,
    ExternalGrids,
    Shunts,
    DcNodes,
    DcLines,
    Converters,
    Areas,
    Measurements,
}

impl Kind {
    /// What one element is called in a message.
    fn one(self) -> &'static str {
        match self {
            Kind::Nodes => "node",
            Kind::Switches => "switch",
            Kind::Lines => "line",
            Kind::Transformers => "transformer",
            Kind::Transformers3 => "three-winding transformer",
            Kind::Loads => "load",
            Kind::Generators => "generator",
            Kind::ExternalGrids => "external grid",
            Kind::Shunts => "shunt",
            Kind::DcNodes => "DC node",
            Kind::DcLines => "DC line",
            Kind::Converters => "converter",
            Kind::Areas => "area",
            Kind::Measurements => "measurement",
        }
    }
}

/// `$body` with `$t` as the table of `$kind`: each has its own element type.
macro_rules! table {
    ($model:expr, $kind:expr, $t:ident => $body:expr) => {
        match $kind {
            Kind::Nodes => {
                let $t = &mut $model.nodes;
                $body
            }
            Kind::Switches => {
                let $t = &mut $model.switches;
                $body
            }
            Kind::Lines => {
                let $t = &mut $model.lines;
                $body
            }
            Kind::Transformers => {
                let $t = &mut $model.transformers;
                $body
            }
            Kind::Transformers3 => {
                let $t = &mut $model.transformers3;
                $body
            }
            Kind::Loads => {
                let $t = &mut $model.loads;
                $body
            }
            Kind::Generators => {
                let $t = &mut $model.generators;
                $body
            }
            Kind::ExternalGrids => {
                let $t = &mut $model.external_grids;
                $body
            }
            Kind::Shunts => {
                let $t = &mut $model.shunts;
                $body
            }
            Kind::DcNodes => {
                let $t = &mut $model.dc_nodes;
                $body
            }
            Kind::DcLines => {
                let $t = &mut $model.dc_lines;
                $body
            }
            Kind::Converters => {
                let $t = &mut $model.converters;
                $body
            }
            Kind::Areas => {
                let $t = &mut $model.areas;
                $body
            }
            Kind::Measurements => {
                let $t = &mut $model.measurements;
                $body
            }
        }
    };
}

/// Lists and objects are read-only in Python: they are copies, and a change to one would be lost.
fn to_py<'py>(py: Python<'py>, value: &Value) -> PyResult<Bound<'py, PyAny>> {
    Ok(match value {
        Value::Null => py.None().into_bound(py),
        Value::Bool(b) => PyBool::new(py, *b).to_owned().into_any(),
        Value::Number(n) => match n.as_i64() {
            Some(n) => n.into_pyobject(py)?.into_any(),
            None => n.as_f64().into_pyobject(py)?.into_any(),
        },
        Value::String(s) => PyString::new(py, s).into_any(),
        Value::Array(items) => {
            let items: Vec<_> = items
                .iter()
                .map(|v| to_py(py, v))
                .collect::<PyResult<_>>()?;
            PyTuple::new(py, items)?.into_any()
        }
        Value::Object(fields) => {
            let dict = PyDict::new(py);
            for (key, v) in fields {
                dict.set_item(key, to_py(py, v)?)?;
            }
            PyMappingProxy::new(py, dict.as_mapping()).into_any()
        }
    })
}

pub(super) fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Value> {
    if value.is_none() {
        return Ok(Value::Null);
    }
    if let Ok(s) = value.cast::<PyString>() {
        return Ok(Value::String(s.to_string()));
    }
    if let Ok(b) = value.extract::<bool>() {
        return Ok(Value::Bool(b));
    }
    if let Ok(n) = value.extract::<i64>() {
        return Ok(n.into());
    }
    if let Ok(x) = value.extract::<f64>() {
        return serde_json::Number::from_f64(x)
            .map(Value::Number)
            .ok_or_else(|| PyValueError::new_err(format!("{x} is not a value; None is no value")));
    }
    if let Ok(fields) = value.cast::<PyMapping>() {
        let mut object = serde_json::Map::new();
        for item in fields.items()?.iter() {
            let (key, v): (String, Bound<'_, PyAny>) = item.extract()?;
            object.insert(key, from_py(&v)?);
        }
        return Ok(Value::Object(object));
    }
    let items: Vec<Value> = value
        .try_iter()?
        .map(|v| from_py(&v?))
        .collect::<PyResult<_>>()?;
    Ok(Value::Array(items))
}

fn refused(kind: Kind, id: &str, why: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(format!("{} \"{id}\": {why}", kind.one()))
}

pub(super) fn analysis_error(e: ModelError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// The elements of one kind, by id.
/// What a reader or an analysis decided on the model's behalf: its `kind`, as
/// `"past_reactive_limit"`, the `group` the kind is of (`"left_out"`, `"assumed"`, `"held"`,
/// `"unused"`, `"past_limit"` or `"read"`), the `ids` of the elements it is about, and its `text`,
/// which `str()` gives too.
#[pyclass(
    frozen,
    get_all,
    skip_from_py_object,
    module = "gridoxide",
    name = "ModelNote"
)]
#[derive(Clone)]
pub struct PyNote {
    kind: String,
    group: String,
    ids: Vec<String>,
    text: String,
}

impl From<&crate::model::Note> for PyNote {
    fn from(note: &crate::model::Note) -> Self {
        Self {
            kind: note.kind.to_string(),
            group: note.group().to_string(),
            ids: note.ids.clone(),
            text: note.text.clone(),
        }
    }
}

#[pymethods]
impl PyNote {
    fn __str__(&self) -> &str {
        &self.text
    }

    fn __repr__(&self) -> String {
        format!("ModelNote({}: {:?})", self.kind, self.text)
    }
}

/// The notes, for Python.
pub(super) fn notes(notes: &[crate::model::Note]) -> Vec<PyNote> {
    notes.iter().map(PyNote::from).collect()
}

#[pyclass(frozen, module = "gridoxide", name = "ModelTable", mapping)]
pub struct PyTable {
    model: Shared,
    kind: Kind,
}

#[pymethods]
impl PyTable {
    fn __len__(&self) -> usize {
        table!(lock(&self.model), self.kind, t => t.len())
    }

    fn __contains__(&self, id: &str) -> bool {
        table!(lock(&self.model), self.kind, t => t.contains(id))
    }

    fn __getitem__(&self, id: &str) -> PyResult<PyElement> {
        if !self.__contains__(id) {
            return Err(PyKeyError::new_err(format!(
                "there is no {} \"{id}\"",
                self.kind.one()
            )));
        }
        Ok(PyElement {
            model: self.model.clone(),
            kind: self.kind,
            id: id.to_string(),
        })
    }

    fn __delitem__(&self, id: &str) -> PyResult<()> {
        let gone = table!(lock(&self.model), self.kind, t => t.remove(id).is_some());
        gone.then_some(())
            .ok_or_else(|| PyKeyError::new_err(format!("there is no {} \"{id}\"", self.kind.one())))
    }

    /// The ids, in the order of the model.
    fn keys(&self) -> Vec<String> {
        table!(lock(&self.model), self.kind, t => t.ids().to_vec())
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(PyList::new(py, self.keys())?.try_iter()?.into_any())
    }

    fn values(&self) -> Vec<PyElement> {
        self.items().into_iter().map(|(_, e)| e).collect()
    }

    fn items(&self) -> Vec<(String, PyElement)> {
        self.keys()
            .into_iter()
            .map(|id| {
                let element = PyElement {
                    model: self.model.clone(),
                    kind: self.kind,
                    id: id.clone(),
                };
                (id, element)
            })
            .collect()
    }

    /// Adds an element with these fields. What it cannot do without has to be among them.
    #[pyo3(signature = (id, **fields))]
    fn add(&self, id: &str, fields: Option<&Bound<'_, PyDict>>) -> PyResult<PyElement> {
        let fields = match fields {
            Some(fields) => from_py(fields.as_any())?,
            None => Value::Object(Default::default()),
        };
        table!(lock(&self.model), self.kind, t => {
            if t.contains(id) {
                return Err(refused(self.kind, id, "there is one already"));
            }
            let item = serde_json::from_value(fields).map_err(|e| refused(self.kind, id, e))?;
            t.insert(id, item);
        });
        self.__getitem__(id)
    }

    fn __repr__(&self) -> String {
        format!("<{} {}(s)>", self.__len__(), self.kind.one())
    }
}

/// One element of a model. Its fields are attributes; setting one changes the model.
#[pyclass(frozen, module = "gridoxide", name = "ModelElement")]
pub struct PyElement {
    model: Shared,
    kind: Kind,
    /// The element's id.
    #[pyo3(get)]
    id: String,
}

impl PyElement {
    fn fields(&self) -> PyResult<serde_json::Map<String, Value>> {
        let gone = || {
            PyRuntimeError::new_err(format!(
                "{} \"{}\" is no longer in the model",
                self.kind.one(),
                self.id
            ))
        };
        let value = table!(lock(&self.model), self.kind, t => {
            serde_json::to_value(t.get(&self.id).ok_or_else(gone)?)
        });
        match value {
            Ok(Value::Object(fields)) => Ok(fields),
            other => Err(refused(self.kind, &self.id, format!("{other:?}"))),
        }
    }

    fn no_field(&self, name: &str, fields: &serde_json::Map<String, Value>) -> PyErr {
        let names: Vec<&str> = fields.keys().map(String::as_str).collect();
        PyAttributeError::new_err(format!(
            "a {} has no \"{name}\"; it has {}",
            self.kind.one(),
            names.join(", ")
        ))
    }
}

#[pymethods]
impl PyElement {
    fn __getattr__<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        let fields = self.fields()?;
        match fields.get(name) {
            Some(value) => to_py(py, value),
            None => Err(self.no_field(name, &fields)),
        }
    }

    fn __setattr__(&self, name: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut fields = self.fields()?;
        let Some(field) = fields.get_mut(name) else {
            return Err(self.no_field(name, &fields));
        };
        *field = from_py(value)?;
        table!(lock(&self.model), self.kind, t => {
            let item = serde_json::from_value(Value::Object(fields))
                .map_err(|e| refused(self.kind, &self.id, format!("{name}: {e}")))?;
            t.insert(&*self.id, item);
        });
        Ok(())
    }

    fn __dir__(&self) -> PyResult<Vec<String>> {
        let mut names: Vec<String> = self.fields()?.into_iter().map(|(name, _)| name).collect();
        names.push("id".into());
        Ok(names)
    }

    fn __repr__(&self) -> PyResult<String> {
        let fields: Vec<String> = self
            .fields()?
            .into_iter()
            .filter(|(_, v)| !v.is_null())
            .map(|(name, v)| format!("{name}={v}"))
            .collect();
        Ok(format!(
            "<{} \"{}\": {}>",
            self.kind.one(),
            self.id,
            fields.join(", ")
        ))
    }
}

/// A grid as its equipment: load it once, change it, and analyse it in several ways.
///
/// `nodes`, `switches`, `lines`, `transformers`, `transformers3`, `loads`, `generators`,
/// `external_grids`, `shunts`, `dc_nodes`, `dc_lines`, `converters`, `areas` and `measurements` hold
/// the elements by id. Powers are in MW and MVAr, voltages in kV, impedances in ohm, admittances in
/// siemens, angles in degrees.
///
///     m = gridoxide.Model.load("case14.m")
///     before = m.power_flow()
///     m.loads["load 9"].p = 50
///     after = m.power_flow()
#[pyclass(frozen, module = "gridoxide", name = "Model")]
pub struct PyModel {
    model: Shared,
    workers: Workers,
}

impl PyModel {
    fn table(&self, kind: Kind) -> PyTable {
        PyTable {
            model: self.model.clone(),
            kind,
        }
    }
}

impl From<Model> for PyModel {
    fn from(model: Model) -> Self {
        Self {
            model: Arc::new(Mutex::new(model)),
            workers: Workers::default(),
        }
    }
}

impl PyModel {
    /// Runs `f` on the model under its lock, its error as Python's.
    pub(super) fn with_model<R>(
        &self,
        f: impl FnOnce(&Model) -> Result<R, ModelError>,
    ) -> PyResult<R> {
        f(&lock(&self.model)).map_err(analysis_error)
    }
}

/// Where Newton's method starts, by its name in Python.
pub(super) fn parse_init(init: &str) -> PyResult<PowerFlowInit> {
    match init {
        "flat" => Ok(PowerFlowInit::Flat),
        "linear_impedance" => Ok(PowerFlowInit::LinearImpedance),
        "dc" => Ok(PowerFlowInit::Dc),
        other => Err(PyValueError::new_err(format!(
            "unknown init '{other}', expected 'flat', 'linear_impedance' or 'dc'"
        ))),
    }
}

#[pymethods]
impl PyModel {
    /// A model without equipment. `base_mva` is the base of its per-unit values.
    #[new]
    #[pyo3(signature = (base_mva=100.0))]
    fn new(base_mva: f64) -> Self {
        Model::new(base_mva).into()
    }

    /// Reads a grid from a MATPOWER case (`.m`), a power-grid-model input document (`.json`), a
    /// UCTE-DEF (`.uct`) or IIDM file (`.xiidm`), PSS/E (`.raw`, `.rawx`) or PowerFactory data
    /// (`.dgs`), or CGMES profiles: the directory they are in, or a list of them.
    ///
    /// `frequency` is what the capacitances of a power-grid-model document are taken at, Hz.
    ///
    /// `buses` is for CGMES, and for PSS/E and PowerFactory, which are converted to it. With `"switches"` the nodes are the `ConnectivityNode`s, where the
    /// profiles have them, and the switches join them as they stand, so opening one changes the
    /// buses. With `"reported"` the nodes are the `TopologicalNode`s of the TP profile, which are
    /// the buses other programs report; switches inside one have no influence.
    ///
    /// `measurements` is a file of measurements for these or a MATPOWER case, which do not
    /// have their own. A `.gridox.json` file beside the profiles is read without it.
    #[staticmethod]
    #[pyo3(signature = (path, *, frequency=50.0, buses="switches", measurements=None))]
    fn load(
        py: Python<'_>,
        path: &Bound<'_, PyAny>,
        frequency: f64,
        buses: &str,
        measurements: Option<PathBuf>,
    ) -> PyResult<Self> {
        let paths = match path.extract::<PathBuf>() {
            Ok(path) => vec![path],
            Err(_) => path.extract::<Vec<PathBuf>>()?,
        };
        let buses = match buses {
            "switches" => crate::load::Buses::Switches,
            "reported" => crate::load::Buses::Reported,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown buses '{other}', expected 'switches' or 'reported'"
                )));
            }
        };
        let options = crate::load::ReadOptions {
            frequency,
            buses,
            measurements,
        };
        py.detach(|| crate::load::model(&paths, &options))
            .map(Self::from)
            .map_err(PyValueError::new_err)
    }

    /// A model of its own with the same equipment: a change to one is not in the other.
    fn copy(&self) -> Self {
        lock(&self.model).clone().into()
    }

    fn __copy__(&self) -> Self {
        self.copy()
    }

    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.copy()
    }

    #[getter]
    fn name(&self) -> String {
        lock(&self.model).name.clone()
    }

    #[getter]
    fn base_mva(&self) -> f64 {
        lock(&self.model).base_mva
    }

    /// What reading the file decided or left out.
    #[getter]
    fn notes(&self) -> Vec<PyNote> {
        notes(&lock(&self.model).notes)
    }

    #[getter]
    fn nodes(&self) -> PyTable {
        self.table(Kind::Nodes)
    }

    #[getter]
    fn switches(&self) -> PyTable {
        self.table(Kind::Switches)
    }

    #[getter]
    fn lines(&self) -> PyTable {
        self.table(Kind::Lines)
    }

    #[getter]
    fn transformers(&self) -> PyTable {
        self.table(Kind::Transformers)
    }

    /// Three-winding transformers.
    #[getter]
    fn transformers3(&self) -> PyTable {
        self.table(Kind::Transformers3)
    }

    #[getter]
    fn loads(&self) -> PyTable {
        self.table(Kind::Loads)
    }

    #[getter]
    fn generators(&self) -> PyTable {
        self.table(Kind::Generators)
    }

    #[getter]
    fn external_grids(&self) -> PyTable {
        self.table(Kind::ExternalGrids)
    }

    #[getter]
    fn shunts(&self) -> PyTable {
        self.table(Kind::Shunts)
    }

    #[getter]
    fn dc_nodes(&self) -> PyTable {
        self.table(Kind::DcNodes)
    }

    #[getter]
    fn dc_lines(&self) -> PyTable {
        self.table(Kind::DcLines)
    }

    /// Converters between an AC node and two DC nodes.
    #[getter]
    fn converters(&self) -> PyTable {
        self.table(Kind::Converters)
    }

    /// Control areas. A node names the one it is in.
    #[getter]
    fn areas(&self) -> PyTable {
        self.table(Kind::Areas)
    }

    /// What `state_estimation` fits the state to. `at` is where, as a dict: `{"node": id}`,
    /// `{"bus": id}` for what is measured of a bus as a whole, `{"branch": {"id": id, "end": 0}}`, or
    /// the id of a `load`, `generator`, `external_grid`, `shunt` or `converter`.
    ///
    ///     m.measurements.add("U1", at={"node": "a"}, voltage=110.4, sigma=0.5)
    ///     m.measurements.add("S1", at={"load": "house"}, p=3.1, q=0.9, sigma=0.05)
    #[getter]
    fn measurements(&self) -> PyTable {
        self.table(Kind::Measurements)
    }

    /// Solves the power flow, balanced or, with `three_phase=True`, of phases a, b and c.
    ///
    /// `enforce_q_limits`, `tol` (per unit) and `max_iter` are for the balanced one. Raises
    /// `RuntimeError` if it does not converge, and `ValueError` for a model it cannot take.
    ///
    /// `control_taps=True` moves the tap changers that have a `control` to hold what it says. The
    /// model keeps its positions; those found are in the result's `taps`.
    ///
    /// `control_areas=True` moves the generators until each area has the `export` it is to, but for
    /// the one with the angle reference. The result's `generators` have what that took.
    ///
    /// `sharing` is who takes up what the schedule lacks: `"reference"`, what is at the angle
    /// reference; `"capability"`, the generators in service that participate, by their `p_max`; or
    /// `"equal"`, the nodes where a generator holds a voltage, each alike.
    ///
    /// `method` is `"newton_raphson"`, or `"linear_impedance"`, with every load and generator a
    /// constant admittance: one linear solve, a start rather than a solution. `init` is where
    /// Newton's method starts: `"linear_impedance"` from that solve, `"flat"` from 1 per unit and
    /// the set-points, or `"dc"` from the angles of a DC power flow.
    ///
    /// A generator or converter that holds the voltage of another node always does; the result's
    /// `remote` says what each reached.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (three_phase=false, *, enforce_q_limits=None, control_taps=false, control_areas=false, sharing="reference", method="newton_raphson", init="linear_impedance", tol=None, max_iter=None))]
    fn power_flow(
        &self,
        py: Python<'_>,
        three_phase: bool,
        enforce_q_limits: Option<bool>,
        control_taps: bool,
        control_areas: bool,
        sharing: &str,
        method: &str,
        init: &str,
        tol: Option<f64>,
        max_iter: Option<usize>,
    ) -> PyResult<PyPowerFlow> {
        if three_phase {
            if enforce_q_limits.is_some()
                || control_taps
                || control_areas
                || sharing != "reference"
                || method != "newton_raphson"
                || init != "linear_impedance"
                || tol.is_some()
                || max_iter.is_some()
            {
                return Err(PyValueError::new_err(
                    "enforce_q_limits, control_taps, control_areas, sharing, method, init, tol \
                     and max_iter are for a balanced power flow",
                ));
            }
            let result = py.detach(|| {
                let model = lock(&self.model);
                (model.power_flow_3ph()).map(|flow| Whole(model.nodes.clone(), flow))
            });
            return PyPowerFlow::new(result.map_err(analysis_error)?);
        }
        let method = match method {
            "newton_raphson" => PowerFlowMethod::NewtonRaphson,
            "linear_impedance" => PowerFlowMethod::LinearImpedance,
            "dc" => {
                return Err(PyValueError::new_err(
                    "the DC power flow is Model.dc_power_flow()",
                ));
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown method '{other}', expected 'newton_raphson' or 'linear_impedance'"
                )));
            }
        };
        let init = parse_init(init)?;
        let sharing: ImbalanceSharing = sharing.parse().map_err(PyValueError::new_err)?;
        let mut options = PowerFlowOptions {
            method,
            init,
            distribute_slack: (lock(&self.model).slack_distribution(sharing))
                .map_err(analysis_error)?,
            ..Default::default()
        };
        options.enforce_q_limits = enforce_q_limits.unwrap_or(options.enforce_q_limits);
        options.control_taps = control_taps;
        if control_areas {
            options.area_interchange = Some(
                lock(&self.model)
                    .area_interchange()
                    .map_err(analysis_error)?,
            );
        }
        options.tol = tol.unwrap_or(options.tol);
        options.max_iter = max_iter.unwrap_or(options.max_iter);
        let result = py.detach(|| lock(&self.model).power_flow_lazy(options));
        PyPowerFlow::new(result.map_err(analysis_error)?)
    }

    /// Solves the power flow with each change of `scenarios`, in parallel: Newton's method alone,
    /// without reactive limits, tap changers or other outer loops. Each starts from the model as it
    /// is.
    ///
    /// A scenario is a dict of what it changes: `"loads"`, load id to `(p, q)` in MW and MVAr;
    /// `"generators"`, generator id to `p` in MW; and `"out"`, the ids of branches out of service,
    /// named as `ModelDcPowerFlow.branches` names them. `{}` is the model as it is.
    ///
    /// A sweep that changes the same loads and generators in every scenario can be one dict of
    /// arrays instead: `{"loads": (ids, p, q), "generators": (ids, p)}`, each of `p` and `q` a
    /// float64 array with a row per scenario and a column per id. The results are the same, and it
    /// is much faster to make and to read.
    ///
    /// `start` is where each starts: `"linear"`, a linear solve of its own, or `"base"`, the model's
    /// power flow, solved first, for changes around one operating point. `init` is where that power
    /// flow starts, as `power_flow` takes it; only with `start="base"`. `threads` is by default one
    /// per core; the model keeps the workers, with the factorization's pattern each worked out, for
    /// the next call with as many. `backend` is how the Newton step is solved: `"klu_native"`,
    /// `"scalar"`, `"block"` or, built with the `klu` feature, `"klu"`.
    ///
    /// Raises `ValueError` for an id the model does not have, for a load or generator whose power
    /// follows the voltage, and where the power flow to start from does not converge.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (scenarios, *, threads=None, start="linear", init=None, tol=None, max_iter=None, backend=None))]
    fn power_flows(
        &self,
        py: Python<'_>,
        scenarios: &Bound<'_, PyAny>,
        threads: Option<usize>,
        start: &str,
        init: Option<&str>,
        tol: Option<f64>,
        max_iter: Option<usize>,
        backend: Option<&str>,
    ) -> PyResult<PyPowerFlows> {
        let changes = batch::Scenarios::read(scenarios)?;
        let mut options = crate::model::BatchOptions {
            threads,
            ..Default::default()
        };
        options.start = match start {
            "linear" => crate::model::Start::Linear,
            "base" => crate::model::Start::Base,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown start '{other}', expected 'linear' or 'base'"
                )));
            }
        };
        if let Some(init) = init {
            if options.start != crate::model::Start::Base {
                return Err(PyValueError::new_err(
                    "init is where the model's power flow starts, which only start='base' solves",
                ));
            }
            options.init = parse_init(init)?;
        }
        options.tol = tol.unwrap_or(options.tol);
        options.max_iter = max_iter.unwrap_or(options.max_iter);
        if let Some(backend) = backend {
            options.backend = super::parse_backend(backend)?;
        }
        let found = py.detach(|| changes.solve(&lock(&self.model), options));
        PyPowerFlows::new(py, found.map_err(analysis_error)?)
    }

    /// The network as the solvers take it, as plain arrays by bus: see `ModelArrays`.
    fn arrays(&self) -> PyResult<PyArrays> {
        self.with_model(PyArrays::new)
    }

    /// Solves the DC power flow: the angles alone, every voltage at 1 per unit and no losses, and a
    /// shunt's conductance a load at nominal voltage, as MATPOWER's `rundcpf` has it. The result
    /// keeps the factorization, for the sensitivity factors and outages: see `ModelDcPowerFlow`.
    ///
    /// `approximation` is the susceptance of a branch: `"ignore_r"` for 1/x, or `"ignore_g"` for
    /// x/(r²+x²).
    ///
    /// Raises `ValueError` where the susceptance matrix is singular.
    #[pyo3(signature = (*, approximation="ignore_r"))]
    fn dc_power_flow(&self, py: Python<'_>, approximation: &str) -> PyResult<PyDcPowerFlow> {
        let options = crate::powerflow::linear::DcOptions {
            approximation: super::parse_dc_approximation(approximation, "approximation")?,
            ..Default::default()
        };
        let found = py.detach(|| lock(&self.model).dc_power_flow(options));
        let found = found.map_err(analysis_error)?;
        Ok(PyDcPowerFlow::new(found, self.workers.clone()))
    }

    /// Solves the power flow, and factorizes its Jacobian where it ends, for what small changes there
    /// do to voltages, flows and losses: see `ModelAcSensitivity`.
    ///
    /// The options are those of `power_flow`. Raises `ValueError` where it does not converge: there
    /// is no state to change then.
    #[pyo3(signature = (*, enforce_q_limits=false, control_taps=false, sharing="reference", tol=None, max_iter=None))]
    fn ac_sensitivity(
        &self,
        py: Python<'_>,
        enforce_q_limits: bool,
        control_taps: bool,
        sharing: &str,
        tol: Option<f64>,
        max_iter: Option<usize>,
    ) -> PyResult<PyAcSensitivity> {
        let sharing = sharing.parse().map_err(PyValueError::new_err)?;
        let default = PowerFlowOptions::default();
        let (nodes, found) = py.detach(|| {
            let model = lock(&self.model);
            let found = model.slack_distribution(sharing).and_then(|sharing| {
                model.ac_sensitivity(PowerFlowOptions {
                    enforce_q_limits,
                    control_taps,
                    distribute_slack: sharing,
                    tol: tol.unwrap_or(default.tol),
                    max_iter: max_iter.unwrap_or(default.max_iter),
                    ..Default::default()
                })
            });
            (model.nodes.clone(), found)
        });
        let found = found.map_err(analysis_error)?;
        let flow = PyPowerFlow::new(Whole(nodes, found.flow().clone()))?;
        Ok(PyAcSensitivity::new(found, Py::new(py, flow)?))
    }

    /// The reactive power it takes to hold `node` at each voltage from `v_max` down to `v_min`, by
    /// `step`, all per unit of its nominal voltage: its Q-V curve, and the margin at the nose.
    ///
    /// What holds the node is a condenser without limits; everything else keeps its reactive limits
    /// if `enforce_q_limits`. `refine` finds the nose from a parabola through the points around
    /// the lowest. `tol` (per unit) and `max_iter` are each point's power flow's.
    ///
    /// Raises `ValueError` for a node that holds the angle reference, is out of service or has no
    /// supply, and for an empty range.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (node, *, v_max=1.10, v_min=0.40, step=0.01, refine=true, enforce_q_limits=false, tol=None, max_iter=None))]
    fn qv_curve(
        &self,
        py: Python<'_>,
        node: &str,
        v_max: f64,
        v_min: f64,
        step: f64,
        refine: bool,
        enforce_q_limits: bool,
        tol: Option<f64>,
        max_iter: Option<usize>,
    ) -> PyResult<PyQvCurve> {
        let mut options = crate::model::QvOptions {
            v_max,
            v_min,
            step,
            refine,
            ..Default::default()
        };
        let pf = &mut options.power_flow;
        pf.enforce_q_limits = enforce_q_limits;
        pf.tol = tol.unwrap_or(pf.tol);
        pf.max_iter = max_iter.unwrap_or(pf.max_iter);
        let curve = py.detach(|| lock(&self.model).qv_curve(node, options));
        PyQvCurve::new(py, curve.map_err(analysis_error)?)
    }

    /// Lets the loads grow, all by one factor and each at its power factor, until the voltage
    /// collapses: how far they can, the P-V curve on the way, and the nodes that give way.
    ///
    /// `loads` are the ids of those that grow, all without it. `sharing` is who feeds the growth, as
    /// for `security_analysis`. With `enforce_q_limits`, generators stop holding their voltage at a
    /// reactive limit: without, the margin is larger than the grid has. `max_steps` bounds the
    /// steps along the curve; `tol` (per unit) and `max_iter` are those of each solve.
    ///
    /// Raises `ValueError` if no load can grow, a load depends on the voltage, or the power flow
    /// before they grow does not converge.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (loads=None, *, sharing="capability", enforce_q_limits=false, max_steps=None, tol=None, max_iter=None))]
    fn continuation(
        &self,
        py: Python<'_>,
        loads: Option<Vec<String>>,
        sharing: &str,
        enforce_q_limits: bool,
        max_steps: Option<usize>,
        tol: Option<f64>,
        max_iter: Option<usize>,
    ) -> PyResult<PyContinuation> {
        let default = crate::model::ContinuationOptions::default();
        let options = crate::model::ContinuationOptions {
            loads,
            sharing: sharing.parse().map_err(PyValueError::new_err)?,
            enforce_q_limits,
            max_steps: max_steps.unwrap_or(default.max_steps),
            tol: tol.unwrap_or(default.tol),
            max_iter: max_iter.unwrap_or(default.max_iter),
        };
        let (nodes, found) = py.detach(|| {
            let model = lock(&self.model);
            (model.nodes.clone(), model.continuation(options))
        });
        PyContinuation::new(py, nodes, found.map_err(analysis_error)?)
    }

    /// Finds the cheapest dispatch of the generators within the limits of the model. Every generator
    /// in service needs a cost and its limits.
    ///
    /// Raises `RuntimeError` if it finds none, and `ValueError` for a model it cannot take.
    #[pyo3(signature = (*, tol=None, max_iter=None))]
    fn optimal_power_flow(
        &self,
        py: Python<'_>,
        tol: Option<f64>,
        max_iter: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        #[cfg(not(feature = "opf"))]
        {
            let _ = (py, tol, max_iter);
            Err(PyRuntimeError::new_err(
                "this build has no optimal power flow: it needs the `opf` feature",
            ))
        }
        #[cfg(feature = "opf")]
        {
            let mut options = crate::opf::ac::AcOpfOptions::default();
            options.nlp.tolerance = tol.unwrap_or(options.nlp.tolerance);
            options.nlp.max_iterations = max_iter.unwrap_or(options.nlp.max_iterations);
            let result = py
                .detach(|| crate::opf::from_model::solve(&lock(&self.model), options))
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok(Py::new(py, PyOptimalPowerFlow::new(py, result)?)?.into_any())
        }
    }

    /// Solves the grid as it is and after each contingency, and holds what flows against the limits
    /// of the lines and transformers: `rating_a`, `temporary_a` and `rating_mva`.
    ///
    /// `contingencies` is a dict of an id for each to a list of the ids of what goes out of service:
    /// branches, generators, loads, nodes, switches or DC equipment. Without it, each line and
    /// each transformer in service goes out alone.
    ///
    /// `sharing` is who takes up what the schedule lacks: `"capability"`, the generators in service
    /// whose `participates` is true, by their `p_max`; `"reference"`, what is at the angle
    /// reference; or `"equal"`, every bus where a generator holds a voltage, alike.
    ///
    /// Raises `ValueError` if the base case does not converge.
    #[pyo3(signature = (contingencies=None, *, sharing="capability", enforce_q_limits=false, tol=None, max_iter=None))]
    fn security_analysis(
        &self,
        py: Python<'_>,
        contingencies: Option<&Bound<'_, PyDict>>,
        sharing: &str,
        enforce_q_limits: bool,
        tol: Option<f64>,
        max_iter: Option<usize>,
    ) -> PyResult<PySecurityAnalysis> {
        let options = security::options(sharing, enforce_q_limits, tol, max_iter)?;
        let contingencies = contingencies.map(security::contingencies).transpose()?;
        py.detach(|| PySecurityAnalysis::solve(&lock(&self.model), contingencies, options))
    }

    /// Simulates what the machines and voltages do over time, from the state a power flow finds.
    /// Only in a build with the `dynamics` feature.
    ///
    /// Each generator needs its `dynamics`, unless it is a wind or solar unit or `typical_data` is
    /// set: then one without is a typical machine of its `source`, on its `rated_mva`.
    ///
    /// `events` is a list of dicts with the time `t` in seconds and the `kind`: `"fault"` at a
    /// `node`, if wanted with `r` and `x` in ohm, and `"clear_fault"`; `"branch_trip"` and
    /// `"branch_close"` of a `branch`; `"generator_trip"` of a `generator`; and `"load_step"`, what a
    /// `node` draws more, `p` in MW and `q` in MVAr.
    ///
    /// The result's series are named after the elements: `"<generator>.omega"`, `"<node>.vmag"`.
    /// Nodes that switches join are one bus, named after the first. `speed_voltages` is as for
    /// `gridoxide.dynamics`.
    ///
    /// Raises `ValueError` if the power flow does not converge or a generator's data is missing.
    #[cfg(feature = "dynamics")]
    #[pyo3(signature = (events=None, *, stop=10.0, step=0.005, f_nom=50.0, speed_voltages=false, typical_data=false, backend=None))]
    #[allow(clippy::too_many_arguments)]
    fn simulate(
        &self,
        py: Python<'_>,
        events: Option<Vec<Bound<'_, PyAny>>>,
        stop: f64,
        step: f64,
        f_nom: f64,
        speed_voltages: bool,
        typical_data: bool,
        backend: Option<&str>,
    ) -> PyResult<super::DynamicsResult> {
        use crate::dynamics::{DynamicsOptions, from_model, run_dynamics};

        let disturbances = (events.unwrap_or_default().iter())
            .map(|event| {
                serde_json::from_value::<from_model::Disturbance>(from_py(event)?)
                    .map_err(|e| PyValueError::new_err(format!("event: {e}")))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let backend = super::dynamics_backend(backend)?;
        let options = from_model::Options {
            f_nom,
            speed_voltages,
            typical_data,
            ..Default::default()
        };
        py.detach(|| {
            let mut dynamics = from_model::build(&lock(&self.model), &options)?;
            let mut events = Vec::new();
            for disturbance in &disturbances {
                events.extend(dynamics.events(disturbance)?);
            }
            let mut report = run_dynamics(
                &mut dynamics.system,
                &DynamicsOptions {
                    end_time: stop,
                    step,
                    events,
                    backend,
                    ..Default::default()
                },
            );
            dynamics.name_buses(&mut report.trajectory);
            let mut result = super::DynamicsResult::new(report, &dynamics.system);
            let notes = dynamics.notes.iter().map(ToString::to_string);
            result.warnings.splice(0..0, notes);
            Ok(result)
        })
        .map_err(analysis_error)
    }

    /// The currents of a short circuit, and what feeds it.
    ///
    /// `fault` is a node's id, for a three-phase one without an impedance of its own, or a dict:
    /// `node`, `type` (`"three_phase"`, `"single_phase_to_ground"`, `"two_phase"` or
    /// `"two_phase_to_ground"`), and if wanted `phase` (`"a"`, `"b"`, `"c"`, `"ab"`, `"ac"`, `"bc"`)
    /// and the fault's `r` and `x`, ohm.
    ///
    /// `method` is `"iec60909"` for the standard's equivalent voltage source, or `"sources"` for each
    /// external grid behind its own voltage, which is power-grid-model's and takes a list of faults
    /// that are there at the same time.
    ///
    /// `scaling` is `"max"` for the largest current, which equipment has to bear, or `"min"` for the
    /// smallest, which protection has to notice. `breaking_delay` is how long after the fault a
    /// breaker opens at the earliest, s.
    #[pyo3(signature = (fault, *, method="iec60909", scaling="max", breaking_delay=0.1))]
    fn short_circuit(
        &self,
        py: Python<'_>,
        fault: &Bound<'_, PyAny>,
        method: &str,
        scaling: &str,
        breaking_delay: f64,
    ) -> PyResult<PyShortCircuit> {
        let method = match method {
            "iec60909" => ShortCircuitMethod::Iec60909,
            "sources" => ShortCircuitMethod::Sources,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown method '{other}', expected 'iec60909' or 'sources'"
                )));
            }
        };
        let options = ShortCircuitOptions {
            method,
            scaling: voltage_scaling(scaling)?,
            breaking_delay,
        };
        let faults = if fault.is_instance_of::<PyString>() || fault.cast::<PyMapping>().is_ok() {
            vec![one_fault(fault)?]
        } else {
            fault
                .try_iter()?
                .map(|f| one_fault(&f?))
                .collect::<PyResult<_>>()?
        };
        let result = py
            .detach(|| lock(&self.model).short_circuit(&faults, options))
            .map_err(analysis_error)?;
        PyShortCircuit::new(py, &result)
    }

    /// The initial short-circuit current of a fault at each node in service, A, as a dict by node,
    /// by IEC 60909's method. `type` and `scaling` are those of `short_circuit`.
    #[pyo3(signature = (r#type="three_phase", *, scaling="max"))]
    fn short_circuit_currents(
        &self,
        py: Python<'_>,
        r#type: &str,
        scaling: &str,
    ) -> PyResult<Py<PyDict>> {
        let kind: FaultType = serde_json::from_value(Value::String(r#type.into()))
            .map_err(|e| PyValueError::new_err(format!("type: {e}")))?;
        let scaling = voltage_scaling(scaling)?;
        let currents = py
            .detach(|| {
                let model = lock(&self.model);
                IecNetwork::new(&model, scaling)?.currents(&model, kind)
            })
            .map_err(analysis_error)?;
        by_id(py, &currents, |py, ik| ik.to_py(py))
    }

    /// The state that the model's `measurements` fit best, balanced or, with `three_phase=True`, of
    /// phases a, b and c.
    ///
    /// `method` is `"newton_raphson"`, or `"iterative_linear"`, whose steps are cheaper and less
    /// exact. `zero_injection=False` lets a bus without load, generator, converter and external grid
    /// feed in what the measurements say instead of nothing. `tol` is per unit; `backend` is as for
    /// `compile`. Of the `suspects` values that fit worst, the residuals have a normalized one.
    ///
    /// `partial=True` estimates the part of the grid that the measurements determine where they do not
    /// determine all; the result's `undetermined` has the other nodes.
    ///
    /// Raises `RuntimeError` if it does not converge or too little is measured, and `ValueError` for a
    /// model it cannot take.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (three_phase=false, *, method="newton_raphson", zero_injection=true, tol=None, max_iter=None, backend="klu_native", suspects=20, partial=false))]
    fn state_estimation(
        &self,
        py: Python<'_>,
        three_phase: bool,
        method: &str,
        zero_injection: bool,
        tol: Option<f64>,
        max_iter: Option<usize>,
        backend: &str,
        suspects: usize,
        partial: bool,
    ) -> PyResult<PyStateEstimation> {
        let mut options = estimation::options(method, zero_injection, tol, max_iter, backend)?;
        options.suspects = suspects;
        options.partial = partial;
        if three_phase {
            let r = py.detach(|| lock(&self.model).state_estimation_lazy::<[f64; 3]>(&options));
            return PyStateEstimation::converged(r);
        }
        let r = py.detach(|| lock(&self.model).state_estimation_lazy::<f64>(&options));
        PyStateEstimation::converged(r)
    }

    /// Estimates the state once per scenario, on `threads` threads, or as many as there are cores for
    /// 0. A scenario is a dict from a measurement's id to the fields that are different in it, or to
    /// `None` where the reading is missing: `[{"U1": {"voltage": 109.8}}, {"U1": None}]`.
    ///
    /// Returns a list of results. One that does not converge has `converged=False` and no state.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (scenarios, three_phase=false, *, method="newton_raphson", zero_injection=true, tol=None, max_iter=None, backend="klu_native", threads=0))]
    fn state_estimation_batch(
        &self,
        py: Python<'_>,
        scenarios: &Bound<'_, PyAny>,
        three_phase: bool,
        method: &str,
        zero_injection: bool,
        tol: Option<f64>,
        max_iter: Option<usize>,
        backend: &str,
        threads: usize,
    ) -> PyResult<Vec<PyStateEstimation>> {
        fn all<T: Phased + PerPhase>(
            results: Result<Vec<StateEstimation<T>>, ModelError>,
        ) -> PyResult<Vec<PyStateEstimation>> {
            let results = results.map_err(analysis_error)?;
            let lazy = results.into_iter().map(LazyEstimation::from);
            Ok(lazy.map(PyStateEstimation::new).collect())
        }
        let options = estimation::options(method, zero_injection, tol, max_iter, backend)?;
        // A copy, as reading the scenarios runs Python, which may use the model.
        let model = lock(&self.model).clone();
        let sets = estimation::scenarios(&model, scenarios)?;
        if three_phase {
            let r = py.detach(|| model.state_estimation_batch_3ph(sets, &options, threads));
            return all(r);
        }
        let r = py.detach(|| model.state_estimation_batch(sets, &options, threads));
        all(r)
    }

    /// What the model's `measurements` do not determine.
    #[pyo3(signature = (three_phase=false, *, zero_injection=true))]
    fn observability(
        &self,
        py: Python<'_>,
        three_phase: bool,
        zero_injection: bool,
    ) -> PyResult<PyObservability> {
        py.detach(|| lock(&self.model).observability(three_phase, zero_injection))
            .map(PyObservability::from)
            .map_err(analysis_error)
    }

    fn __repr__(&self) -> String {
        let m = lock(&self.model);
        format!(
            "<Model \"{}\": {} nodes, {} lines, {} transformers, {} loads, {} generators>",
            m.name,
            m.nodes.len(),
            m.lines.len(),
            m.transformers.len() + m.transformers3.len(),
            m.loads.len(),
            m.generators.len()
        )
    }
}

type Make<T> = dyn Fn(Python<'_>) -> PyResult<Py<T>> + Send + Sync;

/// A dict or list of a result, made when it is first read: Python objects for every branch of a
/// large grid take about as long as solving it, and most who solve read the voltages.
pub(super) struct Made<T> {
    make: Box<Make<T>>,
    made: PyOnceLock<Py<T>>,
}

impl<T> Made<T> {
    /// What `make` makes of `of`.
    pub(super) fn of<R: Send + Sync + 'static>(
        of: &Arc<R>,
        make: impl Fn(Python<'_>, &R) -> PyResult<Py<T>> + Send + Sync + 'static,
    ) -> Self {
        let of = of.clone();
        Self {
            make: Box::new(move |py| make(py, &of)),
            made: PyOnceLock::new(),
        }
    }

    pub(super) fn get(&self, py: Python<'_>) -> PyResult<&Py<T>> {
        self.made.get_or_try_init(py, || (self.make)(py))
    }
}

/// What reading the attribute gives: the same object every time.
impl<'py, T> IntoPyObject<'py> for &Made<T> {
    type Target = T;
    type Output = Bound<'py, T>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Bound<'py, T>> {
        Ok(self.get(py)?.bind(py).clone())
    }
}

/// A value of a balanced result, a float, or of a three-phase one, a tuple of three.
pub(super) trait Phased: Copy + Send + Sync + 'static {
    fn to_py<'py>(self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>>;
}

impl Phased for f64 {
    fn to_py<'py>(self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(self.into_pyobject(py)?.into_any())
    }
}

impl Phased for [f64; 3] {
    fn to_py<'py>(self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(PyTuple::new(py, self)?.into_any())
    }
}

pub(super) fn by_id<T>(
    py: Python<'_>,
    table: &Table<T>,
    value: impl for<'py> Fn(Python<'py>, &T) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    for (id, item) in table.iter() {
        dict.set_item(id, value(py, item)?)?;
    }
    Ok(dict.unbind())
}

pub(super) fn flow<'py, T: Phased>(py: Python<'py>, f: &Flow<T>) -> PyResult<Bound<'py, PyAny>> {
    Ok(PyTuple::new(py, [f.p.to_py(py)?, f.q.to_py(py)?])?.into_any())
}

pub(super) fn flows<T: Phased, const N: usize>(
    py: Python<'_>,
    table: &Table<[Flow<T>; N]>,
) -> PyResult<Py<PyDict>> {
    by_id(py, table, |py, ends| {
        let ends: Vec<_> = ends.iter().map(|f| flow(py, f)).collect::<PyResult<_>>()?;
        Ok(PyTuple::new(py, ends)?.into_any())
    })
}

pub(super) fn voltage<T: Phased>(
    py: Python<'_>,
    table: &Table<Voltage<T>>,
    of: fn(&Voltage<T>) -> T,
) -> PyResult<Py<PyDict>> {
    by_id(py, table, |py, v| of(v).to_py(py))
}

fn converter<'py, T: Phased>(py: Python<'py>, c: &ConverterFlow<T>) -> PyResult<Bound<'py, PyAny>> {
    let dict = PyDict::new(py);
    dict.set_item("p", c.p.to_py(py)?)?;
    dict.set_item("q", c.q.to_py(py)?)?;
    dict.set_item("dc_kv", c.dc_kv)?;
    dict.set_item("dc_current", c.dc_current)?;
    dict.set_item("loss", c.loss)?;
    Ok(dict.into_any())
}

fn tap(py: Python<'_>, t: &TapResult) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("transformer", &t.transformer)?;
    dict.set_item("winding", t.winding)?;
    dict.set_item("before", t.before)?;
    dict.set_item("position", t.position)?;
    let outcome = match t.outcome {
        ControllerOutcome::InDeadband => "in_deadband",
        ControllerOutcome::AtLimit => "at_limit",
        ControllerOutcome::Closest => "closest",
        ControllerOutcome::Insensitive => "insensitive",
        ControllerOutcome::Hunting => "hunting",
        ControllerOutcome::Unfinished => "unfinished",
    };
    dict.set_item("outcome", outcome)?;
    Ok(dict.unbind())
}

fn island(py: Python<'_>, i: &Island) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    // A result that did not converge raises before this.
    let status = match i.status {
        IslandStatus::NoReferenceBus => "no_reference",
        IslandStatus::AmbiguousReferenceBus => "several_references",
        IslandStatus::Converged | IslandStatus::MaxIterationsReached | IslandStatus::Singular => {
            "converged"
        }
    };
    dict.set_item("status", status)?;
    dict.set_item("nodes", &i.nodes)?;
    dict.set_item("references", &i.references)?;
    dict.set_item("mismatch", i.mismatch)?;
    dict.set_item("shared", i.shared)?;
    Ok(dict.unbind())
}

fn remote(py: Python<'_>, r: &RemoteVoltage) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("machine", &r.machine)?;
    dict.set_item("node", &r.node)?;
    dict.set_item("target", r.target)?;
    dict.set_item("reached", r.reached)?;
    dict.set_item("setpoint", r.setpoint)?;
    dict.set_item("moves", r.moves)?;
    let outcome = match r.outcome {
        RemoteOutcome::Held => "held",
        RemoteOutcome::Insensitive => "insensitive",
        RemoteOutcome::Unfinished => "unfinished",
        RemoteOutcome::AtReactiveLimit => "at_reactive_limit",
    };
    dict.set_item("outcome", outcome)?;
    Ok(dict.unbind())
}

fn voltage_scaling(name: &str) -> PyResult<VoltageScaling> {
    match name {
        "max" => Ok(VoltageScaling::Maximum),
        "min" => Ok(VoltageScaling::Minimum),
        other => Err(PyValueError::new_err(format!(
            "unknown scaling '{other}', expected 'max' or 'min'"
        ))),
    }
}

fn one_fault(fault: &Bound<'_, PyAny>) -> PyResult<Fault> {
    if let Ok(node) = fault.cast::<PyString>() {
        return Ok(Fault::bolted(node.to_string(), FaultType::ThreePhase));
    }
    serde_json::from_value(from_py(fault)?)
        .map_err(|e| PyValueError::new_err(format!("a fault: {e}")))
}

/// What one fault draws. Currents are in A.
#[pyclass(frozen, get_all, module = "gridoxide", name = "ModelFault")]
pub struct PyFault {
    node: String,
    r#type: Py<PyAny>,
    /// Into the fault: phases a, b and c, as complex numbers.
    current: Py<PyAny>,
    /// The largest of the phases: the initial symmetrical short-circuit current.
    ik: f64,
    /// √3 · nominal voltage · `ik`, MVA.
    power_mva: f64,
    /// What flows to earth.
    earth: f64,
    /// The highest instantaneous value, by IEC 60909. `None` for a fault to earth on one or two
    /// phases.
    peak: Option<f64>,
    /// The symmetrical current a breaker has to open, by IEC 60909.
    breaking: Option<f64>,
    /// What the fault sees of the grid in the zero, positive and negative sequence, ohm, by IEC
    /// 60909. `None` where a sequence has no path to earth.
    impedance: Py<PyAny>,
}

/// A short circuit by the ids of the model. A current or voltage is a tuple of complex numbers for
/// phases a, b and c, in A, or per unit of the node's nominal voltage.
#[pyclass(frozen, get_all, module = "gridoxide", name = "ModelShortCircuit")]
pub struct PyShortCircuit {
    /// In the order they were given.
    faults: Vec<Py<PyFault>>,
    /// Node id to its voltage to earth during the fault. A node nothing feeds is not in it.
    voltages: Py<PyDict>,
    /// Id to the current into it at `from` and at `to`.
    lines: Py<PyDict>,
    transformers: Py<PyDict>,
    /// Three-winding transformers, with three ends.
    transformers3: Py<PyDict>,
    /// Id to what it feeds in.
    generators: Py<PyDict>,
    /// Motors, and other loads with an `infeed`.
    loads: Py<PyDict>,
    external_grids: Py<PyDict>,
    /// Id to what it draws.
    shunts: Py<PyDict>,
    /// IEC 60909's correction factors: `(id, factor, value)`.
    corrections: Vec<(String, String, f64)>,
    /// Data the model does not have, and what was taken instead: `(kind, id, what)`.
    assumed: Vec<(String, String, String)>,
    /// What may feed the fault but is not in the result, for want of data: `(kind, id, what)`.
    left_out: Vec<(String, String, String)>,
}

impl PyShortCircuit {
    fn new(py: Python<'_>, r: &ShortCircuit) -> PyResult<Self> {
        fn phases<'py>(py: Python<'py>, v: &[Complex<f64>; 3]) -> PyResult<Bound<'py, PyAny>> {
            Ok(PyTuple::new(py, v.map(|v| complex(py, v)))?.into_any())
        }
        fn complex(py: Python<'_>, v: Complex<f64>) -> Bound<'_, PyComplex> {
            PyComplex::from_doubles(py, v.re, v.im)
        }
        fn ends<const N: usize>(
            py: Python<'_>,
            table: &Table<[[Complex<f64>; 3]; N]>,
        ) -> PyResult<Py<PyDict>> {
            by_id(py, table, |py, ends| {
                let ends: Vec<_> = ends
                    .iter()
                    .map(|i| phases(py, i))
                    .collect::<PyResult<_>>()?;
                Ok(PyTuple::new(py, ends)?.into_any())
            })
        }
        let decisions = |of: &[crate::model::Decision]| {
            of.iter()
                .map(|d| (d.kind.to_string(), d.id.clone(), d.what.clone()))
                .collect()
        };
        let faults = r
            .faults
            .iter()
            .map(|f| {
                let kind = serde_json::to_value(f.fault.kind).expect("a name");
                let impedance = f.impedance.map(|z| z.map(|z| complex(py, z)));
                Py::new(
                    py,
                    PyFault {
                        node: f.fault.node.clone(),
                        r#type: to_py(py, &kind)?.unbind(),
                        current: phases(py, &f.current)?.unbind(),
                        ik: f.ik,
                        power_mva: f.power_mva,
                        earth: f.earth,
                        peak: f.peak,
                        breaking: f.breaking,
                        impedance: PyTuple::new(py, impedance)?.into_any().unbind(),
                    },
                )
            })
            .collect::<PyResult<_>>()?;
        Ok(Self {
            faults,
            voltages: by_id(py, &r.voltages, phases)?,
            lines: ends(py, &r.lines)?,
            transformers: ends(py, &r.transformers)?,
            transformers3: ends(py, &r.transformers3)?,
            generators: by_id(py, &r.generators, phases)?,
            loads: by_id(py, &r.loads, phases)?,
            external_grids: by_id(py, &r.external_grids, phases)?,
            shunts: by_id(py, &r.shunts, phases)?,
            corrections: (r.corrections.iter())
                .map(|c| (c.id.clone(), c.factor.clone(), c.value))
                .collect(),
            assumed: decisions(&r.assumed),
            left_out: decisions(&r.left_out),
        })
    }
}

/// A solved power flow, by the ids of the model. A value is a float, or of a three-phase power flow
/// a tuple of phases a, b and c.
#[pyclass(frozen, get_all, module = "gridoxide", name = "ModelPowerFlow")]
pub struct PyPowerFlow {
    iterations: usize,
    /// Node id to voltage, per unit of its nominal one.
    v_pu: Made<PyDict>,
    /// Node id to voltage, kV line to line; of a phase, its voltage to ground times √3.
    v_kv: Made<PyDict>,
    /// Node id to voltage angle, degrees.
    angle: Made<PyDict>,
    /// Nodes in service without a connection to a source: they have no voltage.
    unsupplied: Made<PyList>,
    /// Id to `((p, q), (p, q))`: MW and MVAr into it at `from` and at `to`.
    lines: Made<PyDict>,
    transformers: Made<PyDict>,
    /// Three-winding transformers, with three ends.
    transformers3: Made<PyDict>,
    /// Id to `(p, q)`: what it feeds in.
    generators: Made<PyDict>,
    external_grids: Made<PyDict>,
    /// Id to a dict: the `p` and `q` the converter draws from its AC node, MW and MVAr, the voltage
    /// between its DC nodes `dc_kv`, its `dc_current` in A, positive where it feeds the DC side, and
    /// its `loss`, MW.
    converters: Made<PyDict>,
    /// DC node id to its voltage to earth, kV.
    dc_voltages: Made<PyDict>,
    /// DC line id to its current from `from` to `to`, A.
    dc_lines: Made<PyDict>,
    /// Area id to what it exports, MW.
    areas: Made<PyDict>,
    /// A dict for each tap changer that was to hold something: its `transformer` and `winding`, its
    /// `position` and the one `before`, and the `outcome`: `"in_deadband"`, `"at_limit"`,
    /// `"closest"` where no position comes closer, `"insensitive"` where it has no influence on
    /// what it is to hold, `"hunting"` or `"unfinished"`.
    taps: Made<PyList>,
    /// A dict for each generator or converter that holds the voltage of another node: its
    /// `machine`, the `node` it holds, the `target` and what it `reached` there, kV, the
    /// `setpoint` it holds at its own node for it, kV, how often it `moves`, and the `outcome`:
    /// `"held"`, `"insensitive"` where it barely moves that voltage, `"unfinished"`, or
    /// `"at_reactive_limit"`.
    remote: Made<PyList>,
    /// A dict for each part of the grid that nothing joins to the rest: its `status`,
    /// `"converged"`, `"no_reference"` where it has no source, or `"several_references"`; its
    /// `nodes` and the `references` among them; the `mismatch` the solution leaves, MW or MVAr;
    /// and what its generators were moved by together, `shared`, MW, where the imbalance was
    /// shared out.
    islands: Made<PyList>,
    /// The nodes whose machines reached a reactive limit and stopped holding their voltage, in the
    /// order they did.
    q_limited: Made<PyList>,
    /// What was decided for the model where it left something open.
    notes: Made<PyList>,
}

/// What a power flow found, worked out when it is read.
trait Found: Send + Sync + 'static {
    type Value: Phased;
    /// Whether it converged, and in how many iterations.
    fn ended(&self) -> (bool, usize);
    fn voltages(&self) -> &Table<Voltage<Self::Value>>;
    fn unsupplied(&self) -> Vec<String>;
    fn flow(&self) -> Result<&PowerFlow<Self::Value>, ModelError>;
}

impl Found for LazyPowerFlow {
    type Value = f64;

    fn ended(&self) -> (bool, usize) {
        (self.converged, self.iterations)
    }

    fn voltages(&self) -> &Table<Voltage<f64>> {
        self.voltages()
    }

    fn unsupplied(&self) -> Vec<String> {
        self.unsupplied()
    }

    fn flow(&self) -> Result<&PowerFlow<f64>, ModelError> {
        self.flow()
    }
}

/// The nodes a power flow was solved with, and all it found.
struct Whole<T>(Table<Node>, PowerFlow<T>);

impl<T: Phased + Send + Sync + 'static> Found for Whole<T> {
    type Value = T;

    fn ended(&self) -> (bool, usize) {
        (self.1.converged, self.1.iterations)
    }

    fn voltages(&self) -> &Table<Voltage<T>> {
        &self.1.voltages
    }

    fn unsupplied(&self) -> Vec<String> {
        crate::model::unsupplied(&self.0, &self.1.voltages)
    }

    fn flow(&self) -> Result<&PowerFlow<T>, ModelError> {
        Ok(&self.1)
    }
}

/// A list of what `item` makes of each.
fn list<T>(
    py: Python<'_>,
    of: &[T],
    item: impl Fn(Python<'_>, &T) -> PyResult<Py<PyDict>>,
) -> PyResult<Py<PyList>> {
    let items: Vec<_> = of.iter().map(|i| item(py, i)).collect::<PyResult<_>>()?;
    Ok(PyList::new(py, items)?.unbind())
}

impl PyPowerFlow {
    fn new<F: Found>(found: F) -> PyResult<Self> {
        let (converged, iterations) = found.ended();
        if !converged {
            return Err(PyRuntimeError::new_err(format!(
                "the power flow did not converge in {iterations} iterations"
            )));
        }
        let r = Arc::new(found);
        /// `make` of the whole result.
        fn of<F: Found, T>(
            r: &Arc<F>,
            make: impl Fn(Python<'_>, &PowerFlow<F::Value>) -> PyResult<Py<T>> + Send + Sync + 'static,
        ) -> Made<T> {
            Made::of(r, move |py, r| make(py, r.flow().map_err(analysis_error)?))
        }
        Ok(Self {
            iterations,
            v_pu: Made::of(&r, |py, r| voltage(py, r.voltages(), |v| v.pu)),
            v_kv: Made::of(&r, |py, r| voltage(py, r.voltages(), |v| v.kv)),
            angle: Made::of(&r, |py, r| voltage(py, r.voltages(), |v| v.angle)),
            unsupplied: Made::of(&r, |py, r| Ok(PyList::new(py, r.unsupplied())?.unbind())),
            lines: of(&r, |py, r| flows(py, &r.lines)),
            transformers: of(&r, |py, r| flows(py, &r.transformers)),
            transformers3: of(&r, |py, r| flows(py, &r.transformers3)),
            generators: of(&r, |py, r| by_id(py, &r.generators, flow)),
            external_grids: of(&r, |py, r| by_id(py, &r.external_grids, flow)),
            converters: of(&r, |py, r| by_id(py, &r.converters, converter)),
            dc_voltages: of(&r, |py, r| by_id(py, &r.dc_voltages, |py, v| v.to_py(py))),
            dc_lines: of(&r, |py, r| by_id(py, &r.dc_lines, |py, v| v.to_py(py))),
            areas: of(&r, |py, r| by_id(py, &r.areas, |py, v| v.to_py(py))),
            taps: of(&r, |py, r| list(py, &r.taps, tap)),
            remote: of(&r, |py, r| list(py, &r.remote, remote)),
            islands: of(&r, |py, r| list(py, &r.islands, island)),
            q_limited: of(&r, |py, r| Ok(PyList::new(py, &r.q_limited)?.unbind())),
            notes: of(&r, |py, r| Ok(PyList::new(py, notes(&r.notes))?.unbind())),
        })
    }
}

/// The Q-V curve of a node: what `Model.qv_curve` found.
#[pyclass(frozen, get_all, module = "gridoxide", name = "ModelQvCurve")]
pub struct PyQvCurve {
    node: String,
    /// `"nose_found"`, `"nose_not_reached"` where the curve still falls at `v_min`, so that the
    /// nose's margin is a lower bound, or `"failed"` where too few points converged.
    status: &'static str,
    /// The voltages held that converged, per unit of the node's nominal one, from the highest down.
    voltage: Vec<f64>,
    /// At each, the reactive power fed in at the node to hold it, MVAr. Negative is drawn.
    q: Vec<f64>,
    /// At each, Newton's iterations.
    iterations: Vec<usize>,
    /// The bottom of the curve as a dict: `voltage`, `q`, `margin` (`-q`, MVAr: larger is
    /// stronger) and `refined`, whether it is from the parabola. `None` if the curve failed.
    nose: Option<Py<PyDict>>,
    /// The voltages held whose power flow did not converge.
    failed: Vec<f64>,
    /// The node's voltage without anything added, per unit; NaN if that power flow did not
    /// converge.
    base_voltage: f64,
    /// Whether a generator holds the node's voltage already: then `q` includes what it fed in.
    already_controlled: bool,
}

impl PyQvCurve {
    fn new(py: Python<'_>, c: crate::model::QvCurve) -> PyResult<Self> {
        use crate::model::QvStatus;
        let nose = match c.nose {
            Some(n) => {
                let dict = PyDict::new(py);
                dict.set_item("voltage", n.voltage)?;
                dict.set_item("q", n.q)?;
                dict.set_item("margin", n.margin)?;
                dict.set_item("refined", n.refined)?;
                Some(dict.unbind())
            }
            None => None,
        };
        Ok(Self {
            node: c.node,
            status: match c.status {
                QvStatus::NoseFound => "nose_found",
                QvStatus::NoseNotReached => "nose_not_reached",
                QvStatus::Failed => "failed",
            },
            voltage: c.points.iter().map(|p| p.voltage).collect(),
            q: c.points.iter().map(|p| p.q).collect(),
            iterations: c.points.iter().map(|p| p.iterations).collect(),
            nose,
            failed: c.failed,
            base_voltage: c.base_voltage,
            already_controlled: c.already_controlled,
        })
    }
}

#[pymethods]
impl PyQvCurve {
    fn __repr__(&self) -> String {
        format!(
            "ModelQvCurve(node={:?}, status={:?}, points={})",
            self.node,
            self.status,
            self.voltage.len()
        )
    }
}

/// How far the loads can grow: what `Model.continuation` found.
#[pyclass(frozen, get_all, module = "gridoxide", name = "ModelContinuation")]
pub struct PyContinuation {
    /// `"fold"` where the curve turns, `"generator_limit"` where a generator that reaches a
    /// reactive limit ends it, or `"stopped"` where the curve could not be followed further, so
    /// that the margin is a lower bound.
    end: &'static str,
    /// Of `"generator_limit"`, the node whose voltage the generator held.
    limit_node: Option<String>,
    /// What the growing loads draw before they grow, MW.
    load: f64,
    /// How much they can grow, as a share of that: 0.5 is half as much again.
    max_growth: f64,
    /// The same in MW.
    margin: f64,
    /// The growth at each point of the curve.
    growth: Vec<f64>,
    /// Node id to its voltage at each point, per unit of its nominal one.
    v_pu: Py<PyDict>,
    /// The nodes that give way, the fastest first, as `(node, participation, voltage)`:
    /// participation is a share of the first one's, the voltage per unit at the end.
    weakest: Vec<(String, f64, f64)>,
    /// The generators that stopped holding a voltage, in order, as dicts: `node`, `generators`,
    /// `limit` (`"max"` or `"min"`), `growth`, and `until`, the growth at which they held it again,
    /// or `None`.
    at_q_limit: Py<PyList>,
    /// The generators that feed in more than they can at the end, as `(generator, p, limit)`.
    past_limits: Vec<(String, f64, f64)>,
    /// The power flow at the end.
    power_flow: Py<PyPowerFlow>,
}

impl PyContinuation {
    fn new(py: Python<'_>, nodes: Table<Node>, c: crate::model::Continuation) -> PyResult<Self> {
        use crate::model::ContinuationEnd;
        let v_pu = PyDict::new(py);
        for (k, node) in c.nodes.iter().enumerate() {
            v_pu.set_item(
                node,
                c.points.iter().map(|p| p.voltages[k]).collect::<Vec<_>>(),
            )?;
        }
        let (end, limit_node) = match c.end {
            ContinuationEnd::Fold => ("fold", None),
            ContinuationEnd::GeneratorLimit(node) => ("generator_limit", Some(node)),
            ContinuationEnd::Stopped => ("stopped", None),
        };
        Ok(Self {
            end,
            limit_node,
            load: c.load,
            max_growth: c.growth,
            margin: c.margin,
            growth: c.points.iter().map(|p| p.growth).collect(),
            v_pu: v_pu.unbind(),
            weakest: (c.weakest.into_iter())
                .map(|w| (w.node, w.participation, w.voltage))
                .collect(),
            at_q_limit: list(py, &c.at_q_limit, |py, a| {
                let dict = PyDict::new(py);
                dict.set_item("node", &a.node)?;
                dict.set_item("generators", &a.generators)?;
                dict.set_item("limit", if a.highest { "max" } else { "min" })?;
                dict.set_item("growth", a.growth)?;
                dict.set_item("until", a.until)?;
                Ok(dict.unbind())
            })?,
            past_limits: (c.past_limits.into_iter())
                .map(|g| (g.generator, g.p, g.limit))
                .collect(),
            power_flow: Py::new(py, PyPowerFlow::new(Whole(nodes, c.flow))?)?,
        })
    }
}

#[pymethods]
impl PyContinuation {
    fn __repr__(&self) -> String {
        format!(
            "ModelContinuation(end={:?}, margin={:.1} MW, points={})",
            self.end,
            self.margin,
            self.growth.len()
        )
    }
}

/// A solved optimal power flow, by the ids of the model: a local optimum.
#[cfg(feature = "opf")]
#[pyclass(frozen, get_all, module = "gridoxide", name = "ModelOptimalPowerFlow")]
pub struct PyOptimalPowerFlow {
    /// Per hour, in the currency of the costs.
    cost: f64,
    iterations: usize,
    /// Node id to voltage, per unit of its nominal one.
    v_pu: Py<PyDict>,
    /// Node id to voltage, kV line to line.
    v_kv: Py<PyDict>,
    /// Node id to voltage angle, degrees.
    angle: Py<PyDict>,
    /// Id to `(p, q)`: the output of each generator in service, MW and MVAr.
    generators: Py<PyDict>,
    /// Id to `(p, q)`: what each converter in service draws from its AC node.
    converters: Py<PyDict>,
    /// Node id to `(p, q)`: what one more MWh, and one more MVArh, there would cost.
    prices: Py<PyDict>,
    /// Id to `((p, q), (p, q))`: MW and MVAr into it at `from` and at `to`.
    lines: Py<PyDict>,
    transformers: Py<PyDict>,
    /// Three-winding transformers, with three ends.
    transformers3: Py<PyDict>,
    /// What was assumed where the model left something open.
    notes: Vec<PyNote>,
}

#[cfg(feature = "opf")]
impl PyOptimalPowerFlow {
    fn new(py: Python<'_>, r: crate::opf::from_model::OptimalPowerFlow) -> PyResult<Self> {
        if r.status != crate::opf::OptStatus::Optimal {
            return Err(PyRuntimeError::new_err(format!(
                "no optimal dispatch ({:?}) after {} iterations, largest constraint violation \
                 {:.3e} pu",
                r.status, r.iterations, r.violation
            )));
        }
        Ok(Self {
            cost: r.cost,
            iterations: r.iterations,
            v_pu: voltage(py, &r.voltages, |v| v.pu)?,
            v_kv: voltage(py, &r.voltages, |v| v.kv)?,
            angle: voltage(py, &r.voltages, |v| v.angle)?,
            generators: by_id(py, &r.generators, flow)?,
            converters: by_id(py, &r.converters, flow)?,
            prices: by_id(py, &r.prices, flow)?,
            lines: flows(py, &r.lines)?,
            transformers: flows(py, &r.transformers)?,
            transformers3: flows(py, &r.transformers3)?,
            notes: notes(&r.notes),
        })
    }
}
