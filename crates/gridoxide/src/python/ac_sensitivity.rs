//! `Model.ac_sensitivity`: what small changes do to a solved power flow, by id.

use std::collections::{BTreeMap, HashMap};

use pyo3::prelude::*;

use super::model::{PyPowerFlow, analysis_error};
use crate::model::{AcChange, AcQuantity, AcSensitivities, BranchEnd};

/// A tap changer: its transformer and the winding it is on.
type Tap = (String, usize);

/// A solved power flow and how it answers to small changes, each answer one linear solve.
/// `Model.ac_sensitivity()` makes one.
///
/// The answers are derivatives where the power flow ends: machines that hold a voltage there go on
/// holding it, those at a reactive limit stay at it, and tap changers stay where they are. The angle
/// reference takes up what does not add up to zero, with the change of the losses.
///
/// A tap changer is named `(transformer, winding)`, the winding counted from 0.
///
/// It is of the model as it was when made: a later change does not reach it.
#[pyclass(frozen, module = "gridoxide", name = "ModelAcSensitivity")]
pub struct PyAcSensitivity {
    inner: AcSensitivities,
    /// The power flow the changes are to.
    #[pyo3(get)]
    power_flow: Py<PyPowerFlow>,
}

impl PyAcSensitivity {
    pub(super) fn new(inner: AcSensitivities, power_flow: Py<PyPowerFlow>) -> Self {
        Self { inner, power_flow }
    }

    fn effects(&self, on: AcQuantity) -> PyResult<PyAcEffects> {
        let found = self.inner.effects(&on).map_err(analysis_error)?;
        let nodes = || self.inner.nodes().iter().cloned().zip(&found.nodes);
        let taps = self.inner.taps().iter().zip(&found.taps);
        Ok(PyAcEffects {
            per_mw: nodes().map(|(id, (p, _))| (id, *p)).collect(),
            per_mvar: nodes().map(|(id, (_, q))| (id, *q)).collect(),
            per_tap: taps
                .map(|(tap, x)| ((tap.transformer.clone(), tap.winding), *x))
                .collect(),
        })
    }
}

#[pymethods]
impl PyAcSensitivity {
    /// The nodes with supply.
    #[getter]
    fn nodes(&self) -> Vec<String> {
        self.inner.nodes().to_vec()
    }

    /// Each tap changer with where the power flow has it, and its lowest and highest position.
    #[getter]
    fn taps(&self) -> BTreeMap<Tap, (i32, i32, i32)> {
        (self.inner.taps().iter())
            .map(|t| {
                (
                    (t.transformer.clone(), t.winding),
                    (t.position, t.low, t.high),
                )
            })
            .collect()
    }

    /// What these changes do together: `p` and `q`, dicts of node id to what it feeds in more, MW
    /// and MVAr, and `taps`, a dict of tap changer to how many positions it moves.
    ///
    /// Reactive power fed in where a machine holds the voltage changes nothing, and neither does
    /// active power at the angle reference.
    #[pyo3(signature = (*, p=HashMap::new(), q=HashMap::new(), taps=HashMap::new()))]
    fn response(
        &self,
        p: HashMap<String, f64>,
        q: HashMap<String, f64>,
        taps: HashMap<Tap, i32>,
    ) -> PyResult<PyAcResponse> {
        let fed = |node: String, p, q| AcChange::Injection { node, p, q };
        let mut changes: Vec<AcChange> = p.into_iter().map(|(n, p)| fed(n, p, 0.0)).collect();
        changes.extend(q.into_iter().map(|(n, q)| fed(n, 0.0, q)));
        changes.extend(
            (taps.into_iter()).map(|((transformer, winding), by)| AcChange::Tap {
                transformer,
                winding,
                by,
            }),
        );
        let found = self.inner.response(&changes).map_err(analysis_error)?;
        let nodes = || self.inner.nodes().iter().cloned().zip(&found.voltages);
        Ok(PyAcResponse {
            v_kv: nodes().map(|(id, (kv, _))| (id, *kv)).collect(),
            angles: nodes().map(|(id, (_, degrees))| (id, *degrees)).collect(),
            flows: (found.flows.into_iter())
                .map(|(at, flow)| ((at.branch, at.end), flow))
                .collect(),
            losses: found.losses,
        })
    }

    /// What moves the active power into a line or transformer at `end`, counted from 0, or with
    /// `reactive` the reactive power: every node and tap changer, by one solve.
    #[pyo3(signature = (branch, end=0, *, reactive=false))]
    fn effects_on_flow(&self, branch: String, end: usize, reactive: bool) -> PyResult<PyAcEffects> {
        let at = BranchEnd { branch, end };
        self.effects(match reactive {
            true => AcQuantity::ReactivePower(at),
            false => AcQuantity::ActivePower(at),
        })
    }

    /// What moves the voltage of a node: every node and tap changer, by one solve.
    fn effects_on_voltage(&self, node: String) -> PyResult<PyAcEffects> {
        self.effects(AcQuantity::Voltage(node))
    }

    fn __repr__(&self) -> String {
        format!(
            "ModelAcSensitivity(nodes={}, taps={})",
            self.inner.nodes().len(),
            self.inner.taps().len()
        )
    }
}

/// What a change does: `ModelAcSensitivity.response`.
#[pyclass(frozen, get_all, module = "gridoxide", name = "ModelAcResponse")]
pub struct PyAcResponse {
    /// How much each node's voltage changes, kV.
    v_kv: HashMap<String, f64>,
    /// Its angle, degrees.
    angles: HashMap<String, f64>,
    /// By `(branch, end)`, how much more flows into a line or transformer there: `(MW, MVAr)`.
    flows: HashMap<(String, usize), (f64, f64)>,
    /// How much more the lines and transformers lose, MW.
    losses: f64,
}

/// What moves a flow, in MW or MVAr, or a voltage, in kV: `ModelAcSensitivity.effects_on_flow` and
/// `effects_on_voltage`.
#[pyclass(frozen, get_all, module = "gridoxide", name = "ModelAcEffects")]
pub struct PyAcEffects {
    /// By node, the effect of a MW fed in there.
    per_mw: HashMap<String, f64>,
    /// By node, the effect of a MVAr.
    per_mvar: HashMap<String, f64>,
    /// By tap changer, the effect of one position up, from the highest what one down undoes.
    per_tap: BTreeMap<Tap, f64>,
}
