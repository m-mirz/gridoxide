//! `Model.arrays()`: the network as the solvers take it, as plain arrays, for a reimplementation
//! to start from exactly what gridoxide solves.

use std::collections::HashMap;

use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;

use crate::model::Model;
use crate::network::{Bus, BusType, YBusSparse, linear_initial_guess, without_supply};

/// The network of a model as the solvers take it: buses by index, in per unit of `base_mva` and
/// each bus's nominal voltage. It is of the model as it was; a later change does not reach it.
///
/// It exists so that an implementation outside gridoxide, such as `scripts/bench/jax_oracle.py`,
/// can take the very admittance matrix and injections gridoxide solves rather than build its own
/// from the same file: a disagreement is then of the solvers, not of how each reads the grid.
#[pyclass(frozen, module = "gridoxide", name = "ModelArrays")]
pub struct PyArrays {
    /// What power is per unit of, MVA.
    #[pyo3(get)]
    base_mva: f64,
    /// The id of each bus's node, the first of several joined by switches. The star point of a
    /// transformer `"t"` is `"t star"`, and the voltage behind the impedance of an external grid
    /// `"g"` is `"g source"`.
    #[pyo3(get)]
    bus_ids: Vec<String>,
    /// Each branch, named as `ModelDcPowerFlow.branches` names it: lines, then transformers, a
    /// three-winding one's legs as `"{id} winding {w}"`.
    #[pyo3(get)]
    branch_ids: Vec<String>,
    bus_of: HashMap<String, Option<usize>>,
    /// Each bus's nominal voltage, kV, which its per unit is of.
    #[pyo3(get)]
    kv: Vec<f64>,
    /// The network's buses.
    buses: Vec<Bus>,
    /// Those without supply taken out of the solve: where Newton's method starts.
    start: Vec<Bus>,
    ybus: YBusSparse,
}

impl PyArrays {
    pub(super) fn new(model: &Model) -> Result<Self, crate::model::ModelError> {
        let network = model.balanced()?;
        let ybus = network.ybus();
        let mut start = network.buses.clone();
        without_supply(&mut start, &ybus);
        let nodes = model.nodes.ids().iter().cloned();
        Ok(Self {
            base_mva: model.base_mva,
            bus_ids: network.bus_ids(model),
            branch_ids: network.branch_names(model),
            bus_of: nodes
                .zip(network.topology.bus_of_node.iter().copied())
                .collect(),
            kv: network.topology.kv.clone(),
            buses: network.buses.clone(),
            start,
            ybus,
        })
    }
}

#[pymethods]
impl PyArrays {
    #[getter]
    fn n_buses(&self) -> usize {
        self.buses.len()
    }

    /// The bus a node of the model is in, `None` for a node out of service. Raises `KeyError` for
    /// an id that is no node.
    fn bus_of(&self, node: &str) -> PyResult<Option<usize>> {
        let bus = self.bus_of.get(node).copied();
        bus.ok_or_else(|| PyKeyError::new_err(format!("there is no node \"{node}\"")))
    }

    /// The admittance matrix as `(rows, cols, g, b)`, one entry per stored nonzero, row after
    /// row with the columns ascending.
    fn ybus(&self) -> (Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>) {
        let (mut rows, mut cols, mut g, mut b) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for i in 0..self.ybus.n() {
            for &(j, y) in self.ybus.row(i) {
                rows.push(i);
                cols.push(j);
                g.push(y.re);
                b.push(y.im);
            }
        }
        (rows, cols, g, b)
    }

    /// Per bus `(kind, p, q)`: `kind` 0 for the angle reference, 1 for a bus that holds its
    /// voltage, 2 for one that does not; `p` and `q` what it feeds in at constant power, net of
    /// load, per unit. The kinds are a list of ints: `Vec<u8>` would come to Python as `bytes`.
    fn bus_spec(&self) -> (Vec<u32>, Vec<f64>, Vec<f64>) {
        let kind = |b: &Bus| match b.bus_type {
            BusType::Slack => 0u32,
            BusType::PV => 1,
            BusType::PQ => 2,
        };
        (
            self.buses.iter().map(kind).collect(),
            self.buses.iter().map(|b| b.p_spec).collect(),
            self.buses.iter().map(|b| b.q_spec).collect(),
        )
    }

    /// `(v, angle)` per bus, per unit and radians, where Newton's method starts its first
    /// iteration: the linear initial guess, with a bus without supply at zero.
    fn initial_guess(&self) -> (Vec<f64>, Vec<f64>) {
        let mut buses = self.start.clone();
        linear_initial_guess(&mut buses, &self.ybus);
        (
            buses.iter().map(|b| b.voltage_mag).collect(),
            buses.iter().map(|b| b.voltage_ang).collect(),
        )
    }

    /// Per bus, the injections whose power follows the voltage, which `bus_spec` leaves out.
    fn zip_term_counts(&self) -> Vec<usize> {
        self.start.iter().map(|b| b.zip_terms.len()).collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "ModelArrays(buses={}, branches={})",
            self.buses.len(),
            self.branch_ids.len()
        )
    }
}
