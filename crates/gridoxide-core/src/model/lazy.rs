//! Results that are worked out when they are read.
//!
//! What Newton's method finds is a voltage per bus. What it means for each line, generator, area or
//! island takes about as long to work out as one of its iterations, and many who solve read only a
//! part of it.

use std::sync::{Arc, LazyLock};

use super::balanced::BalancedNetwork;
use super::estimation::{PerPhase, StateEstimation};
use super::{Kept, Model, ModelError, Node, PowerFlow, Table, Voltage};
use crate::network::YBusSparse;
use crate::powerflow::PowerFlowReport;
use crate::se::nr::SeStatus;

/// Made at the first reading. What it is made of is let go then.
type Later<T> = LazyLock<T, Box<dyn FnOnce() -> T + Send>>;

/// A solved power flow: whether it converged, and the rest of a [`PowerFlow`] when it is read.
///
/// It is of the model as it was when it was solved, whatever changes before the reading.
/// For that it holds the network and shares the model's tables until it is read: of many kept unread,
/// each takes about twice the memory of a [`PowerFlow`] where the model changed in between.
pub struct LazyPowerFlow {
    pub converged: bool,
    pub iterations: usize,
    nodes: Table<Node>,
    voltages: Later<Table<Voltage<f64>>>,
    flow: Later<Result<PowerFlow<f64>, ModelError>>,
}

impl LazyPowerFlow {
    pub(super) fn new(
        model: &Model,
        network: Arc<BalancedNetwork>,
        ybus: Arc<YBusSparse>,
        report: PowerFlowReport,
    ) -> Self {
        let model = model.for_results();
        let nodes = model.nodes.clone();
        let (converged, iterations) = (report.converged(), report.iterations());
        let of = Arc::new((model, network, ybus, report));
        let same = of.clone();
        Self {
            converged,
            iterations,
            nodes,
            voltages: Later::new(Box::new(move || {
                let (model, network, _, report) = &*of;
                network.voltages(model, report)
            })),
            flow: Later::new(Box::new(move || {
                let (model, network, ybus, report) = &*same;
                network.read(model, ybus, report)
            })),
        }
    }

    /// [`PowerFlow::voltages`].
    pub fn voltages(&self) -> &Table<Voltage<f64>> {
        &self.voltages
    }

    /// The nodes in service without a connection to a source.
    pub fn unsupplied(&self) -> Vec<String> {
        unsupplied(&self.nodes, self.voltages())
    }

    /// All of it.
    pub fn flow(&self) -> Result<&PowerFlow<f64>, ModelError> {
        self.flow.as_ref().map_err(Clone::clone)
    }
}

/// The nodes in service that have no voltage.
pub fn unsupplied<T>(nodes: &Table<Node>, voltages: &Table<Voltage<T>>) -> Vec<String> {
    (nodes.iter())
        .filter(|(id, node)| node.in_service && !voltages.contains(id))
        .map(|(id, _)| id.to_string())
        .collect()
}

/// An estimated state: how the estimate ended, and the rest of a [`StateEstimation`] when it is
/// read. As [`LazyPowerFlow`], it is of the model as it was.
pub struct LazyEstimation<T> {
    pub status: SeStatus,
    pub iterations: usize,
    /// [`StateEstimation::objective`].
    pub objective: f64,
    state: Later<StateEstimation<T>>,
}

impl<T: PerPhase> LazyEstimation<T> {
    pub(super) fn new(
        (status, iterations, objective): (SeStatus, usize, f64),
        state: Box<dyn FnOnce() -> StateEstimation<T> + Send>,
    ) -> Self {
        Self {
            status,
            iterations,
            objective,
            state: Later::new(state),
        }
    }

    /// All of it.
    pub fn state(&self) -> &StateEstimation<T> {
        &self.state
    }
}

impl<T: PerPhase> From<StateEstimation<T>> for LazyEstimation<T> {
    fn from(state: StateEstimation<T>) -> Self {
        let ended = (state.status, state.iterations, state.objective);
        Self::new(ended, Box::new(move || state))
    }
}

impl Model {
    /// The model's equipment as it is, to read a result by. It shares the tables until the model
    /// changes them, and so leaves out those no result needs and that change most: the loads and
    /// the measurements.
    pub(super) fn for_results(&self) -> Model {
        Model {
            name: String::new(),
            loads: Table::default(),
            measurements: Table::default(),
            notes: Vec::new(),
            kept: Kept::default(),
            base_mva: self.base_mva,
            nodes: self.nodes.clone(),
            switches: self.switches.clone(),
            lines: self.lines.clone(),
            transformers: self.transformers.clone(),
            transformers3: self.transformers3.clone(),
            generators: self.generators.clone(),
            external_grids: self.external_grids.clone(),
            shunts: self.shunts.clone(),
            dc_nodes: self.dc_nodes.clone(),
            dc_lines: self.dc_lines.clone(),
            converters: self.converters.clone(),
            areas: self.areas.clone(),
        }
    }
}
