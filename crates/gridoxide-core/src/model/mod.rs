//! A grid as its equipment: to load once from any format, change, and analyse in several ways.
//!
//! A [`Model`] holds loads, lines, transformers and so on by id, in physical units. It knows no
//! file format; importers fill it. The solvers work on numbered buses in per unit instead, which
//! [`balanced`] and [`unbalanced`] make from the model: for one equivalent phase, and for phases a, b
//! and c. A model may hold per-phase data and still be solved as balanced, and the other way round.
//!
//! The network made for a balanced analysis is kept until the model changes, so that several
//! analyses share it. So is the solver's factorization, for a power flow after a change that leaves
//! it valid.
//!
//! ```
//! use gridoxide_core::powerflow::PowerFlowOptions;
//! use gridoxide_core::model::{ExternalGrid, Line, Load, Model, Node};
//!
//! let mut model = Model::default();
//! model.nodes.insert("a", Node::new(10.0));
//! model.nodes.insert("b", Node::new(10.0));
//! model.external_grids.insert("grid", ExternalGrid::ideal("a", 10.0));
//! model.lines.insert("line", Line::new("a", "b", 0.1, 0.2));
//! model.loads.insert("load", Load::new("b", 2.0, 0.5));
//! let before = model.power_flow(PowerFlowOptions::default())?;
//!
//! model.loads.get_mut("load").unwrap().p = 4.0.into();
//! let after = model.power_flow(PowerFlowOptions::default())?;
//! assert!(after.voltages.get("b").unwrap().kv < before.voltages.get("b").unwrap().kv);
//! # Ok::<(), gridoxide_core::model::ModelError>(())
//! ```

use std::sync::{Arc, Mutex, MutexGuard};

mod ac_sensitivity;
pub mod balanced;
mod batch;
mod cascade;
mod continuation;
pub mod cost;
mod dc;
mod dc_power_flow;
pub mod dynamics;
mod equipment;
mod estimation;
mod iec;
mod lazy;
mod measurement;
pub mod note;
mod qv;
mod result;
mod reuse;
mod security;
mod short_circuit;
mod table;
mod topology;
pub mod unbalanced;

pub use ac_sensitivity::{AcChange, AcEffects, AcQuantity, AcResponse, AcSensitivities, AcTap};
pub use balanced::{BalancedNetwork, Solved};
pub use batch::{BatchInput, BatchOptions, Change, PowerFlows, Start, Sweep};
pub use cascade::{Cascade, CascadeEnd, CascadeOptions, CascadeRound, Trip};
pub use continuation::{
    AtQLimit, Continuation, ContinuationEnd, ContinuationOptions, ContinuationPoint, LoadGrowth,
    WeakNode,
};
pub use dc::{DcGrid, DcPoint};
pub use dc_power_flow::{DcContingencies, DcPowerFlow};
pub use equipment::{
    Area, Converter, ConverterControl, DcLine, DcNode, Ends, ExternalGrid, Generator, Infeed,
    InfeedLevel, Line, Load, Node, Power, Shunt, Switch, TapChanger, TapControl, TapStep,
    TemporaryLimit, Transformer, Transformer3, Winding, ZeroSequence,
};
pub use estimation::{
    ChiSquared, EstimationNetwork, EstimationOptions, EstimationRows, Observability, PerPhase,
    Residual, StateEstimation, Undetermined,
};
pub use iec::{Correction, Decision, IecNetwork};
pub use lazy::{LazyEstimation, LazyPowerFlow, unsupplied};
pub use measurement::{MeasuredAt, Measurement, Reading};
pub use note::{Group, Kind, Note};
pub use qv::{QvCurve, QvNose, QvOptions, QvPoint, QvStatus};
pub use result::{ConverterFlow, Flow, Island, PowerFlow, RemoteVoltage, TapResult, Voltage};
pub use security::{
    BranchEnd, Contingency, Curative, EndFlow, ImbalanceSharing, Limit, PastLimit,
    SecurityAnalysis, SecurityOptions, Violation, Worst,
};
pub use short_circuit::{
    Fault, FaultCurrent, ShortCircuit, ShortCircuitMethod, ShortCircuitOptions,
};
pub use table::Table;
pub use topology::Topology;
pub use unbalanced::UnbalancedNetwork;

use crate::network::YBusSparse;
use crate::powerflow::outerloop::AreaDefinition;
use crate::powerflow::{PowerFlowOptions, PowerFlowReport};
use reuse::Reuse;

/// Why a model cannot be analysed.
#[derive(Clone, Debug, PartialEq)]
pub enum ModelError {
    /// An element says something that cannot be, as `line "a": …`.
    Invalid(String),
    /// The analysis needs data these elements do not have.
    Missing {
        what: &'static str,
        elements: Vec<String>,
    },
    /// The analysis has no way to take an element as it is.
    Unsupported(String),
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelError::Invalid(what) | ModelError::Unsupported(what) => write!(f, "{what}"),
            ModelError::Missing { what, elements } => {
                const NAMED: usize = 5;
                let named = elements[..elements.len().min(NAMED)].join(", ");
                write!(f, "{what} missing for {named}")?;
                match elements.len().saturating_sub(NAMED) {
                    0 => Ok(()),
                    more => write!(f, " and {more} more"),
                }
            }
        }
    }
}

impl std::error::Error for ModelError {}

/// A grid: see the [module](self).
#[derive(Clone, Debug)]
pub struct Model {
    pub name: String,
    /// The base of the per-unit values the solvers work in, MVA.
    pub base_mva: f64,
    pub nodes: Table<Node>,
    pub switches: Table<Switch>,
    pub lines: Table<Line>,
    pub transformers: Table<Transformer>,
    pub transformers3: Table<Transformer3>,
    pub loads: Table<Load>,
    pub generators: Table<Generator>,
    pub external_grids: Table<ExternalGrid>,
    pub shunts: Table<Shunt>,
    pub dc_nodes: Table<DcNode>,
    pub dc_lines: Table<DcLine>,
    pub converters: Table<Converter>,
    pub areas: Table<Area>,
    /// What [`state_estimation`](Self::state_estimation) fits the state to. No other analysis
    /// uses them.
    pub measurements: Table<Measurement>,
    /// What the importer decided or left out.
    pub notes: Vec<Note>,
    kept: Kept,
}

impl Default for Model {
    fn default() -> Self {
        Self {
            name: String::new(),
            base_mva: 100.0,
            nodes: Table::default(),
            switches: Table::default(),
            lines: Table::default(),
            transformers: Table::default(),
            transformers3: Table::default(),
            loads: Table::default(),
            generators: Table::default(),
            external_grids: Table::default(),
            shunts: Table::default(),
            dc_nodes: Table::default(),
            dc_lines: Table::default(),
            converters: Table::default(),
            areas: Table::default(),
            measurements: Table::default(),
            notes: Vec::new(),
            kept: Kept::default(),
        }
    }
}

/// What a model's networks depend on: the revision of every table of equipment, and the base.
type Revision = ([u64; 13], u64);

/// What analyses leave for the next one.
#[derive(Default)]
struct Kept {
    /// The balanced network, with the revision of the model it was made from.
    network: Mutex<Option<(Revision, Arc<BalancedNetwork>)>>,
    /// Taken out while a power flow uses it: another one at the same time starts without.
    reuse: Mutex<Reuse>,
    /// The workers of [`Model::power_flows`], each with the factorization's pattern it worked out.
    batch: Mutex<batch::KeptBatch>,
    /// What a batch takes of the network, for the next batch of the network as it is.
    input: Mutex<batch::KeptInput>,
    /// The factorizations of the last DC power flow, for the next with the same susceptances.
    dc: Mutex<dc_power_flow::KeptDc>,
    /// The network of the last state estimation and its estimator, taken out while one uses them.
    estimation: Mutex<estimation::KeptEstimation>,
}

/// What is kept is replaced as a whole, so a panic elsewhere leaves it usable.
fn lock<T>(kept: &Mutex<T>) -> MutexGuard<'_, T> {
    kept.lock().unwrap_or_else(|e| e.into_inner())
}

impl std::fmt::Debug for Kept {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Kept")
    }
}

/// A copy of the model has the network and what only reads are made of, but makes its own solvers.
impl Clone for Kept {
    fn clone(&self) -> Self {
        Kept {
            network: Mutex::new(lock(&self.network).clone()),
            reuse: Mutex::default(),
            batch: Mutex::default(),
            // Of the network, which the copy keeps too.
            input: Mutex::new(lock(&self.input).clone()),
            dc: Mutex::new(lock(&self.dc).clone()),
            estimation: Mutex::default(),
        }
    }
}

impl Model {
    /// A model without equipment, its per-unit values on this base, MVA.
    pub fn new(base_mva: f64) -> Self {
        Self {
            base_mva,
            ..Default::default()
        }
    }

    fn revision(&self) -> Revision {
        (
            [
                self.nodes.revision(),
                self.switches.revision(),
                self.lines.revision(),
                self.transformers.revision(),
                self.transformers3.revision(),
                self.loads.revision(),
                self.generators.revision(),
                self.external_grids.revision(),
                self.shunts.revision(),
                self.dc_nodes.revision(),
                self.dc_lines.revision(),
                self.converters.revision(),
                self.areas.revision(),
            ],
            self.base_mva.to_bits(),
        )
    }

    /// The network of a balanced analysis, made anew only if the model changed since the last one.
    pub fn balanced(&self) -> Result<Arc<BalancedNetwork>, ModelError> {
        let revision = self.revision();
        let last = lock(&self.kept.network).clone();
        let network = match last {
            Some((of, network)) if of == revision => return Ok(network),
            // The first three are the nodes, switches and lines, which is what makes the buses.
            Some((of, network)) if of.0[..3] == revision.0[..3] => {
                BalancedNetwork::on(self, network.topology.clone())
            }
            _ => BalancedNetwork::new(self),
        };
        let network = Arc::new(network?);
        *lock(&self.kept.network) = Some((revision, network.clone()));
        Ok(network)
    }

    /// Solves the balanced power flow. A per-phase load or generator counts with its total.
    ///
    /// Where a generator holds the voltage of another node, its reactive power is found for that,
    /// whatever [`PowerFlowOptions::control_remote_voltage`] says.
    ///
    /// With [`PowerFlowOptions::control_taps`], the tap changers with a [`TapControl`] move to hold
    /// what it says. The model keeps its positions; [`PowerFlow::taps`] has those found.
    ///
    /// A solve that does not converge is not an error: [`PowerFlow::converged`] says so.
    pub fn power_flow(&self, options: PowerFlowOptions) -> Result<PowerFlow<f64>, ModelError> {
        let (network, ybus, report) = self.run_power_flow(options)?;
        network.read(self, &ybus, &report)
    }

    /// As [`power_flow`](Self::power_flow), with the result worked out when it is read.
    pub fn power_flow_lazy(&self, options: PowerFlowOptions) -> Result<LazyPowerFlow, ModelError> {
        let (network, ybus, report) = self.run_power_flow(options)?;
        Ok(LazyPowerFlow::new(self, network, ybus, report))
    }

    #[allow(clippy::type_complexity)]
    fn run_power_flow(
        &self,
        options: PowerFlowOptions,
    ) -> Result<(Arc<BalancedNetwork>, Arc<YBusSparse>, PowerFlowReport), ModelError> {
        let network = self.balanced()?;
        let mut reuse = std::mem::take(&mut *lock(&self.kept.reuse));
        let (ybus, solver) = reuse.prepare(&network, options.backend);
        let report = network.run(ybus, solver, options);
        let ybus = ybus.clone();
        *lock(&self.kept.reuse) = reuse;
        Ok((network, ybus, report))
    }

    /// The [`Area`]s' scheduled exports as [`PowerFlowOptions::area_interchange`] takes them, for a
    /// power flow that moves the generators until each area exports what it is to.
    ///
    /// An area's generators share what it has to move by their output. What the model's areas have
    /// no say in is the one with the angle reference: its export follows from the others' and the
    /// losses. See [`AreaInterchange`](crate::powerflow::outerloop::AreaInterchange) for why, and
    /// [`PowerFlow::areas`] for the result.
    pub fn area_interchange(&self) -> Result<AreaDefinition, ModelError> {
        self.balanced()?.area_definition(self)
    }

    /// Solves the power flow of the three phases. A balanced load or generator has a third in each.
    ///
    /// Lines, transformers and shunts need their zero sequence, and no generator may hold a
    /// voltage: an error names those in the way. Tap changers stay at their position.
    pub fn power_flow_3ph(&self) -> Result<PowerFlow<[f64; 3]>, ModelError> {
        UnbalancedNetwork::new(self)?.solve(self)
    }

    /// The currents of faults that are there at the same time, and what feeds them.
    ///
    /// By IEC 60909's method ([`ShortCircuitMethod::Iec60909`]) it is one fault at a time; an
    /// [`IecNetwork`] takes many on one factorization.
    pub fn short_circuit(
        &self,
        faults: &[Fault],
        options: ShortCircuitOptions,
    ) -> Result<ShortCircuit, ModelError> {
        short_circuit::solve(self, faults, options)
    }

    /// The initial short-circuit current of a bolted fault at each node, A, by IEC 60909's method.
    pub fn short_circuit_currents(
        &self,
        kind: crate::shortcircuit::FaultType,
        scaling: crate::shortcircuit::VoltageScaling,
    ) -> Result<Table<f64>, ModelError> {
        IecNetwork::new(self, scaling)?.currents(self, kind)
    }
}

impl Line {
    /// A line of this impedance, in ohm, with everything else left out.
    pub fn new(from: impl Into<String>, to: impl Into<String>, r: f64, x: f64) -> Self {
        Self {
            name: None,
            from: from.into(),
            to: to.into(),
            in_service: Ends::default(),
            r,
            x,
            g: 0.0,
            b: 0.0,
            zero: None,
            end_temperature: None,
            rating_mva: None,
            rating_a: [None; 2],
            temporary_a: Default::default(),
            angle_min: None,
            angle_max: None,
        }
    }
}

impl Transformer {
    /// A transformer of this impedance, in ohm on the `to` side, with everything else left out.
    pub fn new(
        from: impl Into<String>,
        to: impl Into<String>,
        rated_kv: [f64; 2],
        r: f64,
        x: f64,
    ) -> Self {
        Self {
            name: None,
            from: from.into(),
            to: to.into(),
            in_service: Ends::default(),
            rated_kv,
            r,
            x,
            g: 0.0,
            b: 0.0,
            shift: 0.0,
            clock: 0,
            tap: None,
            windings: None,
            zero: None,
            neutral: [[0.0; 2]; 2],
            rated_mva: None,
            generator_unit: false,
            rating_mva: None,
            rating_a: [None; 2],
            temporary_a: Default::default(),
            angle_min: None,
            angle_max: None,
        }
    }
}

impl Transformer3 {
    /// One of these impedances, in ohm of each winding, with everything else left out.
    pub fn new(nodes: [String; 3], rated_kv: [f64; 3], r: [f64; 3], x: [f64; 3]) -> Self {
        Self {
            name: None,
            nodes,
            in_service: Ends::default(),
            rated_kv,
            r,
            x,
            g: [0.0; 3],
            b: [0.0; 3],
            shift: [0.0; 2],
            clock: [0; 2],
            taps: Vec::new(),
            windings: None,
            zero: None,
            neutral: [[0.0; 2]; 3],
            rated_mva: [None; 3],
            rating_a: [None; 3],
            temporary_a: Default::default(),
        }
    }
}

impl Load {
    /// A load of constant power, MW and MVAr.
    pub fn new(node: impl Into<String>, p: impl Into<Power>, q: impl Into<Power>) -> Self {
        Self {
            name: None,
            node: node.into(),
            in_service: true,
            p: p.into(),
            q: q.into(),
            kind: crate::network::ZipKind::ConstPower,
            infeed: None,
            exponents: None,
        }
    }
}

impl Generator {
    /// A generator that feeds in this power, MW and MVAr, and holds no voltage.
    pub fn new(node: impl Into<String>, p: impl Into<Power>, q: impl Into<Power>) -> Self {
        Self {
            name: None,
            node: node.into(),
            in_service: true,
            p: p.into(),
            q: q.into(),
            voltage: None,
            voltage_node: None,
            p_min: None,
            p_max: None,
            participates: true,
            q_min: None,
            q_max: None,
            cost: None,
            kind: crate::network::ZipKind::ConstPower,
            infeed: None,
            rated_mva: None,
            source: None,
            x_transient: None,
            dynamics: None,
        }
    }
}

impl DcLine {
    /// One of this resistance, in ohm.
    pub fn new(from: impl Into<String>, to: impl Into<String>, r: f64) -> Self {
        Self {
            name: None,
            from: from.into(),
            to: to.into(),
            in_service: true,
            r,
        }
    }
}

impl Converter {
    /// One without losses that draws no reactive power.
    pub fn new(
        node: impl Into<String>,
        positive: impl Into<String>,
        negative: impl Into<String>,
        control: ConverterControl,
    ) -> Self {
        Self {
            name: None,
            node: node.into(),
            dc_nodes: [positive.into(), negative.into()],
            in_service: true,
            control,
            q: 0.0,
            voltage: None,
            voltage_node: None,
            q_min: None,
            q_max: None,
            line_commutated: false,
            loss_idle: 0.0,
            loss_linear: 0.0,
            loss_quadratic: 0.0,
        }
    }
}

impl ExternalGrid {
    /// A grid that holds this voltage, in kV, at the node itself.
    pub fn ideal(node: impl Into<String>, voltage: f64) -> Self {
        Self {
            name: None,
            node: node.into(),
            in_service: true,
            voltage,
            angle: 0.0,
            short_circuit_mva: None,
            r_over_x: 0.1,
            z0_over_z1: 1.0,
        }
    }
}
