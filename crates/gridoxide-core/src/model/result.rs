//! A power flow's result by the ids of the model.

use super::Table;
use crate::powerflow::outerloop::{ControllerOutcome, RemoteOutcome};

/// `T` is `f64` for a balanced result and `[f64; 3]` for phases a, b and c.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Voltage<T> {
    /// Per unit of the node's nominal voltage.
    pub pu: T,
    /// Line to line; of a phase, its voltage to ground times √3.
    pub kv: T,
    /// Degrees.
    pub angle: T,
}

/// MW and MVAr.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Flow<T> {
    pub p: T,
    pub q: T,
}

/// A converter in service.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ConverterFlow<T> {
    /// What it draws from its AC node.
    pub p: T,
    pub q: T,
    /// Between its DC nodes, kV.
    pub dc_kv: f64,
    /// A, positive where it feeds the DC side.
    pub dc_current: f64,
    /// MW.
    pub loss: f64,
}

/// Where a tap changer that holds something ended.
#[derive(Clone, Debug, PartialEq)]
pub struct TapResult {
    pub transformer: String,
    pub winding: usize,
    /// The position in the model, which the solve started from.
    pub before: i32,
    pub position: i32,
    pub outcome: ControllerOutcome,
}

/// What a generator or converter that holds the voltage of another node than its own reached.
#[derive(Clone, Debug, PartialEq)]
pub struct RemoteVoltage {
    /// The generator or converter.
    pub machine: String,
    /// The node whose voltage it holds.
    pub node: String,
    /// What that node is to have, and has, kV.
    pub target: f64,
    pub reached: f64,
    /// The voltage it holds at its own node to get there, kV.
    pub setpoint: f64,
    /// How often its own voltage was moved.
    pub moves: usize,
    pub outcome: RemoteOutcome,
}

#[derive(Clone, Debug)]
pub struct PowerFlow<T> {
    /// Where this is false, nothing below is a solution.
    pub converged: bool,
    pub iterations: usize,
    /// By node. One out of service, or without a connection to a reference, is not in it.
    pub voltages: Table<Voltage<T>>,
    /// The power into the line at `from` and at `to`.
    pub lines: Table<[Flow<T>; 2]>,
    pub transformers: Table<[Flow<T>; 2]>,
    pub transformers3: Table<[Flow<T>; 3]>,
    /// What each generator in service feeds in.
    pub generators: Table<Flow<T>>,
    /// What each external grid in service feeds in at its node.
    pub external_grids: Table<Flow<T>>,
    pub converters: Table<ConverterFlow<T>>,
    /// By DC node: its voltage to earth, kV. Where nothing earths the DC grid, its poles are taken
    /// to be as far above earth as below. A node whose voltage nothing holds is not in it.
    pub dc_voltages: Table<f64>,
    /// The current from `from` to `to`, A.
    pub dc_lines: Table<f64>,
    /// What each area exports, MW: the power into its branches to elsewhere, at its own side, and
    /// what its converters draw for DC links to other areas.
    pub areas: Table<f64>,
    /// The tap changers that were to hold something, if the analysis was to move them.
    pub taps: Vec<TapResult>,
    /// For each generator or converter that holds the voltage of another node.
    pub remote: Vec<RemoteVoltage>,
    /// What was decided for the model where it left something open.
    pub notes: Vec<String>,
}
