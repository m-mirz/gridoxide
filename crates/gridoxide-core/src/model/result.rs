//! A power flow's result by the ids of the model.

use super::{Model, Note, Table, Topology};
use crate::powerflow::outerloop::{ControllerOutcome, RemoteOutcome};
use crate::powerflow::solver::{IslandReport, IslandStatus};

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

/// A part of the grid that no line, transformer or closed switch joins to the rest, and how its
/// solve ended.
#[derive(Clone, Debug, PartialEq)]
pub struct Island {
    pub status: IslandStatus,
    /// Its nodes, by id, in the order of [`Model::nodes`].
    pub nodes: Vec<String>,
    /// The nodes at its angle reference: none where it has no source, and more than one where it
    /// has too many.
    pub references: Vec<String>,
    /// The most power, MW or MVAr, that the solution leaves unbalanced at one of its buses. `None`
    /// where it was not solved.
    pub mismatch: Option<f64>,
    /// What its generators were moved by together, MW, where the solve shared out the imbalance.
    pub shared: Option<f64>,
}

impl Island {
    /// The islands of a balanced solve, whose mismatches are per unit of `base` MVA. `behind`
    /// pairs the bus that holds the voltage behind an external grid's impedance with the bus of its
    /// node.
    pub(super) fn read(
        model: &Model,
        topology: &Topology,
        reports: &[IslandReport],
        base: f64,
        shift: Option<&[f64]>,
        behind: impl IntoIterator<Item = (usize, usize)>,
    ) -> Vec<Island> {
        let buses = topology.kv.len();
        let mut island_of = vec![None; buses];
        let mut reference = vec![false; buses];
        // Past the buses of nodes are those the network adds: star points, which are never a
        // reference, and the voltages behind external grids, which stand for their node.
        let behind: std::collections::HashMap<usize, usize> = behind.into_iter().collect();
        let of = |bus: usize| match bus {
            bus if bus < buses => Some(bus),
            bus => behind.get(&bus).copied(),
        };
        for (k, report) in reports.iter().enumerate() {
            for bus in report.bus_indices.iter().filter_map(|&i| of(i)) {
                island_of[bus].get_or_insert(k);
            }
            for bus in report.slack_indices.iter().filter_map(|&i| of(i)) {
                reference[bus] = true;
            }
        }
        let mut islands: Vec<Island> = (reports.iter())
            .map(|report| Island {
                status: report.status,
                nodes: Vec::new(),
                references: Vec::new(),
                mismatch: report.max_mismatch.map(|m| m * base),
                shared: shift.map(|s| report.bus_indices.iter().map(|&i| s[i]).sum::<f64>() * base),
            })
            .collect();
        for (id, at) in model.nodes.ids().iter().zip(&topology.bus_of_node) {
            let Some((island, at)) = at.and_then(|at| Some((island_of[at]?, at))) else {
                continue;
            };
            let island = &mut islands[island];
            island.nodes.push(id.to_string());
            if reference[at] {
                island.references.push(id.to_string());
            }
        }
        // Those of star points alone.
        islands.retain(|island| !island.nodes.is_empty());
        islands
    }
}

#[derive(Clone, Debug)]
pub struct PowerFlow<T> {
    /// Where this is false, nothing below is a solution: [`islands`](Self::islands) say where it
    /// failed.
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
    /// Each island with a node in service. Empty for three phases, whose solve does not tell its
    /// islands apart from its phases.
    pub islands: Vec<Island>,
    /// The nodes whose machines reached a reactive limit and stopped holding their voltage, in the
    /// order they did, where the analysis was to hold the limits.
    pub q_limited: Vec<String>,
    /// What was decided for the model where it left something open.
    pub notes: Vec<Note>,
}
