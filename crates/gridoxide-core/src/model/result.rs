//! A power flow's result by the ids of the model.

use super::Table;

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
    /// What was decided for the model where it left something open.
    pub notes: Vec<String>,
}
