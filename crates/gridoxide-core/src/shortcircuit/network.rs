//! The network [`short_circuit`](super::short_circuit) solves: numbered nodes, in per unit.
//! [`Model::short_circuit`](crate::model::Model::short_circuit) makes it from a model.

use num_complex::Complex;

use crate::network::ShuntAdm3Ph;
use crate::network::Transformer3PhSeq;

/// One source, reduced to the Norton equivalent a short-circuit calculation
/// needs: an internal admittance at its node, behind a fixed EMF.
#[derive(Clone, Copy, Debug)]
pub struct ScSource {
    pub node: usize,
    /// Positive- (= negative-) sequence internal admittance, per unit.
    pub y1: Complex<f64>,
    /// Zero-sequence internal admittance, per unit.
    pub y0: Complex<f64>,
    /// Radians. The only part of the source's voltage that survives into a
    /// short-circuit calculation: its magnitude is the voltage factor `c`.
    pub angle: f64,
}

/// The passive circuit plus its sources as Norton equivalents.
///
/// Neither loads nor generation are in it: the standard isolates the
/// short-circuit current from the dispatch. Shunt admittances are, as they are
/// passive elements and not a dispatch decision.
pub struct ScNetwork3Ph {
    /// Node `k`'s phases are rows `3k`, `3k+1`, `3k+2`.
    pub n_nodes: usize,
    /// Lines and transformers.
    pub branches: Vec<Transformer3PhSeq>,
    pub shunts: Vec<ShuntAdm3Ph>,
    pub sources: Vec<ScSource>,
    /// Per node, its line-to-line voltage base, V. It also selects the voltage
    /// factor of a source there.
    pub u_rated: Vec<f64>,
    /// The three-phase base power.
    pub s_base_va: f64,
}
