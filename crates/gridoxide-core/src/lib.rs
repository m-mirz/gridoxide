//! gridoxide's solvers, without any file format.
//!
//! - [`model`]: the grid as equipment, to load once, change and analyse.
//! - [`network`]: numbered buses and branches in per unit, the admittance matrix, islands,
//!   branch flows and what merges buses.
//! - [`powerflow`]: the AC power flow by Newton-Raphson with its outer loops, the direct
//!   methods, and batches of them.
//! - [`analysis`]: what is built on the power flow, such as sensitivities, continuation and
//!   Q-V curves.
//! - [`se`]: state estimation and its measurements.
//! - [`shortcircuit`]: short circuits.
//!
//! Every reader and writer of a file format lives in `gridoxide`, on top, as
//! do OPF, remedial actions, dynamics and the C and Python bindings. The
//! sparse LU is gridoxide-sparse's.

pub mod analysis;
pub mod model;
pub mod network;
pub mod powerflow;
pub mod se;
pub mod shortcircuit;
