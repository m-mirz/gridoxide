//! gridoxide's solvers, without any file format.
//!
//! - The network model: [`types`], [`network`] (the Y-bus and island
//!   classification), [`topology`], [`branch_flow`], [`jacobian`]
//!   and [`json`], gridoxide's own network document.
//! - The grid as equipment, to load once, change and analyse: [`model`].
//! - Power flow: [`powerflow`], Newton-Raphson ([`solver`]) with its
//!   outer loops ([`outerloop`]) or one of the direct methods in [`linear`],
//!   and what is built directly on it — batches ([`batch`],
//!   [`scenario`]), sensitivities ([`ac_sensitivity`]), continuation and Q-V
//!   curves ([`continuation`], [`qv`]), node-breaker
//!   switching ([`switches`]), reactive dispatch
//!   ([`dispatch`]) and the injection Hessian OPF needs
//!   ([`injection_hessian`]).
//! - State estimation ([`se`]) and its [`measurement`] model.
//! - Short circuit ([`shortcircuit`]).
//!
//! Every reader and writer of a file format lives in `gridoxide`, on top, as
//! do OPF, remedial actions, dynamics and the C and Python bindings. The
//! sparse LU is gridoxide-sparse's.

pub mod ac_sensitivity;
pub mod batch;
pub mod branch_flow;
pub mod continuation;
pub mod cost;
pub mod dispatch;
pub mod injection_hessian;
pub mod jacobian;
pub mod json;
pub mod linear;
pub mod measurement;
pub mod model;
pub mod network;
pub mod outerloop;
pub mod powerflow;
pub mod qv;
pub mod roots;
pub mod scenario;
pub mod se;
pub mod shortcircuit;
pub mod solver;
pub mod switches;
pub mod topology;
pub mod types;
