//! What makes several things one point of the network: union-find, the compaction of its groups, and
//! the clamp of impedances close to zero.
//!
//! The nodes and switches of a grid are in [`Model`](crate::model::Model), and its buses in
//! [`model::Topology`](crate::model::Topology).

pub mod reduction;

pub(crate) use reduction::ideal_connection_z;
pub use reduction::{
    IDEAL_CONNECTION_Y, UnionFind, ZERO_IMPEDANCE_THRESHOLD, clamp_branch_impedance, merge_groups,
    union_all,
};
