//! The DC power flow of a [`Model`], and its sensitivity factors by the model's ids.

use std::collections::HashMap;

use super::topology::invalid;
use super::{Model, ModelError};
use crate::powerflow::linear::{
    DcIslandStatus, DcOptions, DcSensitivity, DcSolver, dc_branches, shunts_as_load,
};

/// A DC power flow of a model, with the factorization of its susceptance matrix kept for the
/// sensitivity factors and outages, which are each a solve against it.
///
/// Nodes and branches are named by their ids, and a leg of a three-winding transformer as
/// `"{id} winding {w}"`, `w` from 0. What is per branch comes in the order of
/// [`branches`](Self::branches), and what is per node in that of [`nodes`](Self::nodes). Power is
/// in MW, positive into a branch at its `from` end, and angles are in degrees.
///
/// It is of the model as it was: a later change does not reach it.
pub struct DcPowerFlow {
    base_mva: f64,
    branches: Vec<String>,
    /// Branch id to its place, `None` where two branches have the id.
    branch_at: HashMap<String, Option<usize>>,
    /// The nodes with supply, and the bus of each.
    nodes: Vec<String>,
    node_bus: Vec<usize>,
    bus_of: HashMap<String, usize>,
    angles: Vec<f64>,
    flows: Vec<f64>,
    slack_pickup: Vec<f64>,
    /// The places, among the solver's islands, of those `slack_pickup` is of: those with a
    /// reference.
    referenced: Vec<usize>,
    max_residual: f64,
    sensitivity: DcSensitivity,
}

/// What [`DcPowerFlow::contingencies`] finds: one row per outage.
pub struct DcContingencies {
    /// Per outage, each node's angle, degrees, outage after outage.
    pub angles: Vec<f64>,
    /// Per outage, each branch's flow, MW, outage after outage.
    pub flows: Vec<f64>,
    /// Per outage, whether there is a state after it. One that cuts the grid apart has none, and
    /// its rows are NaN.
    pub solved: Vec<bool>,
}

impl Model {
    /// Solves the DC power flow: the angles alone, every voltage at 1 per unit and no losses, and
    /// a shunt's conductance a load at nominal voltage, as MATPOWER's `rundcpf` has it.
    ///
    /// The factorization stays with the result, for the sensitivity factors and the outages.
    pub fn dc_power_flow(&self, options: DcOptions) -> Result<DcPowerFlow, ModelError> {
        let network = self.balanced()?;
        let mut buses = network.buses.clone();
        shunts_as_load(&mut buses, &network.shunts);
        // Of the buses as they are: the solve takes the parts without a reference out.
        let branch_count = network.lines.len() + network.transformers.len();
        let flat = dc_branches(&network.lines, &network.transformers, options);
        let sensitivity = DcSensitivity::new(&buses, &flat, branch_count);
        let solver = DcSolver::new(&buses, &network.lines, &network.transformers, options);
        let solution = solver.solve(&mut buses);
        let bus_ids = network.bus_ids(self);
        let mut supplied = vec![true; buses.len()];
        let mut slack_pickup = Vec::new();
        let mut referenced = Vec::new();
        for (k, island) in solution.islands.iter().enumerate() {
            match island.status {
                DcIslandStatus::Solved | DcIslandStatus::SolvedMultipleReferences => {
                    slack_pickup.push(island.slack_pickup * self.base_mva);
                    referenced.push(k);
                }
                DcIslandStatus::NoReferenceBus => {
                    for &i in &island.bus_indices {
                        supplied[i] = false;
                    }
                }
                DcIslandStatus::Singular => {
                    return Err(ModelError::Invalid(format!(
                        "the DC power flow has no solution where \"{}\" is: its susceptance \
                         matrix is singular",
                        bus_ids[island.bus_indices[0]]
                    )));
                }
            }
        }

        let sensitivity = sensitivity.ok_or_else(|| {
            ModelError::Invalid("the DC susceptance matrix is singular".to_string())
        })?;

        let branches = network.branch_names(self);
        debug_assert_eq!(branches.len(), branch_count);
        let mut branch_at: HashMap<String, Option<usize>> = HashMap::new();
        for (k, id) in branches.iter().enumerate() {
            branch_at
                .entry(id.clone())
                .and_modify(|at| *at = None)
                .or_insert(Some(k));
        }

        let mut nodes = Vec::new();
        let mut node_bus = Vec::new();
        let mut bus_of = HashMap::new();
        for (id, at) in self.nodes.ids().iter().zip(&network.topology.bus_of_node) {
            if let Some(at) = at.filter(|&at| supplied[at]) {
                nodes.push(id.clone());
                node_bus.push(at);
                bus_of.insert(id.clone(), at);
            }
        }

        Ok(DcPowerFlow {
            base_mva: self.base_mva,
            angles: buses.iter().map(|b| b.voltage_ang).collect(),
            flows: solution
                .branch_p
                .iter()
                .map(|p| p * self.base_mva)
                .collect(),
            max_residual: solution.max_residual * self.base_mva,
            slack_pickup,
            referenced,
            branches,
            branch_at,
            nodes,
            node_bus,
            bus_of,
            sensitivity,
        })
    }
}

impl DcPowerFlow {
    /// The branches, in the order of what is per branch.
    pub fn branches(&self) -> &[String] {
        &self.branches
    }

    /// The nodes with supply, in the order of what is per node.
    pub fn nodes(&self) -> &[String] {
        &self.nodes
    }

    /// The flow into each branch at its `from` end, MW.
    pub fn flows(&self) -> &[f64] {
        &self.flows
    }

    /// Each node's voltage angle, degrees.
    pub fn angles(&self) -> Vec<f64> {
        self.node_angles(&self.angles).collect()
    }

    /// What the angle reference takes up in each part of the grid that has one, MW: the rest of
    /// that part's injections, as there are no losses.
    pub fn slack_pickup(&self) -> &[f64] {
        &self.slack_pickup
    }

    /// The largest difference between what a bus feeds in and what flows out of it, MW: round-off
    /// on a sound grid, and more where the susceptance matrix is ill-conditioned.
    pub fn max_residual(&self) -> f64 {
        self.max_residual
    }

    fn branch(&self, id: &str) -> Result<usize, ModelError> {
        match self.branch_at.get(id) {
            Some(Some(k)) => Ok(*k),
            Some(None) => Err(invalid("branch", id, "is the id of more than one branch")),
            None => Err(ModelError::Invalid(format!(
                "there is no branch \"{id}\" in the DC power flow"
            ))),
        }
    }

    fn bus(&self, node: &str) -> Result<usize, ModelError> {
        (self.bus_of.get(node).copied()).ok_or_else(|| {
            ModelError::Invalid(format!(
                "there is no node \"{node}\" with supply in the DC power flow"
            ))
        })
    }

    /// The place of each of these branches among the solvers' branches: lines, then
    /// transformers, as [`BalancedNetwork`](super::BalancedNetwork) has them.
    pub fn branch_places(&self, ids: &[&str]) -> Result<Vec<usize>, ModelError> {
        ids.iter().map(|id| self.branch(id)).collect()
    }

    /// What power is per unit of, MVA.
    pub fn base_mva(&self) -> f64 {
        self.base_mva
    }

    /// Of an angle per bus, radians, as the solvers give them: each node's, degrees.
    pub fn node_angles<'a>(&'a self, per_bus: &'a [f64]) -> impl Iterator<Item = f64> + 'a {
        (self.node_bus.iter()).map(|&at| per_bus[at].to_degrees())
    }

    /// Of what each island's reference takes up, per unit, in the order of the solver's islands:
    /// those [`slack_pickup`](Self::slack_pickup) has, MW.
    pub fn pickups<'a>(&'a self, per_island: &'a [f64]) -> impl Iterator<Item = f64> + 'a {
        (self.referenced.iter()).map(|&k| per_island[k] * self.base_mva)
    }

    fn base(&self, flows: Option<&[f64]>) -> Result<Vec<f64>, ModelError> {
        match flows {
            None => Ok(self.flows.clone()),
            Some(flows) if flows.len() == self.branches.len() => Ok(flows.to_vec()),
            Some(flows) => Err(ModelError::Invalid(format!(
                "{} flows for {} branches",
                flows.len(),
                self.branches.len()
            ))),
        }
    }

    /// How much more each branch carries per MW fed in at `node` and taken up by the angle
    /// reference. `None` for a node in a part of the grid that is no more than its reference.
    pub fn ptdf_column(&self, node: &str) -> Result<Option<Vec<f64>>, ModelError> {
        Ok(self.sensitivity.ptdf_column(self.bus(node)?))
    }

    /// How much more `branch` carries per MW fed in at each node: one solve, where the columns of
    /// all nodes would take one each. `None` for a branch that carries no DC flow.
    pub fn ptdf_row(&self, branch: &str) -> Result<Option<Vec<f64>>, ModelError> {
        let row = self.sensitivity.ptdf_row(self.branch(branch)?);
        Ok(row.map(|row| self.node_bus.iter().map(|&at| row[at]).collect()))
    }

    /// The share of `branch`'s flow that each branch takes on when it goes out, `-1` for itself.
    /// `None` if its going out cuts the grid apart.
    pub fn lodf_column(&self, branch: &str) -> Result<Option<Vec<f64>>, ModelError> {
        Ok(self.sensitivity.lodf_column(self.branch(branch)?))
    }

    /// Whether taking these branches out together cuts the grid apart.
    pub fn separates(&self, out: &[&str]) -> Result<bool, ModelError> {
        let out = self.branch_places(out)?;
        Ok(match out.as_slice() {
            [one] => self.sensitivity.is_radial(*one),
            out => self.sensitivity.is_breaking_set(out),
        })
    }

    /// The flows after these branches go out together, MW, from `before` or the DC power flow's
    /// own. `None` if that cuts the grid apart, or a branch is named twice.
    ///
    /// Several at once are not one after the other: each changes where the others' flow goes,
    /// which one solve of the size of the set takes in.
    pub fn outage_flows(
        &self,
        out: &[&str],
        before: Option<&[f64]>,
    ) -> Result<Option<Vec<f64>>, ModelError> {
        let out = self.branch_places(out)?;
        let before = self.base(before)?;
        Ok(match out.as_slice() {
            [one] => self.sensitivity.outage_flows(&before, *one),
            out => self.sensitivity.multi_outage_flows(&before, out),
        })
    }

    /// How much more each branch carries, MW, for what the nodes feed in more, MW. Within each
    /// part of the grid, the angle reference takes up what does not add up to zero.
    pub fn flow_changes(&self, injections: &[(&str, f64)]) -> Result<Vec<f64>, ModelError> {
        let mut by_bus = vec![0.0; self.angles.len()];
        for (node, p) in injections {
            by_bus[self.bus(node)?] += p;
        }
        (self.sensitivity.transfer_factors(&by_bus))
            .ok_or_else(|| ModelError::Invalid("the DC susceptance matrix is singular".into()))
    }

    /// Each of these branches out on its own: the angles and flows after it. They run in parallel
    /// on the current rayon pool, one solve each.
    pub fn contingencies(&self, out: &[&str]) -> Result<DcContingencies, ModelError> {
        let out = self.branch_places(out)?;
        let base: Vec<f64> = self.flows.iter().map(|f| f / self.base_mva).collect();
        let found = (self.sensitivity.contingencies(&self.angles, &base, &out))
            .expect("the base is of this network");
        let mut angles = Vec::with_capacity(out.len() * self.node_bus.len());
        for k in 0..out.len() {
            angles.extend(self.node_angles(found.angles(k)));
        }
        Ok(DcContingencies {
            angles,
            flows: found.flows.iter().map(|f| f * self.base_mva).collect(),
            solved: found.solved,
        })
    }
}
