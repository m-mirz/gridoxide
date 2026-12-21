//! Many power flows of one model at once, each with changes of its own: by the model's ids, on
//! [`BatchSolver`] and its threads.

use std::collections::HashMap;
use std::sync::Arc;

use rayon::prelude::*;

use super::topology::invalid;
use super::{BalancedNetwork, Model, ModelError, lock};
use crate::network::Bus;
use crate::network::{YBusSparse, ZipKind, without_supply};
use crate::powerflow::PowerFlowOptions;
use crate::powerflow::batch::{BatchSolver, BatchStart};
use crate::powerflow::scenario::{BusOverride, Scenario};
use crate::powerflow::solver::{JacobianBackend, SolveStatus};

/// What one power flow of a batch changes of the model. Each scenario starts from the model as it
/// is, not from the one before.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Change {
    /// Load id, and its `p` (MW) and `q` (MVAr) in place of the model's. A load whose power
    /// follows the voltage cannot change here.
    pub loads: Vec<(String, f64, f64)>,
    /// Generator id, and its `p` (MW) in place of the model's. That of a generator at the angle
    /// reference changes nothing, as it balances the grid.
    pub generators: Vec<(String, f64)>,
    /// The branches out of service, named as [`DcPowerFlow::branches`](super::DcPowerFlow::branches)
    /// names them.
    pub out: Vec<String>,
}

/// Where each power flow of a batch starts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Start {
    /// From a linear solve of its own.
    #[default]
    Linear,
    /// From the model's power flow as it is, solved first: for changes around one operating point.
    Base,
}

/// How a batch is solved.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BatchOptions {
    /// On the largest mismatch, per unit.
    pub tol: f64,
    pub max_iter: usize,
    pub backend: JacobianBackend,
    pub start: Start,
    /// Workers; `None` for one per core. The model keeps them, with what each has worked out of
    /// the network, for the next batch with as many.
    pub threads: Option<usize>,
}

impl Default for BatchOptions {
    fn default() -> Self {
        let pf = PowerFlowOptions::default();
        Self {
            tol: pf.tol,
            max_iter: pf.max_iter,
            backend: pf.backend,
            start: Start::default(),
            threads: None,
        }
    }
}

/// What a batch of power flows found: per scenario, a row per node with supply.
#[derive(Clone, Debug, PartialEq)]
pub struct PowerFlows {
    /// The nodes with supply in the model as it is, in the order of each row.
    pub nodes: Vec<String>,
    /// Per scenario, each node's voltage, per unit of its nominal one, one scenario after another.
    /// Zero where a change cuts the node off from every source.
    pub v_pu: Vec<f64>,
    /// As `v_pu`, the angle, degrees.
    pub angles: Vec<f64>,
    /// Per scenario, how its Newton iteration ended. One that does not converge is a result.
    pub status: Vec<SolveStatus>,
    /// Per scenario, Newton's iterations.
    pub iterations: Vec<usize>,
    /// Per scenario, the largest mismatch where it ended, per unit.
    pub max_mismatch: Vec<f64>,
}

/// The batch solver a model keeps, with what it was made for.
pub(super) type KeptBatch = Option<(JacobianBackend, usize, BatchSolver)>;

/// A batch of power flows as the solvers take it: the model's network, its buses as every
/// scenario starts from them, and the changes of the model by id as overrides of those buses and
/// outages by place. [`Model::power_flows`] solves on it, and so can a solver of its own, such as
/// one on a GPU.
pub struct BatchInput {
    prepared: Arc<Prepared>,
    /// The buses with the voltages of the model's power flow, where `start` is
    /// [`BatchStart::Template`].
    solved: Option<Vec<Bus>>,
    pub start: BatchStart,
}

/// What a batch takes of a model that does not depend on where it starts. The model keeps it
/// until it changes: making the admittance matrix alone takes longer than solving a small grid.
pub(super) struct Prepared {
    network: Arc<BalancedNetwork>,
    ybus: YBusSparse,
    /// The network's buses, those without supply taken out of the solve.
    buses: Vec<Bus>,
    /// The nodes with supply, and per node its bus and the ratio of the bus's nominal voltage to
    /// the node's.
    nodes: Vec<String>,
    columns: Vec<(usize, f64)>,
    branch_at: HashMap<String, Option<usize>>,
}

/// What a model keeps of its last batch.
pub(super) type KeptInput = Option<Arc<Prepared>>;

impl Model {
    fn prepared(&self) -> Result<Arc<Prepared>, ModelError> {
        let network = self.balanced()?;
        let mut kept = lock(&self.kept.input);
        if let Some(prepared) = kept.as_ref().filter(|p| Arc::ptr_eq(&p.network, &network)) {
            return Ok(prepared.clone());
        }
        let ybus = network.ybus();
        let mut buses = network.buses.clone();
        without_supply(&mut buses, &ybus);
        // Taking a bus out of the solve sets its voltage to zero.
        let supplied: Vec<bool> = buses.iter().map(|b| b.voltage_mag != 0.0).collect();
        let mut branch_at: HashMap<String, Option<usize>> = HashMap::new();
        for (k, id) in network.branch_names(self).into_iter().enumerate() {
            (branch_at.entry(id))
                .and_modify(|at| *at = None)
                .or_insert(Some(k));
        }
        let mut nodes = Vec::new();
        let mut columns = Vec::new();
        for ((id, node), at) in self.nodes.iter().zip(&network.topology.bus_of_node) {
            if let Some(at) = at.filter(|&at| supplied[at]) {
                nodes.push(id.to_string());
                columns.push((at, network.topology.kv[at] / node.kv));
            }
        }
        let prepared = Arc::new(Prepared {
            network,
            ybus,
            buses,
            nodes,
            columns,
            branch_at,
        });
        *kept = Some(prepared.clone());
        Ok(prepared)
    }

    /// The batch as the solvers take it, for `options.start`: from the model's power flow, solved
    /// here with `options`' tolerance and backend, for [`Start::Base`].
    pub fn batch_input(&self, options: &BatchOptions) -> Result<BatchInput, ModelError> {
        let prepared = self.prepared()?;
        let (solved, start) = match options.start {
            Start::Linear => (None, BatchStart::Linear),
            Start::Base => {
                let network = &prepared.network;
                let mut reuse = std::mem::take(&mut *lock(&self.kept.reuse));
                let (ybus, solver) = reuse.prepare(network, options.backend);
                let found = network.solve_on(
                    self,
                    ybus,
                    solver,
                    PowerFlowOptions {
                        tol: options.tol,
                        max_iter: options.max_iter,
                        backend: options.backend,
                        ..Default::default()
                    },
                );
                *lock(&self.kept.reuse) = reuse;
                let found = found?;
                if !found.flow.converged {
                    return Err(ModelError::Invalid(format!(
                        "the power flow to start from does not converge in {} iterations",
                        found.flow.iterations
                    )));
                }
                let mut buses = prepared.buses.clone();
                for (to, from) in buses.iter_mut().zip(&found.buses) {
                    to.voltage_mag = from.voltage_mag;
                    to.voltage_ang = from.voltage_ang;
                }
                (Some(buses), BatchStart::Template)
            }
        };
        Ok(BatchInput {
            prepared,
            solved,
            start,
        })
    }

    /// Solves the power flow of the model with each change of `scenarios`, in parallel. Newton's
    /// method alone: no reactive limits, tap changers or other outer loops.
    ///
    /// Scenarios that only change power share the admittance matrix, and each worker its
    /// factorization's pattern. One with branches out changes the matrix in place on its worker,
    /// where that leaves the grid in one piece, and builds it anew where it does not.
    pub fn power_flows(
        &self,
        scenarios: &[Change],
        options: BatchOptions,
    ) -> Result<PowerFlows, ModelError> {
        let input = self.batch_input(&options)?;
        let solved = input.scenarios(self, scenarios)?;
        let threads = options
            .threads
            .unwrap_or_else(rayon::current_num_threads)
            .max(1);
        let mut kept = lock(&self.kept.batch);
        if !matches!(&*kept, Some((b, t, _)) if *b == options.backend && *t == threads) {
            let solver = BatchSolver::with_threads(options.backend, threads)
                .map_err(|e| ModelError::Unsupported(e.to_string()))?;
            *kept = Some((options.backend, threads, solver));
        }
        let (_, _, batch) = kept.as_mut().expect("just made");
        batch.set_start(input.start);
        let network = input.network();
        let outages = solved.iter().any(|s| !s.branch_outages.is_empty());
        let found = match outages {
            false => batch.solve_voltages(
                input.buses(),
                input.ybus(),
                &solved,
                options.tol,
                options.max_iter,
            ),
            true => batch.solve_contingency_voltages(
                input.buses(),
                &network.lines,
                &network.transformers,
                &network.shunts,
                &solved,
                options.tol,
                options.max_iter,
            ),
        }
        .map_err(|e| ModelError::Invalid(e.to_string()))?;
        drop(kept);

        let (v_pu, angles) = input
            .by_node((found.iter()).map(|f| (f.voltage_mag.as_slice(), f.voltage_ang.as_slice())));
        Ok(PowerFlows {
            nodes: input.nodes().to_vec(),
            v_pu,
            angles,
            status: found.iter().map(|f| f.stats.status).collect(),
            iterations: found.iter().map(|f| f.stats.iterations()).collect(),
            max_mismatch: found.iter().map(|f| f.stats.final_mismatch()).collect(),
        })
    }
}

impl BatchInput {
    pub fn network(&self) -> &BalancedNetwork {
        &self.prepared.network
    }

    pub fn ybus(&self) -> &YBusSparse {
        &self.prepared.ybus
    }

    /// The network's buses, those without supply taken out of the solve, with the voltages every
    /// scenario starts from where `start` is [`BatchStart::Template`].
    pub fn buses(&self) -> &[Bus] {
        self.solved.as_deref().unwrap_or(&self.prepared.buses)
    }

    /// The nodes with supply, in the order of [`by_node`](Self::by_node)'s rows.
    pub fn nodes(&self) -> &[String] {
        &self.prepared.nodes
    }

    /// Each change as the solvers take it: overrides of the buses' injections, which replace
    /// those of [`buses`](Self::buses), and outages by place. `model` is the one this was made
    /// of, as it was. The changes are worked out in parallel, on the current rayon pool: by id, a
    /// large one takes a tenth of its solve.
    pub fn scenarios(
        &self,
        model: &Model,
        changes: &[Change],
    ) -> Result<Vec<Scenario>, ModelError> {
        (changes.par_iter())
            .map(|change| self.scenario(model, change))
            .collect()
    }

    fn scenario(&self, model: &Model, change: &Change) -> Result<Scenario, ModelError> {
        let (network, base) = (self.network(), model.base_mva);
        let mut by_bus: HashMap<usize, (f64, f64)> = HashMap::new();
        for (id, p, q) in &change.loads {
            let load = (model.loads.get(id))
                .ok_or_else(|| ModelError::Invalid(format!("there is no load \"{id}\"")))?;
            if load.kind != ZipKind::ConstPower || load.exponents.is_some() {
                return Err(invalid("load", id, "its power follows the voltage"));
            }
            let at = network.topology.bus(model, "load", id, &load.node)?;
            if let Some(at) = at.filter(|_| load.in_service) {
                let d = by_bus.entry(at).or_default();
                d.0 -= (p - load.p.total()) / base;
                d.1 -= (q - load.q.total()) / base;
            }
        }
        for (id, p) in &change.generators {
            let g = (model.generators.get(id))
                .ok_or_else(|| ModelError::Invalid(format!("there is no generator \"{id}\"")))?;
            if g.kind != ZipKind::ConstPower {
                return Err(invalid("generator", id, "its power follows the voltage"));
            }
            let at = network.topology.bus(model, "generator", id, &g.node)?;
            if let Some(at) = at.filter(|_| g.in_service) {
                by_bus.entry(at).or_default().0 += (p - g.p.total()) / base;
            }
        }
        let mut overrides: Vec<BusOverride> = (by_bus.into_iter())
            .map(|(at, (dp, dq))| {
                let bus = &self.buses()[at];
                BusOverride::new(at).p(bus.p_spec + dp).q(bus.q_spec + dq)
            })
            .collect();
        overrides.sort_by_key(|o| o.bus);
        let branch_outages = (change.out.iter())
            .map(|id| match self.prepared.branch_at.get(id.as_str()) {
                Some(Some(k)) => Ok(*k),
                Some(None) => Err(invalid("branch", id, "is the id of more than one branch")),
                None => Err(ModelError::Invalid(format!("there is no branch \"{id}\""))),
            })
            .collect::<Result<_, _>>()?;
        Ok(Scenario {
            bus_overrides: overrides,
            branch_outages,
        })
    }

    /// Of each scenario's voltages per bus, per unit of the bus's nominal voltage and radians, as
    /// the solvers give them: each node's, per unit of its own nominal voltage, and degrees, a row
    /// per scenario.
    pub fn by_node<'a>(
        &self,
        voltages: impl IntoIterator<Item = (&'a [f64], &'a [f64])>,
    ) -> (Vec<f64>, Vec<f64>) {
        let (mut v_pu, mut angles) = (Vec::new(), Vec::new());
        for (mag, ang) in voltages {
            for &(at, ratio) in &self.prepared.columns {
                v_pu.push(mag[at] * ratio);
                angles.push(ang[at].to_degrees());
            }
        }
        (v_pu, angles)
    }
}
