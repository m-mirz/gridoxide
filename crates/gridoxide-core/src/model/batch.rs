//! Many power flows of one model at once, each with changes of its own: by the model's ids, on
//! [`BatchSolver`] and its threads.

use std::collections::HashMap;

use super::topology::invalid;
use super::{Model, ModelError, lock};
use crate::network::{ZipKind, without_supply};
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
}

/// The batch solver a model keeps, with what it was made for.
pub(super) type KeptBatch = Option<(JacobianBackend, usize, BatchSolver)>;

impl Model {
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
        let network = self.balanced()?;
        let base = self.base_mva;
        let ybus = network.ybus();
        let mut template = network.buses.clone();
        without_supply(&mut template, &ybus);
        // Taking a bus out of the solve sets its voltage to zero.
        let supplied: Vec<bool> = template.iter().map(|b| b.voltage_mag != 0.0).collect();

        let names = network.branch_names(self);
        let mut branch_at: HashMap<&str, Option<usize>> = HashMap::new();
        for (k, id) in names.iter().enumerate() {
            (branch_at.entry(id))
                .and_modify(|at| *at = None)
                .or_insert(Some(k));
        }
        let mut solved = Vec::with_capacity(scenarios.len());
        for change in scenarios {
            let mut by_bus: HashMap<usize, (f64, f64)> = HashMap::new();
            for (id, p, q) in &change.loads {
                let load = (self.loads.get(id))
                    .ok_or_else(|| ModelError::Invalid(format!("there is no load \"{id}\"")))?;
                if load.kind != ZipKind::ConstPower || load.exponents.is_some() {
                    return Err(invalid("load", id, "its power follows the voltage"));
                }
                let at = network.topology.bus(self, "load", id, &load.node)?;
                if let Some(at) = at.filter(|_| load.in_service) {
                    let d = by_bus.entry(at).or_default();
                    d.0 -= (p - load.p.total()) / base;
                    d.1 -= (q - load.q.total()) / base;
                }
            }
            for (id, p) in &change.generators {
                let g = (self.generators.get(id)).ok_or_else(|| {
                    ModelError::Invalid(format!("there is no generator \"{id}\""))
                })?;
                if g.kind != ZipKind::ConstPower {
                    return Err(invalid("generator", id, "its power follows the voltage"));
                }
                let at = network.topology.bus(self, "generator", id, &g.node)?;
                if let Some(at) = at.filter(|_| g.in_service) {
                    by_bus.entry(at).or_default().0 += (p - g.p.total()) / base;
                }
            }
            let mut overrides: Vec<BusOverride> = (by_bus.into_iter())
                .map(|(at, (dp, dq))| {
                    let bus = &template[at];
                    BusOverride::new(at).p(bus.p_spec + dp).q(bus.q_spec + dq)
                })
                .collect();
            overrides.sort_by_key(|o| o.bus);
            let branch_outages = (change.out.iter())
                .map(|id| match branch_at.get(id.as_str()) {
                    Some(Some(k)) => Ok(*k),
                    Some(None) => Err(invalid("branch", id, "is the id of more than one branch")),
                    None => Err(ModelError::Invalid(format!("there is no branch \"{id}\""))),
                })
                .collect::<Result<_, _>>()?;
            solved.push(Scenario {
                bus_overrides: overrides,
                branch_outages,
            });
        }

        let start = match options.start {
            Start::Linear => BatchStart::Linear,
            Start::Base => {
                let mut reuse = std::mem::take(&mut *lock(&self.kept.reuse));
                let (ybus, solver) = reuse.prepare(&network, options.backend);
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
                for (to, from) in template.iter_mut().zip(&found.buses) {
                    to.voltage_mag = from.voltage_mag;
                    to.voltage_ang = from.voltage_ang;
                }
                BatchStart::Template
            }
        };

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
        batch.set_start(start);
        let outages = solved.iter().any(|s| !s.branch_outages.is_empty());
        let found = match outages {
            false => batch.solve_voltages(&template, &ybus, &solved, options.tol, options.max_iter),
            true => batch.solve_contingency_voltages(
                &template,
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

        let mut nodes = Vec::new();
        let mut at_bus = Vec::new();
        for ((id, node), at) in self.nodes.iter().zip(&network.topology.bus_of_node) {
            if let Some(at) = at.filter(|&at| supplied[at]) {
                nodes.push(id.to_string());
                at_bus.push((at, network.topology.kv[at] / node.kv));
            }
        }
        let mut v_pu = Vec::with_capacity(found.len() * nodes.len());
        let mut angles = Vec::with_capacity(found.len() * nodes.len());
        for one in &found {
            for &(at, ratio) in &at_bus {
                v_pu.push(one.voltage_mag[at] * ratio);
                angles.push(one.voltage_ang[at].to_degrees());
            }
        }
        Ok(PowerFlows {
            nodes,
            v_pu,
            angles,
            status: found.iter().map(|f| f.stats.status).collect(),
            iterations: found.iter().map(|f| f.stats.iterations()).collect(),
        })
    }
}
