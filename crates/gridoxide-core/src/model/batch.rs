//! Many power flows of one model at once, each with changes of its own: by the model's ids, on
//! [`BatchSolver`] and its threads.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use rayon::prelude::*;

use super::topology::invalid;
use super::{BalancedNetwork, Model, ModelError, lock};
use crate::network::Bus;
use crate::network::{YBusSparse, ZipKind, without_supply};
use crate::powerflow::batch::{BatchSolver, BatchStart};
use crate::powerflow::scenario::{BusOverride, Scenario};
use crate::powerflow::solver::{JacobianBackend, SolveStatus};
use crate::powerflow::{PowerFlowInit, PowerFlowOptions};

/// What one power flow of a batch changes of the model. Each scenario starts from the model as it
/// is, not from the one before.
///
/// The changes of a sweep mostly name the same loads and generators in the same order. An id they
/// share, as a clone of one `Arc`, is looked up once for all of them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Change {
    /// Load id, and its `p` (MW) and `q` (MVAr) in place of the model's. A load whose power
    /// follows the voltage cannot change here.
    pub loads: Vec<(Arc<str>, f64, f64)>,
    /// Generator id, and its `p` (MW) in place of the model's. That of a generator at the angle
    /// reference changes nothing, as it balances the grid.
    pub generators: Vec<(Arc<str>, f64)>,
    /// The branches out of service, named as [`DcPowerFlow::branches`](super::DcPowerFlow::branches)
    /// names them.
    pub out: Vec<String>,
}

/// The changes of a sweep, where every scenario changes the same loads and generators: their ids
/// once, and their powers as matrices, one row per scenario after another, a column per id.
///
/// The same scenarios as a [`Change`] each, with the ids in this order, have the same results to
/// the last bit. This form names an id once instead of once per scenario.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sweep {
    pub scenarios: usize,
    pub loads: Vec<String>,
    /// Per scenario and load, MW and MVAr in place of the model's.
    pub load_p: Vec<f64>,
    pub load_q: Vec<f64>,
    pub generators: Vec<String>,
    /// Per scenario and generator, MW in place of the model's.
    pub generator_p: Vec<f64>,
}

impl Sweep {
    /// That each matrix has a finite value per scenario and id, and no id is there twice: two values
    /// for one load would both count, as differences from the model's.
    fn check(&self) -> Result<(), ModelError> {
        for (what, ids, values) in [
            ("load p", &self.loads, &self.load_p),
            ("load q", &self.loads, &self.load_q),
            ("generator p", &self.generators, &self.generator_p),
        ] {
            if values.len() != self.scenarios * ids.len() {
                return Err(ModelError::Invalid(format!(
                    "{what} has {} values, not {} scenarios times {} ids",
                    values.len(),
                    self.scenarios,
                    ids.len()
                )));
            }
        }
        for (kind, ids, values) in [
            ("load", &self.loads, &self.load_p),
            ("load", &self.loads, &self.load_q),
            ("generator", &self.generators, &self.generator_p),
        ] {
            if let Some(at) = values.iter().position(|v| !v.is_finite()) {
                let (scenario, column) = (at / ids.len(), at % ids.len());
                return Err(missing(kind, &ids[column], scenario, values[at]));
            }
        }
        for (kind, ids) in [("load", &self.loads), ("generator", &self.generators)] {
            let mut seen = HashSet::with_capacity(ids.len());
            if let Some(id) = ids.iter().find(|id| !seen.insert(id.as_str())) {
                return Err(invalid(kind, id, "is in the sweep twice"));
            }
        }
        Ok(())
    }
}

impl Change {
    /// That each power of this change, the batch's `scenario`-th, is finite.
    fn check(&self, scenario: usize) -> Result<(), ModelError> {
        let loads = (self.loads.iter()).flat_map(|(id, p, q)| [("load", id, *p), ("load", id, *q)]);
        let generators = self.generators.iter().map(|(id, p)| ("generator", id, *p));
        match loads.chain(generators).find(|(.., v)| !v.is_finite()) {
            Some((kind, id, v)) => Err(missing(kind, id, scenario, v)),
            None => Ok(()),
        }
    }
}

/// The error for a power that is not a number, as a gap in a time series is.
fn missing(kind: &str, id: &str, scenario: usize, value: f64) -> ModelError {
    let what = format_args!("{value} is not a value, in scenario {scenario}, counted from 0");
    invalid(kind, id, what)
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
    /// Where the model's power flow starts, for [`Start::Base`]; no scenario starts there.
    pub init: PowerFlowInit,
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
            init: pf.init,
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
    /// here with `options`' start, tolerance and backend, for [`Start::Base`].
    pub fn batch_input(&self, options: &BatchOptions) -> Result<BatchInput, ModelError> {
        let prepared = self.prepared()?;
        let (solved, start) = match options.start {
            Start::Linear => (None, BatchStart::Linear),
            Start::Base => {
                let network = &prepared.network;
                let mut reuse = std::mem::take(&mut *lock(&self.kept.reuse));
                let (ybus, solver) = reuse.prepare(network, options.backend);
                let found = network.run(
                    ybus,
                    solver,
                    PowerFlowOptions {
                        init: options.init,
                        tol: options.tol,
                        max_iter: options.max_iter,
                        backend: options.backend,
                        ..Default::default()
                    },
                );
                *lock(&self.kept.reuse) = reuse;
                if !found.converged() {
                    return Err(ModelError::Invalid(format!(
                        "the power flow to start from does not converge in {} iterations",
                        found.iterations()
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
        self.solve_batch(options, |input| input.scenarios(self, scenarios))
    }

    /// As [`power_flows`](Self::power_flows), of a sweep given as matrices.
    pub fn power_flow_sweep(
        &self,
        sweep: &Sweep,
        options: BatchOptions,
    ) -> Result<PowerFlows, ModelError> {
        self.solve_batch(options, |input| input.sweep(self, sweep))
    }

    /// Solves the scenarios that `scenarios` makes, on the batch's workers, of its input.
    fn solve_batch(
        &self,
        options: BatchOptions,
        scenarios: impl FnOnce(&BatchInput) -> Result<Vec<Scenario>, ModelError> + Send,
    ) -> Result<PowerFlows, ModelError> {
        let input = self.batch_input(&options)?;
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
        let solved = batch.install(|| scenarios(&input))?;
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
        let voltages: Vec<(&[f64], &[f64])> = (found.iter())
            .map(|f| (f.voltage_mag.as_slice(), f.voltage_ang.as_slice()))
            .collect();
        let (v_pu, angles) = batch.install(|| input.by_node(&voltages));
        drop(kept);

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

/// The bus of a load or generator, and the power the model has it at, MW and MVAr.
type Place = (usize, f64, f64);

/// Per load or generator a change names, its id and where it is.
type Places = Vec<(Arc<str>, Option<Place>)>;

/// The places of what a batch's first change names, which the others mostly name too.
struct Resolved {
    loads: Places,
    generators: Places,
}

/// Where the `k`-th id of a change is, if it is the very one the first change has there.
fn known(first: &Places, k: usize, id: &Arc<str>) -> Option<Option<Place>> {
    (first.get(k))
        .filter(|(known, _)| Arc::ptr_eq(known, id))
        .map(|(_, place)| *place)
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
    /// of, as it was. The changes are worked out in parallel, on the current rayon pool.
    pub fn scenarios(
        &self,
        model: &Model,
        changes: &[Change],
    ) -> Result<Vec<Scenario>, ModelError> {
        let Some(first) = changes.first() else {
            return Ok(Vec::new());
        };
        let first = Resolved {
            loads: (first.loads.iter())
                .map(|(id, ..)| Ok((id.clone(), self.load(model, id)?)))
                .collect::<Result<_, ModelError>>()?,
            generators: (first.generators.iter())
                .map(|(id, _)| Ok((id.clone(), self.generator(model, id)?)))
                .collect::<Result<_, ModelError>>()?,
        };
        (changes.par_iter().enumerate())
            .map(|(k, change)| {
                change.check(k)?;
                self.scenario(model, change, &first)
            })
            .collect()
    }

    /// As [`scenarios`](Self::scenarios), of a sweep given as matrices.
    pub fn sweep(&self, model: &Model, sweep: &Sweep) -> Result<Vec<Scenario>, ModelError> {
        sweep.check()?;
        let base = model.base_mva;
        let loads: Vec<Option<Place>> = (sweep.loads.iter())
            .map(|id| self.load(model, id))
            .collect::<Result<_, _>>()?;
        let generators: Vec<Option<Place>> = (sweep.generators.iter())
            .map(|id| self.generator(model, id))
            .collect::<Result<_, _>>()?;
        // The columns by bus, loads before generators, which is the order `scenario` adds them in.
        // A generator's is after those of the loads.
        let mut columns: Vec<(usize, usize, f64, f64)> = (loads.iter().chain(&generators))
            .enumerate()
            .filter_map(|(column, place)| place.map(|(at, p0, q0)| (at, column, p0, q0)))
            .collect();
        columns.sort_by_key(|&(at, ..)| at);
        let by_bus: Vec<&[(usize, usize, f64, f64)]> =
            columns.chunk_by(|a, b| a.0 == b.0).collect();
        let (n, m) = (loads.len(), generators.len());
        Ok((0..sweep.scenarios)
            .into_par_iter()
            .map(|k| {
                let (p, q) = (&sweep.load_p[k * n..][..n], &sweep.load_q[k * n..][..n]);
                let output = &sweep.generator_p[k * m..][..m];
                let bus_overrides = (by_bus.iter())
                    .map(|of_bus| {
                        let (dp, dq) =
                            (of_bus.iter()).fold((0.0, 0.0), |d, &(_, column, p0, q0)| {
                                let (dp, dq) = match column.checked_sub(n) {
                                    None => (-(p[column] - p0) / base, -(q[column] - q0) / base),
                                    Some(generator) => ((output[generator] - p0) / base, 0.0),
                                };
                                (d.0 + dp, d.1 + dq)
                            });
                        let at = of_bus[0].0;
                        let bus = &self.buses()[at];
                        BusOverride::new(at).p(bus.p_spec + dp).q(bus.q_spec + dq)
                    })
                    .collect();
                Scenario {
                    bus_overrides,
                    branch_outages: Vec::new(),
                }
            })
            .collect())
    }

    /// The bus of a load, and the power the model has it at, MW and MVAr. `None` where it is not
    /// part of the solve.
    fn load(&self, model: &Model, id: &str) -> Result<Option<Place>, ModelError> {
        let load = (model.loads.get(id))
            .ok_or_else(|| ModelError::Invalid(format!("there is no load \"{id}\"")))?;
        if load.kind != ZipKind::ConstPower || load.exponents.is_some() {
            return Err(invalid("load", id, "its power follows the voltage"));
        }
        let at = (self.network().topology).bus(model, "load", id, &load.node)?;
        Ok(at
            .filter(|_| load.in_service)
            .map(|bus| (bus, load.p.total(), load.q.total())))
    }

    /// As [`load`](Self::load), of a generator.
    fn generator(&self, model: &Model, id: &str) -> Result<Option<Place>, ModelError> {
        let g = (model.generators.get(id))
            .ok_or_else(|| ModelError::Invalid(format!("there is no generator \"{id}\"")))?;
        if g.kind != ZipKind::ConstPower {
            return Err(invalid("generator", id, "its power follows the voltage"));
        }
        let at = (self.network().topology).bus(model, "generator", id, &g.node)?;
        Ok(at
            .filter(|_| g.in_service)
            .map(|bus| (bus, g.p.total(), g.q.total())))
    }

    fn scenario(
        &self,
        model: &Model,
        change: &Change,
        first: &Resolved,
    ) -> Result<Scenario, ModelError> {
        let base = model.base_mva;
        let mut moved: Vec<(usize, f64, f64)> =
            Vec::with_capacity(change.loads.len() + change.generators.len());
        for (k, (id, p, q)) in change.loads.iter().enumerate() {
            let place = known(&first.loads, k, id).map_or_else(|| self.load(model, id), Ok)?;
            if let Some((at, p0, q0)) = place {
                moved.push((at, -(p - p0) / base, -(q - q0) / base));
            }
        }
        for (k, (id, p)) in change.generators.iter().enumerate() {
            let place =
                known(&first.generators, k, id).map_or_else(|| self.generator(model, id), Ok)?;
            if let Some((at, p0, _)) = place {
                moved.push((at, (p - p0) / base, 0.0));
            }
        }
        moved.sort_by_key(|&(at, ..)| at);
        let overrides = (moved.chunk_by(|a, b| a.0 == b.0))
            .map(|of_bus| {
                let (dp, dq) = (of_bus.iter()).fold((0.0, 0.0), |d, m| (d.0 + m.1, d.1 + m.2));
                let at = of_bus[0].0;
                let bus = &self.buses()[at];
                BusOverride::new(at).p(bus.p_spec + dp).q(bus.q_spec + dq)
            })
            .collect();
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
    /// per scenario. In parallel, on the current rayon pool.
    pub fn by_node(&self, voltages: &[(&[f64], &[f64])]) -> (Vec<f64>, Vec<f64>) {
        let columns = &self.prepared.columns;
        rayon::join(
            || {
                rows(voltages.len(), columns.len(), |scenario, node| {
                    let (at, ratio) = columns[node];
                    voltages[scenario].0[at] * ratio
                })
            },
            || {
                rows(voltages.len(), columns.len(), |scenario, node| {
                    voltages[scenario].1[columns[node].0].to_degrees()
                })
            },
        )
    }
}

/// The values `of` gives by row and column, one row after another.
fn rows(n: usize, width: usize, of: impl Fn(usize, usize) -> f64 + Sync) -> Vec<f64> {
    let mut all = vec![0.0; n * width];
    // A chunk has at least one value.
    (all.par_chunks_mut(width.max(1)).enumerate()).for_each(|(row, values)| {
        for (column, value) in values.iter_mut().enumerate() {
            *value = of(row, column);
        }
    });
    all
}
