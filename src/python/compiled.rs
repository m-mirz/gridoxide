//! `gridoxide.CompiledModel`: a [`Model`](crate::model::Model) as the solvers take it, for many
//! analyses of one grid from Python.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::{
    BatchResult, ContingencyResult, Float64Buffer, overrides_to_scenarios, parse_backend,
    parse_dc_approximation,
};
use crate::batch::{BatchSolver, BatchStart, Scenario, uniform_load_scaling};
use crate::branch_flow::{Terminal, branch_params, bus_voltages, terminal_flow};
use crate::linear::{
    DcIslandStatus, DcOptions, DcSensitivity, DcSolution, DcSolver, LinearIslandStatus,
    dc_branches, linear_power_flow, shunts_as_load,
};
use crate::model::{BalancedNetwork, Model};
use crate::network::{YBusSparse, build_ybus, linear_initial_guess, stamp_shunts, without_supply};
use crate::solver::{IslandReport, IslandStatus, JacobianBackend, PersistentSolver, SolveStatus};
use crate::types::{Bus, BusType};
use crate::{PowerFlowInit, PowerFlowMethod};

fn parse_method(name: &str) -> PyResult<PowerFlowMethod> {
    match name {
        "newton_raphson" => Ok(PowerFlowMethod::NewtonRaphson),
        "dc" => Ok(PowerFlowMethod::Dc),
        "linear_impedance" => Ok(PowerFlowMethod::LinearImpedance),
        other => Err(PyValueError::new_err(format!(
            "unknown method '{other}', expected 'newton_raphson', 'dc', or 'linear_impedance'"
        ))),
    }
}

fn parse_init(name: &str) -> PyResult<PowerFlowInit> {
    match name {
        "flat" => Ok(PowerFlowInit::Flat),
        "linear_impedance" => Ok(PowerFlowInit::LinearImpedance),
        "dc" => Ok(PowerFlowInit::Dc),
        other => Err(PyValueError::new_err(format!(
            "unknown init '{other}', expected 'flat', 'linear_impedance', or 'dc'"
        ))),
    }
}

fn ybus_of(network: &BalancedNetwork) -> YBusSparse {
    let (lines, transformers) = (&network.lines, &network.transformers);
    let mut ybus = build_ybus(network.buses.len(), lines, transformers);
    stamp_shunts(&mut ybus, &network.shunts);
    ybus.finish()
}

/// A `Model` as the solvers take it: buses and branches by index, values per unit on `base_mva` and
/// on each bus's base voltage. `Model.compile` makes one.
///
/// It is for many runs on one grid. Each analysis keeps what it can use again, such as the
/// factorization of the last `solve()`, so a run after the first is faster.
///
/// It is a snapshot: a later change to the model does not reach it, and what is done with it does
/// not reach the model.
///
/// A bus is one node, or several joined by closed switches. `bus_ids()` and `branch_ids()` name
/// what an index is of, and `bus_of(node)` is the index of a node.
//
// `unsendable`: with the `klu` or `pardiso` feature `PersistentSolver` owns raw pointers into state
// of a library that is not safe to use from several threads.
#[pyclass(unsendable, module = "gridoxide")]
pub(super) struct CompiledModel {
    pub(super) network: BalancedNetwork,
    /// The network's buses with those no source supplies taken out: where a run starts.
    pub(super) start: Vec<Bus>,
    /// As the last `solve()` left them.
    buses: Vec<Bus>,
    pub(super) ybus: YBusSparse,
    pub(super) backend: JacobianBackend,
    pub(super) dc_opts: DcOptions,
    base_mva: f64,
    bus_ids: Vec<String>,
    bus_of_node: HashMap<String, Option<usize>>,
    branch_ids: Vec<String>,
    /// In the order of the network's `switch_branch`.
    switch_ids: Vec<String>,

    solver: PersistentSolver,
    /// The DC solve's islands and factorizations.
    dc_solver: Option<DcSolver>,
    sensitivity: Option<DcSensitivity>,
    /// The pools of `solve_batch` and `dc_contingencies`, with their thread counts: starting the
    /// threads again on every call would take longer than many a batch.
    batch: Option<(usize, BatchSolver)>,
    dc_pool: Option<(usize, rayon::ThreadPool)>,
    stored_scenarios: Vec<Scenario>,

    // What the last `solve()` found; cleared by the next.
    solved: bool,
    islands: Vec<IslandReport>,
    dc_solution: Option<DcSolution>,
    outer: Option<crate::OuterLoopOutcome>,
}

impl CompiledModel {
    pub(super) fn new(
        model: &Model,
        backend: &str,
        retain: &[String],
        dc_approximation: &str,
    ) -> PyResult<Self> {
        let backend = parse_backend(backend)?;
        let dc_opts = DcOptions {
            approximation: parse_dc_approximation(dc_approximation)?,
            ..DcOptions::default()
        };
        let network = match retain {
            [] => model.balanced().map(Arc::unwrap_or_clone),
            ids => {
                let ids: HashSet<&str> = ids.iter().map(String::as_str).collect();
                BalancedNetwork::retaining(model, &ids)
            }
        }
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let nodes = model.nodes.ids().iter().cloned();
        let branch_ids = network.branch_ids(model).into_iter();
        let ybus = ybus_of(&network);
        let mut start = network.buses.clone();
        without_supply(&mut start, &ybus);
        Ok(Self {
            bus_ids: network.bus_ids(model),
            bus_of_node: nodes
                .zip(network.topology.bus_of_node.iter().copied())
                .collect(),
            branch_ids: branch_ids.map(|(id, _)| id.to_string()).collect(),
            switch_ids: model.switches.ids().to_vec(),
            buses: start.clone(),
            start,
            ybus,
            network,
            backend,
            dc_opts,
            base_mva: model.base_mva,
            solver: PersistentSolver::new(backend),
            dc_solver: None,
            sensitivity: None,
            batch: None,
            dc_pool: None,
            stored_scenarios: Vec::new(),
            solved: false,
            islands: Vec::new(),
            dc_solution: None,
            outer: None,
        })
    }

    fn solve_dc(&mut self) -> PyResult<()> {
        self.buses = self.network.buses.clone();
        shunts_as_load(&mut self.buses, &self.network.shunts);
        let network = &self.network;
        let solver = self.dc_solver.get_or_insert_with(|| {
            DcSolver::new(
                &network.buses,
                &network.lines,
                &network.transformers,
                self.dc_opts,
            )
        });
        let solution = solver.solve(&mut self.buses);
        let singular: Vec<&[usize]> = solution
            .islands
            .iter()
            .filter(|i| i.status == DcIslandStatus::Singular)
            .map(|i| i.bus_indices.as_slice())
            .collect();
        if !singular.is_empty() {
            return Err(PyRuntimeError::new_err(format!(
                "DC susceptance matrix is singular (component(s) with buses {singular:?})"
            )));
        }
        self.dc_solution = Some(solution);
        Ok(())
    }

    fn solve_linear_impedance(&mut self) -> PyResult<()> {
        self.buses = self.start.clone();
        let report = linear_power_flow(&mut self.buses, &self.ybus);
        let singular: Vec<&[usize]> = report
            .islands
            .iter()
            .filter(|i| i.status == LinearIslandStatus::Singular)
            .map(|i| i.bus_indices.as_slice())
            .collect();
        if !singular.is_empty() {
            return Err(PyRuntimeError::new_err(format!(
                "linearized system is singular (component(s) with buses {singular:?})"
            )));
        }
        Ok(())
    }

    fn require_dc(&self) -> PyResult<&DcSolution> {
        self.dc_solution.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err("the last solve was no DC one: call solve(method=\"dc\")")
        })
    }

    /// The sensitivity factors: of the network alone, so they need no solve.
    fn require_sensitivity(&mut self) -> PyResult<&DcSensitivity> {
        if self.sensitivity.is_none() {
            let network = &self.network;
            let branches = dc_branches(&network.lines, &network.transformers, self.dc_opts);
            let sensitivity = DcSensitivity::new(&network.buses, &branches, self.branch_ids.len())
                .ok_or_else(|| {
                    PyRuntimeError::new_err(
                        "the reduced susceptance matrix is singular, so no sensitivity factors \
                         exist for this network",
                    )
                })?;
            self.sensitivity = Some(sensitivity);
        }
        Ok(self.sensitivity.as_ref().expect("just populated"))
    }

    fn check_branches(&self, branches: &[usize]) -> PyResult<()> {
        let n = self.branch_ids.len();
        match branches.iter().find(|&&b| b >= n) {
            Some(b) => Err(PyValueError::new_err(format!(
                "branch {b} is out of range (0..{n})"
            ))),
            None => Ok(()),
        }
    }

    /// The flows an outage starts from: those given, or the last DC solve's.
    fn base_flows(&self, given: Option<Vec<f64>>) -> PyResult<Vec<f64>> {
        let Some(flows) = given else {
            return Ok(self.require_dc()?.branch_p.clone());
        };
        let n = self.branch_ids.len();
        if flows.len() != n {
            return Err(PyValueError::new_err(format!(
                "base_flows has {} entries, expected one per branch ({n})",
                flows.len()
            )));
        }
        Ok(flows)
    }

    /// The buses a batch starts from, and how, for `start`.
    pub(super) fn batch_start(&self, start: &str) -> PyResult<(Vec<Bus>, BatchStart)> {
        match start {
            "linear" => Ok((self.start.clone(), BatchStart::Linear)),
            "last" => {
                let mut buses = self.start.clone();
                for (to, from) in buses.iter_mut().zip(&self.buses) {
                    to.voltage_mag = from.voltage_mag;
                    to.voltage_ang = from.voltage_ang;
                }
                Ok((buses, BatchStart::Template))
            }
            other => Err(PyValueError::new_err(format!(
                "unknown start {other:?}, expected 'linear' or 'last'"
            ))),
        }
    }

    /// Has a batch solver for `threads` ready, with where its scenarios start.
    fn prepare_batch(&mut self, threads: Option<usize>, start: BatchStart) -> PyResult<()> {
        let want = threads.unwrap_or_else(rayon::current_num_threads).max(1);
        if self.batch.as_ref().map(|(n, _)| *n) != Some(want) {
            let solver = BatchSolver::with_threads(self.backend, want)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            self.batch = Some((want, solver));
        }
        let (_, batch) = self.batch.as_mut().expect("just populated");
        batch.set_start(start);
        Ok(())
    }

    fn run_batch(
        &mut self,
        scenarios: &[Scenario],
        threads: Option<usize>,
        start: &str,
        tol: f64,
        max_iter: usize,
    ) -> PyResult<Vec<BatchResult>> {
        let (buses, start) = self.batch_start(start)?;
        self.prepare_batch(threads, start)?;
        let (_, batch) = self.batch.as_mut().expect("just prepared");
        let reports = batch
            .solve_voltages(&buses, &self.ybus, scenarios, tol, max_iter)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(reports
            .into_iter()
            .map(|r| BatchResult {
                voltage_mag: r.voltage_mag,
                voltage_ang: r.voltage_ang,
                iterations: r.stats.iterations(),
                converged: r.stats.status == SolveStatus::Converged,
                max_mismatch: r.stats.final_mismatch(),
            })
            .collect())
    }
}

#[pymethods]
impl CompiledModel {
    /// What the values are per unit of, MVA.
    #[getter]
    fn base_mva(&self) -> f64 {
        self.base_mva
    }

    /// Buses, with those the model has no node for: the star point of a three-winding transformer,
    /// and the voltage behind an external grid's impedance.
    #[getter]
    fn n_buses(&self) -> usize {
        self.buses.len()
    }

    /// Branches, the length of every branch-indexed result: lines, then external grids with an
    /// impedance, then transformers (a three-winding one is three) and the switches that stay
    /// branches.
    #[getter]
    fn n_branches(&self) -> usize {
        self.branch_ids.len()
    }

    /// What was decided for the model where it left something open.
    #[getter]
    fn notes(&self) -> Vec<String> {
        self.network.notes.clone()
    }

    /// The id of each bus's node, the first of several joined by switches. The star point of a
    /// transformer `"t"` is `"t star"`, and the voltage behind the impedance of an external grid
    /// `"g"` is `"g source"`.
    fn bus_ids(&self) -> Vec<String> {
        self.bus_ids.clone()
    }

    /// The bus a node of the model is in, `None` for a node out of service. Raises `KeyError` for
    /// an id that is no node.
    fn bus_of(&self, node: &str) -> PyResult<Option<usize>> {
        let bus = self.bus_of_node.get(node).copied();
        bus.ok_or_else(|| PyKeyError::new_err(format!("there is no node \"{node}\"")))
    }

    /// The id of what each branch is of. The three branches of a three-winding transformer have the
    /// same one, in the order of its windings.
    fn branch_ids(&self) -> Vec<String> {
        self.branch_ids.clone()
    }

    /// The switches that stay branches: `(id, branch, open)`.
    fn switches(&self) -> Vec<(String, usize, bool)> {
        let branches = self.switch_ids.iter().zip(&self.network.switch_branch);
        branches
            .filter_map(|(id, branch)| {
                let at = (*branch)?;
                let open =
                    self.network.transformers[at - self.network.lines.len()].from_status == 0;
                Some((id.clone(), at, open))
            })
            .collect()
    }

    /// Opens or closes a switch that stays a branch. The model is not changed.
    fn set_switch(&mut self, id: &str, open: bool) -> PyResult<()> {
        let at = self.switch_ids.iter().position(|switch| switch == id);
        if !at.is_some_and(|at| self.network.set_switch(at, open)) {
            return Err(PyValueError::new_err(format!(
                "\"{id}\" is no switch that stays a branch: give its id to compile(retain=...). One \
                 whose ends are one bus all the same is never a branch"
            )));
        }
        self.ybus = ybus_of(&self.network);
        self.start = self.network.buses.clone();
        without_supply(&mut self.start, &self.ybus);
        // Not only the values: a part that loses its supply changes the number of unknowns.
        self.reset();
        Ok(())
    }

    /// Solves the power flow, from a new start each time. Every part of the grid with a source is
    /// solved; a part without one is at zero voltage. Raises `RuntimeError` where a part does not
    /// converge or has no solution.
    ///
    /// `method` is `"newton_raphson"`, `"dc"`, which is linear and has active power only, or
    /// `"linear_impedance"`, with every load and generator as a constant admittance. What follows is
    /// for Newton's method.
    ///
    /// `tol` is the largest power mismatch left, per unit. `init` is where it starts:
    /// `"linear_impedance"` from that method's result, `"flat"` from 1 p.u. and the set-points, and
    /// `"dc"` from the angles of a DC solve.
    ///
    /// These controls can be combined, each with its own report:
    ///
    /// - `enforce_q_limits` ends the voltage control of a generator at its reactive limit
    ///   (`q_limit_switches()`).
    /// - `control_taps` moves the tap changers that have a `control` (`tap_controllers()`).
    /// - `distribute_slack` shares the imbalance equally among the generators, and `slack_weights`
    ///   by a weight for each bus (`slack_shift()`). Limits of active power are not looked at.
    ///
    /// Generators that hold the voltage of another node than their own always do
    /// (`remote_voltage_control()`).
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        method="newton_raphson",
        *,
        tol=1e-6,
        max_iter=20,
        init="linear_impedance",
        enforce_q_limits=false,
        control_taps=false,
        distribute_slack=false,
        slack_weights=None,
        max_outer=40,
        max_tap_shift=3,
    ))]
    fn solve(
        &mut self,
        method: &str,
        tol: f64,
        max_iter: usize,
        init: &str,
        enforce_q_limits: bool,
        control_taps: bool,
        distribute_slack: bool,
        slack_weights: Option<Vec<f64>>,
        max_outer: usize,
        max_tap_shift: i32,
    ) -> PyResult<()> {
        let method = parse_method(method)?;
        let init = parse_init(init)?;
        let controls =
            enforce_q_limits || control_taps || distribute_slack || slack_weights.is_some();
        if controls && method != PowerFlowMethod::NewtonRaphson {
            return Err(PyValueError::new_err(
                "enforce_q_limits, control_taps, distribute_slack and slack_weights are for \
                 method=\"newton_raphson\"",
            ));
        }
        if let Some(weights) = &slack_weights {
            if distribute_slack {
                return Err(PyValueError::new_err(
                    "distribute_slack shares equally and slack_weights by weight: give one",
                ));
            }
            if weights.len() != self.buses.len() {
                return Err(PyValueError::new_err(format!(
                    "slack_weights has {} entries, expected one per bus ({})",
                    weights.len(),
                    self.buses.len()
                )));
            }
        }
        self.solved = false;
        self.islands.clear();
        self.dc_solution = None;
        self.outer = None;
        match method {
            PowerFlowMethod::Dc => self.solve_dc()?,
            PowerFlowMethod::LinearImpedance => self.solve_linear_impedance()?,
            PowerFlowMethod::NewtonRaphson => {
                self.buses = self.start.clone();
                let network = &self.network;
                crate::initialize_newton(
                    &mut self.buses,
                    &network.lines,
                    &network.transformers,
                    &self.ybus,
                    init,
                    self.dc_opts,
                );
                let control_taps = control_taps && !network.regulation.is_empty();
                let remote = network.machines.iter().any(|m| m.at_bus != m.controls_bus);
                let distribution = match slack_weights {
                    Some(weights) => {
                        Some(crate::outerloop::SlackDistribution::from_weights(weights))
                    }
                    None => distribute_slack
                        .then(|| crate::outerloop::SlackDistribution::uniform(&self.buses)),
                };
                self.islands =
                    if enforce_q_limits || distribution.is_some() || control_taps || remote {
                        let report = crate::run_power_flow_with_remote(
                            std::mem::take(&mut self.buses),
                            &network.lines,
                            &network.transformers,
                            &network.shunts,
                            crate::TapData {
                                changers: &network.changers,
                                regulation: &network.regulation,
                            },
                            crate::RemoteControlData {
                                machines: &network.machines,
                            },
                            crate::PowerFlowOptions {
                                control_taps,
                                control_remote_voltage: remote,
                                tap_max_shift: max_tap_shift,
                                enforce_q_limits,
                                distribute_slack: distribution,
                                max_outer_iter: max_outer,
                                // The buses handed over are at the start already.
                                init: PowerFlowInit::Flat,
                                tol,
                                max_iter,
                                backend: self.backend,
                                ..Default::default()
                            },
                        );
                        self.buses = report.buses;
                        self.outer = report.outer;
                        report.islands
                    } else {
                        self.solver
                            .solve(&mut self.buses, &self.ybus, tol, max_iter)
                    };
                for island in &self.islands {
                    let why = match island.status {
                        IslandStatus::Converged
                        | IslandStatus::NoReferenceBus
                        | IslandStatus::AmbiguousReferenceBus => continue,
                        IslandStatus::MaxIterationsReached => {
                            format!("power flow did not converge within {max_iter} iterations")
                        }
                        IslandStatus::Singular => "Jacobian is singular".to_string(),
                    };
                    return Err(PyRuntimeError::new_err(format!(
                        "{why} (component with buses {:?})",
                        island.bus_indices
                    )));
                }
            }
        }
        self.solved = true;
        Ok(())
    }

    /// Drops the factorizations kept from earlier runs, so that the next one takes as long as the
    /// first.
    fn reset(&mut self) {
        self.solver.reset();
        self.sensitivity = None;
        self.dc_solver = None;
        self.dc_solution = None;
    }

    /// Per-bus voltage magnitude, per unit.
    fn voltage_mag(&self) -> Vec<f64> {
        self.buses.iter().map(|b| b.voltage_mag).collect()
    }

    /// Per-bus voltage angle, radians.
    fn voltage_ang(&self) -> Vec<f64> {
        self.buses.iter().map(|b| b.voltage_ang).collect()
    }

    /// Per-bus voltage magnitude, kV line to line.
    fn voltage_kv(&self) -> Vec<f64> {
        let kv = self.buses.iter().map(|b| b.voltage_mag * b.u_rated / 1e3);
        kv.collect()
    }

    /// Active power into each branch at its `from` end in the last `solve()`, per unit. Tap changers
    /// are at the positions that solve left them at.
    fn branch_flow_p(&self) -> PyResult<Vec<f64>> {
        if !self.solved {
            return Err(PyRuntimeError::new_err("branch_flow_p needs a solve()"));
        }
        if let Some(dc) = &self.dc_solution {
            return Ok(dc.branch_p.clone());
        }
        let moved = self.outer.as_ref().map(|o| &o.transformers);
        let transformers = moved
            .filter(|t| !t.is_empty())
            .unwrap_or(&self.network.transformers);
        let v = bus_voltages(&self.buses);
        Ok(branch_params(&self.network.lines, transformers)
            .iter()
            .map(|branch| terminal_flow(branch, Terminal::From, &v).0)
            .collect())
    }

    /// How each connected part of the grid ended in the last Newton `solve()`, as a dict: `status`
    /// (`"converged"`, `"max_iterations"`, `"singular"`, `"no_reference"`,
    /// `"ambiguous_reference"`), `buses`, `references` (its slack buses) and `max_mismatch` (per
    /// unit, `None` where nothing was solved). A part with no reference or with several does not make
    /// `solve()` raise.
    fn islands(&self, py: Python<'_>) -> PyResult<Vec<Py<PyDict>>> {
        self.islands
            .iter()
            .map(|island| {
                let d = PyDict::new(py);
                let status = match island.status {
                    IslandStatus::Converged => "converged",
                    IslandStatus::MaxIterationsReached => "max_iterations",
                    IslandStatus::Singular => "singular",
                    IslandStatus::NoReferenceBus => "no_reference",
                    IslandStatus::AmbiguousReferenceBus => "ambiguous_reference",
                };
                d.set_item("status", status)?;
                d.set_item("buses", &island.bus_indices)?;
                d.set_item("references", &island.slack_indices)?;
                d.set_item("max_mismatch", island.max_mismatch)?;
                Ok(d.unbind())
            })
            .collect()
    }

    /// Every transformer branch's tap position after the last solve, `None` where it has no tap
    /// changer. Transformers come after the lines: the last one here is the last branch.
    fn tap_positions(&self) -> Vec<Option<i32>> {
        let moved = self
            .outer
            .as_ref()
            .map(|o| &o.changers)
            .filter(|c| !c.is_empty());
        moved
            .unwrap_or(&self.network.changers)
            .iter()
            .map(|c| c.as_ref().map(|c| c.position))
            .collect()
    }

    /// One entry per tap controller the last solve ran: the element id, the
    /// transformer it acts on, the bus it holds, where it started, where it
    /// finished, and how it finished.
    ///
    /// The outcome is a string: `"in_deadband"`, `"closest"` (the best position
    /// the table offers, with the target still out of reach — common, since a
    /// tap moves in finite steps), `"at_limit"` (it asked for a ratio or angle
    /// the changer cannot produce), `"insensitive"` (it cannot move its own
    /// controlled quantity), `"hunting"` (it reversed direction too often to be
    /// converging), or `"unfinished"`.
    fn tap_controllers<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        use crate::outerloop::ControllerOutcome;
        let Some(outer) = self.outer.as_ref() else {
            return Ok(Vec::new());
        };
        outer
            .taps
            .iter()
            .map(|c| {
                let d = PyDict::new(py);
                d.set_item("id", c.id.clone())?;
                d.set_item("transformer", c.transformer)?;
                d.set_item("controlled_bus", c.controlled_bus)?;
                d.set_item("initial_position", c.initial_position)?;
                d.set_item("final_position", c.final_position)?;
                d.set_item("steps_moved", c.steps_moved)?;
                d.set_item("direction_changes", c.direction_changes)?;
                d.set_item(
                    "outcome",
                    match c.outcome {
                        ControllerOutcome::InDeadband => "in_deadband",
                        ControllerOutcome::Closest => "closest",
                        ControllerOutcome::AtLimit => "at_limit",
                        ControllerOutcome::Insensitive => "insensitive",
                        ControllerOutcome::Hunting => "hunting",
                        ControllerOutcome::Unfinished => "unfinished",
                    },
                )?;
                Ok(d)
            })
            .collect()
    }

    /// What each machine that holds the voltage of another bus reached in the last Newton solve.
    ///
    /// One dict per machine: `{machine, controller_bus, controlled_bus, target, reached, setpoint,
    /// moves, outcome}`, where `outcome` is `"held"`, `"insensitive"`, `"unfinished"` or
    /// `"at_reactive_limit"`. Empty where the model has no such machine.
    fn remote_voltage_control(&self, py: Python<'_>) -> PyResult<Vec<Py<PyDict>>> {
        let Some(outer) = self.outer.as_ref() else {
            return Ok(Vec::new());
        };
        outer
            .remote
            .iter()
            .map(|r| {
                let d = PyDict::new(py);
                d.set_item("machine", r.machine.clone())?;
                d.set_item("controller_bus", r.controller_bus)?;
                d.set_item("controlled_bus", r.controlled_bus)?;
                d.set_item("target", r.target)?;
                d.set_item("reached", r.reached)?;
                d.set_item("setpoint", r.setpoint)?;
                d.set_item("moves", r.moves)?;
                d.set_item(
                    "outcome",
                    match r.outcome {
                        crate::outerloop::RemoteOutcome::Held => "held",
                        crate::outerloop::RemoteOutcome::Insensitive => "insensitive",
                        crate::outerloop::RemoteOutcome::Unfinished => "unfinished",
                        crate::outerloop::RemoteOutcome::AtReactiveLimit => "at_reactive_limit",
                    },
                )?;
                Ok(d.unbind())
            })
            .collect()
    }

    /// Traces one bus's Q-V curve: how much reactive support holding it at a
    /// given voltage would take, and how much margin there is before no
    /// setpoint is reachable.
    ///
    /// The minimum of the curve is the reactive margin. Returns
    /// `{bus, base_voltage, already_controlled, status, points: [...], nose,
    /// failed}`, where each point is `{voltage, q, iterations}` and `nose` is
    /// `{voltage, q, margin_pu, refined}` or `None`.
    ///
    /// `status` is `"nose_found"`, `"nose_not_reached"` — the sweep stopped
    /// while the curve was still falling, so the margin is a *lower bound* —
    /// `"failed"`, or `"rejected"`.
    ///
    /// Complements `continuation`, which asks how much further the whole system
    /// can be loaded. The two measure related but different things and are known
    /// not to agree on which bus is weakest; the physics is gated in
    /// `tests/qv_test.rs`, against a closed-form two-bus curve.
    #[pyo3(signature = (bus, v_max=1.10, v_min=0.40, step=0.01, refine=true, enforce_q_limits=false,
                        *, tol=1e-6, max_iter=60))]
    #[allow(clippy::too_many_arguments)]
    fn qv_curve(
        &self,
        py: Python<'_>,
        bus: usize,
        v_max: f64,
        v_min: f64,
        step: f64,
        refine: bool,
        enforce_q_limits: bool,
        tol: f64,
        max_iter: usize,
    ) -> PyResult<Py<PyDict>> {
        use crate::qv::{QvOptions, QvStatus, qv_curve};

        let curve = qv_curve(
            &self.start,
            &self.network.lines,
            &self.network.transformers,
            &self.network.shunts,
            bus,
            QvOptions {
                pf: crate::PowerFlowOptions {
                    enforce_q_limits,
                    tol,
                    max_iter,
                    backend: self.backend,
                    ..Default::default()
                },
                v_max,
                v_min,
                step,
                refine,
            },
        );
        if let QvStatus::Rejected(why) = &curve.status {
            return Err(PyValueError::new_err(format!("bus {bus}: {why:?}")));
        }

        let d = PyDict::new(py);
        d.set_item("bus", curve.bus)?;
        d.set_item("base_voltage", curve.base_voltage)?;
        d.set_item("already_controlled", curve.already_controlled)?;
        d.set_item(
            "status",
            match curve.status {
                QvStatus::NoseFound => "nose_found",
                QvStatus::NoseNotReached => "nose_not_reached",
                QvStatus::Failed => "failed",
                QvStatus::Rejected(_) => "rejected",
            },
        )?;
        let points: Vec<Py<PyDict>> = curve
            .points
            .iter()
            .map(|p| {
                let e = PyDict::new(py);
                e.set_item("voltage", p.voltage)?;
                e.set_item("q", p.q)?;
                e.set_item("iterations", p.iterations)?;
                Ok(e.unbind())
            })
            .collect::<PyResult<_>>()?;
        d.set_item("points", points)?;
        d.set_item("failed", curve.failed.clone())?;
        match &curve.nose {
            None => d.set_item("nose", py.None())?,
            Some(n) => {
                let e = PyDict::new(py);
                e.set_item("voltage", n.voltage)?;
                e.set_item("q", n.q)?;
                e.set_item("margin_pu", n.margin_pu)?;
                e.set_item("refined", n.refined)?;
                d.set_item("nose", e)?;
            }
        }
        Ok(d.unbind())
    }

    /// Shares the reactive power of each bus at a held voltage among the machines that hold it, at the
    /// last solved state.
    ///
    /// The power flow finds one reactive power for such a bus. It is shared in proportion to the
    /// machines' reactive ranges, or evenly where those have none, within each machine's own limits.
    /// A bus can be inside its summed limit while one of its machines is at its own, which only this
    /// shows.
    ///
    /// Returns one dict per bus: `{bus, required, attributed, unattributed, basis, machines}`, each
    /// machine `{id, at_bus, q, q_min, q_max, at_limit, share}`, per unit. `unattributed` is what no
    /// machine could take.
    fn machine_dispatch(&self, py: Python<'_>) -> PyResult<Vec<Py<PyDict>>> {
        let split = crate::dispatch::allocate(
            &self.network.machines,
            &self.network.nonregulating_q(),
            &self.buses,
            &self.ybus,
        );
        split
            .into_iter()
            .map(|bd| {
                let d = PyDict::new(py);
                d.set_item("bus", bd.bus)?;
                d.set_item("required", bd.required)?;
                d.set_item("attributed", bd.attributed)?;
                d.set_item("unattributed", bd.unattributed)?;
                d.set_item(
                    "basis",
                    match bd.basis {
                        crate::dispatch::KeyBasis::Explicit => "explicit",
                        crate::dispatch::KeyBasis::Capability => "capability",
                        crate::dispatch::KeyBasis::Uniform => "uniform",
                    },
                )?;
                let machines: Vec<Py<PyDict>> = bd
                    .machines
                    .into_iter()
                    .map(|m| {
                        let e = PyDict::new(py);
                        e.set_item("id", m.id)?;
                        e.set_item("at_bus", m.at_bus)?;
                        e.set_item("q", m.q)?;
                        e.set_item("q_min", m.q_min)?;
                        e.set_item("q_max", m.q_max)?;
                        e.set_item("at_limit", m.at_limit)?;
                        e.set_item("share", m.share)?;
                        Ok(e.unbind())
                    })
                    .collect::<PyResult<_>>()?;
                d.set_item("machines", machines)?;
                Ok(d.unbind())
            })
            .collect()
    }

    /// Buses switched `PV → PQ` on their reactive limit by the last solve, in
    /// switch order. Empty unless `solve(enforce_q_limits=True)`.
    fn q_limit_switches(&self) -> Vec<usize> {
        self.outer
            .as_ref()
            .map(|o| o.q_limit_switches.clone())
            .unwrap_or_default()
    }

    /// Per bus, how much its active schedule moved, per unit. Empty unless
    /// `solve(distribute_slack=True)` or `solve(slack_weights=...)`.
    fn slack_shift(&self) -> Vec<f64> {
        self.outer
            .as_ref()
            .and_then(|o| o.slack.as_ref())
            .map(|s| s.shift.clone())
            .unwrap_or_default()
    }

    /// Per outer loop, `(name, iterations, converged)` for the last solve.
    /// Empty when no loop was configured.
    fn outer_loops(&self) -> Vec<(String, usize, bool)> {
        self.outer
            .as_ref()
            .and_then(|o| o.report.as_ref())
            .map(|r| {
                r.loops
                    .iter()
                    .map(|l| {
                        (
                            l.name.to_string(),
                            l.iterations,
                            l.status == crate::outerloop::OuterLoopStatus::Stable,
                        )
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Per connected part, `(buses, pickup)` of the last DC solve, per unit: what its reference bus
    /// took up. DC has no losses, so it is the negative of all other injections there.
    fn dc_slack_pickup(&self) -> PyResult<Vec<(Vec<usize>, f64)>> {
        Ok(self
            .require_dc()?
            .islands
            .iter()
            .map(|i| (i.bus_indices.clone(), i.slack_pickup))
            .collect())
    }

    /// `max |Σ(flows out of bus) − P_bus|` over the last DC solve. Round-off
    /// (~1e-15) on a healthy network; a large value means `B` was
    /// ill-conditioned, most often from clamped zero-impedance branches.
    fn dc_max_residual(&self) -> PyResult<f64> {
        Ok(self.require_dc()?.max_residual)
    }

    /// `∂P_branch/∂P_bus` over every branch, for an injection at `bus` taken up by the reference of its
    /// part of the grid. `None` where that has no reference bus.
    ///
    /// The factors are of the grid alone: they need no solve. Their factorization is kept for later
    /// calls.
    fn ptdf_column(&mut self, bus: usize) -> PyResult<Option<Vec<f64>>> {
        if bus >= self.buses.len() {
            return Err(PyValueError::new_err(format!(
                "bus {bus} is out of range (0..{})",
                self.buses.len()
            )));
        }
        Ok(self.require_sensitivity()?.ptdf_column(bus))
    }

    /// `∂P_branch/∂P_bus` over every bus, for one branch — one solve rather
    /// than one per bus, since the reduced susceptance matrix is symmetric.
    fn ptdf_row(&mut self, branch: usize) -> PyResult<Option<Vec<f64>>> {
        self.check_branches(&[branch])?;
        Ok(self.require_sensitivity()?.ptdf_row(branch))
    }

    /// The fraction of `branch`'s pre-outage flow that lands on each other
    /// branch when it trips. `None` if the branch is radial — removing it
    /// islands the network, so no redistribution factors exist.
    fn lodf_column(&mut self, branch: usize) -> PyResult<Option<Vec<f64>>> {
        self.check_branches(&[branch])?;
        Ok(self.require_sensitivity()?.lodf_column(branch))
    }

    /// Whether removing `branch` would disconnect the network.
    fn is_radial(&mut self, branch: usize) -> PyResult<bool> {
        self.check_branches(&[branch])?;
        Ok(self.require_sensitivity()?.is_radial(branch))
    }

    /// Branch flows after `branch` trips, given the flows before: `base_flows`, by default those of the
    /// last solve, which then has to be a DC one. `None` if the branch is radial: its power has nowhere
    /// to go.
    #[pyo3(signature = (branch, base_flows=None))]
    fn outage_flows(
        &mut self,
        branch: usize,
        base_flows: Option<Vec<f64>>,
    ) -> PyResult<Option<Vec<f64>>> {
        self.check_branches(&[branch])?;
        let base = self.base_flows(base_flows)?;
        Ok(self.require_sensitivity()?.outage_flows(&base, branch))
    }

    /// Every single-branch outage of `branches`, each on its own: `(angles, flows, solved)`, the bus
    /// angles (radians) and the active power into each branch at its `from` end (per unit), and for each
    /// outage whether there is a state after it. A radial branch has none; its rows are NaN. Starts
    /// from the last solve, which has to be a DC one.
    ///
    /// The first two are read-only float64 buffers (`Float64Buffer`), one outage after another, which
    /// `numpy.frombuffer(angles).reshape(len(branches), -1)` reads without a copy.
    ///
    /// The outages run in parallel on `threads` workers, by default one per core, with one triangular
    /// solve each on one factorization.
    #[pyo3(signature = (branches, threads=None))]
    fn dc_contingencies(
        &mut self,
        branches: Vec<usize>,
        threads: Option<usize>,
    ) -> PyResult<(Float64Buffer, Float64Buffer, Vec<bool>)> {
        self.check_branches(&branches)?;
        let flows = self.require_dc()?.branch_p.clone();
        let angles: Vec<f64> = self.buses.iter().map(|b| b.voltage_ang).collect();
        if let Some(t) = threads
            && self.dc_pool.as_ref().map(|(n, _)| *n) != Some(t.max(1))
        {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(t.max(1))
                .build()
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            self.dc_pool = Some((t.max(1), pool));
        }
        self.require_sensitivity()?;
        let sensitivity = self.sensitivity.as_ref().expect("just populated");
        let run = || sensitivity.contingencies(&angles, &flows, &branches);
        let out = match (threads, &self.dc_pool) {
            (Some(_), Some((_, pool))) => pool.install(run),
            _ => run(),
        }
        .expect("base vectors sized from this model");
        Ok((
            Float64Buffer::new(out.angles),
            Float64Buffer::new(out.flows),
            out.solved,
        ))
    }

    /// Branch flows after **every** branch in `branches` trips at once — the
    /// N-2/N-k generalization of `outage_flows`.
    ///
    /// Not obtainable by applying `outage_flows` repeatedly: each single-branch
    /// factor was computed on the intact network, so chaining them ignores how
    /// the outages interact. One `k × k` solve on top of `k` triangular solves
    /// gives the exact answer.
    ///
    /// `None` if removing the whole set would disconnect the network (see
    /// `is_breaking_set`), or if an index is repeated or out of range. An empty
    /// set returns the base flows unchanged.
    #[pyo3(signature = (branches, base_flows=None))]
    fn multi_outage_flows(
        &mut self,
        branches: Vec<usize>,
        base_flows: Option<Vec<f64>>,
    ) -> PyResult<Option<Vec<f64>>> {
        self.check_branches(&branches)?;
        let base = self.base_flows(base_flows)?;
        Ok(self
            .require_sensitivity()?
            .multi_outage_flows(&base, &branches))
    }

    /// Whether removing every branch in `branches` at once would disconnect the
    /// network — the multi-branch analogue of `is_radial`.
    fn is_breaking_set(&mut self, branches: Vec<usize>) -> PyResult<bool> {
        self.check_branches(&branches)?;
        Ok(self.require_sensitivity()?.is_breaking_set(&branches))
    }

    /// Branch-flow response to an arbitrary per-bus injection pattern, in
    /// per-unit. The primitive `ptdf_column` is a special case of; within
    /// each island whatever does not sum to zero is absorbed at its
    /// reference.
    fn transfer_factors(&mut self, injections: Vec<f64>) -> PyResult<Vec<f64>> {
        if injections.len() != self.buses.len() {
            return Err(PyValueError::new_err(format!(
                "injections has {} entries, expected one per bus ({})",
                injections.len(),
                self.buses.len()
            )));
        }
        self.require_sensitivity()?
            .transfer_factors(&injections)
            .ok_or_else(|| PyRuntimeError::new_err("the reduced susceptance matrix is singular"))
    }

    /// Solves many outages in parallel: one entry in `contingencies` for each, a list of the
    /// branches out of service.
    ///
    /// Returns a `ContingencyResult` per scenario, in order, which unpacks as
    /// `(status, voltage_mag, voltage_ang)`. `status` is `"converged"`,
    /// `"max_iterations"` or `"singular"` — a contingency that leaves an
    /// unsolvable network is a screening result, not an error, so it does not
    /// raise.
    ///
    /// The symbolic factorization is shared across every contingency that
    /// leaves the network connected; those that sever it fall back to a full
    /// rebuild, and their orphaned buses come back pinned to zero rather than
    /// as a spurious singular solve.
    ///
    /// `start` as for `solve_batch`.
    #[pyo3(signature = (contingencies, threads=None, start="linear", *, tol=1e-6, max_iter=20))]
    fn solve_contingencies(
        &mut self,
        contingencies: Vec<Vec<usize>>,
        threads: Option<usize>,
        start: &str,
        tol: f64,
        max_iter: usize,
    ) -> PyResult<Vec<ContingencyResult>> {
        let (template, start) = self.batch_start(start)?;
        let scenarios: Vec<Scenario> = contingencies
            .into_iter()
            .map(|branch_outages| Scenario {
                bus_overrides: Vec::new(),
                branch_outages,
            })
            .collect();
        self.prepare_batch(threads, start)?;
        let (_, batch) = self.batch.as_mut().expect("just prepared");
        let reports = batch
            .solve_contingency_voltages(
                &template,
                &self.network.lines,
                &self.network.transformers,
                &self.network.shunts,
                &scenarios,
                tol,
                max_iter,
            )
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(reports
            .into_iter()
            .map(|r| ContingencyResult {
                status: match r.stats.status {
                    SolveStatus::Converged => "converged",
                    SolveStatus::MaxIterationsReached => "max_iterations",
                    SolveStatus::Singular => "singular",
                },
                iterations: r.stats.iterations(),
                voltage_mag: r.voltage_mag,
                voltage_ang: r.voltage_ang,
            })
            .collect())
    }

    /// Solves many scenarios of injections in parallel: one `BatchResult` for each, in their order.
    ///
    /// A scenario is a list of `(bus, p, q)`, per unit; a bus that is not in it keeps its values. `None`
    /// solves the scenarios `set_scenarios` stored, which keeps their conversion out of the call.
    ///
    /// `start` is where each scenario starts: `"linear"`, a linear solve of the scenario itself, or
    /// `"last"`, the voltages of the last `solve()`, for a sweep around one operating point. `threads`
    /// is by default one per core; the pool is kept for the next call.
    ///
    /// A scenario that does not converge is reported by `BatchResult.converged`, not raised.
    #[pyo3(signature = (scenarios=None, threads=None, start="linear", *, tol=1e-6, max_iter=20))]
    fn solve_batch(
        &mut self,
        scenarios: Option<Vec<Vec<(usize, f64, f64)>>>,
        threads: Option<usize>,
        start: &str,
        tol: f64,
        max_iter: usize,
    ) -> PyResult<Vec<BatchResult>> {
        match scenarios {
            Some(scenarios) => {
                let scenarios = overrides_to_scenarios(scenarios);
                self.run_batch(&scenarios, threads, start, tol, max_iter)
            }
            None => {
                let scenarios = std::mem::take(&mut self.stored_scenarios);
                let result = self.run_batch(&scenarios, threads, start, tol, max_iter);
                self.stored_scenarios = scenarios;
                result
            }
        }
    }

    /// Stores scenarios, in `solve_batch`'s format, for later
    /// `solve_batch()` calls without them.
    fn set_scenarios(&mut self, scenarios: Vec<Vec<(usize, f64, f64)>>) {
        self.stored_scenarios = overrides_to_scenarios(scenarios);
    }

    /// `solve_batch` for the common time-series/QSTS shape: each entry of
    /// `scales` becomes one scenario with every bus's `p_spec`/`q_spec`
    /// multiplied by that factor. Drives `scripts/bench/bench_batch.py`.
    #[pyo3(signature = (scales, threads=None, *, tol=1e-6, max_iter=20))]
    fn solve_batch_scaled(
        &mut self,
        scales: Vec<f64>,
        threads: Option<usize>,
        tol: f64,
        max_iter: usize,
    ) -> PyResult<Vec<BatchResult>> {
        let scenarios: Vec<Scenario> = scales
            .into_iter()
            .map(|f| uniform_load_scaling(&self.start, f))
            .collect();
        self.run_batch(&scenarios, threads, "linear", tol, max_iter)
    }

    /// The Y-bus as `(rows, cols, g, b)` triplets, one entry per stored
    /// nonzero, row-major with columns ascending within a row.
    ///
    /// Exists so an external reimplementation — `scripts/bench/jax_oracle.py`
    /// — can consume the *exact* admittance matrix this solver uses rather
    /// than rebuilding one from the same input file. Without that, a
    /// disagreement between the two could equally be a model-conversion
    /// difference (tap ratios, shunt stamping, switch merging) as a solver
    /// difference, and the comparison would prove nothing.
    fn ybus_triplets(&self) -> (Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>) {
        let n = self.ybus.n();
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut g = Vec::new();
        let mut b = Vec::new();
        for i in 0..n {
            for &(j, y) in self.ybus.row(i) {
                rows.push(i);
                cols.push(j);
                g.push(y.re);
                b.push(y.im);
            }
        }
        (rows, cols, g, b)
    }

    /// Per-bus `(bus_type, p_spec, q_spec)` in node order, where `bus_type`
    /// is 0 = Slack, 1 = PV, 2 = PQ. Injections are net (generation minus
    /// load) in per-unit, matching `types::Bus`.
    ///
    /// `u32` rather than `u8` deliberately: PyO3 maps `Vec<u8>` to Python
    /// `bytes`, not a list of ints, which silently turns `np.asarray(kinds)`
    /// into a 0-d array and makes every downstream mask wrong instead of
    /// raising.
    fn bus_spec(&self) -> (Vec<u32>, Vec<f64>, Vec<f64>) {
        let mut kinds = Vec::with_capacity(self.network.buses.len());
        let mut p = Vec::with_capacity(self.network.buses.len());
        let mut q = Vec::with_capacity(self.network.buses.len());
        for bus in &self.network.buses {
            kinds.push(match bus.bus_type {
                BusType::Slack => 0u32,
                BusType::PV => 1,
                BusType::PQ => 2,
            });
            p.push(bus.p_spec);
            q.push(bus.q_spec);
        }
        (kinds, p, q)
    }

    /// `(voltage_mag, voltage_ang)` after `network::linear_initial_guess`,
    /// i.e. the exact state this model's Newton loop starts its first
    /// iteration from. Lets the oracle begin from the same point rather than
    /// a flat start, so a mismatch cannot be blamed on landing in a different
    /// basin.
    fn initial_guess(&self) -> (Vec<f64>, Vec<f64>) {
        let mut buses = self.start.clone();
        linear_initial_guess(&mut buses, &self.ybus);
        (
            buses.iter().map(|b| b.voltage_mag).collect(),
            buses.iter().map(|b| b.voltage_ang).collect(),
        )
    }

    /// Number of voltage-dependent ZIP terms on each bus.
    ///
    /// The oracle models constant-power injections only. It calls this to
    /// *assert* every bus is pure constant-power rather than silently
    /// producing a wrong answer on a network where `effective_injection`
    /// contributes voltage-dependent terms the oracle does not implement.
    fn zip_term_counts(&self) -> Vec<usize> {
        self.start.iter().map(|b| b.zip_terms.len()).collect()
    }
}
