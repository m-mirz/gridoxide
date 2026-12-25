//! The GPU sessions: many power flows of a model on an NVIDIA GPU, AC and DC, by the model's ids.

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use super::Float64Buffer;
use super::batch::{self, PyPowerFlows, Scenarios};
use super::model::{PyModel, analysis_error, parse_init};
use crate::gpu::Outcome;
use crate::model::{BatchInput, BatchOptions, Change, DcPowerFlow, Model, Start};
use crate::network::{Bus, linear_initial_guess};
use crate::powerflow::batch::{BatchSolver, BatchStart, Scenario};
use crate::powerflow::linear::{DcIslandStatus, DcOptions, shunts_as_load};

/// One scenario's end: its status, iterations, last mismatch and voltages per bus.
type Row = (&'static str, usize, f64, Vec<f64>, Vec<f64>);

fn gpu_error(e: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

/// How Python names how a scenario on the device ended.
fn outcome(outcome: Outcome) -> &'static str {
    match outcome {
        Outcome::Converged => "converged",
        Outcome::NotConverged => "max_iterations",
        Outcome::Diverged | Outcome::Splits => "diverged",
    }
}

/// Many AC power flows of one model on an NVIDIA GPU: a session for the model as it was when
/// made. See `gridoxide::gpu::GpuBatchSolver`.
///
/// `GpuBatchSolver(model, capacity=1024, reuse_below=None, cpu_handoff=None, chord_steps=0,
/// chord_below=0.5, tol=1e-6, max_iter=20, init="linear_impedance")` solves the model's power flow
/// on the CPU, which every scenario starts from, as `Model.power_flows(start="base")` starts them;
/// the device has no linear start of its own. `init` is where that power flow starts, as
/// `Model.power_flow` takes it; where it does not converge, `ValueError` is raised. Scenarios are
/// those of `Model.power_flows`, and so are the results: a `ModelPowerFlows`, whose `status` can
/// also be `"diverged"`, a mismatch that is not finite or grew past bounds.
///
/// The session keeps cuDSS's analysis and the device's buffers for `capacity` scenarios, so every
/// solve after the first costs no analysis; more scenarios than that take turns in its slots.
/// Every scenario stops at its own convergence. `reuse_below` (for example 0.1) keeps a scenario
/// on its last factors while its mismatch falls more than that factor per step: fewer
/// factorizations, and an end point anywhere within the tolerance rather than the CPU's.
/// `cpu_handoff` finishes the last few active scenarios of a call on the CPU. Both are off by
/// default.
#[pyclass(unsendable, module = "gridoxide")]
pub(super) struct GpuBatchSolver {
    session: crate::gpu::GpuBatchSolver,
    opts: crate::gpu::BatchOptions,
    /// The model as it was, which the scenarios' ids are of.
    model: Model,
    input: BatchInput,
    /// For the outages that cut the grid apart, which the device does not solve: the same start,
    /// on the CPU.
    cpu: BatchSolver,
    /// What `set_scenarios` stored, for a `solve_sweep()` without scenarios.
    stored: Vec<Scenario>,
}

impl GpuBatchSolver {
    fn scenarios(&self, scenarios: &Bound<'_, PyAny>) -> PyResult<Vec<Scenario>> {
        let read = Scenarios::read(scenarios)?;
        read.of(&self.input, &self.model).map_err(analysis_error)
    }

    fn found(&self, py: Python<'_>, input: &BatchInput, rows: Vec<Row>) -> PyResult<PyPowerFlows> {
        let voltages: Vec<_> = (rows.iter())
            .map(|r| (r.3.as_slice(), r.4.as_slice()))
            .collect();
        PyPowerFlows::from_parts(
            py,
            input.nodes().to_vec(),
            py.detach(|| input.by_node(&voltages)),
            rows.iter().map(|r| r.0).collect(),
            rows.iter().map(|r| r.1).collect(),
            rows.iter().map(|r| r.2).collect(),
        )
    }
}

#[pymethods]
impl GpuBatchSolver {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (model, capacity=1024, reuse_below=None, cpu_handoff=None, chord_steps=0, chord_below=0.5, tol=1e-6, max_iter=20, init="linear_impedance"))]
    fn new(
        model: PyRef<'_, PyModel>,
        capacity: usize,
        reuse_below: Option<f64>,
        cpu_handoff: Option<usize>,
        chord_steps: usize,
        chord_below: f64,
        tol: f64,
        max_iter: usize,
        init: &str,
    ) -> PyResult<Self> {
        let options = BatchOptions {
            init: parse_init(init)?,
            tol,
            max_iter,
            start: Start::Base,
            ..Default::default()
        };
        let (model, input) = model.with_model(|m| Ok((m.clone(), m.batch_input(&options)?)))?;
        let network = input.network();
        let session = crate::gpu::GpuBatchSolver::with_branches(
            input.buses(),
            &network.lines,
            &network.transformers,
            &network.shunts,
            capacity,
        )
        .map_err(gpu_error)?;
        let opts = crate::gpu::BatchOptions {
            tol,
            max_iter,
            reuse_below,
            cpu_handoff,
            chord_steps,
            chord_below,
            ..crate::gpu::BatchOptions::default()
        };
        let mut cpu = BatchSolver::new(options.backend);
        cpu.set_start(BatchStart::Template);
        Ok(Self {
            session,
            opts,
            model,
            input,
            cpu,
            stored: Vec::new(),
        })
    }

    /// Scenarios at a time.
    #[getter]
    fn capacity(&self) -> usize {
        self.session.capacity()
    }

    /// The nodes with supply, the columns of every result's rows.
    #[getter]
    fn nodes(&self) -> Vec<String> {
        self.input.nodes().to_vec()
    }

    /// As `Model.power_flows`, on the device, for scenarios that change loads and generators.
    /// `None` solves those `set_scenarios` stored, which keeps their conversion out of the call.
    #[pyo3(signature = (scenarios=None))]
    fn solve_sweep(
        &mut self,
        py: Python<'_>,
        scenarios: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyPowerFlows> {
        let given = scenarios.map(|s| self.scenarios(s)).transpose()?;
        let scenarios = given.as_deref().unwrap_or(&self.stored);
        let report = (self.session.solve_sweep(scenarios, &self.opts))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let rows = (report.scenarios.into_iter())
            .map(|r| {
                // Mismatch evaluations, as the CPU counts them: one per step and the one that
                // ended the scenario.
                let steps = r.newton_steps + 1;
                let status = outcome(r.outcome);
                (
                    status,
                    steps,
                    r.final_mismatch,
                    r.voltage_mag,
                    r.voltage_ang,
                )
            })
            .collect();
        self.found(py, &self.input, rows)
    }

    /// Stores scenarios, as `solve_sweep` takes them, for `solve_sweep()` without them.
    fn set_scenarios(&mut self, scenarios: &Bound<'_, PyAny>) -> PyResult<()> {
        self.stored = self.scenarios(scenarios)?;
        Ok(())
    }

    /// As `Model.power_flows` with each list of branch ids out, on the device. An outage that
    /// cuts the grid apart has another sparsity pattern than the batch's, and is solved on the
    /// CPU, as `Model.power_flows` solves it, with the CPU's status.
    fn solve_contingencies(
        &mut self,
        py: Python<'_>,
        contingencies: Vec<Vec<String>>,
    ) -> PyResult<PyPowerFlows> {
        let changes: Vec<Change> = (contingencies.into_iter())
            .map(|out| Change {
                out,
                ..Default::default()
            })
            .collect();
        let scenarios = (self.input.scenarios(&self.model, &changes)).map_err(analysis_error)?;
        let report = (self.session.solve_contingencies(&scenarios, &self.opts))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let splits: Vec<Scenario> = (scenarios.iter().zip(&report.scenarios))
            .filter(|(_, r)| r.outcome == Outcome::Splits)
            .map(|(s, _)| s.clone())
            .collect();
        let network = self.input.network();
        let mut on_cpu = (self.cpu.solve_contingency_voltages(
            self.input.buses(),
            &network.lines,
            &network.transformers,
            &network.shunts,
            &splits,
            self.opts.tol,
            self.opts.max_iter,
        ))
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .into_iter();
        let rows = (report.scenarios.into_iter())
            .map(|r| match r.outcome {
                Outcome::Splits => {
                    let r = on_cpu.next().expect("one CPU result per split");
                    let (stats, mismatch) = (&r.stats, r.stats.final_mismatch());
                    let status = batch::status(stats.status);
                    (
                        status,
                        stats.iterations(),
                        mismatch,
                        r.voltage_mag,
                        r.voltage_ang,
                    )
                }
                _ => {
                    let status = outcome(r.outcome);
                    let steps = r.newton_steps + 1;
                    (
                        status,
                        steps,
                        r.final_mismatch,
                        r.voltage_mag,
                        r.voltage_ang,
                    )
                }
            })
            .collect();
        self.found(py, &self.input, rows)
    }

    /// One power flow of `model` as it is now, on the device: from the linear initial guess
    /// (`start="linear"`, as `Model.power_flow` starts) or a flat start (`"flat"`). `model` must
    /// have the session's network with the same kinds of bus, or `ValueError` is raised. Worth
    /// it on large grids only: one system is cuDSS's worst case. Make the session with
    /// `capacity=1` for it.
    #[pyo3(signature = (model, start="linear"))]
    fn solve_single(
        &mut self,
        py: Python<'_>,
        model: PyRef<'_, PyModel>,
        start: &str,
    ) -> PyResult<PyPowerFlows> {
        let input = model.with_model(|m| m.batch_input(&BatchOptions::default()))?;
        let mut buses = input.buses().to_vec();
        match start {
            "linear" => linear_initial_guess(&mut buses, input.ybus()),
            "flat" => {}
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown start '{other}', expected 'linear' or 'flat'"
                )));
            }
        }
        let r = (self.session.solve_single(&mut buses, &self.opts))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let row = (outcome(r.outcome), r.newton_steps + 1, r.final_mismatch);
        self.found(
            py,
            &input,
            vec![(row.0, row.1, row.2, r.voltage_mag, r.voltage_ang)],
        )
    }
}

/// DC N-1 and DC sweeps of one model on an NVIDIA GPU: a session for the model's DC network as it
/// was when made. See `gridoxide::gpu::GpuDcSolver`.
///
/// `GpuDcSolver(model, capacity=1024, approximation="ignore_r")` solves the model's DC power flow
/// on the CPU, as `Model.dc_power_flow` does, and keeps cuDSS's factorization of the reduced
/// susceptance matrix and the device's buffers for `capacity` outages at a time. What it gives is
/// as `ModelDcPowerFlow` gives it: per node in the order of `nodes`, per branch in that of
/// `branches`, MW and degrees.
#[pyclass(unsendable, module = "gridoxide")]
pub(super) struct GpuDcSolver {
    session: crate::gpu::GpuDcSolver,
    /// The model as it was, which the scenarios' ids are of, and its DC power flow.
    model: Model,
    dc: DcPowerFlow,
    input: BatchInput,
    /// The network's buses as the DC solve takes them, a shunt's conductance a load.
    buses: Vec<Bus>,
    /// What `set_scenarios` stored, for `solve_sweep()`.
    stored: Vec<Scenario>,
}

impl GpuDcSolver {
    /// The scenarios as the DC solve takes them: each injection the network's, changed, with the
    /// shunts' conductance as load. A bus without supply is not in the solve, so its injection
    /// is not the network's in the AC batch's buses; it is here.
    fn scenarios(&self, scenarios: &Bound<'_, PyAny>) -> PyResult<Vec<Scenario>> {
        let read = Scenarios::read(scenarios)?;
        let mut scenarios = (read.of(&self.input, &self.model)).map_err(analysis_error)?;
        for scenario in &mut scenarios {
            for o in &mut scenario.bus_overrides {
                let before = self.input.buses()[o.bus].p_spec;
                o.p_spec = o.p_spec.map(|p| self.buses[o.bus].p_spec + p - before);
            }
        }
        Ok(scenarios)
    }
}

/// The buses of a network as the DC solve takes them.
fn dc_buses(network: &crate::model::BalancedNetwork) -> Vec<Bus> {
    let mut buses = network.buses.clone();
    shunts_as_load(&mut buses, &network.shunts);
    buses
}

#[pymethods]
impl GpuDcSolver {
    #[new]
    #[pyo3(signature = (model, capacity=1024, approximation="ignore_r"))]
    fn new(model: PyRef<'_, PyModel>, capacity: usize, approximation: &str) -> PyResult<Self> {
        let options = DcOptions {
            approximation: super::parse_dc_approximation(approximation, "approximation")?,
            ..DcOptions::default()
        };
        let (model, dc, input) = model.with_model(|m| {
            let input = m.batch_input(&BatchOptions::default())?;
            Ok((m.clone(), m.dc_power_flow(options)?, input))
        })?;
        let network = input.network();
        let session = crate::gpu::GpuDcSolver::new(
            &network.buses,
            &network.lines,
            &network.transformers,
            options,
            capacity,
        )
        .map_err(gpu_error)?;
        Ok(Self {
            session,
            buses: dc_buses(network),
            model,
            dc,
            input,
            stored: Vec::new(),
        })
    }

    /// Outages per chunk.
    #[getter]
    fn capacity(&self) -> usize {
        self.session.capacity()
    }

    #[getter]
    fn nodes(&self) -> Vec<String> {
        self.dc.nodes().to_vec()
    }

    #[getter]
    fn branches(&self) -> Vec<String> {
        self.dc.branches().to_vec()
    }

    /// Each of these branches out on its own, on the device: `(angles, flows, solved)` as
    /// `ModelDcPowerFlow.contingencies` gives them.
    fn solve_contingencies(
        &mut self,
        branches: Vec<String>,
    ) -> PyResult<(Float64Buffer, Float64Buffer, Vec<bool>)> {
        let ids: Vec<&str> = branches.iter().map(String::as_str).collect();
        let places = self.dc.branch_places(&ids).map_err(analysis_error)?;
        let units = crate::gpu::Units {
            angle: 1f64.to_degrees(),
            flow: self.dc.base_mva(),
        };
        let out = (self.session)
            .solve_contingencies_in(&self.buses, &places, units)
            .map_err(gpu_error)?;
        Ok((
            Float64Buffer::new(self.dc.nodes_of_outages(out.angles)),
            Float64Buffer::new(out.flows),
            out.solved,
        ))
    }

    /// The DC power flow of `model` as it is now, which must have the session's network, its
    /// reduced solve on the device: `(angles, flows, slack_pickup)` as `ModelDcPowerFlow` gives
    /// them. Raises `RuntimeError` where a part of the grid's matrix is singular.
    fn solve_single(
        &mut self,
        model: PyRef<'_, PyModel>,
    ) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut buses = model.with_model(|m| Ok(dc_buses(&*m.balanced()?)))?;
        if buses.len() != self.buses.len() {
            return Err(PyValueError::new_err(format!(
                "the model has {} buses, the session {}",
                buses.len(),
                self.buses.len()
            )));
        }
        let solution = self.session.solve_single(&mut buses).map_err(gpu_error)?;
        if (solution.islands.iter()).any(|i| i.status == DcIslandStatus::Singular) {
            return Err(PyRuntimeError::new_err(
                "the DC susceptance matrix is singular",
            ));
        }
        let angles: Vec<f64> = buses.iter().map(|b| b.voltage_ang).collect();
        let pickup: Vec<f64> = solution.islands.iter().map(|i| i.slack_pickup).collect();
        let base = self.dc.base_mva();
        Ok((
            self.dc.node_angles(&angles).collect(),
            solution.branch_p.iter().map(|p| p * base).collect(),
            self.dc.pickups(&pickup).collect(),
        ))
    }

    /// The DC power flow with each change of `scenarios`, as `Model.power_flows` takes them, on
    /// the device; a `q` changes nothing, and branches out are `solve_contingencies`'. `None`
    /// solves those `set_scenarios` stored. Returns `(angles, flows, slack_pickup)`, read-only
    /// float64 buffers, a row per scenario: as `ModelDcPowerFlow` gives them for one.
    ///
    /// The session factored its matrix once, so a sweep is one solve with many right-hand sides
    /// per `capacity` scenarios.
    #[pyo3(signature = (scenarios=None))]
    fn solve_sweep(
        &mut self,
        scenarios: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Float64Buffer, Float64Buffer, Float64Buffer)> {
        let given = scenarios.map(|s| self.scenarios(s)).transpose()?;
        let scenarios = given.as_deref().unwrap_or(&self.stored);
        let out = (self.session.solve_sweep(&self.buses, scenarios))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let base = self.dc.base_mva();
        let (mut angles, mut pickup) = (Vec::new(), Vec::new());
        for k in 0..out.len() {
            angles.extend(self.dc.node_angles(out.angles(k)));
            pickup.extend(self.dc.pickups(out.slack_pickup(k)));
        }
        Ok((
            Float64Buffer::new(angles),
            Float64Buffer::new(out.flows.iter().map(|f| f * base).collect()),
            Float64Buffer::new(pickup),
        ))
    }

    /// Stores scenarios, as `solve_sweep` takes them, for `solve_sweep()`: which keeps their
    /// conversion out of what a benchmark times.
    fn set_scenarios(&mut self, scenarios: &Bound<'_, PyAny>) -> PyResult<()> {
        self.stored = self.scenarios(scenarios)?;
        Ok(())
    }
}
