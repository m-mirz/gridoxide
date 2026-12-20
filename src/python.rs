//! PyO3 bindings, built into the private `gridoxide._gridoxide` compiled
//! extension module and re-exported by `python/gridoxide/__init__.py` — this
//! is a mixed Rust/Python maturin project (`pyproject.toml`'s
//! `python-source = "python"` + `module-name = "gridoxide._gridoxide"`) so
//! that `python/gridoxide/matpower.py` can ship alongside this compiled
//! extension in the same installed package. Only built via `maturin`
//! (`maturin develop --features python`), never via a plain `cargo
//! build`/`cargo test` — see the `python` feature's doc comment in
//! Cargo.toml for why.
//!
//! Mirrors `solver::PersistentSolver`'s "construct once per topology, call
//! `.solve()` as many times as needed" pattern directly, since that's
//! exactly the shape every other tool in `scripts/bench/` already exposes
//! (PGM's `PowerGridModel.calculate_power_flow`, lightsim2grid's
//! `GridModel.ac_pf`, pandapower's `pp.runpp`) — a Python caller times
//! `solve()` itself with `time.perf_counter()`, the same methodology
//! `bench_pgm.py`/`bench_lightsim2grid.py`/etc. already use, so
//! `scripts/bench/bench_gridoxide_native.py` doesn't need any bespoke
//! protocol on top of this.

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

#[cfg(feature = "gpu")]
use crate::batch::{BatchSolver, BatchStart};
use crate::batch::{BusOverride, Scenario};
#[cfg(feature = "cgmes")]
use crate::cgmes::load_profiles;
use crate::linear::DcApproximation;
#[cfg(feature = "gpu")]
use crate::linear::DcIslandStatus;
use crate::network::build_ybus;
#[cfg(feature = "gpu")]
use crate::network::{ShuntAdm, linear_initial_guess};
use crate::pgm::PgmInput;
use crate::solver::{JacobianBackend, SolveStatus};
use crate::types::Bus;
#[cfg(feature = "gpu")]
use crate::types::{Line, Transformer};

mod compiled;
mod model;

fn parse_backend(name: &str) -> PyResult<JacobianBackend> {
    match name {
        "scalar" => Ok(JacobianBackend::Scalar),
        "block" => Ok(JacobianBackend::Block),
        #[cfg(feature = "klu")]
        "klu" => Ok(JacobianBackend::Klu),
        #[cfg(not(feature = "klu"))]
        "klu" => Err(PyValueError::new_err(
            "the 'klu' backend needs the crate's `klu` Cargo feature enabled too \
             (maturin develop --features python,klu)",
        )),
        "klu_native" => Ok(JacobianBackend::KluNative),
        #[cfg(feature = "pardiso")]
        "pardiso" => Ok(JacobianBackend::Pardiso),
        #[cfg(not(feature = "pardiso"))]
        "pardiso" => Err(PyValueError::new_err(
            "the 'pardiso' backend needs the crate's `pardiso` Cargo feature enabled too \
             (maturin develop --features python,pardiso, with MKLROOT set)",
        )),
        other => Err(PyValueError::new_err(format!(
            "unknown backend '{other}', expected 'scalar', 'block', 'klu', 'klu_native', or 'pardiso'"
        ))),
    }
}

fn source_model(ideal: bool) -> crate::pgm::SourceModel {
    if ideal {
        crate::pgm::SourceModel::Ideal
    } else {
        crate::pgm::SourceModel::Impedance
    }
}

fn parse_dc_approximation(name: &str) -> PyResult<DcApproximation> {
    match name {
        "ignore_r" => Ok(DcApproximation::IgnoreR),
        "ignore_g" => Ok(DcApproximation::IgnoreG),
        other => Err(PyValueError::new_err(format!(
            "unknown dc_approximation '{other}', expected 'ignore_r' (b = 1/x) or \
             'ignore_g' (b = x/(r²+x²))"
        ))),
    }
}

/// `solve_batch`'s `(bus_index, p_spec, q_spec)` lists as scenarios.
fn overrides_to_scenarios(scenarios: Vec<Vec<(usize, f64, f64)>>) -> Vec<Scenario> {
    scenarios
        .into_iter()
        .map(|overrides| {
            Scenario::new(
                overrides
                    .into_iter()
                    .map(|(bus, p, q)| BusOverride::new(bus).p(p).q(q))
                    .collect(),
            )
        })
        .collect()
}

/// One scenario's outcome from [`CompiledModel::solve_batch`]. Carries
/// voltages plus the convergence detail `solver::SolveStats` now returns
/// instead of printing.
#[pyclass]
struct BatchResult {
    /// Per-bus voltage magnitude in per-unit, in node order.
    #[pyo3(get)]
    voltage_mag: Vec<f64>,
    /// Per-bus voltage angle in radians, in node order.
    #[pyo3(get)]
    voltage_ang: Vec<f64>,
    /// Newton iterations this scenario used.
    #[pyo3(get)]
    iterations: usize,
    #[pyo3(get)]
    converged: bool,
    /// Max |mismatch| at the final iteration.
    #[pyo3(get)]
    max_mismatch: f64,
}

/// One contingency's outcome from [`CompiledModel::solve_contingencies`].
///
/// It used to be a `(status, voltage_mag, voltage_ang)` tuple, and still
/// unpacks and indexes as one. An object keeps the voltages in Rust until a
/// caller reads them: building every scenario's Python lists inside the call
/// held the interpreter lock for a sixth of an eight-thread N-1 sweep.
#[pyclass]
struct ContingencyResult {
    #[pyo3(get)]
    status: &'static str,
    /// Newton iterations this contingency used.
    #[pyo3(get)]
    iterations: usize,
    /// Per-bus voltage magnitude in per-unit, in node order.
    #[pyo3(get)]
    voltage_mag: Vec<f64>,
    /// Per-bus voltage angle in radians, in node order.
    #[pyo3(get)]
    voltage_ang: Vec<f64>,
}

#[pymethods]
impl ContingencyResult {
    fn __len__(&self) -> usize {
        3
    }

    /// `(status, voltage_mag, voltage_ang)`, as the tuple it replaced.
    fn __getitem__(&self, py: Python<'_>, index: isize) -> PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;
        match if index < 0 { index + 3 } else { index } {
            0 => self.status.into_py_any(py),
            1 => self.voltage_mag.clone().into_py_any(py),
            2 => self.voltage_ang.clone().into_py_any(py),
            _ => Err(pyo3::exceptions::PyIndexError::new_err(
                "a contingency result has three items",
            )),
        }
    }
}

/// One scenario's outcome from [`StateEstimationModel::solve_batch`].
#[pyclass]
struct SeBatchOutcome {
    /// Per-bus voltage magnitude in per-unit, in node order.
    #[pyo3(get)]
    voltage_mag: Vec<f64>,
    /// Per-bus voltage angle in radians, in node order.
    #[pyo3(get)]
    voltage_ang: Vec<f64>,
    #[pyo3(get)]
    iterations: usize,
    /// `J(x) = ½ rᵀWr` at the estimate.
    #[pyo3(get)]
    objective: f64,
    #[pyo3(get)]
    converged: bool,
}

/// The extension module's Rust function name must match `pyproject.toml`'s
/// `module-name = "gridoxide._gridoxide"` (its last dotted segment) — maturin
/// links this as `PyInit__gridoxide`, loaded by `python/gridoxide/__init__.py`
/// via `from ._gridoxide import CompiledModel`, not imported directly by
/// end users.
/// State estimation over a PGM network and its sensors.
///
/// Deliberately a separate class from `CompiledModel` rather than a method on
/// it. The two solve different problems from different inputs: power flow is
/// given injections and computes voltages, while state estimation is given
/// noisy measurements and computes the most likely voltages. They do not even
/// share an unknown count — state estimation has no PV buses, so every bus
/// carries a magnitude.
///
/// `unsendable` for the reason `CompiledModel` is: with `klu` or `pardiso`
/// its persistent estimator holds a factorization through raw pointers, which
/// are not `Send`, so without it the bindings do not compile with either
/// backend.
#[pyclass(unsendable)]
struct StateEstimationModel {
    buses: Vec<Bus>,
    /// The state every `solve()` restarts from, so calling one after another is
    /// idempotent rather than cumulative.
    ///
    /// Held directly rather than reached through a `PgmNetwork`, which is what
    /// it used to be — the phase domain has no such object, and this was the
    /// only thing ever taken from it.
    buses_template: Vec<Bus>,
    /// 1 symmetric, 3 in the phase domain.
    phases: usize,
    /// Document node id to *node* index; a node owns `phases` buses, starting
    /// at `phases * index`.
    node_idx: std::collections::HashMap<u64, usize>,
    se_net: crate::se::SeNetwork,
    measurements: Vec<crate::measurement::Measurement>,
    options: crate::se::nr::SeOptions,
    report: Option<crate::se::nr::SeReport>,
    /// Keeps the symbolic factorization between `solve()` calls, the way
    /// `CompiledModel` keeps `PersistentSolver`'s. The measurement set on a
    /// model never changes structure — it is fixed at load — so the cache is
    /// valid for the model's whole life.
    estimator: crate::se::nr::PersistentEstimator,
}

impl StateEstimationModel {
    /// The model of `case`. One value of `options` is shared by the field and
    /// the estimator: these used to be two separately-constructed copies,
    /// harmless while nothing read the field — `solve_batch` now does.
    fn from_case(
        case: crate::se::case::SeCase,
        options: crate::se::nr::SeOptions,
    ) -> PyResult<Self> {
        Ok(Self {
            buses: case.buses.clone(),
            buses_template: case.buses,
            phases: case.phases,
            node_idx: case.node_idx,
            se_net: case.network,
            measurements: case.measurements,
            options,
            report: None,
            estimator: crate::se::nr::PersistentEstimator::new(options),
        })
    }
}

fn parse_se_method(name: &str) -> PyResult<crate::se::nr::SeMethod> {
    match name {
        "newton_raphson" => Ok(crate::se::nr::SeMethod::NewtonRaphson),
        "iterative_linear" => Ok(crate::se::nr::SeMethod::IterativeLinear),
        other => Err(PyValueError::new_err(format!(
            "unknown method {other:?}, expected 'newton_raphson' or 'iterative_linear'"
        ))),
    }
}

#[pymethods]
impl StateEstimationModel {
    /// Loads a PGM-format JSON document containing sensors.
    ///
    /// The document needs voltage, power or current sensors; unlike a
    /// power-flow document it does *not* need `p_specified` on its loads or
    /// `u_ref` on its sources, since those are quantities state estimation
    /// solves for rather than inputs it consumes.
    ///
    /// # `asymmetric`
    ///
    /// `False` (the default) estimates one bus per node, with every sensor read
    /// as a balanced total. `True` estimates in the **phase domain**: three
    /// buses per node, laid out `3·node + phase`, with each asym sensor reading
    /// its own phase against a line-to-neutral voltage base rather than
    /// reducing to a total. That is what makes an unbalanced network estimable
    /// rather than approximable, and on a distribution feeder the unbalance is
    /// the question rather than a refinement.
    ///
    /// Everything downstream is the same object either way — `solve`,
    /// `solve_batch`, `observability` and `bad_data` do not know which domain
    /// they are in, because a three-phase branch terminal is a six-coefficient
    /// current functional where a scalar one has two. What changes is the
    /// length of `voltage_mag()` and what `phases` reports.
    ///
    /// The phase domain refuses, by name, the components its conversion does
    /// not carry: `link`, `three_winding_transformer`, `voltage_regulator`, and
    /// transformer winding pairs outside Dyn and YNyn.
    ///
    /// # `zero_injection`
    ///
    /// `True` (the default) holds every node with no load or generator at
    /// exactly zero injection, as a hard constraint, as power-grid-model does.
    /// `False` drops them on the document's nodes: such a node injects whatever
    /// its sensors say, which is plain weighted least squares. The constraints
    /// gridoxide's own model needs stay (a source's node, a three-winding
    /// transformer's star point; see `SeCase::drop_zero_injection`). An
    /// unmetered node without the constraint is unobservable, and `solve` then
    /// reports a singular gain matrix.
    ///
    /// # `ideal_sources`
    ///
    /// `True` makes each `source`'s node the slack (its angle the reference,
    /// its magnitude estimated) with no impedance behind it, instead of
    /// power-grid-model's virtual bus behind the source impedance. A sensor on
    /// the source then reads part of its node's injection. Symmetric only.
    #[staticmethod]
    #[pyo3(signature = (path, backend="klu_native", method="newton_raphson", tol=1e-8, max_iter=20, s_base_va=1e6, freq_hz=50.0, asymmetric=false, zero_injection=true, ideal_sources=false))]
    #[allow(clippy::too_many_arguments)]
    fn from_pgm_json(
        path: &str,
        backend: &str,
        method: &str,
        tol: f64,
        max_iter: usize,
        s_base_va: f64,
        freq_hz: f64,
        asymmetric: bool,
        zero_injection: bool,
        ideal_sources: bool,
    ) -> PyResult<Self> {
        if asymmetric && ideal_sources {
            return Err(PyValueError::new_err(
                "ideal_sources is symmetric only: the phase domain models every source with \
                 its impedance",
            ));
        }
        let method = parse_se_method(method)?;
        let raw = std::fs::read_to_string(path)
            .map_err(|e| PyRuntimeError::new_err(format!("reading {path}: {e}")))?;
        let input: PgmInput = serde_json::from_str(&raw)
            .map_err(|e| PyValueError::new_err(format!("parsing {path} as PGM JSON: {e}")))?;
        // One door onto both domains. The assembly behind the phase-domain one
        // is eight calls in a particular order; `SeCase` is where that lives, so
        // that this binding and the CLI cannot drift apart in how they build a
        // model.
        let case = if asymmetric {
            crate::pgm::se::se_case_from_pgm_3ph(&input, s_base_va, freq_hz)
        } else {
            crate::pgm::se::se_case_from_pgm_with(
                &input,
                s_base_va,
                freq_hz,
                source_model(ideal_sources),
            )
        }
        .map_err(|e| PyValueError::new_err(format!("{path}: {e}")))?;
        let mut case = case;
        if !zero_injection {
            case.drop_zero_injection();
        }

        Self::from_case(
            case,
            crate::se::nr::SeOptions {
                tol,
                max_iter,
                backend: parse_backend(backend)?,
                method,
            },
        )
    }

    /// Loads a MATPOWER case (`.m`) by gridoxide's own reader, and places
    /// `measurements` on it.
    ///
    /// The network is the one MATPOWER's `runpf` solves, read directly: the
    /// reference bus is the angle reference, with its magnitude estimated, and
    /// no converter stands in between, so phase shifts and transformer charging
    /// are exactly the case's. No bus is held at zero injection.
    ///
    /// Each measurement is `(kind, at, value, sigma)`, in MATPOWER's own terms:
    ///
    /// - `"vm"`: |V| at bus number `at`, per unit;
    /// - `"p_inj"`, `"q_inj"`: the injection at bus number `at`, MW and MVAr,
    ///   positive into the network (generation less load; not the shunt);
    /// - `"p_from"`, `"q_from"`, `"p_to"`, `"q_to"`: the flow at one end of the
    ///   branch in row `at` of `mpc.branch` (0-based), MW and MVAr, positive
    ///   out of that end's bus into the branch.
    ///
    /// `sigma` is in the value's own units. `nodes()` pairs each bus number
    /// with its index.
    #[staticmethod]
    #[pyo3(signature = (path, measurements, backend="klu_native", method="newton_raphson", tol=1e-8, max_iter=20))]
    fn from_matpower(
        path: &str,
        measurements: Vec<(String, u64, f64, f64)>,
        backend: &str,
        method: &str,
        tol: f64,
        max_iter: usize,
    ) -> PyResult<Self> {
        use crate::matpower::{CaseMeasurement, MatpowerError, MeasuredQuantity as Q};
        let method = parse_se_method(method)?;
        let net = crate::matpower::read(path).map_err(|e| match e {
            MatpowerError::Io(e) => PyRuntimeError::new_err(format!("reading {path}: {e}")),
            e => PyValueError::new_err(format!("{path}: {e}")),
        })?;
        let measurements = measurements
            .into_iter()
            .map(|(kind, at, value, sigma)| {
                let quantity = match kind.as_str() {
                    "vm" => Q::VoltageMagnitude,
                    "p_inj" => Q::ActiveInjection,
                    "q_inj" => Q::ReactiveInjection,
                    "p_from" => Q::ActiveFlowFrom,
                    "q_from" => Q::ReactiveFlowFrom,
                    "p_to" => Q::ActiveFlowTo,
                    "q_to" => Q::ReactiveFlowTo,
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "unknown measurement kind {other:?}, expected 'vm', 'p_inj', \
                             'q_inj', 'p_from', 'q_from', 'p_to' or 'q_to'"
                        )));
                    }
                };
                Ok(CaseMeasurement {
                    quantity,
                    at,
                    value,
                    sigma,
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        let case = crate::matpower::se_case(&net, &measurements)
            .map_err(|e| PyValueError::new_err(format!("{path}: {e}")))?;
        Self::from_case(
            case,
            crate::se::nr::SeOptions {
                tol,
                max_iter,
                backend: parse_backend(backend)?,
                method,
            },
        )
    }

    /// 1 symmetric, 3 in the phase domain.
    ///
    /// The one thing a caller downstream genuinely needs to know, because
    /// `voltage_mag()` is a list of nodes in the first case and a list of
    /// node-phases in the second, and the two are different claims about the
    /// same network.
    #[getter]
    fn phases(&self) -> usize {
        self.phases
    }

    /// `(node id, bus index)` for every document node, in index order.
    ///
    /// A node's phase `p` is at `bus index + p` in the phase domain. Returned
    /// rather than left to the caller because the arithmetic is the model's,
    /// not the document's.
    fn nodes(&self) -> Vec<(u64, usize)> {
        let mut out: Vec<(u64, usize)> = self
            .node_idx
            .iter()
            .map(|(&id, &i)| (id, self.phases * i))
            .collect();
        out.sort_unstable();
        out
    }

    /// Number of buses, including the virtual slack bus gridoxide synthesizes
    /// per active source.
    #[getter]
    fn n_nodes(&self) -> usize {
        self.buses.len()
    }

    /// The loaded value of measurement `i`, per-unit.
    ///
    /// `solve_batch` overrides rows by index, so a caller building scenarios
    /// needs to be able to read the template it is overriding — otherwise
    /// varying one row means re-deriving the whole aggregated set in Python.
    fn measurement_value(&self, i: usize) -> PyResult<f64> {
        self.measurements
            .get(i)
            .map(|m| m.value)
            .ok_or_else(|| PyValueError::new_err(format!("no measurement {i}")))
    }

    /// The loaded standard deviation of measurement `i`, per-unit.
    fn measurement_sigma(&self, i: usize) -> PyResult<f64> {
        self.measurements
            .get(i)
            .map(|m| m.sigma)
            .ok_or_else(|| PyValueError::new_err(format!("no measurement {i}")))
    }

    /// Number of scalar measurements after aggregation — one per `z` entry, so
    /// a power sensor contributes two.
    #[getter]
    fn n_measurements(&self) -> usize {
        self.measurements.len()
    }

    /// Runs the estimate from a linear start. Raises if it does not converge.
    fn solve(&mut self) -> PyResult<()> {
        self.buses = self.buses_template.clone();
        crate::se::nr::linear_start(&mut self.buses, &self.se_net, &self.measurements);
        let report = self
            .estimator
            .estimate(&self.measurements, &mut self.buses, &self.se_net);
        let status = report.status;
        self.report = Some(report);
        match status {
            crate::se::nr::SeStatus::Converged => Ok(()),
            crate::se::nr::SeStatus::MaxIterations => Err(PyRuntimeError::new_err(
                "state estimation did not converge within max_iter",
            )),
            crate::se::nr::SeStatus::Singular => Err(PyRuntimeError::new_err(
                "the gain matrix is singular; the measurements likely leave part of \
                 the state unobservable — call observability() for the detail",
            )),
        }
    }

    /// Estimates many scenarios over this model's topology and measurement
    /// structure, across `threads` workers.
    ///
    /// Each scenario is `[(measurement_index, value, sigma), ...]`, replacing
    /// those rows of the loaded measurement set. Everything not named keeps the
    /// loaded reading. Deliberately index-based rather than document-based:
    /// what may vary between scenarios is exactly values and sigmas, since
    /// anything else would move the gain matrix's sparsity pattern and throw
    /// away the shared factorization batching exists for.
    ///
    /// Returns one `SeBatchOutcome` per scenario, in scenario order regardless
    /// of thread count. A scenario that fails to converge is reported rather
    /// than raised — a divergent scenario must not poison the batch.
    #[pyo3(signature = (scenarios, threads=0))]
    fn solve_batch(
        &mut self,
        scenarios: Vec<Vec<(usize, f64, f64)>>,
        threads: usize,
    ) -> PyResult<Vec<SeBatchOutcome>> {
        use crate::se::batch::{MeasurementOverride, SeBatchSolver, SeScenario};

        let scenarios: Vec<SeScenario> = scenarios
            .into_iter()
            .map(|rows| {
                SeScenario::new(
                    rows.into_iter()
                        .map(|(i, value, sigma)| {
                            MeasurementOverride::new(i).value(value).sigma(sigma)
                        })
                        .collect(),
                )
            })
            .collect();

        let solver = if threads == 0 {
            SeBatchSolver::new(self.options)
        } else {
            SeBatchSolver::with_threads(self.options, threads)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        };
        let results = solver
            .estimate(
                &self.buses_template,
                &self.se_net,
                &self.measurements,
                &scenarios,
            )
            .map_err(|e| PyValueError::new_err(e.to_string()))?;

        Ok(results
            .into_iter()
            .map(|r| SeBatchOutcome {
                voltage_mag: r.buses.iter().map(|b| b.voltage_mag).collect(),
                voltage_ang: r.buses.iter().map(|b| b.voltage_ang).collect(),
                iterations: r.report.iterations,
                objective: r.report.objective,
                converged: matches!(r.report.status, crate::se::nr::SeStatus::Converged),
            })
            .collect())
    }

    /// Per-bus voltage magnitude in per-unit, in node order.
    fn voltage_mag(&self) -> Vec<f64> {
        self.buses.iter().map(|b| b.voltage_mag).collect()
    }

    /// Per-bus voltage angle in radians, in node order.
    fn voltage_ang(&self) -> Vec<f64> {
        self.buses.iter().map(|b| b.voltage_ang).collect()
    }

    /// `z - h(x)` at the final state, one per measurement.
    fn residuals(&self) -> Vec<f64> {
        self.report
            .as_ref()
            .map(|r| r.residuals.clone())
            .unwrap_or_default()
    }

    /// `J(x) = 1/2 r^T W r` at the final state.
    ///
    /// A large value is not a convergence failure: it means the measurements
    /// disagree with each other. `bad_data()` is what interprets it.
    #[getter]
    fn objective(&self) -> f64 {
        self.report
            .as_ref()
            .map(|r| r.objective)
            .unwrap_or(f64::NAN)
    }

    /// Which buses and quantities the measurements leave undetermined, as a
    /// list of `(bus, "angle" | "magnitude")`.
    ///
    /// Empty means fully observable. Entries beyond the physical node count
    /// refer to gridoxide's synthesized buses, which are expected to appear
    /// whenever a source's own power is unmeasured.
    fn observability(&self) -> Vec<(usize, String)> {
        let layout =
            crate::se::jacobian::StateLayout::new(&self.buses, &self.measurements, &self.se_net);
        let report = crate::se::observability::analyze(
            &self.measurements,
            &self.buses,
            &self.se_net,
            &layout,
            &crate::se::constraints::Constraints::new(&self.se_net),
        );
        report
            .unobservable
            .iter()
            .chain(&report.structurally_unmeasured)
            .map(|u| {
                let quantity = match u.quantity {
                    crate::se::observability::Quantity::Angle => "angle",
                    crate::se::observability::Quantity::Magnitude => "magnitude",
                };
                (u.bus, quantity.to_string())
            })
            .collect()
    }

    /// Bad-data analysis at the solved state.
    ///
    /// Returns `(chi_squared, degrees_of_freedom, p_value, suspects)`, where
    /// each suspect is `(measurement_index, normalized_residual)` worst first.
    /// A p-value below 0.05 conventionally means the measurements are not
    /// merely noisy; a normalized residual above 3 conventionally identifies
    /// the culprit.
    #[pyo3(signature = (candidates=20))]
    fn bad_data(&self, candidates: usize) -> PyResult<(f64, usize, f64, Vec<(usize, f64)>)> {
        let Some(report) = self.report.as_ref() else {
            return Err(PyRuntimeError::new_err("call solve() before bad_data()"));
        };
        let layout =
            crate::se::jacobian::StateLayout::new(&self.buses, &self.measurements, &self.se_net);
        let constraints = crate::se::constraints::Constraints::new(&self.se_net);
        let bad = crate::se::bad_data::analyze(
            &self.measurements,
            &report.residuals,
            &self.buses,
            &self.se_net,
            &layout,
            &constraints,
            crate::se::bad_data::Candidates { limit: candidates },
        );
        Ok((
            bad.chi_squared,
            bad.degrees_of_freedom,
            bad.p_value,
            bad.suspects
                .iter()
                .map(|s| (s.measurement, s.normalized_residual))
                .collect(),
        ))
    }
}

/// One node's short-circuit result.
#[pyclass]
struct ShortCircuitNode {
    /// The document's own node id.
    #[pyo3(get)]
    id: u64,
    /// Per-phase voltage magnitude, per unit, as `[a, b, c]`.
    #[pyo3(get)]
    u_pu: [f64; 3],
    /// Per-phase voltage angle, radians.
    #[pyo3(get)]
    u_angle: [f64; 3],
    /// Per-phase voltage magnitude in volts, line-to-neutral.
    #[pyo3(get)]
    u: [f64; 3],
    #[pyo3(get)]
    energized: bool,
    /// Symmetrical-component magnitudes `(zero, positive, negative)` of this
    /// node's voltage — the view IEC 60909 and powsybl's short-circuit API are
    /// both written in. A three-phase fault leaves only the positive
    /// component; a two-phase fault clear of ground has no zero component at
    /// all.
    #[pyo3(get)]
    sequence: (f64, f64, f64),
}

/// One fault's current.
#[pyclass]
struct ShortCircuitFault {
    #[pyo3(get)]
    id: u64,
    /// Per-phase fault-current magnitude, amperes.
    #[pyo3(get)]
    i_f: [f64; 3],
    /// Per-phase fault-current angle, radians.
    #[pyo3(get)]
    i_f_angle: [f64; 3],
}

/// One source's contribution to the fault.
#[pyclass]
struct ShortCircuitSource {
    #[pyo3(get)]
    id: u64,
    #[pyo3(get)]
    i: [f64; 3],
    #[pyo3(get)]
    i_angle: [f64; 3],
}

/// One branch's terminal currents — a `line`, `transformer` or `link`.
#[pyclass]
struct ShortCircuitBranch {
    /// The document's own `line`, `transformer` or `link` id.
    #[pyo3(get)]
    id: u64,
    /// Whether a closed terminal connects this branch to an energized node.
    /// A de-energized branch is still reported, carrying zero current.
    #[pyo3(get)]
    energized: bool,
    /// Per-phase current magnitude at the `from` terminal, amperes, referred
    /// to that terminal's own node base — so the two ends of a transformer are
    /// on different bases, as power-grid-model reports them.
    #[pyo3(get)]
    i_from: [f64; 3],
    #[pyo3(get)]
    i_from_angle: [f64; 3],
    /// Per-phase current magnitude at the `to` terminal, amperes.
    #[pyo3(get)]
    i_to: [f64; 3],
    #[pyo3(get)]
    i_to_angle: [f64; 3],
}

/// One shunt's current, flowing from its node into the shunt.
///
/// Inactive shunts have no entry: IEC 60909 keeps shunt admittances, unlike
/// loads and generation, so a shunt that is switched on is part of the network
/// the fault sees.
#[pyclass]
struct ShortCircuitShunt {
    #[pyo3(get)]
    id: u64,
    #[pyo3(get)]
    i: [f64; 3],
    #[pyo3(get)]
    i_angle: [f64; 3],
}

/// The result of [`short_circuit`].
#[pyclass]
struct ShortCircuitResult {
    #[pyo3(get)]
    nodes: Vec<Py<ShortCircuitNode>>,
    #[pyo3(get)]
    faults: Vec<Py<ShortCircuitFault>>,
    #[pyo3(get)]
    sources: Vec<Py<ShortCircuitSource>>,
    /// Lines, then transformers, then links. Fully open branches are absent.
    #[pyo3(get)]
    branches: Vec<Py<ShortCircuitBranch>>,
    /// Active shunts only.
    #[pyo3(get)]
    shunts: Vec<Py<ShortCircuitShunt>>,
}

/// One machine running out of reactive capability, as
/// [`continuation`] found it.
#[pyclass]
struct ContinuationEvent {
    #[pyo3(get)]
    bus: usize,
    /// `"max"` or `"min"`.
    #[pyo3(get)]
    limit: String,
    /// The λ at which it saturated — located, not rounded to a step.
    ///
    /// Trailing underscore because `lambda` is a Python keyword and
    /// `event.lambda` will not parse. The rest of the binding spells λ out
    /// (`lambdas`, `lambda_max`), which collides with nothing.
    #[pyo3(name = "lambda_", get)]
    lambda: f64,
}

/// The P-V curve and the loadability limit at the end of it.
#[pyclass]
struct ContinuationCurve {
    /// λ at every point, in walk order. λ = 0 is the base case.
    #[pyo3(get)]
    lambdas: Vec<f64>,
    /// Cumulative arclength — the parameter the walk advances in, and the one
    /// that stays meaningful through the nose where λ does not.
    #[pyo3(get)]
    arclengths: Vec<f64>,
    /// `voltage_mag[point][bus]`, per-unit.
    #[pyo3(get)]
    voltage_mag: Vec<Vec<f64>>,
    /// `"upper"` or `"lower"` per point.
    #[pyo3(get)]
    branch: Vec<String>,
    #[pyo3(get)]
    events: Vec<Py<ContinuationEvent>>,
    /// `None` when the walk stopped for some other reason — in which case the
    /// last λ is a lower bound on the limit, not the limit.
    #[pyo3(get)]
    lambda_max: Option<f64>,
    /// `"saddle_node"` or `"limit_induced"`. They are different answers: at a
    /// limit-induced maximum the Jacobian is *not* singular, and the limit is
    /// the point a machine saturated.
    #[pyo3(get)]
    critical_kind: Option<String>,
    /// The bus whose voltage collapses.
    #[pyo3(get)]
    critical_bus: Option<usize>,
    /// `(bus, share)` sorted by share of the collapse mode, largest first.
    #[pyo3(get)]
    weakest: Vec<(usize, f64)>,
    /// Additional load carried at the limit, MW on `base_mva`.
    #[pyo3(get)]
    margin_mw: Option<f64>,
    #[pyo3(get)]
    margin_pu: Option<f64>,
    #[pyo3(get)]
    status: String,
    #[pyo3(get)]
    warnings: Vec<String>,
}

/// Traces the P-V curve of a PGM-format JSON network to the point of voltage
/// collapse.
///
/// Answers the question an ordinary power flow cannot: *how much further can
/// this be loaded?* At the collapse point the Jacobian is singular, so Newton
/// simply fails — indistinguishable from a bad initial guess. Continuation
/// reformulates the problem so that point is regular and walks through it.
///
/// **The answer is a property of the loading direction, not of the network
/// alone.** By default every net consumer grows at constant power factor and
/// the slack picks it up; `pickup` shares that pickup over the named buses
/// instead, and `buses` restricts which loads grow.
///
/// `enforce_q_limits` is worth setting: reactive limits usually decide where
/// the nose is, and the λ at which each machine saturates is located exactly
/// rather than rounded to whichever step noticed it.
///

// --- RMS dynamics -----------------------------------------------------------
//
// Only present when the `dynamics` feature was built in.
// `hasattr(gridoxide, "dynamics")` is the check a caller makes.

/// A trajectory: one column per observable, one row per time point.
///
/// Returned as plain lists rather than as numpy arrays, so the extension keeps
/// no numpy dependency; `numpy.asarray(result.values())` is one call away for
/// anyone who wants one.
#[cfg(feature = "dynamics")]
#[pyclass]
pub struct DynamicsResult {
    #[pyo3(get)]
    status: String,
    #[pyo3(get)]
    steps: usize,
    #[pyo3(get)]
    newton_iterations: usize,
    #[pyo3(get)]
    events_applied: usize,
    /// Anything noticed that is not an error — a de-energized island, an event
    /// naming something that does not exist.
    #[pyo3(get)]
    warnings: Vec<String>,
    /// What each relay did: `(id, crossing time, firing time)`. The crossing
    /// time is **located** inside the step, not rounded to its boundary.
    #[pyo3(get)]
    relay_actions: Vec<(String, f64, f64)>,
    /// The first machine to fall out of step, `(id, time, angle)`, or `None` if they all stay
    /// in. The angle is from the infinite bus of its island or, without one, from the centre of
    /// inertia, in radians.
    #[pyo3(get)]
    loss_of_synchronism: Option<(String, f64, f64)>,
    #[pyo3(get)]
    time: Vec<f64>,
    #[pyo3(get)]
    names: Vec<String>,
    rows: Vec<Vec<f64>>,
}

#[cfg(feature = "dynamics")]
#[pymethods]
impl DynamicsResult {
    /// One observable's whole series, by name.
    ///
    /// The names are `"<machine>.<state>"` for a device state — `"G1.delta"`,
    /// `"G1.omega"` — and `"bus<i>.vmag"` / `"bus<i>.vang"` for the network.
    fn series(&self, name: &str) -> PyResult<Vec<f64>> {
        let column = self
            .names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| PyValueError::new_err(format!("no observable named {name:?}")))?;
        Ok(self.rows.iter().map(|r| r[column]).collect())
    }

    /// Every column, in `names` order — the whole trajectory as a list of rows.
    fn values(&self) -> Vec<Vec<f64>> {
        self.rows.clone()
    }

    /// Whether the run reached its end time.
    fn completed(&self) -> bool {
        self.status == "completed"
    }

    fn __repr__(&self) -> String {
        format!(
            "DynamicsResult(status={:?}, steps={}, points={}, observables={})",
            self.status,
            self.steps,
            self.time.len(),
            self.names.len()
        )
    }
}

/// Runs an RMS (phasor-domain) dynamic simulation over a gridoxide JSON
/// document carrying a `dynamics` section.
///
/// ```python
/// result = gridoxide.dynamics("case.json", stop=10.0, step=0.005)
/// omega = result.series("G1.omega")
/// ```
///
/// The document states the machines, their controls and the schedule of faults,
/// trips and load steps; the base case is solved and every device initialized
/// so that nothing moves until the first event does. `events` overrides the
/// document's own schedule when given, which is what a caller sweeping clearing
/// times wants.
///
/// `speed_voltages` overrides the document's own choice of machine
/// formulation: `False` (the default) makes the classical `ω ≈ 1` assumption,
/// `True` carries the rotor speed on the speed-voltage terms and writes the
/// swing equation in torque, which is what Dynawo does. On Kundur's Example
/// 13.2 the difference is 0.6% of terminal power at a 0.9% speed deviation.
///
/// The physics is gated in the Rust suite — against closed forms, against a
/// finite-difference oracle, and against Dynawo's own published answer for
/// Kundur's Example 13.2. This binding only has to reach it.
#[cfg(feature = "dynamics")]
#[pyfunction]
#[pyo3(signature = (
    path, stop = 10.0, step = 0.005, tol = 1e-9, max_newton = 20,
    damping_steps = 2, backend = None, events = None, speed_voltages = None,
    relays = None,
))]
#[allow(clippy::too_many_arguments)]
fn dynamics(
    py: Python<'_>,
    path: &str,
    stop: f64,
    step: f64,
    tol: f64,
    max_newton: usize,
    damping_steps: usize,
    backend: Option<&str>,
    events: Option<Vec<Bound<'_, pyo3::types::PyAny>>>,
    speed_voltages: Option<bool>,
    relays: Option<Vec<Bound<'_, pyo3::types::PyAny>>>,
) -> PyResult<DynamicsResult> {
    use crate::dynamics::{DynamicsOptions, DynamicsStatus, json, run_dynamics};
    use crate::solver::JacobianBackend;

    let backend = match backend {
        None | Some("scalar") => JacobianBackend::Scalar,
        Some("klu_native") => JacobianBackend::KluNative,
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "backend must be \"scalar\" or \"klu_native\", got {other:?}"
            )));
        }
    };

    let mut document = json::read(path).map_err(|e| PyValueError::new_err(e.to_string()))?;
    // The document states this; the argument overrides it, so one case can be
    // asked both ways without editing the file.
    if let Some(on) = speed_voltages {
        document.dynamics.speed_voltages = on;
    }
    let (mut system, mut schedule, mut protection) = document
        .build_with_relays()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    // An overriding schedule is given as dicts in the same shape the document
    // uses, so there is one vocabulary for events and not two.
    if let Some(given) = events {
        let mut parsed = Vec::with_capacity(given.len());
        for item in given {
            let text: String = py
                .import("json")?
                .call_method1("dumps", (item,))?
                .extract()?;
            let spec: json::EventSpec = serde_json::from_str(&text)
                .map_err(|e| PyValueError::new_err(format!("event: {e}")))?;
            parsed.push(crate::dynamics::Event::from(spec));
        }
        schedule = parsed;
    }
    // Relays are given in the same shape the document uses, so there is one
    // vocabulary for protection and not two.
    if let Some(given) = relays {
        let mut parsed = Vec::with_capacity(given.len());
        for item in given {
            let text: String = py
                .import("json")?
                .call_method1("dumps", (item,))?
                .extract()?;
            parsed.push(
                serde_json::from_str(&text)
                    .map_err(|e| PyValueError::new_err(format!("relay: {e}")))?,
            );
        }
        protection = parsed;
    }

    let report = run_dynamics(
        &mut system,
        &DynamicsOptions {
            end_time: stop,
            step,
            tol,
            max_newton,
            damping_steps,
            events: schedule,
            relays: protection,
            backend,
            ..Default::default()
        },
    );

    let status = match report.status {
        DynamicsStatus::Completed => "completed".to_string(),
        DynamicsStatus::NewtonFailed { time } => format!("newton_failed at {time}"),
        DynamicsStatus::Singular { time } => format!("singular at {time}"),
        DynamicsStatus::LostSynchronism { time } => format!("lost_synchronism at {time}"),
        DynamicsStatus::Stopped { time } => format!("stopped at {time}"),
    };
    Ok(DynamicsResult {
        status,
        steps: report.steps,
        newton_iterations: report.newton_iterations,
        events_applied: report.events_applied,
        warnings: report.warnings.iter().map(|w| w.to_string()).collect(),
        relay_actions: report
            .relay_actions
            .iter()
            .map(|a| (a.id.clone(), a.crossed_at, a.fired_at))
            .collect(),
        loss_of_synchronism: report
            .loss_of_synchronism
            .map(|l| (system.device_id(l.unit).to_string(), l.time, l.angle)),
        time: report.trajectory.time,
        names: report.trajectory.names,
        rows: report.trajectory.rows,
    })
}

/// One mode of the linearized system.
#[cfg(feature = "dynamics")]
#[pyclass]
pub struct DynamicsMode {
    /// Real part of the eigenvalue, in reciprocal seconds. Positive grows.
    #[pyo3(get)]
    sigma: f64,
    /// Imaginary part, in radians per second.
    #[pyo3(get)]
    omega: f64,
    /// Damping ratio. **Negative means growing.**
    #[pyo3(get)]
    damping: f64,
    /// Oscillation frequency in Hz; zero for a non-oscillatory mode.
    #[pyo3(get)]
    frequency: f64,
    /// `1/e` decay time in seconds; `inf` for an undamped mode.
    #[pyo3(get)]
    time_constant: f64,
    /// `(state name, factor)`, largest first, normalized to sum to one.
    #[pyo3(get)]
    participation: Vec<(String, f64)>,
    /// The mode shape at the rotor angles: `(state name, magnitude, phase in
    /// degrees)`, scaled so the largest is `1∠0`.
    ///
    /// Participation says whose a mode is; the shape says how they move. Two
    /// rotors near opposite phase are swinging *against* each other, which is
    /// what separates an inter-area mode from a local one. Empty for a
    /// non-oscillatory mode, where a relative phase means nothing.
    #[pyo3(get)]
    shape: Vec<(String, f64, f64)>,
    /// How far this eigenvalue may be from the true one, in reciprocal seconds.
    ///
    /// Zero from the dense method, which does not iterate. From the sparse one
    /// it is measured rather than estimated, and it is what says whether an
    /// answer is an answer.
    #[pyo3(get)]
    residual: f64,
}

#[cfg(feature = "dynamics")]
#[pymethods]
impl DynamicsMode {
    fn __repr__(&self) -> String {
        format!(
            "DynamicsMode({:+.5}{:+.5}j, damping={:.4}, f={:.4} Hz)",
            self.sigma, self.omega, self.damping, self.frequency
        )
    }
}

/// How one mode moves when one parameter does.
#[cfg(feature = "dynamics")]
#[pyclass]
pub struct ModeSensitivity {
    /// The device, indexed as the units were declared.
    #[pyo3(get)]
    device: usize,
    /// The device's own name.
    #[pyo3(get)]
    unit: String,
    /// The parameter — `"h"` or `"d"`.
    #[pyo3(get)]
    name: String,
    /// Its current value, so a relative sensitivity is one multiplication away.
    #[pyo3(get)]
    value: f64,
    /// `d(Re λ)/dp`, per unit of the parameter.
    #[pyo3(get)]
    d_sigma: f64,
    /// `d(Im λ)/dp`, radians per second per unit of the parameter.
    #[pyo3(get)]
    d_omega: f64,
    /// `dζ/dp` — usually the one that matters, since damping is what a study is
    /// choosing between.
    #[pyo3(get)]
    d_damping: f64,
    /// `df/dp`, hertz per unit of the parameter.
    #[pyo3(get)]
    d_frequency: f64,
}

#[cfg(feature = "dynamics")]
#[pymethods]
impl ModeSensitivity {
    fn __repr__(&self) -> String {
        format!(
            "ModeSensitivity({}.{} = {:.4}, dzeta/dp={:+.3e})",
            self.unit, self.name, self.value, self.d_damping
        )
    }
}

/// What a small-signal analysis reports, and how it was reached.
#[cfg(feature = "dynamics")]
#[pyclass]
pub struct SmallSignalResult {
    /// The modes, least damped first.
    #[pyo3(get)]
    modes: Vec<Py<DynamicsMode>>,
    /// `"dense"` or `"sparse"` — see [`shift`](Self::shift).
    #[pyo3(get)]
    method: String,
    /// The shift the sparse method was aimed at, as `(re, im)`; `None` for the
    /// dense method, which needs no aim because it computes everything.
    #[pyo3(get)]
    shift: Option<(f64, f64)>,
    /// Whether every mode met its tolerance. Always true of the dense method.
    #[pyo3(get)]
    converged: bool,
    /// Whether `modes` is every mode the system has, or only those near the
    /// shift.
    ///
    /// The distinction a caller must not lose: "no unstable modes" drawn from a
    /// partial list is not a statement about the system.
    #[pyo3(get)]
    complete: bool,
    /// How the **least-damped** mode moves with each tunable parameter, ranked
    /// by how much damping a 1% change buys.
    ///
    /// Empty unless `sensitivities=True` was asked for. The critical mode only,
    /// because that is the question — a table of every mode against every
    /// parameter is one nobody reads, and on a large case it is thousands of
    /// rows.
    #[pyo3(get)]
    sensitivities: Vec<Py<ModeSensitivity>>,
}

#[cfg(feature = "dynamics")]
#[pymethods]
impl SmallSignalResult {
    fn __repr__(&self) -> String {
        match self.shift {
            None => format!(
                "SmallSignalResult({} modes, dense, complete)",
                self.modes.len()
            ),
            Some((re, im)) => format!(
                "SmallSignalResult({} modes, sparse near {re:+.4}{im:+.4}j, partial)",
                self.modes.len()
            ),
        }
    }

    fn __len__(&self) -> usize {
        self.modes.len()
    }

    /// Indexing and iteration, so this reads as the list of modes it replaced.
    ///
    /// The result used to *be* a list. Making it an object was needed to carry
    /// which method answered — the difference between "every mode" and "the
    /// ones near a shift" changes what a caller may conclude — and keeping the
    /// sequence protocol means no caller has to care.
    fn __getitem__(&self, py: Python<'_>, index: isize) -> PyResult<Py<DynamicsMode>> {
        let len = self.modes.len() as isize;
        let index = if index < 0 { index + len } else { index };
        if index < 0 || index >= len {
            return Err(pyo3::exceptions::PyIndexError::new_err(
                "mode index out of range",
            ));
        }
        Ok(self.modes[index as usize].clone_ref(py))
    }
}

/// Linearizes a case about its equilibrium and returns its modes.
///
/// ```python
/// modes = gridoxide.small_signal("case.json")
/// worst = modes[0]                      # least damped first
/// print(worst.frequency, worst.damping, worst.participation[:3])
/// ```
///
/// This answers a question no single run can — what oscillations the system
/// has at all, and which machines take part in each — and it is the only
/// reliable way to find a *negatively* damped mode, since a time-domain run
/// finds one only if the disturbance happened to excite it.
///
/// Refuses a case that is not at an equilibrium: a linearization about a point
/// the system is not sitting at describes nothing in particular, and its
/// eigenvalues would look entirely plausible.
///
/// # Asking about one band
///
/// Below two thousand states this computes *every* mode. Past that — and
/// whenever `freq` or `near` is given — it switches to a sparse method that
/// computes only the `count` modes nearest a point in the complex plane:
///
/// ```python
/// # the inter-area modes, on a case too large to decompose whole
/// result = gridoxide.small_signal("big.json", freq=0.5, count=10)
/// assert result.complete is False        # these are not all the modes
/// print(result.method, result.shift, result.converged)
/// ```
///
/// `result.complete` is the flag that matters. A partial list supports no
/// statement about the system as a whole, and reading "nothing unstable" off
/// one is a mistake the object is shaped to prevent.
#[cfg(feature = "dynamics")]
#[pyfunction]
#[pyo3(signature = (
    path,
    speed_voltages = None,
    freq = None,
    damping = None,
    near = None,
    count = None,
    tol = None,
    sensitivities = false,
))]
#[allow(clippy::too_many_arguments)]
fn small_signal(
    py: Python<'_>,
    path: &str,
    speed_voltages: Option<bool>,
    freq: Option<f64>,
    damping: Option<f64>,
    near: Option<(f64, f64)>,
    count: Option<usize>,
    tol: Option<f64>,
    sensitivities: bool,
) -> PyResult<SmallSignalResult> {
    use crate::dynamics::{json, smallsignal};
    use smallsignal::{Method, SmallSignalOptions};

    let mut document = json::read(path).map_err(|e| PyValueError::new_err(e.to_string()))?;
    if let Some(on) = speed_voltages {
        document.dynamics.speed_voltages = on;
    }
    let (mut system, _) = document
        .build()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    if near.is_some() && freq.is_some() {
        return Err(PyValueError::new_err(
            "near names the shift outright; do not also give freq",
        ));
    }
    if near.is_none() && freq.is_none() && damping.is_some() {
        return Err(PyValueError::new_err(
            "damping only says how far off the axis to aim; give freq to say where",
        ));
    }

    let aimed = match (near, freq) {
        (Some((re, im)), _) => Some(num_complex::Complex::new(re, im)),
        (None, Some(hz)) => {
            if hz <= 0.0 {
                return Err(PyValueError::new_err("freq must be positive"));
            }
            Some(SmallSignalOptions::near_frequency(hz, damping.unwrap_or(0.05)).shift)
        }
        (None, None) => None,
    };

    let result = match aimed {
        Some(shift) => {
            let mut opts = SmallSignalOptions {
                shift,
                ..SmallSignalOptions::default()
            };
            if let Some(count) = count {
                opts.count = count;
            }
            if let Some(tol) = tol {
                opts.tol = tol;
            }
            smallsignal::analyze_near(&system, &opts)
        }
        None => smallsignal::analyze(&system),
    }
    .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let sensitivities = if sensitivities {
        mode_sensitivities(py, &mut system, &result)?
    } else {
        Vec::new()
    };

    let modes = result
        .modes
        .iter()
        .map(|mode| {
            Py::new(
                py,
                DynamicsMode {
                    sigma: mode.eigenvalue.re,
                    omega: mode.eigenvalue.im,
                    damping: mode.damping,
                    frequency: mode.frequency,
                    time_constant: mode.time_constant,
                    participation: result.participants(mode),
                    shape: result.shape(mode),
                    residual: mode.residual,
                },
            )
        })
        .collect::<PyResult<Vec<_>>>()?;

    let (method, shift, complete) = match result.method {
        Method::Dense => ("dense".to_string(), None, true),
        Method::Sparse { shift, .. } => ("sparse".to_string(), Some((shift.re, shift.im)), false),
    };

    Ok(SmallSignalResult {
        modes,
        method,
        shift,
        converged: result.converged,
        complete,
        sensitivities,
    })
}

/// The critical mode's sensitivity to every tunable parameter, ranked.
#[cfg(feature = "dynamics")]
fn mode_sensitivities(
    py: Python<'_>,
    system: &mut crate::dynamics::DynamicSystem,
    result: &crate::dynamics::smallsignal::SmallSignal,
) -> PyResult<Vec<Py<ModeSensitivity>>> {
    use crate::dynamics::smallsignal;

    let Some(mode) = result.critical().cloned() else {
        return Ok(Vec::new());
    };
    let parameters = smallsignal::tunable_parameters(system);
    if parameters.is_empty() {
        return Ok(Vec::new());
    }
    let mut computed = smallsignal::sensitivities(system, &mode, &parameters)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    computed.sort_by(|a, b| {
        let (x, y) = (a.d_damping * a.value, b.d_damping * b.value);
        y.abs()
            .partial_cmp(&x.abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Device names come from the states they own: every state of one device
    // shares its prefix, so no second list is needed to say whose a parameter
    // is.
    let mut units: Vec<&str> = Vec::new();
    for name in &result.state_names {
        let unit = name.split('.').next().unwrap_or(name);
        if !units.contains(&unit) {
            units.push(unit);
        }
    }

    computed
        .into_iter()
        .map(|s| {
            Py::new(
                py,
                ModeSensitivity {
                    device: s.parameter.device,
                    unit: units
                        .get(s.parameter.device)
                        .map(|u| (*u).to_string())
                        .unwrap_or_default(),
                    name: s.parameter.name,
                    value: s.value,
                    d_sigma: s.d_eigenvalue.re,
                    d_omega: s.d_eigenvalue.im,
                    d_damping: s.d_damping,
                    d_frequency: s.d_frequency,
                },
            )
        })
        .collect()
}

/// The physics is gated in `tests/continuation_test.rs` (against a closed-form
/// two-bus nose) and `tests/continuation_events_test.rs` (against a brute-force
/// bisection); this binding only has to reach it.
#[pyfunction]
#[pyo3(signature = (
    path, enforce_q_limits = false, target_lambda = None, lower_branch = false,
    step = 0.1, max_steps = 200, parametrization = None,
    buses = None, pickup = None, base_mva = 100.0, s_base_va = None, freq_hz = 50.0,
))]
#[allow(clippy::too_many_arguments)]
fn continuation(
    py: Python<'_>,
    path: &str,
    enforce_q_limits: bool,
    target_lambda: Option<f64>,
    lower_branch: bool,
    step: f64,
    max_steps: usize,
    parametrization: Option<&str>,
    buses: Option<Vec<usize>>,
    pickup: Option<Vec<usize>>,
    base_mva: f64,
    s_base_va: Option<f64>,
    freq_hz: f64,
) -> PyResult<ContinuationCurve> {
    use crate::PowerFlowOptions;
    use crate::continuation::augmented::Parametrization;
    use crate::continuation::{
        ContinuationOptions, ContinuationStatus, CriticalPointKind, CurveBranch, LoadingDirection,
        QLimitKind, StopCriterion, run_continuation,
    };
    use crate::pgm::pgm_to_buses_and_branches;

    // `None` takes the library default rather than naming it here: the choice
    // is a performance cliff (pseudo-arclength's bordering row is dense, and
    // costs ~90x a sparse one at a few thousand buses), so the binding must not
    // be able to drift away from it.
    let parametrization = match parametrization {
        None => Parametrization::default(),
        Some("local") => Parametrization::Local,
        Some("natural") => Parametrization::Natural,
        Some("arclength") => Parametrization::PseudoArcLength,
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "parametrization must be \"local\", \"natural\" or \"arclength\", got {other:?}"
            )));
        }
    };
    if target_lambda.is_some() && lower_branch {
        return Err(PyValueError::new_err(
            "target_lambda and lower_branch ask for different walks",
        ));
    }

    let raw = std::fs::read_to_string(path)
        .map_err(|e| PyRuntimeError::new_err(format!("reading {path}: {e}")))?;
    let input: PgmInput = serde_json::from_str(&raw)
        .map_err(|e| PyValueError::new_err(format!("parsing {path}: {e}")))?;
    let (net_buses, lines, transformers) =
        pgm_to_buses_and_branches(input, s_base_va.unwrap_or(base_mva * 1e6), freq_hz);
    let n = net_buses.len();

    let check = |list: &[usize], what: &str| -> PyResult<()> {
        match list.iter().find(|i| **i >= n) {
            Some(i) => Err(PyValueError::new_err(format!(
                "{what}: bus {i} is out of range for a {n}-bus network"
            ))),
            None => Ok(()),
        }
    };

    let direction = match &buses {
        Some(list) => {
            check(list, "buses")?;
            LoadingDirection::scale_buses(&net_buses, list)
        }
        None => LoadingDirection::scale_loads(&net_buses),
    };
    let direction = match &pickup {
        None => direction,
        Some(list) => {
            check(list, "pickup")?;
            let mut weights = vec![0.0; n];
            for &i in list {
                weights[i] = 1.0;
            }
            LoadingDirection::scale_loads_with_pickup(&net_buses, &weights)
        }
    };

    let curve = run_continuation(
        net_buses,
        &lines,
        &transformers,
        &[],
        ContinuationOptions {
            direction,
            parametrization,
            stop: StopCriterion {
                target_lambda,
                trace_lower_branch: lower_branch,
            },
            step,
            max_steps,
            power_flow: PowerFlowOptions {
                enforce_q_limits,
                ..Default::default()
            },
            base_mva,
            ..Default::default()
        },
    );

    if let ContinuationStatus::Rejected(why) = &curve.status {
        return Err(PyValueError::new_err(format!(
            "continuation was not attempted: {why:?}"
        )));
    }
    if let ContinuationStatus::BaseCaseFailed(status) = &curve.status {
        return Err(PyRuntimeError::new_err(format!(
            "the base case did not converge ({status:?}), so there is no curve to trace from"
        )));
    }

    let events = curve
        .q_limit_events()
        .into_iter()
        .map(|(bus, limit, lambda)| {
            Py::new(
                py,
                ContinuationEvent {
                    bus,
                    limit: match limit {
                        QLimitKind::Max => "max".to_string(),
                        QLimitKind::Min => "min".to_string(),
                    },
                    lambda,
                },
            )
        })
        .collect::<PyResult<Vec<_>>>()?;

    let critical = curve.critical.as_ref();
    Ok(ContinuationCurve {
        lambdas: curve.lambdas(),
        arclengths: curve.points.iter().map(|p| p.arclength).collect(),
        voltage_mag: curve.points.iter().map(|p| p.voltage_mag.clone()).collect(),
        branch: curve
            .points
            .iter()
            .map(|p| match p.branch {
                CurveBranch::Upper => "upper".to_string(),
                CurveBranch::Lower => "lower".to_string(),
            })
            .collect(),
        events,
        lambda_max: critical.map(|c| c.lambda_max),
        critical_kind: critical.map(|c| match c.kind {
            CriticalPointKind::SaddleNode => "saddle_node".to_string(),
            CriticalPointKind::LimitInduced { .. } => "limit_induced".to_string(),
        }),
        critical_bus: critical.and_then(|c| c.critical_bus()),
        weakest: critical
            .map(|c| c.weakest.iter().map(|w| (w.bus, w.participation)).collect())
            .unwrap_or_default(),
        margin_mw: critical.map(|c| c.margin_mw),
        margin_pu: critical.map(|c| c.margin_pu),
        status: format!("{:?}", curve.status),
        warnings: curve.warnings.iter().map(|w| format!("{w:?}")).collect(),
    })
}

/// Runs an IEC 60909 short-circuit calculation over a PGM-format JSON file.
///
/// Unlike `CompiledModel`, this is a plain function rather than a
/// construct-then-solve class: a short-circuit calculation is a single direct
/// solve with nothing worth caching between calls — no factorization is reused,
/// because the fault boundary conditions change the matrix itself.
///
/// `scaling` is `"max"` (default) or `"min"`, choosing the IEC 60909 voltage
/// factor `c`. The maximum is what equipment ratings are sized against; the
/// minimum is the protection-sensitivity study.
#[pyfunction]
#[pyo3(signature = (path, scaling = "max", s_base_va = 1e6, freq_hz = 50.0))]
fn short_circuit(
    py: Python<'_>,
    path: &str,
    scaling: &str,
    s_base_va: f64,
    freq_hz: f64,
) -> PyResult<ShortCircuitResult> {
    use crate::pgm::shortcircuit::short_circuit_from_pgm;
    use crate::shortcircuit::{SequenceValue, ShortCircuitOptions, VoltageScaling};

    let scaling = match scaling {
        "max" | "maximum" => VoltageScaling::Maximum,
        "min" | "minimum" => VoltageScaling::Minimum,
        other => {
            return Err(PyValueError::new_err(format!(
                "scaling must be \"max\" or \"min\", got {other:?}"
            )));
        }
    };

    let raw = std::fs::read_to_string(path)
        .map_err(|e| PyRuntimeError::new_err(format!("reading {path}: {e}")))?;
    let input: PgmInput = serde_json::from_str(&raw)
        .map_err(|e| PyValueError::new_err(format!("parsing {path}: {e}")))?;

    let (net, report) =
        short_circuit_from_pgm(&input, s_base_va, freq_hz, ShortCircuitOptions { scaling })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

    // Node index → the document's own id, so Python sees the ids it wrote
    // rather than gridoxide's internal ordering.
    let mut id_of = vec![0u64; net.n_nodes];
    for (&id, &idx) in &net.node_idx {
        id_of[idx] = id;
    }

    let nodes = report
        .nodes
        .iter()
        .enumerate()
        .map(|(idx, n)| {
            let s = SequenceValue::from_phase(&report.u_bus[idx]);
            Py::new(
                py,
                ShortCircuitNode {
                    id: id_of[idx],
                    u_pu: n.u_pu,
                    u_angle: n.u_angle,
                    u: n.u,
                    energized: n.energized,
                    sequence: (s.zero.norm(), s.positive.norm(), s.negative.norm()),
                },
            )
        })
        .collect::<PyResult<Vec<_>>>()?;

    let faults = report
        .faults
        .iter()
        .map(|f| {
            Py::new(
                py,
                ShortCircuitFault {
                    id: f.id,
                    i_f: f.i_f,
                    i_f_angle: f.i_f_angle,
                },
            )
        })
        .collect::<PyResult<Vec<_>>>()?;

    let sources = report
        .sources
        .iter()
        .map(|s| {
            Py::new(
                py,
                ShortCircuitSource {
                    id: s.id,
                    i: s.i,
                    i_angle: s.i_angle,
                },
            )
        })
        .collect::<PyResult<Vec<_>>>()?;

    let branches = report
        .branches
        .iter()
        .map(|b| {
            Py::new(
                py,
                ShortCircuitBranch {
                    id: b.id,
                    energized: b.energized,
                    i_from: b.i_from,
                    i_from_angle: b.i_from_angle,
                    i_to: b.i_to,
                    i_to_angle: b.i_to_angle,
                },
            )
        })
        .collect::<PyResult<Vec<_>>>()?;

    let shunts = report
        .shunts
        .iter()
        .map(|s| {
            Py::new(
                py,
                ShortCircuitShunt {
                    id: s.id,
                    i: s.i,
                    i_angle: s.i_angle,
                },
            )
        })
        .collect::<PyResult<Vec<_>>>()?;

    Ok(ShortCircuitResult {
        nodes,
        faults,
        sources,
        branches,
        shunts,
    })
}

/// How the network responds to one variable — the forward direction.
#[pyclass]
struct SensitivityColumn {
    /// dP/dp for every branch, in flat branch order (lines, then transformers).
    #[pyo3(get)]
    d_branch_active: Vec<f64>,
    /// dQ/dp for every branch.
    #[pyo3(get)]
    d_branch_reactive: Vec<f64>,
    /// d|V|/dp for every bus, per unit.
    #[pyo3(get)]
    d_voltage_magnitude: Vec<f64>,
    /// dθ/dp for every bus, radians.
    #[pyo3(get)]
    d_voltage_angle: Vec<f64>,
}

/// What moves one quantity — the adjoint direction.
#[pyclass]
struct SensitivityRow {
    /// df/dP for every bus.
    #[pyo3(get)]
    d_active_injection: Vec<f64>,
    /// df/dQ for every bus.
    #[pyo3(get)]
    d_reactive_injection: Vec<f64>,
    /// df/dk for every branch — zero for a line.
    #[pyo3(get)]
    d_transformer_ratio: Vec<f64>,
    /// df/dα for every branch, per radian — zero for a line.
    #[pyo3(get)]
    d_phase_shift: Vec<f64>,
}

/// A converged AC operating point, factorized once and ready to differentiate.
///
/// Construct it from a PGM-format file, then ask as many questions as you like:
/// every accessor is a triangular solve against the one factorization taken at
/// construction, never a refactorization. That is why this is a class where
/// `short_circuit` is a plain function — here there is genuinely something
/// worth holding on to between calls.
///
/// ```python
/// s = gridoxide.AcSensitivityModel("network.json")
/// col = s.column(active_injection=2)      # bus 2 ramps — what responds?
/// row = s.row(branch=8)                   # branch 8 is loaded — what moves it?
/// ```
#[pyclass(unsendable)]
struct AcSensitivityModel {
    inner: crate::ac_sensitivity::AcSensitivity,
    n_buses: usize,
    n_branches: usize,
}

fn parse_terminal(name: &str) -> PyResult<crate::branch_flow::Terminal> {
    match name {
        "from" => Ok(crate::branch_flow::Terminal::From),
        "to" => Ok(crate::branch_flow::Terminal::To),
        other => Err(PyValueError::new_err(format!(
            "terminal must be \"from\" or \"to\", got {other:?}"
        ))),
    }
}

#[pymethods]
impl AcSensitivityModel {
    /// Solves the AC power flow in `path` and factorizes its Jacobian.
    ///
    /// Raises if the power flow does not converge: a derivative taken at a
    /// non-converged point is meaningless rather than merely imprecise, and
    /// silently returning one would be the worst of both.
    #[new]
    #[pyo3(signature = (path, s_base_va = 1e6, freq_hz = 50.0, tol = 1e-8, max_iter = 50))]
    fn new(path: &str, s_base_va: f64, freq_hz: f64, tol: f64, max_iter: usize) -> PyResult<Self> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| PyRuntimeError::new_err(format!("reading {path}: {e}")))?;
        let input: PgmInput = serde_json::from_str(&raw)
            .map_err(|e| PyValueError::new_err(format!("parsing {path}: {e}")))?;
        let (buses, lines, transformers) =
            crate::pgm::pgm_to_buses_and_branches(input, s_base_va, freq_hz);

        let opts = crate::PowerFlowOptions {
            tol,
            max_iter,
            ..Default::default()
        };
        let report = crate::run_power_flow(
            buses,
            &lines,
            &transformers,
            &[],
            crate::TapData::none(),
            opts,
        );
        if report.stats.status != SolveStatus::Converged {
            return Err(PyRuntimeError::new_err(format!(
                "the power flow did not converge ({:?}); there is no operating point to \
                 differentiate",
                report.stats.status
            )));
        }

        let ybus = build_ybus(report.buses.len(), &lines, &transformers).finish();
        let n_buses = report.buses.len();
        let n_branches = lines.len() + transformers.len();
        let inner =
            crate::ac_sensitivity::AcSensitivity::new(&report.buses, &ybus, &lines, &transformers)
                .ok_or_else(|| {
                    PyRuntimeError::new_err("the Jacobian is singular at the solved point")
                })?;
        Ok(Self {
            inner,
            n_buses,
            n_branches,
        })
    }

    #[getter]
    fn n_buses(&self) -> usize {
        self.n_buses
    }

    /// Branch count, in the flat order every returned vector uses: lines first,
    /// then transformers.
    #[getter]
    fn n_branches(&self) -> usize {
        self.n_branches
    }

    /// The forward direction: pick exactly one variable, get the whole
    /// network's response.
    ///
    /// Exactly one of the four keyword arguments must be given. `active_injection`
    /// and `reactive_injection` take a bus index; `transformer_ratio` and
    /// `phase_shift` take a branch index.
    #[pyo3(signature = (*, active_injection = None, reactive_injection = None,
                           transformer_ratio = None, phase_shift = None,
                           terminal = "from"))]
    fn column(
        &self,
        active_injection: Option<usize>,
        reactive_injection: Option<usize>,
        transformer_ratio: Option<usize>,
        phase_shift: Option<usize>,
        terminal: &str,
    ) -> PyResult<SensitivityColumn> {
        use crate::ac_sensitivity::Variable;
        let chosen: Vec<Variable> = [
            active_injection.map(Variable::ActiveInjection),
            reactive_injection.map(Variable::ReactiveInjection),
            transformer_ratio.map(Variable::TransformerRatio),
            phase_shift.map(Variable::PhaseShift),
        ]
        .into_iter()
        .flatten()
        .collect();
        let [variable] = chosen[..] else {
            return Err(PyValueError::new_err(
                "pass exactly one of active_injection, reactive_injection, \
                 transformer_ratio or phase_shift",
            ));
        };

        let terminal = parse_terminal(terminal)?;
        let flows = self
            .inner
            .branch_response(variable, terminal)
            .ok_or_else(|| PyValueError::new_err("index out of range, or a singular solve"))?;
        let state = self
            .inner
            .state_response(variable)
            .ok_or_else(|| PyValueError::new_err("index out of range, or a singular solve"))?;

        Ok(SensitivityColumn {
            d_branch_active: flows.iter().map(|(p, _)| *p).collect(),
            d_branch_reactive: flows.iter().map(|(_, q)| *q).collect(),
            d_voltage_magnitude: state.d_vmag,
            d_voltage_angle: state.d_theta,
        })
    }

    /// The adjoint direction: pick one quantity, get everything that moves it.
    ///
    /// Either a `branch` (with `quantity` "active" or "reactive") or a `bus`
    /// (with `quantity` "magnitude" or "angle").
    #[pyo3(signature = (*, branch = None, bus = None, quantity = "active", terminal = "from"))]
    fn row(
        &self,
        branch: Option<usize>,
        bus: Option<usize>,
        quantity: &str,
        terminal: &str,
    ) -> PyResult<SensitivityRow> {
        use crate::ac_sensitivity::Function;
        let function = match (branch, bus) {
            (Some(branch), None) => {
                let terminal = parse_terminal(terminal)?;
                match quantity {
                    "active" => Function::BranchActivePower { branch, terminal },
                    "reactive" => Function::BranchReactivePower { branch, terminal },
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "for a branch, quantity must be \"active\" or \"reactive\", got {other:?}"
                        )));
                    }
                }
            }
            (None, Some(bus)) => match quantity {
                "magnitude" | "active" => Function::VoltageMagnitude(bus),
                "angle" => Function::VoltageAngle(bus),
                other => {
                    return Err(PyValueError::new_err(format!(
                        "for a bus, quantity must be \"magnitude\" or \"angle\", got {other:?}"
                    )));
                }
            },
            _ => return Err(PyValueError::new_err("pass exactly one of branch or bus")),
        };

        let row = self
            .inner
            .function_row(function)
            .ok_or_else(|| PyValueError::new_err("index out of range, or a singular solve"))?;
        Ok(SensitivityRow {
            d_active_injection: row.d_active,
            d_reactive_injection: row.d_reactive,
            d_transformer_ratio: row.d_ratio,
            d_phase_shift: row.d_phase,
        })
    }
}

/// A branch at its limit, and what relieving it is worth.
#[cfg(feature = "opf")]
#[pyclass]
struct DcOpfBinding {
    /// Flat branch index — lines first, then transformers.
    #[pyo3(get)]
    branch: usize,
    /// Flow, MW. Signed, so it says which of the two limits is active.
    #[pyo3(get)]
    flow: f64,
    /// The rating it reached, MW.
    #[pyo3(get)]
    rate: f64,
    /// Shadow price, $/MWh — what one more MW of capacity here would save.
    #[pyo3(get)]
    price: f64,
}

/// The result of an AC optimal power flow.
#[cfg(feature = "opf")]
#[pyclass]
struct AcOpfResult {
    /// Total cost, $/h. **A local optimum** — AC-OPF is nonconvex, so no
    /// solver certifies more, and this is what published AC objectives mean.
    #[pyo3(get)]
    objective: f64,
    /// Active dispatch per generator, MW, in the OPF document's order.
    #[pyo3(get)]
    p_gen: Vec<f64>,
    /// Reactive dispatch per generator, MVAr.
    #[pyo3(get)]
    q_gen: Vec<f64>,
    /// The `index` each dispatch entry belongs to.
    #[pyo3(get)]
    generator_index: Vec<usize>,
    /// Bus voltage magnitudes, per-unit.
    #[pyo3(get)]
    magnitudes: Vec<f64>,
    /// Bus voltage angles, radians.
    #[pyo3(get)]
    angles: Vec<f64>,
    /// `(P, Q)` entering each branch at its from-terminal, MW and MVAr.
    #[pyo3(get)]
    flows: Vec<(f64, f64)>,
    /// Active-power locational marginal price per bus, $/MWh.
    #[pyo3(get)]
    lmp_p: Vec<f64>,
    /// Reactive-power price per bus, $/MVArh.
    #[pyo3(get)]
    lmp_q: Vec<f64>,
    #[pyo3(get)]
    iterations: usize,
    /// Largest constraint violation, per-unit. **Read this with the
    /// objective**: on a nonconvex problem a lower cost at an infeasible point
    /// is not a better answer.
    #[pyo3(get)]
    violation: f64,
}

/// The result of a DC optimal power flow.
#[cfg(feature = "opf")]
#[pyclass]
struct DcOpfResult {
    /// Total cost, $/h.
    #[pyo3(get)]
    objective: f64,
    /// Dispatch per generator, MW, in the OPF document's generator order.
    #[pyo3(get)]
    dispatch: Vec<f64>,
    /// The `index` each dispatch entry belongs to, so results can be matched
    /// back to the source case's generator table.
    #[pyo3(get)]
    generator_index: Vec<usize>,
    /// Bus voltage angles, radians.
    #[pyo3(get)]
    angles: Vec<f64>,
    /// Flow per branch, MW.
    #[pyo3(get)]
    flows: Vec<f64>,
    /// **Locational marginal price** per bus, $/MWh — the cost of serving one
    /// more MW there. Uniform when nothing is congested; the spread between
    /// buses *is* the congestion.
    #[pyo3(get)]
    lmp: Vec<f64>,
    /// Load shed, MW, per load in the OPF document. All zero on a case whose
    /// demand can be served.
    #[pyo3(get)]
    shed: Vec<f64>,
    #[pyo3(get)]
    binding: Vec<Py<DcOpfBinding>>,
}

/// Runs a DC optimal power flow: least-cost dispatch subject to generator
/// limits and branch ratings.
///
/// A plain function rather than a class, unlike `AcSensitivityModel` — each
/// solve builds its own program, so there is nothing worth keeping between
/// calls.
///
/// Costs and limits come from the companion OPF document, which defaults to
/// `<path>` with its extension replaced by `.opf.json` — the pair
/// `gridoxide-matpower` writes.
///
/// Raises if no optimal dispatch exists. With `allow_shedding` left on that is
/// rare, since shedding keeps an over-committed case solvable and reports
/// *where* demand could not be served; turning it off makes such a case
/// infeasible instead, which is sometimes the answer wanted.
///
/// `solver` is `"ipm"` (default) — the built-in interior-point method, which
/// needs nothing installed — or `"highs"`, the reference backend, available
/// only when the extension was built with the `opf-highs` feature. The two are
/// cross-checked against each other in `tests/opf_cross_test.rs`, so this
/// picks a dependency rather than an answer.
///
/// `dc_approximation` is `"ignore_g"` (default here, `b = x/(r²+x²)`) or
/// `"ignore_r"` (`b = 1/x`). Note the default is the opposite of
/// `Model.compile`'s, and deliberately so: each matches what
/// its own domain's reference implementations compute. `"ignore_g"` is what
/// PowerModels builds its DC model from, and what pglib-opf's published
/// objectives were produced with, while `b = 1/x` is what MATPOWER's
/// `makeBdc` and pandapower use for power flow. The difference is not
/// cosmetic — `1/x` overstates susceptance on resistive branches, which on
/// `case30_ieee` lands on a congested branch and moves the objective 0.4%.
#[cfg(feature = "opf")]
#[pyfunction]
#[pyo3(signature = (path, data_path = None, shed_price = 10_000.0,
                    allow_shedding = true, dc_approximation = "ignore_g",
                    solver = "ipm", freq_hz = 50.0))]
fn dc_opf(
    py: Python<'_>,
    path: &str,
    data_path: Option<&str>,
    shed_price: f64,
    allow_shedding: bool,
    dc_approximation: &str,
    solver: &str,
    freq_hz: f64,
) -> PyResult<DcOpfResult> {
    use crate::opf::dc::{DcOpf, DcOpfOptions};
    use crate::opf::ipm::IpmSolver;
    use crate::opf::model::OpfData;
    use crate::opf::{OptStatus, Solver};

    let data_path = match data_path {
        Some(p) => std::path::PathBuf::from(p),
        None => std::path::PathBuf::from(path).with_extension("opf.json"),
    };

    let network_text = std::fs::read_to_string(path)
        .map_err(|e| PyRuntimeError::new_err(format!("reading {path}: {e}")))?;
    let data_text = std::fs::read_to_string(&data_path).map_err(|e| {
        PyRuntimeError::new_err(format!(
            "reading {}: {e} — pass data_path if the companion OPF document is elsewhere",
            data_path.display()
        ))
    })?;

    let input: PgmInput = serde_json::from_str(&network_text)
        .map_err(|e| PyValueError::new_err(format!("parsing {path}: {e}")))?;
    let data = OpfData::from_json(&data_text)
        .map_err(|e| PyValueError::new_err(format!("parsing {}: {e}", data_path.display())))?;

    let options = DcOpfOptions {
        shed_price,
        allow_shedding,
    };
    let approximation = parse_dc_approximation(dc_approximation)?;
    let refused = |e: String| PyValueError::new_err(e);
    let model =
        crate::pgm::opf::to_model(&input, &data, freq_hz).map_err(|e| refused(e.to_string()))?;
    let problem = crate::opf::from_model::dc_problem(&model, approximation)
        .map_err(|e| refused(e.to_string()))?;

    let opf =
        DcOpf::build(problem.network, options).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let solution = match solver {
        "ipm" => {
            let mut s = IpmSolver::new();
            s.solve(opf.problem())
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        }
        "highs" => {
            #[cfg(feature = "opf-highs")]
            {
                let mut s = crate::opf::highs::HighsSolver::new()
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                s.solve(opf.problem())
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
            }
            #[cfg(not(feature = "opf-highs"))]
            {
                return Err(PyValueError::new_err(
                    "solver='highs' needs the extension built with the opf-highs \
                     feature, which links a local HiGHS install",
                ));
            }
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown solver '{other}', expected 'ipm' or 'highs'"
            )));
        }
    };
    let result = opf.interpret(&solution);

    if result.status != OptStatus::Optimal {
        return Err(PyRuntimeError::new_err(format!(
            "no optimal dispatch ({:?}); an infeasible case usually means demand cannot be \
             served within the limits",
            result.status
        )));
    }

    // Lists by the documents' order, as `ac_opf`'s.
    let read = problem.back.read_dc(&model, &result);
    let flows: Vec<f64> = (read.lines.iter().chain(read.transformers.iter()))
        .map(|(_, &p)| p)
        .collect();
    let binding = (result.binding.iter().zip(&read.binding))
        .map(|(b, of)| {
            let transformer = || {
                let at = model.transformers.position(&of.id);
                model.lines.len() + at.expect("a line or a transformer")
            };
            let branch = model.lines.position(&of.id).unwrap_or_else(transformer);
            let (flow, rate, price) = (b.flow, b.rate, b.price);
            Py::new(
                py,
                DcOpfBinding {
                    branch,
                    flow,
                    rate,
                    price,
                },
            )
        })
        .collect::<PyResult<Vec<_>>>()?;
    let by_node = |table: &crate::model::Table<f64>| -> Vec<f64> {
        (model.nodes.ids().iter())
            .map(|id| table.get(id).copied().unwrap_or(0.0))
            .collect()
    };

    Ok(DcOpfResult {
        objective: result.objective,
        dispatch: read.generators.iter().map(|(_, &p)| p).collect(),
        generator_index: (data.generator.iter())
            .filter(|g| read.generators.contains(&format!("generator {}", g.index)))
            .map(|g| g.index)
            .collect(),
        angles: (by_node(&read.angles).iter())
            .map(|a| a.to_radians())
            .collect(),
        flows,
        lmp: by_node(&read.prices),
        shed: read.shed.iter().map(|(_, &p)| p).collect(),
        binding,
    })
}

/// Solves an AC optimal power flow.
///
/// The full problem `dc_opf` linearizes: real voltage magnitudes, reactive
/// power and losses, optimizing generator active *and* reactive output
/// together.
///
/// **Nonconvex**, so the answer is a local optimum satisfying the first-order
/// conditions rather than a proven global one. That is the state of the art
/// and what every published AC-OPF objective means — but it makes
/// `result.violation` part of the answer rather than diagnostics: a lower cost
/// at an infeasible point is not better.
///
/// Costs, limits and per-bus voltage bounds come from the companion OPF
/// document, defaulting to `<path>` with its extension replaced by
/// `.opf.json`.
#[cfg(feature = "opf")]
#[pyfunction]
#[pyo3(signature = (path, data_path = None, enforce_limits = true,
                    max_iterations = 3000, tolerance = 1e-8, freq_hz = 50.0))]
fn ac_opf(
    py: Python<'_>,
    path: &str,
    data_path: Option<&str>,
    enforce_limits: bool,
    max_iterations: usize,
    tolerance: f64,
    freq_hz: f64,
) -> PyResult<AcOpfResult> {
    use crate::opf::ac::AcOpfOptions;
    use crate::opf::model::OpfData;

    let data_path = match data_path {
        Some(p) => std::path::PathBuf::from(p),
        None => std::path::PathBuf::from(path).with_extension("opf.json"),
    };
    let network_text = std::fs::read_to_string(path)
        .map_err(|e| PyRuntimeError::new_err(format!("reading {path}: {e}")))?;
    let data_text = std::fs::read_to_string(&data_path).map_err(|e| {
        PyRuntimeError::new_err(format!(
            "reading {}: {e} — pass data_path if the companion OPF document is elsewhere",
            data_path.display()
        ))
    })?;
    let input: PgmInput = serde_json::from_str(&network_text)
        .map_err(|e| PyValueError::new_err(format!("parsing {path}: {e}")))?;
    let data = OpfData::from_json(&data_text)
        .map_err(|e| PyValueError::new_err(format!("parsing {}: {e}", data_path.display())))?;

    let mut options = AcOpfOptions {
        enforce_limits,
        ..AcOpfOptions::default()
    };
    options.nlp.max_iterations = max_iterations;
    options.nlp.tolerance = tolerance;

    // Released for the duration of the solve: an AC-OPF on a large network is
    // seconds of pure computation touching no Python object, so holding the
    // interpreter lock through it would serialize callers for no reason.
    // (`detach` is pyo3 0.29's name for what was `allow_threads`.)
    let (model, result) = py
        .detach(|| {
            let model = crate::pgm::opf::to_model(&input, &data, freq_hz)?;
            let result = crate::opf::from_model::solve(&model, options)?;
            Ok((model, result))
        })
        .map_err(|e: crate::opf::from_model::ModelOpfError| PyValueError::new_err(e.to_string()))?;

    if result.status != crate::opf::OptStatus::Optimal {
        return Err(PyRuntimeError::new_err(format!(
            "no optimal dispatch ({:?}), largest constraint violation {:.3e} pu",
            result.status, result.violation
        )));
    }

    // Lists by the documents' order: a node that is left out, as nothing supplies it, has zeros.
    let voltage = |id: &String| result.voltages.get(id);
    let price = |id: &String| result.prices.get(id);
    let nodes = model.nodes.ids();
    let from = |(_, ends): (&str, &[crate::model::Flow<f64>; 2])| (ends[0].p, ends[0].q);
    Ok(AcOpfResult {
        objective: result.cost,
        p_gen: result.generators.iter().map(|(_, s)| s.p).collect(),
        q_gen: result.generators.iter().map(|(_, s)| s.q).collect(),
        // Not the document's list: one at a node that is left out has no output.
        generator_index: (data.generator.iter())
            .filter(|g| {
                result
                    .generators
                    .get(&format!("generator {}", g.index))
                    .is_some()
            })
            .map(|g| g.index)
            .collect(),
        magnitudes: (nodes.iter())
            .map(|id| voltage(id).map_or(0.0, |v| v.pu))
            .collect(),
        angles: (nodes.iter())
            .map(|id| voltage(id).map_or(0.0, |v| v.angle.to_radians()))
            .collect(),
        flows: (result.lines.iter().map(from))
            .chain(result.transformers.iter().map(from))
            .collect(),
        lmp_p: nodes
            .iter()
            .map(|id| price(id).map_or(0.0, |s| s.p))
            .collect(),
        lmp_q: nodes
            .iter()
            .map(|id| price(id).map_or(0.0, |s| s.q))
            .collect(),
        iterations: result.iterations,
        violation: result.violation,
    })
}

/// Which nonlinear solver an [`OptimalPowerFlowModel`] runs.
#[cfg(feature = "opf")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AcOpfSolver {
    Nlp,
    #[cfg(feature = "opf-ipopt")]
    Ipopt,
}

/// An AC optimal power flow on a MATPOWER case, built once and solved on
/// demand.
///
/// The persistent counterpart of `ac_opf`, for a caller that times or repeats
/// the solve apart from reading the case. Built by `from_matpower`.
#[cfg(feature = "opf")]
#[pyclass]
struct OptimalPowerFlowModel {
    opf: crate::opf::ac::AcOpf,
    solver: AcOpfSolver,
    tol: f64,
    max_iter: usize,
    bus_numbers: Vec<u64>,
    reference_angle: f64,
    notes: Vec<String>,
    result: Option<crate::opf::ac::AcOpfResult>,
}

#[cfg(feature = "opf")]
impl OptimalPowerFlowModel {
    fn solved(&self) -> PyResult<&crate::opf::ac::AcOpfResult> {
        self.result
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("no solution yet: call solve() first"))
    }
}

#[cfg(feature = "opf")]
#[pymethods]
impl OptimalPowerFlowModel {
    /// Reads a MATPOWER `.m` case with its `mpc.gencost` and builds the
    /// AC-OPF `runopf` solves on it: polynomial (up to quadratic) or
    /// piecewise-linear cost, bus voltage limits, generator P and Q limits,
    /// `RATE_A` as an apparent-power limit at both branch ends (0 unlimited)
    /// and the `ANGMIN`/`ANGMAX` angle-difference limits. Isolated buses and
    /// out-of-service branches and generators are left out.
    ///
    /// `solver` is `"nlp"` (gridoxide's own interior point, the default),
    /// `"nlp-gpu"`, the same interior point with its model, its vectors and
    /// its KKT system on an NVIDIA GPU, by cuDSS (the extension built with
    /// the `gpu` feature),
    /// or `"ipopt"`, which needs the extension built with the `opf-ipopt`
    /// feature. `tol` and `max_iter` go to the solver as its own tolerance
    /// and iteration limit; IPOPT's `tol` is its scaled KKT error.
    ///
    /// `deterministic` (`"nlp-gpu"` only) keeps cuDSS in its deterministic
    /// mode, so a solve takes the same path every time. `False` halves its
    /// solves' time (as MadNLP's cuDSS runs by default), for benchmarks; the
    /// iteration count may then vary from run to run.
    ///
    /// Every solve starts from the point `solve(init=...)` names.
    #[staticmethod]
    #[pyo3(signature = (path, solver="nlp", tol=1e-8, max_iter=3000, deterministic=true))]
    fn from_matpower(
        path: &str,
        solver: &str,
        tol: f64,
        max_iter: usize,
        deterministic: bool,
    ) -> PyResult<Self> {
        use crate::matpower::MatpowerError;
        let gpu = solver == "nlp-gpu";
        if !deterministic && !gpu {
            return Err(PyValueError::new_err(
                "deterministic=False applies to solver='nlp-gpu' only",
            ));
        }
        let solver = match solver {
            "nlp" => AcOpfSolver::Nlp,
            #[cfg(feature = "gpu")]
            "nlp-gpu" => AcOpfSolver::Nlp,
            #[cfg(not(feature = "gpu"))]
            "nlp-gpu" => {
                return Err(PyValueError::new_err(
                    "solver='nlp-gpu' needs the extension built with the gpu feature",
                ));
            }
            #[cfg(feature = "opf-ipopt")]
            "ipopt" => AcOpfSolver::Ipopt,
            #[cfg(not(feature = "opf-ipopt"))]
            "ipopt" => {
                return Err(PyValueError::new_err(
                    "solver='ipopt' needs the extension built with the opf-ipopt feature",
                ));
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown solver {other:?}, expected 'nlp', 'nlp-gpu' or 'ipopt'"
                )));
            }
        };
        let text = std::fs::read_to_string(path)
            .map_err(|e| PyRuntimeError::new_err(format!("reading {path}: {e}")))?;
        let model = crate::matpower::parse(&text)
            .and_then(|case| crate::matpower::to_model(&case))
            .map_err(|e| match e {
                MatpowerError::Io(e) => PyRuntimeError::new_err(format!("reading {path}: {e}")),
                e => PyValueError::new_err(format!("{path}: {e}")),
            })?;
        let mut options = crate::opf::ac::AcOpfOptions::default();
        options.nlp.tolerance = tol;
        options.nlp.max_iterations = max_iter;
        #[cfg(feature = "gpu")]
        if gpu {
            options.nlp.kkt_solver = if deterministic {
                crate::gpu::cudss_ldlt_solver
            } else {
                crate::gpu::cudss_ldlt_solver_fast
            };
            options.nlp.interior_point = crate::opf::nlp::InteriorPoint::Device { deterministic };
        }
        let _ = gpu;
        // The notes say why costs were not read.
        let case = crate::opf::from_model::problem(&model, &options).map_err(|e| {
            let notes: String = model.notes.iter().map(|note| format!("; {note}")).collect();
            PyValueError::new_err(format!("{path}: {e}{notes}"))
        })?;
        #[allow(unused_mut)]
        let mut opf = crate::opf::ac::AcOpf::build(case.network, options)
            .map_err(|e| PyValueError::new_err(format!("{path}: {e}")))?;
        #[cfg(feature = "gpu")]
        if gpu {
            opf.evaluate_on_device()
                .map_err(|e| PyRuntimeError::new_err(format!("the GPU model: {e}")))?;
        }
        Ok(Self {
            opf,
            solver,
            tol,
            max_iter,
            bus_numbers: (case.back.nodes.iter())
                .map(|id| crate::matpower::bus_of_id(id).expect("the reader's own id"))
                .collect(),
            reference_angle: case.back.reference_angle.to_radians(),
            notes: [model.notes, case.back.notes].concat(),
            result: None,
        })
    }

    /// Solves, starting every bus at 1 p.u. (clamped into its limits) and
    /// zero angle and every generator's Q at the middle of its range, and
    /// its P as `init` says:
    ///
    /// - `"proportional"` (default): the load plus 5%, spread over the
    ///   generators in proportion to their ranges. On PGLib's cases the
    ///   midpoints fall about 23% short of load, and `solver="nlp"` needs
    ///   this start to converge on some of them.
    /// - `"flat"`: at the middle of its range, MATPOWER's and PowerModels'
    ///   flat start.
    ///
    /// Raises `RuntimeError` unless the solver reports a local optimum.
    #[pyo3(signature = (init="proportional"))]
    fn solve(&mut self, py: Python<'_>, init: &str) -> PyResult<()> {
        use crate::opf::ac::AcOpfStart;
        self.opf.set_start(match init {
            "proportional" => AcOpfStart::Proportional,
            "flat" => AcOpfStart::Flat,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown init {other:?}, expected 'proportional' or 'flat'"
                )));
            }
        });
        self.result = None;
        let (opf, solver, tol, max_iter) = (&self.opf, self.solver, self.tol, self.max_iter);
        let result = py.detach(|| match solver {
            AcOpfSolver::Nlp => opf.solve(),
            #[cfg(feature = "opf-ipopt")]
            AcOpfSolver::Ipopt => {
                let options = crate::opf::ipopt::IpoptOptions {
                    tolerance: tol,
                    max_iterations: max_iter.min(i32::MAX as usize) as i32,
                    ..Default::default()
                };
                crate::opf::ipopt::solve(opf, &options).map(|s| opf.interpret(&s))
            }
        });
        let _ = (tol, max_iter);
        let result = result.map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        if result.status != crate::opf::OptStatus::Optimal {
            return Err(PyRuntimeError::new_err(format!(
                "no optimal dispatch ({:?}) after {} iterations, largest constraint \
                 violation {:.3e} pu",
                result.status, result.iterations, result.violation
            )));
        }
        self.result = Some(result);
        Ok(())
    }

    /// Total cost, $/h, of the last solve: a local optimum.
    #[getter]
    fn objective(&self) -> PyResult<f64> {
        Ok(self.solved()?.objective)
    }

    /// Iterations of the last solve.
    #[getter]
    fn iterations(&self) -> PyResult<usize> {
        Ok(self.solved()?.iterations)
    }

    /// Largest constraint violation of the last solve, per unit.
    #[getter]
    fn violation(&self) -> PyResult<f64> {
        Ok(self.solved()?.violation)
    }

    /// What the conversion decided on the case's behalf.
    #[getter]
    fn notes(&self) -> Vec<String> {
        self.notes.clone()
    }

    /// `(bus number, bus index)` for every bus in the OPF, in index order.
    /// Isolated buses are not in it.
    fn nodes(&self) -> Vec<(u64, usize)> {
        self.bus_numbers.iter().copied().zip(0..).collect()
    }

    /// Bus voltage magnitudes, per unit, by bus index.
    fn voltage_mag(&self) -> PyResult<Vec<f64>> {
        Ok(self.solved()?.magnitudes.clone())
    }

    /// Bus voltage angles, radians, by bus index, with the reference bus at
    /// the case's `VA`.
    fn voltage_ang(&self) -> PyResult<Vec<f64>> {
        let offset = self.reference_angle;
        Ok(self.solved()?.angles.iter().map(|a| a + offset).collect())
    }

    /// `(gen row, P MW, Q MVAr)` for every online generator, the row 0-based
    /// in `mpc.gen`.
    fn dispatch(&self) -> PyResult<Vec<(usize, f64, f64)>> {
        let result = self.solved()?;
        Ok(result
            .generator_index
            .iter()
            .zip(&result.p_gen)
            .zip(&result.q_gen)
            .map(|((&row, &p), &q)| (row, p, q))
            .collect())
    }
}

/// Batched power flows on an NVIDIA GPU: a session for one
/// `CompiledModel`'s network. See `gridoxide::gpu::GpuBatchSolver`.
///
/// `GpuBatchSolver(model, capacity=1024, reuse_below=None, cpu_handoff=None,
/// chord_steps=0, chord_below=0.5, tol=1e-6, max_iter=20)`
/// takes what it needs from `model` once: its network,
/// and the voltages of its last `solve()`, which every scenario starts from
/// (`solve_batch`'s `start="last"`; the CPU's `"linear"`, a linear solve per
/// scenario, has no device counterpart). Later changes to the model do not
/// reach it; make a new session for them. The session keeps cuDSS's analysis
/// and the device buffers for `capacity` scenarios, so every solve after the
/// first costs no analysis; more scenarios than that are solved in chunks of
/// it.
///
/// Every scenario stops at its own convergence. `reuse_below` (for example
/// 0.1) keeps a scenario on its last factors while its mismatch falls more
/// than that factor per step: fewer factorizations, an end point anywhere
/// within the tolerance rather than the CPU's. `cpu_handoff` finishes the
/// last few active scenarios of each chunk on the CPU. Both are off by
/// default.
#[cfg(feature = "gpu")]
#[pyclass(unsendable)]
struct GpuBatchSolver {
    session: crate::gpu::GpuBatchSolver,
    opts: crate::gpu::BatchOptions,
    /// For the outages that split the network, which the device does not
    /// solve: the same start, on the CPU.
    template: Vec<Bus>,
    lines: Vec<Line>,
    transformers: Vec<Transformer>,
    shunts: Vec<ShuntAdm>,
    cpu: BatchSolver,
    /// What `set_scenarios` stored, for a `solve_batch()` called without
    /// scenarios.
    stored_scenarios: Vec<Scenario>,
    /// The last call's voltages, scenario after scenario, for `voltages()`.
    last_vm: Vec<f64>,
    last_va: Vec<f64>,
}

/// A read-only float64 array handed to Python without a copy: it owns the
/// Rust vector and exposes it through the buffer protocol, so
/// `numpy.frombuffer(buffer)` (or `memoryview(buffer)`) reads it in place.
/// What `dc_contingencies` and `GpuBatchSolver.voltages` return: a DC N-1 of
/// case9241pegase is 2.9 GB, which copying into `bytes` (zeroed, then filled)
/// took longer than computing.
#[pyclass(frozen, module = "gridoxide")]
struct Float64Buffer {
    data: Vec<f64>,
    /// The buffer's one dimension and stride, which `Py_buffer` points at.
    shape: [isize; 1],
    strides: [isize; 1],
}

impl Float64Buffer {
    fn new(data: Vec<f64>) -> Self {
        let shape = [data.len() as isize];
        Self {
            data,
            shape,
            strides: [8],
        }
    }
}

#[pymethods]
impl Float64Buffer {
    fn __len__(&self) -> usize {
        self.data.len()
    }

    /// # Safety
    ///
    /// Called by CPython with a valid `view`; the pointers it fills in point
    /// into this object, which the view keeps alive (`view.obj`), and the
    /// object is frozen, so they stay valid.
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut pyo3::ffi::Py_buffer,
        flags: std::os::raw::c_int,
    ) -> PyResult<()> {
        use pyo3::exceptions::PyBufferError;
        use pyo3::ffi;
        if view.is_null() {
            return Err(PyBufferError::new_err("null view"));
        }
        if flags & ffi::PyBUF_WRITABLE == ffi::PyBUF_WRITABLE {
            return Err(PyBufferError::new_err("the buffer is read-only"));
        }
        let this = slf.get();
        let (buf, len) = (this.data.as_ptr(), this.data.len());
        let (shape, strides) = (this.shape.as_ptr(), this.strides.as_ptr());
        // SAFETY: `view` is valid (checked non-null, from CPython); every
        // pointer stored points into `this`, kept alive by `obj`.
        unsafe {
            (*view).buf = buf as *mut std::os::raw::c_void;
            (*view).len = (len * 8) as isize;
            (*view).readonly = 1;
            (*view).itemsize = 8;
            (*view).format = if flags & ffi::PyBUF_FORMAT == ffi::PyBUF_FORMAT {
                c"d".as_ptr() as *mut std::os::raw::c_char
            } else {
                std::ptr::null_mut()
            };
            (*view).ndim = 1;
            (*view).shape = if flags & ffi::PyBUF_ND == ffi::PyBUF_ND {
                shape as *mut isize
            } else {
                std::ptr::null_mut()
            };
            (*view).strides = if flags & ffi::PyBUF_STRIDES == ffi::PyBUF_STRIDES {
                strides as *mut isize
            } else {
                std::ptr::null_mut()
            };
            (*view).suboffsets = std::ptr::null_mut();
            (*view).internal = std::ptr::null_mut();
            (*view).obj = slf.into_any().into_ptr();
        }
        Ok(())
    }

    unsafe fn __releasebuffer__(&self, _view: *mut pyo3::ffi::Py_buffer) {}
}

#[cfg(feature = "gpu")]
impl GpuBatchSolver {
    fn keep_voltages<'a>(&mut self, rows: impl Iterator<Item = (&'a [f64], &'a [f64])>) {
        self.last_vm.clear();
        self.last_va.clear();
        for (vm, va) in rows {
            self.last_vm.extend_from_slice(vm);
            self.last_va.extend_from_slice(va);
        }
    }
}

#[cfg(feature = "gpu")]
#[pymethods]
impl GpuBatchSolver {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (model, capacity=1024, reuse_below=None, cpu_handoff=None, chord_steps=0, chord_below=0.5, tol=1e-6, max_iter=20))]
    fn new(
        model: PyRef<'_, compiled::CompiledModel>,
        capacity: usize,
        reuse_below: Option<f64>,
        cpu_handoff: Option<usize>,
        chord_steps: usize,
        chord_below: f64,
        tol: f64,
        max_iter: usize,
    ) -> PyResult<Self> {
        let (template, _) = model.batch_start("last")?;
        let session = crate::gpu::GpuBatchSolver::with_branches(
            &template,
            &model.network.lines,
            &model.network.transformers,
            &model.network.shunts,
            capacity,
        )
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let opts = crate::gpu::BatchOptions {
            tol,
            max_iter,
            reuse_below,
            cpu_handoff,
            chord_steps,
            chord_below,
            ..crate::gpu::BatchOptions::default()
        };
        let mut cpu = BatchSolver::new(model.backend);
        cpu.set_start(BatchStart::Template);
        Ok(Self {
            session,
            opts,
            template,
            lines: model.network.lines.clone(),
            transformers: model.network.transformers.clone(),
            shunts: model.network.shunts.clone(),
            cpu,
            stored_scenarios: Vec::new(),
            last_vm: Vec::new(),
            last_va: Vec::new(),
        })
    }

    /// Scenarios per chunk.
    #[getter]
    fn capacity(&self) -> usize {
        self.session.capacity()
    }

    /// As `CompiledModel.solve_batch`, on the device: `scenarios` in its
    /// format, one `BatchResult` per scenario in order. `None` solves the
    /// scenarios `set_scenarios` stored, which keeps their conversion out of
    /// the call. A scenario that does not converge is reported, not raised.
    #[pyo3(signature = (scenarios=None))]
    fn solve_sweep(
        &mut self,
        scenarios: Option<Vec<Vec<(usize, f64, f64)>>>,
    ) -> PyResult<Vec<BatchResult>> {
        let given = scenarios.map(overrides_to_scenarios);
        let scenarios = given.as_deref().unwrap_or(&self.stored_scenarios);
        let report = self
            .session
            .solve_sweep(scenarios, &self.opts)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let results: Vec<BatchResult> = report
            .scenarios
            .into_iter()
            .map(|r| BatchResult {
                converged: r.outcome == crate::gpu::Outcome::Converged,
                // Mismatch evaluations, as the CPU counts them: one per step
                // and the one that ended the scenario.
                iterations: r.newton_steps + 1,
                max_mismatch: r.final_mismatch,
                voltage_mag: r.voltage_mag,
                voltage_ang: r.voltage_ang,
            })
            .collect();
        self.keep_voltages(
            results
                .iter()
                .map(|r| (r.voltage_mag.as_slice(), r.voltage_ang.as_slice())),
        );
        Ok(results)
    }

    /// The last `solve_sweep` or `solve_contingencies` call's voltages,
    /// `(voltage_mag, voltage_ang)`, every scenario's buses after the
    /// previous scenario's, as read-only float64 buffers (`Float64Buffer`;
    /// p.u. and radians): `numpy.frombuffer(vm).reshape(len(results), -1)` reads them
    /// without a copy. Reading a whole batch through each result's lists
    /// makes a Python float per bus and scenario, which on a large batch
    /// takes as long as the solve.
    fn voltages(&self) -> (Float64Buffer, Float64Buffer) {
        (
            Float64Buffer::new(self.last_vm.clone()),
            Float64Buffer::new(self.last_va.clone()),
        )
    }

    /// Stores scenarios, in `solve_batch`'s format, for later
    /// `solve_batch()` calls without them.
    fn set_scenarios(&mut self, scenarios: Vec<Vec<(usize, f64, f64)>>) {
        self.stored_scenarios = overrides_to_scenarios(scenarios);
    }

    /// A single power flow of `model` as it is now, on the device: its
    /// injections and setpoints, from the voltages of its last `solve()`
    /// (`start="last"`), the linear initial guess (`"linear"`, as `solve()`
    /// starts) or the flat start (`"flat"`, as `solve(init="flat")`). One
    /// `BatchResult`; the model is left unchanged.
    /// `model` must be the session's network with the same bus types, or
    /// `ValueError` is raised. Worth it only on large grids: one system is
    /// cuDSS's worst case. Make the session with `capacity=1` for it.
    #[pyo3(signature = (model, start="last"))]
    fn solve_single(
        &mut self,
        model: PyRef<'_, compiled::CompiledModel>,
        start: &str,
    ) -> PyResult<BatchResult> {
        let (mut buses, how) = if start == "flat" {
            (model.start.clone(), BatchStart::Template)
        } else {
            model.batch_start(start)?
        };
        if how == BatchStart::Linear {
            linear_initial_guess(&mut buses, &model.ybus);
        }
        let r = self
            .session
            .solve_single(&mut buses, &self.opts)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(BatchResult {
            converged: r.outcome == crate::gpu::Outcome::Converged,
            iterations: r.newton_steps + 1,
            max_mismatch: r.final_mismatch,
            voltage_mag: r.voltage_mag,
            voltage_ang: r.voltage_ang,
        })
    }

    /// As `CompiledModel.solve_contingencies`, on the device: one list of
    /// flat branch indices per contingency, one `ContingencyResult` per
    /// contingency in order. `status` is `"converged"`, `"max_iterations"` or
    /// `"diverged"` (a non-finite or exploding mismatch). A contingency that
    /// splits the network has another sparsity pattern than the batch's and
    /// is solved on the CPU, as `CompiledModel.solve_contingencies` solves
    /// it, with the CPU's statuses.
    fn solve_contingencies(
        &mut self,
        contingencies: Vec<Vec<usize>>,
    ) -> PyResult<Vec<ContingencyResult>> {
        use crate::gpu::Outcome;
        let scenarios: Vec<Scenario> = contingencies
            .into_iter()
            .map(|branch_outages| Scenario {
                bus_overrides: Vec::new(),
                branch_outages,
            })
            .collect();
        let report = self
            .session
            .solve_contingencies(&scenarios, &self.opts)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let splits: Vec<usize> = (0..scenarios.len())
            .filter(|&s| report.scenarios[s].outcome == Outcome::Splits)
            .collect();
        let split_scenarios: Vec<Scenario> = splits.iter().map(|&s| scenarios[s].clone()).collect();
        let mut on_cpu = self
            .cpu
            .solve_contingency_voltages(
                &self.template,
                &self.lines,
                &self.transformers,
                &self.shunts,
                &split_scenarios,
                self.opts.tol,
                self.opts.max_iter,
            )
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .into_iter();
        let results: Vec<ContingencyResult> = report
            .scenarios
            .into_iter()
            .map(|r| match r.outcome {
                Outcome::Splits => {
                    let r = on_cpu.next().expect("one CPU result per split");
                    ContingencyResult {
                        status: match r.stats.status {
                            SolveStatus::Converged => "converged",
                            SolveStatus::MaxIterationsReached => "max_iterations",
                            SolveStatus::Singular => "singular",
                        },
                        iterations: r.stats.iterations(),
                        voltage_mag: r.voltage_mag,
                        voltage_ang: r.voltage_ang,
                    }
                }
                outcome => ContingencyResult {
                    status: match outcome {
                        Outcome::Converged => "converged",
                        Outcome::NotConverged => "max_iterations",
                        _ => "diverged",
                    },
                    iterations: r.newton_steps + 1,
                    voltage_mag: r.voltage_mag,
                    voltage_ang: r.voltage_ang,
                },
            })
            .collect();
        self.keep_voltages(
            results
                .iter()
                .map(|r| (r.voltage_mag.as_slice(), r.voltage_ang.as_slice())),
        );
        Ok(results)
    }
}

/// DC N-1 and DC sweeps on an NVIDIA GPU: a session for one
/// `CompiledModel`'s DC network. See `gridoxide::gpu::GpuDcSolver`.
///
/// `GpuDcSolver(model, capacity=1024)` takes the model's DC network once:
/// its branches, DC options, reference buses and injections (shunt
/// conductance as load, as in the model's DC solve). Later
/// changes to the model do not reach it. The session keeps cuDSS's
/// factorization of the reduced susceptance matrix and the device buffers
/// for `capacity` outages at a time.
#[cfg(feature = "gpu")]
#[pyclass(unsendable)]
struct GpuDcSolver {
    session: crate::gpu::GpuDcSolver,
    buses: Vec<Bus>,
    /// Per bus, the shunt conductance `buses` takes as load , which a sweep's overrides keep.
    shunt_load: Vec<f64>,
    n_branches: usize,
    /// What `set_scenarios` stored, for `solve_sweep()`.
    stored_scenarios: Vec<crate::scenario::Scenario>,
}

/// The buses of `model`'s DC solve, and per bus the shunt conductance they
/// take as load.
#[cfg(feature = "gpu")]
fn dc_buses(model: &compiled::CompiledModel) -> (Vec<Bus>, Vec<f64>) {
    let mut buses = model.network.buses.clone();
    let mut shunt_load = vec![0.0; buses.len()];
    for s in &model.network.shunts {
        shunt_load[s.at] += s.y.re;
    }
    crate::linear::shunts_as_load(&mut buses, &model.network.shunts);
    (buses, shunt_load)
}

#[cfg(feature = "gpu")]
#[pymethods]
impl GpuDcSolver {
    #[new]
    #[pyo3(signature = (model, capacity=1024))]
    fn new(model: PyRef<'_, compiled::CompiledModel>, capacity: usize) -> PyResult<Self> {
        let (buses, shunt_load) = dc_buses(&model);
        let session = crate::gpu::GpuDcSolver::new(
            &model.network.buses,
            &model.network.lines,
            &model.network.transformers,
            model.dc_opts,
            capacity,
        )
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self {
            session,
            buses,
            shunt_load,
            n_branches: model.network.lines.len() + model.network.transformers.len(),
            stored_scenarios: Vec::new(),
        })
    }

    /// Outages per chunk.
    #[getter]
    fn capacity(&self) -> usize {
        self.session.capacity()
    }

    /// The base case's DC power flow (on the CPU), then every single-branch
    /// outage of `branches` on the device: `(angles, flows, solved)` as
    /// `CompiledModel.dc_contingencies` returns them, read-only float64
    /// buffers of every outage's bus angles (radians) and from-end branch
    /// flows (per unit), one outage after another, and per outage whether it
    /// has a post-outage state (a radial branch has none; its rows are NaN).
    fn solve_contingencies(
        &mut self,
        branches: Vec<usize>,
    ) -> PyResult<(Float64Buffer, Float64Buffer, Vec<bool>)> {
        if let Some(&b) = branches.iter().find(|&&b| b >= self.n_branches) {
            return Err(PyValueError::new_err(format!(
                "branch {b} is out of range (0..{})",
                self.n_branches
            )));
        }
        let out = self
            .session
            .solve_contingencies(&self.buses, &branches)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok((
            Float64Buffer::new(out.angles),
            Float64Buffer::new(out.flows),
            out.solved,
        ))
    }

    /// A single DC power flow of `model` as it is now, which must be the
    /// session's network, its reduced solve on the device:
    /// `(voltage_ang, branch_flow_p, slack_pickup)`,
    /// as `solve(method="dc")` then `voltage_ang()`, `branch_flow_p()` and
    /// `dc_slack_pickup()` give them (pickups without their bus lists).
    /// Raises `RuntimeError` if an island's matrix is singular, as
    /// `solve(method="dc")` does.
    fn solve_single(
        &mut self,
        model: PyRef<'_, compiled::CompiledModel>,
    ) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let (mut buses, _) = dc_buses(&model);
        if buses.len() != self.buses.len() {
            return Err(PyValueError::new_err(format!(
                "the model has {} buses, the session {}",
                buses.len(),
                self.buses.len()
            )));
        }
        let solution = self
            .session
            .solve_single(&mut buses)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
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
        Ok((
            buses.iter().map(|b| b.voltage_ang).collect(),
            solution.branch_p,
            solution.islands.iter().map(|i| i.slack_pickup).collect(),
        ))
    }

    /// The base case's DC power flow (on the CPU), then every scenario of
    /// `scenarios` on the device, in `solve_batch`'s format: per scenario,
    /// `(bus, p, q)` overrides of the model's injections; `q` is ignored.
    /// Returns `(angles, flows, slack_pickup)`, read-only float64 buffers of
    /// every scenario's bus angles (radians), from-end branch flows and
    /// per-island reference pickups (per unit, islands in `dc_slack_pickup`'s
    /// order), one scenario after another.
    ///
    /// The session factored its matrix once, so a sweep is one multi-column
    /// solve per `capacity` scenarios. A DC solve cannot fail per scenario;
    /// a bus out of range raises `ValueError`.
    #[pyo3(signature = (scenarios=None))]
    fn solve_sweep(
        &mut self,
        scenarios: Option<Vec<Vec<(usize, f64, f64)>>>,
    ) -> PyResult<(Float64Buffer, Float64Buffer, Float64Buffer)> {
        let mut scenarios = match scenarios {
            Some(given) => overrides_to_scenarios(given),
            None => self.stored_scenarios.clone(),
        };
        for (s, sc) in scenarios.iter_mut().enumerate() {
            for ov in &mut sc.bus_overrides {
                let Some(load) = self.shunt_load.get(ov.bus) else {
                    return Err(PyValueError::new_err(format!(
                        "scenario {s} overrides bus {}, but there are {} buses",
                        ov.bus,
                        self.buses.len()
                    )));
                };
                ov.p_spec = ov.p_spec.map(|p| p - load);
            }
        }
        let out = self
            .session
            .solve_sweep(&self.buses, &scenarios)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok((
            Float64Buffer::new(out.angles),
            Float64Buffer::new(out.flows),
            Float64Buffer::new(out.slack_pickup),
        ))
    }

    /// Stores `scenarios`, `solve_sweep`'s format, for `solve_sweep()`,
    /// which keeps their conversion out of what a benchmark times.
    fn set_scenarios(&mut self, scenarios: Vec<Vec<(usize, f64, f64)>>) {
        self.stored_scenarios = overrides_to_scenarios(scenarios);
    }
}

/// The result of `security_analysis`.
#[cfg(feature = "cgmes")]
#[pyclass(name = "SecurityAnalysis")]
struct PySecurityAnalysis {
    inner: crate::security_analysis::SecurityAnalysis,
}

#[cfg(feature = "cgmes")]
#[pymethods]
impl PySecurityAnalysis {
    /// Contingencies solved.
    #[getter]
    fn solved(&self) -> usize {
        self.inner.solved
    }

    /// The contingencies that did not converge, by mRID.
    #[getter]
    fn stalled(&self) -> Vec<String> {
        self.inner.stalled.clone()
    }

    /// The contingencies naming equipment the model lacks, by mRID.
    #[getter]
    fn absent(&self) -> Vec<String> {
        self.inner.absent.clone()
    }

    #[getter]
    fn scenario_time(&self) -> String {
        self.inner.scenario_time.clone()
    }

    /// The contingency datasets' identifiers, which the SAR requires.
    #[getter]
    fn requires(&self) -> Vec<String> {
        self.inner.requires.clone()
    }

    /// The base case's flow at each terminal, by mRID: `(p, q, i)` in MW, Mvar and A.
    fn base_flows(&self) -> std::collections::HashMap<String, (f64, f64, f64)> {
        self.inner
            .base
            .iter()
            .map(|(mrid, flow)| (mrid.clone(), (flow.p_mw, flow.q_mvar, flow.amps)))
            .collect()
    }

    /// At each terminal with a limit, its highest flow after any one contingency, by mRID:
    /// `(contingency, p, q, i)` in MW, Mvar and A.
    fn worst_flows(&self) -> std::collections::HashMap<String, (String, f64, f64, f64)> {
        self.inner
            .worst
            .iter()
            .map(|(mrid, w)| {
                let f = w.flow;
                (
                    mrid.clone(),
                    (w.contingency.clone(), f.p_mw, f.q_mvar, f.amps),
                )
            })
            .collect()
    }

    /// Each violated limit in each state, as a dict: `contingency` (`None` in the base case),
    /// `terminal`, `limit`, `limit_a`, `percent`, `p`, `q`, `i`.
    fn violations(&self, py: Python<'_>) -> PyResult<Vec<Py<pyo3::types::PyDict>>> {
        self.inner
            .violations
            .iter()
            .map(|v| {
                let d = pyo3::types::PyDict::new(py);
                d.set_item("contingency", v.contingency.as_deref())?;
                d.set_item("terminal", &v.terminal)?;
                d.set_item("limit", &v.limit.mrid)?;
                d.set_item("limit_a", v.limit.amps)?;
                d.set_item("percent", v.percent())?;
                d.set_item("p", v.flow.p_mw)?;
                d.set_item("q", v.flow.q_mvar)?;
                d.set_item("i", v.flow.amps)?;
                Ok(d.unbind())
            })
            .collect()
    }

    /// Where capability sharing moved a machine past a limit: `(contingency, machine, MW, limit)`.
    fn past_limits(&self) -> Vec<(Option<String>, String, f64, f64)> {
        self.inner
            .past_limits
            .iter()
            .map(|p| (p.contingency.clone(), p.machine.clone(), p.mw, p.limit))
            .collect()
    }

    /// The analysis as a dataset of the `SecurityAnalysisResult` profile, as text.
    #[pyo3(signature = (publisher, is_version_of, rights_holder, generated_at, title, description))]
    fn to_sar(
        &self,
        publisher: String,
        is_version_of: String,
        rights_holder: String,
        generated_at: String,
        title: String,
        description: String,
    ) -> PyResult<String> {
        self.inner
            .to_sar(&crate::security_analysis::SarHeader {
                title,
                description,
                publisher,
                is_version_of,
                rights_holder,
                generated_at,
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
}

/// Solves a CGMES model's base case and each contingency of its CO files, and holds each
/// terminal's current against its limits. `sharing` is who takes the imbalance: `"capability"`
/// (the machines by `maxOperatingP`), `"reference"` or `"equal"`. `topology` is where the buses
/// come from: `"tp"`, the TP's `TopologicalNode`s, or `"switches"`, the switches as the SSH sets
/// them.
#[cfg(feature = "cgmes")]
#[pyfunction]
#[pyo3(signature = (paths, contingency_paths, sharing="capability", enforce_q_limits=false, topology="tp"))]
fn security_analysis(
    paths: Vec<String>,
    contingency_paths: Vec<String>,
    sharing: &str,
    enforce_q_limits: bool,
    topology: &str,
) -> PyResult<PySecurityAnalysis> {
    let topology = match topology {
        "tp" => crate::cgmes::CgmesTopologyMode::BusBranchFromTp,
        "switches" => crate::cgmes::CgmesTopologyMode::NodeBreakerFromEq,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown topology '{other}', expected 'tp' or 'switches'"
            )));
        }
    };
    let decode = |paths: &[String]| {
        let refs: Vec<&std::path::Path> = paths.iter().map(std::path::Path::new).collect();
        load_profiles(&refs)
            .map_err(|e| PyRuntimeError::new_err(format!("decoding CGMES profiles: {e}")))
    };
    let mut grid = decode(&paths)?;
    let contingencies = decode(&contingency_paths)?;
    let options = crate::security_analysis::SecurityOptions {
        sharing: sharing.parse().map_err(PyValueError::new_err)?,
        enforce_q_limits,
        topology,
        ..Default::default()
    };
    Ok(PySecurityAnalysis {
        inner: crate::security_analysis::run(&mut grid, &contingencies, &options)
            .map_err(PyRuntimeError::new_err)?,
    })
}

#[pymodule]
fn _gridoxide(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<model::PyModel>()?;
    m.add_class::<model::PyTable>()?;
    m.add_class::<model::PyElement>()?;
    m.add_class::<model::PyPowerFlow>()?;
    #[cfg(feature = "opf")]
    m.add_class::<model::PyOptimalPowerFlow>()?;
    m.add_class::<compiled::CompiledModel>()?;
    #[cfg(feature = "cgmes")]
    {
        m.add_class::<PySecurityAnalysis>()?;
        m.add_function(wrap_pyfunction!(security_analysis, m)?)?;
    }
    m.add_class::<BatchResult>()?;
    m.add_class::<ContingencyResult>()?;
    m.add_class::<Float64Buffer>()?;
    #[cfg(feature = "gpu")]
    m.add_class::<GpuBatchSolver>()?;
    #[cfg(feature = "gpu")]
    m.add_class::<GpuDcSolver>()?;
    m.add_class::<StateEstimationModel>()?;
    m.add_class::<SeBatchOutcome>()?;
    m.add_class::<ShortCircuitResult>()?;
    m.add_class::<ShortCircuitNode>()?;
    m.add_class::<ShortCircuitFault>()?;
    m.add_class::<ShortCircuitSource>()?;
    m.add_class::<ShortCircuitBranch>()?;
    m.add_class::<ShortCircuitShunt>()?;
    m.add_function(wrap_pyfunction!(short_circuit, m)?)?;
    m.add_class::<ContinuationCurve>()?;
    m.add_class::<ContinuationEvent>()?;
    m.add_function(wrap_pyfunction!(continuation, m)?)?;
    m.add_class::<AcSensitivityModel>()?;
    m.add_class::<SensitivityColumn>()?;
    m.add_class::<SensitivityRow>()?;

    // Only present when the optimization layer was built in — see the `opf`
    // feature. `hasattr(gridoxide, "dc_opf")` is the check a caller makes.
    // Only present when the RMS dynamics layer was built in — see the
    // `dynamics` feature. `hasattr(gridoxide, "dynamics")` is the check.
    #[cfg(feature = "dynamics")]
    {
        m.add_class::<DynamicsResult>()?;
        m.add_class::<DynamicsMode>()?;
        m.add_class::<SmallSignalResult>()?;
        m.add_class::<ModeSensitivity>()?;
        m.add_function(wrap_pyfunction!(dynamics, m)?)?;
        m.add_function(wrap_pyfunction!(small_signal, m)?)?;
    }
    #[cfg(feature = "opf")]
    {
        m.add_class::<DcOpfResult>()?;
        m.add_class::<DcOpfBinding>()?;
        m.add_class::<AcOpfResult>()?;
        m.add_class::<OptimalPowerFlowModel>()?;
        m.add_function(wrap_pyfunction!(dc_opf, m)?)?;
        m.add_function(wrap_pyfunction!(ac_opf, m)?)?;
    }
    Ok(())
}
