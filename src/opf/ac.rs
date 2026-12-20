//! AC optimal power flow.
//!
//! The real problem, of which [`dc`](super::dc) is the linearization: least-cost
//! dispatch against the *full* power flow equations, with reactive power,
//! voltage magnitudes and losses all present.
//!
//! # What changes from DC
//!
//! Everything that made DC-OPF a convex QP goes away. The balance equations
//! are trigonometric rather than linear, so the feasible set is curved and
//! generally nonconvex; a solution is therefore a **local** optimum satisfying
//! the first-order conditions, not a proven global one. That is not a
//! limitation of this implementation — it is the state of the art, and it is
//! what every published AC-OPF objective means.
//!
//! In exchange, two control families DC cannot express arrive: generator
//! reactive power, and bus voltage magnitude.
//!
//! # Variables
//!
//! \\[ x = [\;\theta_0 \dots \theta_{n-1},\;
//!          |V|_0 \dots |V|_{n-1},\;
//!          P_{g_0} \dots,\; Q_{g_0} \dots\;] \\]
//!
//! Generator outputs are variables in their own right rather than being
//! eliminated into the balance equations. That costs \\(2G\\) unknowns and buys
//! two things: a generator's box constraint becomes a simple variable bound,
//! and several generators can sit on one bus without the model having to
//! decide how to split their output — which the optimizer is precisely there
//! to decide.
//!
//! # Constraints
//!
//! - **Power balance** at every bus, both `P` and `Q`: an equality per bus per
//!   quantity, \\(2n\\) rows. These are the power flow equations.
//! - **Branch apparent-power limits**, two per rated branch (one per
//!   terminal), written \\(P^2 + Q^2 \le \text{rate}^2\\). Squared, so that no
//!   square root — whose derivative is undefined at zero flow — ever enters
//!   the model. Where a rating is a current ([`EndLimit`]), it is
//!   \\(P^2 + Q^2 \le (I\,|V|)^2\\) with the end's own voltage.
//! - **Voltage magnitudes** and **generator boxes** as variable bounds, which
//!   the interior-point method handles directly through its barrier rather
//!   than as constraint rows.
//! - **The reference angle**, pinned by equal bounds.
//! - **Angle-difference limits**, \\(\theta_{min} \le \theta_f - \theta_t \le
//!   \theta_{max}\\) per limited branch: linear rows, so a constant Jacobian
//!   and nothing in the Hessian. MATPOWER's `ANGMIN`/`ANGMAX`.
//!
//! # Where the derivatives come from
//!
//! From one kernel, a branch terminal's flow
//!
//! \\[ P_{ft} = |V_f|^2 g_{self} + |V_f||V_t| (g_{mut}\cos\theta_{ft}
//!     + b_{mut}\sin\theta_{ft}) \\]
//!
//! and its `Q`, with their first and second derivatives in the four
//! variables they touch. A terminal flow is **a bus injection with exactly
//! one neighbour**, and a bus injection is the sum of its terminals' flows
//! plus its shunt's, so the balance rows (in either formulation), the
//! branch limits and the flow definitions all come from it. The evaluation
//! goes element by element over flat arrays (`ac_kernels.rs`), each element
//! writing its own entries: the shape a GPU kernel needs. It equals the
//! Y-bus formulas of [`injection_hessian`](crate::analysis::injection_hessian) to
//! rounding (`opf_ac_test.rs` holds it to them).

use std::collections::HashMap;

use num_complex::Complex;

use crate::network::branch_flow::{BranchParams, Terminal, branch_params};

#[path = "ac_kernels.rs"]
mod kernels;
use crate::network::YBusSparse;
use crate::network::{Bus, BusType, Line, Transformer};
use crate::opf::model::CostCurve;
use crate::opf::nlp::{NlpOptions, NlpSolution, NonlinearProblem};
use crate::opf::{OpfError, OptStatus};

/// A generator, resolved onto a bus, in per-unit.
#[derive(Clone, Debug)]
pub struct AcGenerator {
    pub index: usize,
    pub bus: usize,
    pub p_min: f64,
    pub p_max: f64,
    pub q_min: f64,
    pub q_max: f64,
    pub cost: Option<CostCurve>,
}

/// Everything AC-OPF needs, per-unit on [`base_mva`](Self::base_mva).
#[derive(Clone, Debug)]
pub struct AcOpfNetwork {
    pub n_buses: usize,
    pub reference: usize,
    pub lines: Vec<Line>,
    pub transformers: Vec<Transformer>,
    pub generators: Vec<AcGenerator>,
    /// Per-bus constant-power demand, per-unit.
    pub p_load: Vec<f64>,
    pub q_load: Vec<f64>,
    pub v_min: Vec<f64>,
    pub v_max: Vec<f64>,
    /// Flat branch index → rating in per-unit; absent or `None` is unlimited.
    pub limits: HashMap<usize, Option<f64>>,
    /// Ratings of single branch ends, beside [`limits`](Self::limits), which
    /// rate both ends of a branch alike and as apparent power.
    pub end_limits: Vec<EndLimit>,
    /// Bus shunt admittances, per-unit, stamped onto the Y-bus diagonal.
    pub shunts: Vec<(usize, Complex<f64>)>,
    pub base_mva: f64,
    /// Initial voltage magnitude. `None` starts flat at 1.0.
    pub v_start: Option<f64>,
    /// Bounds on the angle difference across a branch, enforced whatever
    /// [`AcOpfOptions::enforce_limits`] says: that switch is about apparent
    /// power.
    pub angle_limits: Vec<AngleLimit>,
}

/// What a branch end's rating bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RatedQuantity {
    /// The apparent power, whatever the voltage: \\(P^2 + Q^2 \le r^2\\).
    ApparentPower,
    /// The current, as CGMES rates a branch: \\(P^2 + Q^2 \le (r\,|V|)^2\\).
    /// In per-unit the two ratings are one number, and the same limit where
    /// the end's voltage is 1.
    Current,
}

/// The rating of one branch end, per-unit.
#[derive(Clone, Copy, Debug)]
pub struct EndLimit {
    /// Flat branch index.
    pub branch: usize,
    pub terminal: Terminal,
    pub rate: f64,
    pub quantity: RatedQuantity,
}

/// `min ≤ θ_from − θ_to ≤ max`, radians; either side may be infinite.
#[derive(Clone, Copy, Debug)]
pub struct AngleLimit {
    pub from: usize,
    pub to: usize,
    pub min: f64,
    pub max: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct AcOpfOptions {
    /// Bounds applied to every bus magnitude when the network carries none.
    pub default_v_min: f64,
    pub default_v_max: f64,
    /// Whether branch ratings are enforced at all. Turning them
    /// off is the cleanest way to tell a *binding limit* apart from an
    /// infeasible network when a case will not solve.
    pub enforce_limits: bool,
    /// Where every solve starts; see [`AcOpfStart`].
    pub start: AcOpfStart,
    /// How branch flows enter the model; see [`AcOpfFormulation`].
    pub formulation: AcOpfFormulation,
    pub nlp: NlpOptions,
}

/// How the AC-OPF writes branch flows. Both describe the same problem (same
/// feasible set in the voltages and dispatch, same optimum); they differ in
/// what the solver sees.
///
/// - [`BusInjection`](Self::BusInjection): the flows are expressions of the
///   voltages. The balances are the Y-bus injections, and a thermal limit
///   is \\(P(V)^2 + Q(V)^2 \\le \\text{rate}^2\\). The smallest model.
/// - [`BranchFlow`](Self::BranchFlow): `p`, `q` at both ends of every branch
///   are variables of their own (bounded by ±rate where rated), tied to the
///   voltages by four equality rows per branch; the balances sum them, and
///   a thermal limit is \\(p^2 + q^2 \\le \\text{rate}^2\\) on them. PowerModels'
///   `ACPPowerModel` and ExaModelsPower's polar model write it so.
///
/// Why both: from a flat start the flows are 0 and the voltages flat, which
/// the branch-flow model lets be inconsistent for a while, as it lets the
/// balances be; the bus-injection model ties every flow and limit to every
/// voltage step from the first iteration. On case13659_pegase from flat,
/// PowerModels (67 iterations) and ExaModelsPower (62) solve the branch-flow
/// model, and IPOPT fails on the bus-injection one, as JuliaGrid's does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AcOpfFormulation {
    #[default]
    BusInjection,
    BranchFlow,
}

impl Default for AcOpfOptions {
    fn default() -> Self {
        Self {
            default_v_min: 0.9,
            default_v_max: 1.1,
            enforce_limits: true,
            start: AcOpfStart::default(),
            formulation: AcOpfFormulation::default(),
            nlp: NlpOptions::default(),
        }
    }
}

/// The starting point of a solve. Both start every bus at
/// [`AcOpfNetwork::v_start`] (1 p.u. unless set), clamped into its limits,
/// and zero angle, and every generator's reactive output at the middle of its
/// range; they differ in active output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AcOpfStart {
    /// Demand plus 5%, spread over the generators in proportion to their
    /// ranges above `max(p_min, 0)`. See `initial_point` for why.
    #[default]
    Proportional,
    /// Every generator at the middle of its active-power range: MATPOWER's
    /// and PowerModels' flat start, for comparing solvers from one point.
    Flat,
}

/// One enforced branch limit.
type LimitRow = EndLimit;

/// The AC-OPF as a [`NonlinearProblem`].
pub struct AcOpf {
    network: AcOpfNetwork,
    options: AcOpfOptions,
    params: Vec<BranchParams>,
    limit_rows: Vec<LimitRow>,
    n_vars: usize,
    theta: usize,
    vm: usize,
    pg: usize,
    qg: usize,
    /// Generator index → its epigraph column, for those that have one. No
    /// block-start field beside it: unlike `theta`/`vm`/`pg`/`qg`, nothing
    /// indexes this block positionally, because a generator without a
    /// piecewise cost has no column in it at all.
    cost_col: Vec<Option<usize>>,
    /// `(epigraph column, generator column, slope, intercept)` per segment,
    /// one constraint row each.
    cost_rows: Vec<(usize, usize, f64, f64)>,
    /// [`AcOpfFormulation::BranchFlow`]: the first flow column (`p_f, q_f,
    /// p_t, q_t` per branch, in `params` order) and the first flow-definition
    /// row (four per branch, after every other row).
    flow: Option<(usize, usize)>,
    /// The constraints, Jacobian and Hessian, evaluated element by element.
    kernels: kernels::AcKernels,
    /// The same kernels on the GPU, once [`evaluate_on_device`]
    /// (`AcOpf::evaluate_on_device`) has made them; then the model's
    /// evaluations run there.
    #[cfg(feature = "gpu")]
    device: Option<DeviceEvaluation>,
}

/// The model on the device, and the patterns its values fill.
#[cfg(feature = "gpu")]
struct DeviceEvaluation {
    model: std::sync::Mutex<gridoxide_gpu::ac::DeviceAcModel>,
    jacobian: Vec<(usize, usize)>,
    hessian: Vec<(usize, usize)>,
}

/// `(row, column)` beside each value, in parallel: the triplets the CPU's
/// evaluation returns.
#[cfg(feature = "gpu")]
fn triplets(pattern: &[(usize, usize)], values: Vec<f64>) -> Vec<(usize, usize, f64)> {
    use rayon::prelude::*;
    pattern
        .par_iter()
        .zip(values)
        .with_min_len(4096)
        .map(|(&(r, c), v)| (r, c, v))
        .collect()
}

impl AcOpf {
    pub fn build(network: AcOpfNetwork, options: AcOpfOptions) -> Result<Self, OpfError> {
        let n = network.n_buses;
        let g = network.generators.len();
        let params = branch_params(&network.lines, &network.transformers);

        let mut limit_rows = Vec::new();
        if options.enforce_limits {
            for (flat, rate) in network.limits.iter() {
                let Some(rate) = rate else { continue };
                if *flat >= params.len() {
                    continue;
                }
                for terminal in [Terminal::From, Terminal::To] {
                    limit_rows.push(LimitRow {
                        branch: *flat,
                        terminal,
                        rate: *rate,
                        quantity: RatedQuantity::ApparentPower,
                    });
                }
            }
            limit_rows.extend(
                network
                    .end_limits
                    .iter()
                    .filter(|l| l.branch < params.len()),
            );
            limit_rows.sort_by_key(|l| (l.branch, matches!(l.terminal, Terminal::To)));
        }

        // **Piecewise-linear costs enter through an epigraph**, exactly as in
        // `dc`: `min f(p)` becomes `min z` subject to `z ≥ (segment i)(p)`.
        //
        // Here it buys something DC does not need. `CostCurve::evaluate` and
        // `marginal` handle a piecewise curve correctly, so feeding it to the
        // objective directly gives the right *values* — but the objective is
        // then only C⁰, and a Newton method assumes C². The gradient jumps at
        // every breakpoint, and an optimum very often sits exactly on one,
        // since a breakpoint is where marginal cost changes. The epigraph
        // makes the objective linear in `z` and pushes the kinks into
        // constraints, which the solver handles exactly.
        let mut cost_col = vec![None; g];
        let mut cost_rows = Vec::new();
        let mut n_cost = 0;
        for (k, unit) in network.generators.iter().enumerate() {
            if let Some(CostCurve::PiecewiseLinear { points }) = &unit.cost {
                if !unit.cost.as_ref().is_some_and(|c| c.is_convex()) {
                    return Err(OpfError::Backend(format!(
                        "generator {} has a non-convex piecewise-linear cost; its epigraph \
                         describes the convex envelope instead, which charges less than the \
                         curve does",
                        unit.index
                    )));
                }
                let column = 2 * n + 2 * g + n_cost;
                cost_col[k] = Some(column);
                n_cost += 1;
                for pair in points.windows(2) {
                    let ((p0, c0), (p1, c1)) = (pair[0], pair[1]);
                    if p1 == p0 {
                        continue;
                    }
                    let slope = (c1 - c0) / (p1 - p0);
                    cost_rows.push((column, 2 * n + k, slope, c0 - slope * p0));
                }
            }
        }

        let mut shunt = vec![Complex::new(0.0, 0.0); n];
        for &(at, y) in &network.shunts {
            shunt[at] += y;
        }
        let base_vars = 2 * n + 2 * g + n_cost;
        let base_rows = 2 * n + limit_rows.len() + network.angle_limits.len() + cost_rows.len();
        let flow =
            (options.formulation == AcOpfFormulation::BranchFlow).then_some((base_vars, base_rows));
        let flow_size = if flow.is_some() { 4 * params.len() } else { 0 };
        let n_vars = base_vars + flow_size;
        let kernels = kernels::AcKernels::new(
            &params,
            kernels::Layout {
                n,
                theta: 0,
                vm: n,
                pg: 2 * n,
                qg: 2 * n + g,
                shunt,
                p_load: network.p_load.clone(),
                q_load: network.q_load.clone(),
                gen_bus: network.generators.iter().map(|u| u.bus).collect(),
                quadratic: network
                    .generators
                    .iter()
                    .enumerate()
                    .filter_map(|(k, unit)| match &unit.cost {
                        Some(CostCurve::Polynomial { coefficients }) if coefficients.len() > 2 => {
                            Some((2 * n + k, 2.0 * coefficients[2]))
                        }
                        _ => None,
                    })
                    .collect(),
                limits: limit_rows
                    .iter()
                    .map(|l| (l.branch, l.terminal == Terminal::From))
                    .collect(),
                current: limit_rows
                    .iter()
                    .enumerate()
                    .filter(|(_, l)| l.quantity == RatedQuantity::Current)
                    .map(|(r, l)| (r, l.rate * l.rate))
                    .collect(),
                angle: network
                    .angle_limits
                    .iter()
                    .map(|a| (a.from, a.to))
                    .collect(),
                cost: cost_rows.iter().map(|&(e, c, s, _)| (e, c, s)).collect(),
                flow,
                n_vars,
                n_rows: base_rows + flow_size,
            },
        );

        Ok(Self {
            options,
            params,
            limit_rows,
            flow,
            kernels,
            #[cfg(feature = "gpu")]
            device: None,
            n_vars,
            theta: 0,
            vm: n,
            pg: 2 * n,
            qg: 2 * n + g,
            cost_col,
            cost_rows,
            network,
        })
    }

    pub fn network(&self) -> &AcOpfNetwork {
        &self.network
    }

    /// Changes where later solves start; the model is otherwise unchanged.
    pub fn set_start(&mut self, start: AcOpfStart) {
        self.options.start = start;
    }

    /// Whether any enforced rating is a current ([`RatedQuantity::Current`]).
    pub fn has_current_limits(&self) -> bool {
        self.limit_rows
            .iter()
            .any(|l| l.quantity == RatedQuantity::Current)
    }

    /// The bus vector at a given state, for tests that want to re-derive the
    /// power flow independently of the solver's own residual.
    #[doc(hidden)]
    pub fn buses_for_test(&self, angles: &[f64], magnitudes: &[f64]) -> Vec<Bus> {
        (0..self.network.n_buses)
            .map(|i| Bus {
                idx: i,
                bus_type: if i == self.network.reference {
                    BusType::Slack
                } else {
                    BusType::PQ
                },
                voltage_mag: magnitudes[i],
                voltage_ang: angles[i],
                p_spec: 0.0,
                q_spec: 0.0,
                q_min: f64::NEG_INFINITY,
                q_max: f64::INFINITY,
                u_rated: 1.0,
                zip_terms: Vec::new(),
            })
            .collect()
    }

    /// The assembled Y-bus, shunts included. The model itself has none: it
    /// evaluates by element (`ac_kernels`), and tests compare against this.
    #[doc(hidden)]
    pub fn ybus_for_test(&self) -> YBusSparse {
        let network = &self.network;
        let mut builder =
            crate::network::build_ybus(network.n_buses, &network.lines, &network.transformers);
        for &(at, y) in &network.shunts {
            builder.add(at, at, y);
        }
        builder.finish()
    }

    /// The model's constraints, Jacobian and Lagrangian Hessian on the GPU:
    /// the same kernels as this model's own, one thread per element. The
    /// values come in the order of this model's triplets
    /// ([`NonlinearProblem::jacobian`], `lagrangian_hessian`).
    ///
    /// The device has no kernel for a current rating: check
    /// [`has_current_limits`](Self::has_current_limits) first. A model with
    /// one panics here.
    #[cfg(feature = "gpu")]
    pub fn device_model(
        &self,
    ) -> Result<gridoxide_gpu::ac::DeviceAcModel, gridoxide_gpu::LinearError> {
        assert!(
            !self.has_current_limits(),
            "current ratings are evaluated on the CPU only"
        );
        gridoxide_gpu::ac::DeviceAcModel::new(&self.kernels.device_data(self.n_vars))
    }

    /// Evaluates the model's constraints, Jacobian and Lagrangian Hessian on
    /// the GPU from now on ([`device_model`](Self::device_model)): the
    /// interior point then gets the same triplets, to rounding (the device's
    /// sines and cosines round differently), at a fraction of the host's
    /// time (case24464_goc: the Hessian 14.4 -> 0.5 ms, with the copies).
    /// Pair it with a GPU KKT solver, `gridoxide::gpu::cudss_ldlt_solver`.
    #[cfg(feature = "gpu")]
    pub fn evaluate_on_device(&mut self) -> Result<(), gridoxide_gpu::LinearError> {
        let model = self.device_model()?;
        self.device = Some(DeviceEvaluation {
            model: std::sync::Mutex::new(model),
            jacobian: self.kernels.jacobian_pattern(),
            hessian: self.kernels.hessian_pattern(),
        });
        Ok(())
    }

    /// Solves, and interprets the result in physical units.
    pub fn solve(&self) -> Result<AcOpfResult, OpfError> {
        let solution = crate::opf::nlp::solve(self, &self.options.nlp)?;
        Ok(self.interpret(&solution))
    }

    pub fn interpret(&self, solution: &NlpSolution) -> AcOpfResult {
        let n = self.network.n_buses;
        let g = self.network.generators.len();
        let base = self.network.base_mva;
        let x = &solution.x;

        let angles: Vec<f64> = (0..n).map(|i| x[self.theta + i]).collect();
        let magnitudes: Vec<f64> = (0..n).map(|i| x[self.vm + i]).collect();
        let p_gen: Vec<f64> = (0..g).map(|k| x[self.pg + k] * base).collect();
        let q_gen: Vec<f64> = (0..g).map(|k| x[self.qg + k] * base).collect();

        let v: Vec<Complex<f64>> = (0..n)
            .map(|i| Complex::from_polar(magnitudes[i], angles[i]))
            .collect();
        let mut flows = Vec::with_capacity(self.params.len());
        let mut flows_to = Vec::with_capacity(self.params.len());
        for branch in &self.params {
            let at = |terminal| {
                let (p, q) = crate::network::branch_flow::terminal_flow(branch, terminal, &v);
                (p * base, q * base)
            };
            flows.push(at(Terminal::From));
            flows_to.push(at(Terminal::To));
        }

        // The row is `P² + Q² − (r|V|)² ≤ 0` or `P² + Q² ≤ r²`, so raising the
        // rating by dr relaxes it by `2r|V|²dr` or `2r·dr`, and an upper bound
        // that holds has `y ≤ 0` under `L = f − yᵀc`: cost falls by `−y` times
        // that.
        let ratings = self
            .limit_rows
            .iter()
            .enumerate()
            .map(|(r, limit)| {
                let branch = &self.params[limit.branch];
                let (near, (p, q)) = match limit.terminal {
                    Terminal::From => (branch.from, flows[limit.branch]),
                    Terminal::To => (branch.to, flows_to[limit.branch]),
                };
                let volts = match limit.quantity {
                    RatedQuantity::ApparentPower => 1.0,
                    RatedQuantity::Current => magnitudes[near],
                };
                let dual = solution.y.get(2 * n + r).copied().unwrap_or(0.0);
                EndLoading {
                    branch: limit.branch,
                    terminal: limit.terminal,
                    loading: p.hypot(q) / (limit.rate * volts * base),
                    price: (-dual).max(0.0) * 2.0 * limit.rate * volts * volts / base,
                }
            })
            .collect();

        // **The price sign.** The balance row is written
        //
        //     c_i = P_inj(θ,|V|) + P_load − Σ P_g = 0
        //
        // so raising demand by δ shifts the row by −δ, and with the
        // Lagrangian written `L = f − yᵀc` the multiplier is ∂f/∂c. One more
        // MW of demand therefore costs **−y**, not `y`.
        //
        // Worth the arithmetic rather than a guess: the unnegated version
        // produced prices of exactly the right magnitude with the wrong sign
        // on every bus of every case — the failure mode `dc`'s module docs
        // warn about, plausible everywhere and wrong everywhere.
        // `opf_ac_test.rs` pins it against a numerical ∂cost/∂load rather than
        // against this reasoning.
        let lmp_p: Vec<f64> = (0..n).map(|i| -solution.y[i] / base).collect();
        let lmp_q: Vec<f64> = (0..n).map(|i| -solution.y[n + i] / base).collect();

        AcOpfResult {
            status: solution.status,
            objective: solution.objective,
            angles,
            magnitudes,
            p_gen,
            q_gen,
            generator_index: self.network.generators.iter().map(|x| x.index).collect(),
            flows,
            flows_to,
            ratings,
            lmp_p,
            lmp_q,
            iterations: solution.iterations,
            violation: solution.violation,
        }
    }
}

/// How a rated branch end stands at the optimum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EndLoading {
    /// Flat branch index.
    pub branch: usize,
    pub terminal: Terminal,
    /// The flow against the rating, 1 at the limit: apparent power or
    /// current, whichever the rating is.
    pub loading: f64,
    /// What one more MVA of rating here would save, \\$/h: for a current
    /// rating, the current that carries one MVA at 1 p.u. voltage. Zero (to
    /// the solver's tolerance) at an end below its rating.
    pub price: f64,
}

/// A solved AC-OPF, in physical units.
#[derive(Clone, Debug)]
pub struct AcOpfResult {
    /// [`OptStatus::Optimal`] here means the first-order conditions hold — a
    /// **local** optimum. AC-OPF is nonconvex and no solver certifies more.
    pub status: OptStatus,
    /// Total cost, \\$/h.
    pub objective: f64,
    pub angles: Vec<f64>,
    pub magnitudes: Vec<f64>,
    pub p_gen: Vec<f64>,
    pub q_gen: Vec<f64>,
    pub generator_index: Vec<usize>,
    /// `(P, Q)` entering each branch at its from-terminal, MW and MVAr.
    pub flows: Vec<(f64, f64)>,
    /// The same at each branch's to-terminal.
    pub flows_to: Vec<(f64, f64)>,
    /// Every enforced rating, by branch and then end.
    pub ratings: Vec<EndLoading>,
    /// Active-power locational marginal price per bus, \\$/MWh.
    pub lmp_p: Vec<f64>,
    /// Reactive-power price per bus, \\$/MVArh.
    pub lmp_q: Vec<f64>,
    pub iterations: usize,
    /// Largest constraint violation, per-unit. **Read this alongside the
    /// objective**: on a nonconvex problem a lower cost at an infeasible point
    /// is not a better answer, so a comparison that reports only the objective
    /// can be badly misleading.
    pub violation: f64,
}

impl NonlinearProblem for AcOpf {
    fn n_vars(&self) -> usize {
        self.n_vars
    }

    fn n_constraints(&self) -> usize {
        self.kernels.n_rows()
    }

    /// The kernels' patterns are computed at construction.
    fn fixed_pattern(&self) -> bool {
        true
    }

    fn var_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        let n = self.network.n_buses;
        let g = self.network.generators.len();
        let mut lower = vec![f64::NEG_INFINITY; self.n_vars];
        let mut upper = vec![f64::INFINITY; self.n_vars];

        // The reference angle is pinned by equal bounds, which `nlp` rewrites
        // into an equality row rather than trying to put a barrier on it.
        lower[self.theta + self.network.reference] = 0.0;
        upper[self.theta + self.network.reference] = 0.0;

        for i in 0..n {
            lower[self.vm + i] = self.network.v_min[i];
            upper[self.vm + i] = self.network.v_max[i];
        }
        for (k, unit) in self.network.generators.iter().enumerate() {
            lower[self.pg + k] = unit.p_min;
            upper[self.pg + k] = unit.p_max;
            lower[self.qg + k] = unit.q_min;
            upper[self.qg + k] = unit.q_max;
        }
        // Epigraph variables are free; the segment rows bound them from below
        // and minimizing drives them down to the curve.
        for column in self.cost_col.iter().flatten() {
            lower[*column] = f64::NEG_INFINITY;
            upper[*column] = f64::INFINITY;
        }
        // Branch flows within ±rate where rated, as PowerModels and
        // ExaModelsPower bound them: implied by the thermal limit, and a box
        // the barrier keeps the flows inside from the start. A current rating
        // bounds the power at the highest voltage its end may have.
        if let Some((column, _)) = self.flow {
            for limit in &self.limit_rows {
                let branch = &self.params[limit.branch];
                let (end, near) = match limit.terminal {
                    Terminal::From => (0, branch.from),
                    Terminal::To => (2, branch.to),
                };
                let most = match limit.quantity {
                    RatedQuantity::ApparentPower => limit.rate,
                    RatedQuantity::Current => limit.rate * self.network.v_max[near],
                };
                for at in [end, end + 1].map(|k| column + 4 * limit.branch + k) {
                    lower[at] = lower[at].max(-most);
                    upper[at] = upper[at].min(most);
                }
            }
        }
        let _ = g;
        (lower, upper)
    }

    fn constraint_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        let n = self.network.n_buses;
        let mut lower = vec![0.0; 2 * n];
        let mut upper = vec![0.0; 2 * n];
        for limit in &self.limit_rows {
            lower.push(f64::NEG_INFINITY);
            upper.push(match limit.quantity {
                RatedQuantity::ApparentPower => limit.rate * limit.rate,
                // The rating is in the row, with the voltage.
                RatedQuantity::Current => 0.0,
            });
        }
        for angle in &self.network.angle_limits {
            lower.push(angle.min);
            upper.push(angle.max);
        }
        // `z − m·p ≥ k`, one row per segment.
        for &(_, _, _, intercept) in &self.cost_rows {
            lower.push(intercept);
            upper.push(f64::INFINITY);
        }
        // `flow − flow(V) = 0`, four per branch.
        if self.flow.is_some() {
            lower.extend(std::iter::repeat_n(0.0, 4 * self.params.len()));
            upper.extend(std::iter::repeat_n(0.0, 4 * self.params.len()));
        }
        (lower, upper)
    }

    fn objective(&self, x: &[f64]) -> f64 {
        self.network
            .generators
            .iter()
            .enumerate()
            .map(|(k, unit)| match &unit.cost {
                // A piecewise-linear unit's cost is carried by its epigraph
                // variable, not evaluated on the curve — that is what keeps
                // the objective smooth.
                Some(CostCurve::PiecewiseLinear { .. }) => {
                    x[self.cost_col[k].expect("assigned in build")]
                }
                Some(curve) => curve.evaluate(x[self.pg + k]),
                None => 0.0,
            })
            .sum()
    }

    fn gradient(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.n_vars];
        for (k, unit) in self.network.generators.iter().enumerate() {
            match &unit.cost {
                Some(CostCurve::PiecewiseLinear { .. }) => {
                    out[self.cost_col[k].expect("assigned in build")] = 1.0;
                }
                Some(curve) => out[self.pg + k] = curve.marginal(x[self.pg + k]),
                None => {}
            }
        }
        out
    }

    // On the device once `evaluate_on_device` has made it, the CPU's
    // kernels otherwise, or if the device fails.

    fn constraints(&self, x: &[f64]) -> Vec<f64> {
        #[cfg(feature = "gpu")]
        if let Some(device) = &self.device
            && let Ok(out) = device.model.lock().unwrap().constraints(x)
        {
            return out;
        }
        let mut out = vec![0.0; self.n_constraints()];
        self.kernels.constraints(x, &mut out);
        out
    }

    fn jacobian(&self, x: &[f64]) -> Vec<(usize, usize, f64)> {
        #[cfg(feature = "gpu")]
        if let Some(device) = &self.device
            && let Ok(values) = device.model.lock().unwrap().jacobian_values(x)
        {
            return triplets(&device.jacobian, values);
        }
        self.kernels.jacobian(x)
    }

    fn lagrangian_hessian(&self, x: &[f64], y: &[f64]) -> Vec<(usize, usize, f64)> {
        #[cfg(feature = "gpu")]
        if let Some(device) = &self.device
            && let Ok(values) = device.model.lock().unwrap().hessian_values(x, y)
        {
            return triplets(&device.hessian, values);
        }
        self.kernels.lagrangian_hessian(x, y)
    }

    #[cfg(feature = "gpu")]
    fn on_device(&self) -> Option<crate::opf::nlp::DeviceProblem<'_>> {
        self.device
            .as_ref()
            .map(|d| crate::opf::nlp::DeviceProblem {
                model: &d.model,
                jacobian: &d.jacobian,
                hessian: &d.hessian,
            })
    }

    /// A flat voltage profile with the dispatch already roughly meeting
    /// demand.
    ///
    /// Starting each generator at the midpoint of its box is the obvious
    /// choice and a bad one. On pglib's cases `p_min` is usually zero, so
    /// midpoints sum to about half of total `p_max` — some 23% short of load
    /// on every fixture here. The barrier method then opens on a point
    /// violating the balance equations by hundreds of megawatts, and spends
    /// its early iterations dragging the dispatch across the feasible set
    /// rather than optimizing over it. On `case5_pjm` and `case118_ieee` it
    /// never recovered, stalling at the iteration limit with violations of
    /// 1.3 and 5.5 per-unit while smaller cases converged.
    ///
    /// Distributing demand proportionally across the generators' ranges costs
    /// nothing and starts the solve near the balance manifold instead.
    /// Nothing about correctness depends on it — a nonconvex solver's starting
    /// point selects *which* local optimum is found, not whether the answer is
    /// one — but on these cases it is the difference between converging and
    /// not. [`AcOpfStart::Flat`] takes the midpoints anyway, for a caller
    /// comparing solvers from the start they share.
    fn initial_point(&self) -> Vec<f64> {
        let n = self.network.n_buses;
        let mut x = vec![0.0; self.n_vars];
        for i in 0..n {
            x[self.vm + i] = self
                .network
                .v_start
                .unwrap_or(1.0)
                .clamp(self.network.v_min[i], self.network.v_max[i]);
        }

        let demand: f64 = self.network.p_load.iter().sum();
        let floor: f64 = self
            .network
            .generators
            .iter()
            .map(|u| u.p_min.max(0.0))
            .sum();
        let headroom: f64 = self
            .network
            .generators
            .iter()
            .map(|u| (u.p_max - u.p_min.max(0.0)).max(0.0))
            .sum();
        // Losses are a few percent of demand and are pure headroom here, so
        // aiming slightly high beats aiming exactly at load.
        let share = if headroom > 0.0 {
            ((demand * 1.05 - floor) / headroom).clamp(0.0, 1.0)
        } else {
            0.0
        };

        for (k, unit) in self.network.generators.iter().enumerate() {
            let low = unit.p_min.max(0.0);
            x[self.pg + k] = if self.options.start == AcOpfStart::Flat {
                midpoint(unit.p_min, unit.p_max)
            } else if unit.p_max > low {
                low + share * (unit.p_max - low)
            } else {
                midpoint(unit.p_min, unit.p_max)
            };
            // No comparable heuristic for reactive power: how much a network
            // needs depends on the voltage profile being solved for, so the
            // box midpoint is as good a guess as any.
            x[self.qg + k] = midpoint(unit.q_min, unit.q_max);
        }
        // Seed each epigraph variable on its own curve, so the segment rows
        // start satisfied rather than needing to be dragged into feasibility.
        for (k, unit) in self.network.generators.iter().enumerate() {
            if let (Some(column), Some(curve)) = (self.cost_col[k], unit.cost.as_ref()) {
                x[column] = curve.evaluate(x[self.pg + k]);
            }
        }
        x
    }
}

fn midpoint(low: f64, high: f64) -> f64 {
    match (low.is_finite(), high.is_finite()) {
        (true, true) => 0.5 * (low + high),
        (true, false) => low + 1.0,
        (false, true) => high - 1.0,
        (false, false) => 0.0,
    }
}
