# Feature comparison: gridoxide vs. reference tools

A survey of five independent power-flow implementations — what each actually supports (verified
against source/docs, not assumed), compared against gridoxide's own scope. Three (lightsim2grid, power-grid-model, powsybl-open-loadflow) are full
local checkouts under `references/` (gitignored); see each tool's own CLAUDE.md/README for how to consult them further. The other two,
[VeraGrid](https://github.com/SanPen/VeraGrid) (the GridCal successor) and
[pandapower](https://github.com/e2nIEE/pandapower) — both also used as comparison tools in
`scripts/bench/run_case_suite.py` — aren't checked out under `references/`; they're verified instead
by reading their installed packages' own source directly (`pip install VeraGridEngine pandapower`;
see each package's own directory structure for the file paths cited below). The other tools' cells are
a snapshot and will drift as those tools evolve.

`not surveyed` is not `❌`: absence of a survey is not evidence of absence of a feature. A `❌` in the
rows for remedial actions, voltage stability, harmonics, reliability and protection names what was
searched for in the three checkouts. VeraGrid and pandapower were not searched
for those rows, so a `✅` there comes from the packages they ship. The
gridoxide column is a summary; the chapter linked in each cell has the details.

## Summary table

| Feature | lightsim2grid | power-grid-model | powsybl-open-loadflow | VeraGrid | pandapower | **gridoxide (today)** |
|---|---|---|---|---|---|---|
| AC power flow (Newton-Raphson) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| DC (Bθ) power flow | ✅ | ❌ | ✅ (two approximation variants) | ✅ (`SolverType.DC`) | ✅ (`rundcpp`) | ✅ both approximation variants; [DC](../powerflow/dc.md) |
| Constant-admittance linear power flow | ❌ | ✅ (`CalculationMethod.linear`, + `linear_current`) | ❌ | ✅ (`SolverType.LACPF`) | ❌ | ✅ [linear impedance](../powerflow/linear_impedance.md) |
| Gauss-Seidel | ✅ (+ "synch" variant) | ❌ | ❌ | ✅ (`SolverType.GAUSS`) | ✅ (`algorithm="gs"`) | ❌ |
| Fast-decoupled (XB/BX) | ✅ | ❌ | ✅ | ✅ (`SolverType.FASTDECOUPLED` — one generic variant, not confirmed as a separate XB/BX split) | ✅ explicit `"fdbx"`/`"fdxb"` split (`pypower/fdpf.py`) | ❌ |
| **Q-limit enforcement (PV→PQ switching)** | ❌ explicitly disclaimed | ⚠️ stubbed, "not yet fully implemented" | ✅ `ReactiveLimitsOuterLoop`, incl. capability curves | ✅ `PowerFlowOptions.control_q` | ✅ `enforce_q_lims` (NR algorithm only, per its own docstring) | ✅ opt-in, combines with the other loops; [Q limits](../powerflow/q_limits.md) |
| Distributed slack (multi-bus) | ✅ | ❌ | ✅ + area-interchange control | ✅ `PowerFlowOptions.distributed_slack` | ✅ `distributed_slack` + per-generator `slack_weight` | ✅ + area-interchange control; [distributed slack](../powerflow/distributed_slack.md), [areas](../powerflow/area_interchange.md) |
| **Remote** voltage control (controller regulates a *different* bus) | ❌ | ❌ | ✅ `VoltageControl.controlledBus` ≠ controller's own bus | ✅ `control_remote_voltage` (`PQV`/`P` bus modes) | ❌ no built-in equivalent found in `control/` | ⚠️ CGMES import only, opt-in, one controlling bus per target; [outer loops](../powerflow/outer_loops.md) |
| **Shared** voltage control (several controllers, one controlled bus) | ❌ | ❌ | ✅ inside the Newton system: one `DISTR_Q` equation per controller, split by reactive key | ⚠️ splits one bus's Q across its own devices, not across buses | ❌ | ⚠️ machines at one bus: summed limits, reactive power split after the solve. Not across buses; [Q limits](../powerflow/q_limits.md) |
| Transformer tap / phase-shifter auto-control | ❌ (fixed at init only) | ✅ `TapChangingStrategy` outer loop | ✅ several outer loops (voltage, reactive power, phase) | ✅ `control_taps_modules`/`control_taps_phase` options | ✅ `control.DiscreteTapControl`/`ContinuousTapControl` (`control/trafo_control.py`) | ✅ voltage and active-power control, discrete steps; [tap control](../powerflow/tap_control.md) |
| 3-winding transformers | ❌ absent | ✅ (star-equivalent via 2 legs) | ✅ | ✅ (`Devices/transformer3w.py`, plus a generic N-winding `transformerNw.py`) | ✅ (`create_transformer3w`) | ✅ star equivalent, symmetric and per phase |
| Switches / node-breaker topology | ❌ (TODO in source) | ⚠️ implicit via `from_status`/`to_status`, no discrete switch component | ✅ full node-breaker + `NodeBreakerTraverser` | ✅ (`Devices/Branches/switch.py`; CIM/IIDM importers also read node-breaker topology directly) | ✅ (`create_switch`/`create_switches` — bus-bus, bus-line, bus-trafo; core, not bolted-on, to pandapower's own topology model) | ✅ full node-breaker from CGMES, switches operable between solves; [node-breaker](../cgmes/node_breaker.md) |
| HVDC | ✅ DC lines | ❌ | ✅ VSC/LCC | ✅ (`hvdc_line.py`, `vsc.py`) + UPFC (`upfc.py`) | ✅ `create_dcline` (lossy point-to-point) + `create_vsc`/`create_vsc_stacked`/`create_vsc_bipolar` | ✅ DC network with VSC/CSC converters and losses, CGMES import only |
| SVC (static var compensator) | ❌ | ❌ | ✅ | ✅ (`ControllableShunt`: stepped `Bmin`/`Bmax` regulating a `control_bus`'s voltage to `Vset`) | ✅ `create_svc` + `create_tcsc` + `create_ssc`, the broadest FACTS coverage of the six | ⚠️ CGMES import only: voltage control or fixed Q, no slope, no TCSC/SSC; [SVC](../cgmes/static_var_compensator.md) |
| Asymmetric / unbalanced power flow | ❌ symmetric only | ✅ | ✅ (`LfAsym*`) | ✅ (dedicated `Simulations/PowerFlow3ph/` driver) | ✅ (`runpp_3ph`) | ✅ phase domain, three buses per node |
| **CGMES / CIM import** | ❌ (0 CGMES/CIM-named files in its tree) | ❌ (0 CGMES/CIM-named files in its tree) | ✅ native, the reference implementation here | ✅ (48 CGMES/CIM-named files) | ✅ `converter/cim` (54 CGMES/CIM-named files) | ✅ EQ/SSH/TP/SV/DY profiles, node-breaker or bus-branch; [CGMES](../cgmes/index.md) |
| **Multi-island / disconnected components** | not surveyed | not surveyed | ⚠️ `connected_component_mode=MAIN` solves the largest component, drops the rest | not surveyed | not surveyed | ✅ every island solved, with a status each; [multi-island](../powerflow/multi_island.md) |
| **Contingency / N-1 batch analysis** | ✅ `ContingencyAnalysis`, reuses factorization, ~20x speedup claimed | ❌ | ✅ + Woodbury fast-DC path | ✅ linear *and* nonlinear (full AC) contingency analysis, a HELM-based variant, SRAP support, and a time-series variant | ✅ `contingency` module, with a `run_contingency_ls2g` variant that offloads the actual solves to lightsim2grid for speed | ✅ DC N-k by Woodbury update; AC N-k sharing one factorization pattern, parallel; [DC](../powerflow/dc.md) |
| Time-series / batch injections | ✅ `TimeSerie`, ~13x speedup claimed | ✅ batch datasets, parallel via `threading` param | — | ✅ time-series variants of power flow, OPF, linear analysis, *and* contingency analysis | ✅ `timeseries` module (`run_time_series`, pluggable `DataSource`/`OutputWriter`) | ⚠️ parallel batches of independent scenarios; no time-series driver, no state carried between steps |
| Input validation | ❌ | ✅ `validate_input_data`/`validate_batch_data` | — | ❌ no generic equivalent found (only format-specific CIM/FMU import validation) | ✅ `diagnostic()` (disconnected elements, implausible values, wrong reference system, ...) | ❌ |
| Short-circuit calculation | ❌ | ✅ (IEC 60909) | ❌ | ✅ (3-phase, LG, LL, LLG fault types — `Simulations/ShortCircuitStudies/`) | ✅ (IEC 60909-style, `shortcircuit` module) | ✅ IEC 60909, all four fault types, phase domain or [from CGMES](../short_circuit/iec_cgmes.md) with peak and breaking currents; [short circuit](../short_circuit/index.md) |
| State estimation | ❌ | ✅ WLS, sym + asym, two methods, voltage/power/current sensors, batched; no bad-data detection | ❌ | ✅ (WLS + observability analysis + pseudo-measurement augmentation) | ✅ (WLS, `estimation` module) | ✅ WLS, sym + asym, both PGM methods, voltage/power/current sensors, batched, observability, bad-data detection; [state estimation](../state_estimation/index.md) |
| Sensitivity analysis / OPF | ❌ / ❌ | ❌ / ❌ | ✅ / ❌ | ✅ (PTDF/LODF, `Simulations/LinearFactors/`) / ✅ (linear *and* nonlinear AC OPF, `Simulations/OPF/`) | ✅ (PTDF) / ✅ native AC+DC OPF (`runopp`/`rundcopp`), plus a bridge to PandaModels.jl | ✅ DC (PTDF/LODF, N-k) and [AC](../sensitivity/ac.md) / ✅ DC and AC [OPF](../opf/index.md), no tap variables or security constraints |
| Pluggable "outer loop" architecture | ❌ | ⚠️ ad hoc (tap optimizer only) | ✅ extensively (14+ outer loops) | ⚠️ ad hoc (control flags in `PowerFlowOptions`) | ✅ `Controller` base classes that third-party code can subclass | ⚠️ ordered list of loops that run together, internal rather than extensible; [outer loops](../powerflow/outer_loops.md) |
| **RMS / transient stability** (phasor-domain dynamics) | ❌ | ❌ | ❌ | ✅ `Simulations/Rms/` | ❌ | ✅ machines, exciters, governors, stabilizers, relays; reads `.dyr`, CGMES DY and Dynawo; [dynamics](../dynamics/index.md) |
| **EMT** (electromagnetic transients) | ❌ | ❌ | ❌ | ✅ `Simulations/EMT/` | ❌ | ❌ |
| **Small-signal / modal** (eigenvalue) analysis | ❌ | ❌ | ❌ | ✅ `Simulations/SmallSignalStabilityRms/` + `SmallSignalStabilityEmt/` | ❌ | ⚠️ RMS only: modes, participation factors, mode shapes, sensitivities, dense or sparse; [small-signal](../dynamics/smallsignal.md) |
| **Remedial action optimization** (CRAC / CNEC, preventive + curative) | ❌ | ❌ | ❌ — the job of [powsybl-open-rao](https://github.com/powsybl/powsybl-open-rao), a separate project and gridoxide's reference | not surveyed (its contingency row mentions SRAP support, which is adjacent) | not surveyed | ✅ preventive, automatic and curative, second preventive, costly optimization; [remedial actions](../rao/index.md) |
| **Voltage stability / continuation power flow** (P-V and Q-V curves, loadability limit) | ❌ no match for continuation/CPF/loadability in its tree (its `cpf` hits are `dcpf`) | ❌ same | ❌ same | ✅ P-V curves | not surveyed | ✅ [P-V curves and loadability limit](../powerflow/continuation.md), [Q-V curves](../powerflow/qv.md) |
| **Harmonic analysis / frequency scan** | ❌ no match for harmonic/frequency-scan in its tree | ❌ same | ❌ same | not surveyed | not surveyed | ❌ |
| **Reliability / adequacy** (Monte Carlo, LOLE/EENS) | ❌ no match for reliability/monte-carlo/LOLE/EENS in its tree | ❌ same | ❌ same | ✅ under `Simulations/` | not surveyed | ❌ |
| **Protection coordination** (relay curves, selectivity) | ❌ explicitly not simulated — "ignore the protection, that are NOT simulated" in its own examples | ❌ no match in its tree | ❌ same | not surveyed | ✅ `protection` package | ❌ |
| **Input formats** beyond CGMES | ⚠️ ingests from pandapower and pypowsybl/IIDM rather than reading files itself | ⚠️ own PGM format only | ✅ IIDM native | ✅ Matpower, PSS/E RAW | ✅ Matpower / PYPOWER | ⚠️ PGM-JSON, native JSON, [MATPOWER](../import/matpower.md), [UCTE-DEF](../import/ucte.md), [IIDM](../import/iidm.md); no PSS/E RAW |
| Sparse solver | KLU/Eigen/NICSLU/CKTSO, pluggable at runtime | hand-rolled 2×2-block LU, pivot perturbation off by default | KLU via JNI (primary path) | SciPy's SuperLU, not pluggable | SciPy's `spsolve`, optionally UMFPACK | faer, own 2×2-block LU, KLU, own Rust KLU port, oneMKL PARDISO; [backends](../solvers/backends.md) |

## Per-tool notes

What the table does not show.

### lightsim2grid (C++/Python)

- Built for repeated solves: `ContingencyAnalysis` and `TimeSerie` reuse the Y-bus factorization, as
  gridoxide's `PersistentSolver` does.
- Taps and phase shifts change only between solves. `docs/disclaimer.rst` lists what is left out: Q
  limits, tap control, unbalanced networks.

### power-grid-model (C++/Python)

- No PV bus type. A `voltage_regulator` component fixes `|U|` and solves for Q instead.
- Newton-Raphson runs on a block-sparse LU of 2×2 real blocks per bus, the design gridoxide's `Block`
  backend mirrors. It pivots only within a block and does not perturb pivots by default, so it raises
  `SparseMatrixError` on some networks.
- Batches reuse the topology and the factorization while only loads, generation and source setpoints
  change.
- Input validation exists but does not run by itself.

### powsybl-open-loadflow (Java)

- Nearly every feature beyond the plain solve is an outer loop, discovered through ServiceLoader. The
  widest voltage control of the five: remote, shared, prioritized (generators, then transformers, then
  shunts) and secondary.
- Also has a Newton-Krylov solver, and several strategies each for the starting point and the choice of
  slack bus.
- The Woodbury fast path for contingencies is DC only; its README names AC performance as open work.

### VeraGrid (Python, the successor of GridCal)

- The widest range of studies of the five, and the only one with EMT and RMS simulation. Also
  continuation power flow, stochastic and reliability analysis, investment planning and transfer
  capacity.
- Many solvers, among them Levenberg-Marquardt, Iwamoto, Powell's Dog Leg and HELM.
- Controls are flags applied inside the Newton iteration, not separate loops.
- Converges on 9 of the 12 MATPOWER cases in `scripts/bench/README.md`, at about pypowsybl's speed. The
  first call in a process also pays for numba compilation.

### pandapower (Python)

- The power flow and the native OPF are a numba-accelerated PYPOWER, itself a port of MATPOWER. The rest
  is a richer network model and packages built on top.
- The only one with a backward/forward sweep (`"bfsw"`), suited to radial networks. Also Iwamoto and HELM.
- The only tool besides gridoxide to converge on all 12 MATPOWER cases.

## Where gridoxide stands out

- **Remedial action optimization**, which none of the five has. It is scored against 197 scenarios of
  powsybl-open-rao's own test suite; see [What is validated](../rao/index.md#what-is-validated).
- **Every island solved**, with a status each, where powsybl solves only the main one by default.
- **CGMES import in a focused library.** Of the 8 conformance configurations in
  `scripts/bench/README.md` §6 it is faster than pypowsybl wherever both solve, and it solves
  `MicroGrid-Type2-HVDC-MAS`, which pypowsybl does not attempt.
- **Robust factorization.** It converges on all 12 MATPOWER cases, where power-grid-model's block LU
  refuses pivots on several. Five sparse backends are available, though lightsim2grid offers more at
  run time.
- **Checks that need no second tool.** `scripts/bench/check_matpower_residual.py` tests a solved case
  against the MATPOWER file's own equations, and `check_cgmes_sv_consistency.py` a CGMES model's
  published voltages against its own EQ and SSH data.

## What is missing

What gridoxide does have is described in the chapters the table links to. The gaps, by area:

- **Solvers.** Gauss-Seidel and fast-decoupled (XB/BX) power flow.
- **Voltage control.** Several machines at *different* buses holding one remote bus, which needs
  `DISTR_Q`-style equations inside the Newton system; reactive capability as a curve of P, where the
  IIDM importer takes the curve's envelope; secondary voltage control.
- **Taps and shunts.** Continuous-then-round voltage strategies, `reactivePower`-mode tap control,
  shunt-section control, and tap control inside a contingency or batch sweep and in DC. See
  [Transformer Tap Control](../powerflow/tap_control.md).
- **Distributed slack and area interchange.** PGM JSON has no area concept, and no UCTE file states a
  net position, so those need targets from the caller. DC has a single slack per island.
- **Elements reachable only through CGMES.** Converter setpoints and SVC regulation are fixed at import
  time, with no element in gridoxide's own network model to change between solves. TCSC, SSC and the
  wider FACTS set are absent.
- **Sensitivities.** AC *contingency* sensitivities — an outage is a finite topology change, not a
  derivative, so `BatchSolver::solve_contingencies` re-solves — and differentiation through the outer
  loops.
- **Optimal power flow.** Taps and phase shifters as decision variables, unit commitment, and
  security-constrained OPF.
- **Remedial actions.** Loop flows, relative margins, HVDC and counter-trade range actions, the
  angle/voltage monitoring pass, MARMOT multi-timestamp and CNE XML export. An integer tap would win
  nothing on the reference's suite: all 24 scenarios whose configuration asks for
  `APPROXIMATED_INTEGERS` match with continuous optimization and rounding.
- **Input validation** before a solve, as PGM's `validate_input_data` and pandapower's `diagnostic()`
  do it, and reading PSS/E RAW.

Some analysis types are a different question asked of the network rather than a refinement of
something present. In order of how much of the foundation exists:

- **Quasi-static time series.** `BatchSolver` runs many scenarios over one topology in parallel. What
  is missing is chronology — carrying storage state of charge, tap positions and controller memory from
  one step to the next — plus a driver and a result writer. simbench ships the profiles.
- **EMT, harmonics, reliability and protection coordination.** Each needs modelling gridoxide has no
  foundation for: sub-cycle three-phase stepping, per-frequency Y-buses, outage-rate data, relay
  curves.

See [Resources](./resources.md) for the datasets and reference implementations each would be
validated against.

## Note on state estimation

gridoxide estimates in both domains, symmetric and per-phase, snapshot and batched, with voltage, power
and current sensors.

`se::nr::estimate` is Gauss-Newton on the normal equations, validated against
power-grid-model's own state-estimation fixtures (committed under `tests/data/pgm/state_estimation/`
with their MPL-2.0 license files): per-unit magnitudes agree to 1.5e-9 on `transmission-case` — measured, against a standing assertion of 1e-6, since a gate is a floor and not a claim — and
every sparse backend produces the same answer, since the gain matrix is an ordinary square system.
See the [State Estimation](../state_estimation/index.md) chapter.

Both analyses VeraGrid is credited with above are present. Observability
(`se::observability::analyze`) separates structural from numerical unobservability and names the
buses and quantities involved, rather than only reporting that a factorization failed. Bad-data
detection (`se::bad_data::analyze`) runs the chi-squared test and identifies culprits by largest
normalized residual. Zero injections are enforced as hard equality constraints rather than as
high-weight pseudo-measurements — the approach that avoids the ill-conditioning power-grid-model has
two fixtures named after.

Both of power-grid-model's calculation methods are implemented and agree with each other:
Newton-Raphson (`se::nr`) and the prefactorized `iterative_linear` (`se::iterative`), selectable per
call. `link` is stamped as a branch, see the
[zero-impedance](../powerflow/zero_impedance_branches.md) chapter. Pseudo-measurement augmentation — filling an
unobservable region with forecast values, which VeraGrid does — is not implemented; gridoxide reports
the unobservable set instead, which is the prerequisite for it.

### The two leads

- **Bad-data detection, which power-grid-model does not have at all.** Checked against its own
  documentation rather than assumed: it reports a per-sensor residual and stops there — no
  chi-squared test, no identification of a culprit. `se::bad_data::analyze` does both.
- **Newton-Raphson robustness.** power-grid-model's Newton-Raphson estimator raises
  `SparseMatrixError` on every benchmark case from 300 buses up, on documents its own
  iterative-linear method estimates from the same sensors without complaint, and that gridoxide's
  Newton-Raphson converges on to 1e-14. See `scripts/bench/README.md` §7.

### The phase domain

`SeNetwork::from_3ph` builds the measurement model for a 3N-bus network, `pgm::pgm_3ph_maps` supplies
the object-ID maps a sensor resolves against, and `pgm::measurement::measurements_from_pgm_3ph` maps
sensors onto phase-expanded targets. `pgm::se::se_case_from_pgm_3ph` does all of it, and
`gridox estimate --asymmetric` and `StateEstimationModel.from_pgm_json(..., asymmetric=True)` reach it.

`Target`, `StateLayout`, the Jacobian, the constraints, both methods and the batch solver are the same in
both domains, because a three-phase branch terminal is a six-coefficient `CurrentFunctional` where a
scalar one has two. A branch is indexed `3·branch + phase` to match the `3·node + phase` bus convention,
which is what keeps `Target` identical.

**Sensors.** An asymmetric sensor describes its three phases separately, against a line-to-neutral
voltage base and a `s_base/3` power base. A symmetric one needs only a rotation: a voltage reading is
line-to-line over `u_rated` in the scalar case and line-to-neutral over `u_rated/√3` here, the same
number for a balanced set, and a power reading is a three-phase total over `s_base` against a per-phase
value over `s_base/3`, likewise. So the value replicates and only the angle rotates by 0/−120/+120,
which is power-grid-model's own `ComplexValue<asymmetric_t>` broadcast.

**Components.** An ideal connection is phase-transparent, so a `link`'s sequence parameters are one
`branch_calc_param` repeated. A three-winding transformer is three two-winding legs to a synthesized
star node, as in the symmetric model, plus each leg's **winding configuration**: T1 is `wye_n`/`wye_n`
at clock 0 whatever `winding_1` is, while T2 and T3 carry their own winding against `winding_1` at a
reversed clock, as `three_winding_transformer.hpp::convert_to_two_winding_transformers` specifies. A
`voltage_regulator` is ignored: it pins a generator's bus and lets Q float, a boundary condition for a
power flow and meaningless where every bus voltage is an unknown to be recovered.

**Sources are where the two tools differ.** Voltage magnitudes alone do not determine a phase
relationship. With flows among the measurements the source impedance couples the phases, but given only
magnitudes the three per-phase rotations are three separate symmetries where `StateLayout` removes one,
and the gain matrix is correctly singular. power-grid-model answers such a case because its source is a
*boundary condition*, a fixed balanced three-phase voltage; gridoxide's is an unknown behind a
synthesized impedance.

Constraining the three angles of that virtual bus to differ by ±120° would remove exactly the two
directions in question and contradict the data. power-grid-model's own
`single-node-source-asym-voltage-sensor` reads three phases whose sequence angles are 0.1, 0.2 and 0.3,
on a node with no appliance — zero injection, so zero current through the source branch, so
`V_virtual = V_node` exactly. The virtual bus is as unbalanced as the measurement says the node is. The
balance is a property of the initial state gridoxide synthesizes, not of the equivalent it represents,
so those two directions are undetermined and reporting singular is the correct answer.

### Current sensors

`sym_current_sensor` and `asym_current_sensor` are read in both angle frames, on both calculation
methods. They are stored as real and imaginary components rather than as a magnitude and an angle:
`arg(I)` has a branch cut, so a polar residual taken near ±π would chase a 2π error, and `|I|` has an
unbounded derivative on an unloaded branch. The variance decomposition is power-grid-model's
second-order formula.

Two rules are enforced that power-grid-model checks only in its Python validation layer, its C++ core
accepting and double-counting the mixture: a power sensor and a current sensor may not share a
terminal, and two current sensors on one terminal may not disagree about the frame. A current sensor on
a `link` is refused outright, as power-grid-model refuses it — a link's admittance is a regularization
constant, so the current through one is an artifact of that choice rather than a measurement.

power-grid-model refuses to run when a global-angle sensor has no voltage angle to reference, raising
`NotObservableError`. gridoxide reports it through
`ObservabilityReport::global_current_without_angle_reference` instead. The state is fully determined
there — determined to the *wrong* reference, since `StateLayout` pins a bus the sensor contradicts — so
calling it unobservable would misname it.

### Batches, islands and the starting point

`se::batch::SeBatchSolver` (`crates/gridoxide-core/src/se/batch.rs`) estimates many scenarios over one
topology and measurement structure, parallel across cores, each worker amortizing one symbolic
factorization. `MeasurementOverride` varies values and sigmas and refuses to vary `kind` or `target`,
mirroring `BusOverride`'s refusal to change `bus_type`.

A node in a component with no source is **de-energized**: topology decides it
(`SeNetwork::energized`), it contributes no rows and no constraints, a sensor on it is ignored, and it
is reported at zero, as power-grid-model reports `energized: 0`.

Gauss-Newton starts from `se::nr::linear_start`, which carries the network's structural phase shifts.
From a flat start it can converge to a *different* stationary point on a network containing a
phase-shifting transformer, with an objective nine orders of magnitude worse than the true optimum.

### Limits

- **Gauss-Newton diverges on a large enough error**, in both domains. It takes an undamped step, so a
  measurement far enough from consistent throws the first one past the basin: on `transmission-case`
  the phase domain converges at a 15σ error and diverges at 20σ, the symmetric problem converges at 20σ
  and diverges at 50σ. It reports `MaxIterations` rather than a converged-looking answer. A line search
  would raise the limit; there is none.
- **The iterative-linear method takes more iterations** than power-grid-model's, up to twice as many,
  at no greater cost per iteration. See [its chapter](../state_estimation/iterative.md).
- **Bad-data detection is exercised on single gross errors only.** Every benchmark and fixture
  estimates from data that is perfectly consistent apart from an injected error, so nothing measures
  how the detector behaves against a plausible measurement set: several small errors at once,
  correlated errors, or a gross error on a barely-redundant measurement.

## Note on realistic benchmark coverage

`gridoxide.matpower` (`python/gridoxide/matpower.py`, with `scripts/bench/matpower_to_pgm.py` a thin CLI wrapper around it)
populates `voltage_regulator.q_min`/`q_max` from MATPOWER's
`gen` matrix `Qmax`/`Qmin` columns (summed across every active gen at a bus, matching how
`p_specified` is already summed). Confirmed against all 12 real benchmark cases: 11 of them have at
least one PV bus whose unconstrained Q genuinely exceeds its nameplate limit (from 4 violations on
the smallest case to 166 on `case3120sp`), and `outerloop::ReactiveLimits` converges on
every one of them, including cases needing dozens of simultaneous PV→PQ switches across several
outer iterations. MATPOWER represents "no limit" as literal `+-Inf` on some real cases (e.g.
`case9241pegase`) — the converter omits the key entirely in that case rather than writing a
non-standard `Infinity` JSON token, matching PGM's own "unset means unbounded" convention exactly.
