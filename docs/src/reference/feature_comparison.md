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
searched for in the three checkouts. VeraGrid and pandapower were not searched for those rows. Every
cell claiming support for gridoxide names the function or type implementing it.

## Summary table

| Feature | lightsim2grid | power-grid-model | powsybl-open-loadflow | VeraGrid | pandapower | **gridoxide (today)** |
|---|---|---|---|---|---|---|
| AC power flow (Newton-Raphson) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| DC (Bθ) power flow | ✅ | ❌ | ✅ (two approximation variants) | ✅ (`SolverType.DC`) | ✅ (`rundcpp`) | ✅ `linear::btheta::dc_power_flow`, both approximation variants |
| Constant-admittance linear power flow | ❌ | ✅ (`CalculationMethod.linear`, + `linear_current`) | ❌ | ✅ (`SolverType.LACPF`) | ❌ | ✅ `linear::impedance::linear_power_flow` |
| Gauss-Seidel | ✅ (+ "synch" variant) | ❌ | ❌ | ✅ (`SolverType.GAUSS`) | ✅ (`algorithm="gs"`) | ❌ |
| Fast-decoupled (XB/BX) | ✅ | ❌ | ✅ | ✅ (`SolverType.FASTDECOUPLED` — one generic variant, not confirmed as a separate XB/BX split) | ✅ explicit `"fdbx"`/`"fdxb"` split (`pypower/fdpf.py`) | ❌ |
| **Q-limit enforcement (PV→PQ switching)** | ❌ explicitly disclaimed | ⚠️ stubbed, "not yet fully implemented" | ✅ `ReactiveLimitsOuterLoop`, incl. capability curves | ✅ `PowerFlowOptions.control_q` | ✅ `enforce_q_lims` (NR algorithm only, per its own docstring) | ✅ `outerloop::ReactiveLimits` (opt-in; plain `newton_raphson` still ignores `q_min`/`q_max`), composable with distributed slack and tap control — see [Outer Loops](../powerflow/outer_loops.md) |
| Distributed slack (multi-bus) | ✅ | ❌ | ✅ + area-interchange control | ✅ `PowerFlowOptions.distributed_slack` | ✅ `distributed_slack` + per-generator `slack_weight` | ✅ `outerloop::DistributedSlack` with `SlackDistribution` — per-bus participation weights (`uniform` over `Slack`+`PV`, or explicit, normalized **per island** so a disconnected network sizes each island's correction by its own generators). Reports the shift per bus, the residual per island, and names any island left on a single slack rather than skipping it silently. Bus types do not change, so `PersistentSolver` keeps its symbolic factorization across the whole outer loop — unlike the Q-limit loop, which must reset. Area-interchange control too: `outerloop::AreaInterchange` holds each control area's net export at a scheduled value, with the slack's own area as the dependent one — the system is over-determined by exactly one, because both ends of a tie are measured into the branch and so sum to its losses rather than cancelling. It generalizes distributed slack (one area, zero target, *is* distributed slack — asserted by running both and comparing shifts) and the two may not both be configured. All three importers supply areas: CGMES from `ControlArea`/`TieFlow` with membership derived by cutting the tie branches, IIDM from `<iidm:area>`'s `<voltageLevelRef>` directly, UCTE from its `##Z` country codes. CGMES and IIDM also state the schedule (`netInterchange`/`interchangeTarget`, both negated — both state an import). `gridox solve --area-interchange`. See [Distributed Slack](../powerflow/distributed_slack.md) and [Area Interchange Control](../powerflow/area_interchange.md) |
| **Remote** voltage control (controller regulates a *different* bus) | ❌ | ❌ | ✅ `VoltageControl.controlledBus` ≠ controller's own bus | ✅ `control_remote_voltage`: controlled bus → `PQV` mode, controller bus → `P` mode (`Compilers/circuit_to_data.py::set_bus_control_voltage`) | ❌ no built-in equivalent found in `control/` | ⚠️ CGMES import only: `RegulatingControl.Terminal` resolves to the controlled bus, and `outerloop::RemoteVoltageControl` (`--control-remote-voltage`) moves the control onto the machine — the controller bus becomes `PV` and its setpoint is driven until the controlled bus reaches target, so the reactive power is produced where the machine is and the machine's *own* capability is what bounds it. Reaches the same fixed point as the exact formulation (fix `|V|` at the controlled bus, free `Q` at the controller) without making the unknown layout depend on more than `BusType`; the test suite checks the fixed point directly. Opt-in, because it changes answers. Without it the controlled bus is pinned and the reactive power appears there instead. Not yet: several machines at *different* buses holding one bus, which needs `DISTR_Q` and which no vendored fixture has |
| **Shared** voltage control (several controllers, one controlled bus) | ❌ | ❌ | ✅ genuine reactive dispatch *inside* the Newton system: `DISTR_Q` equations `0 = qPercent_i·Σ_j q_j − q_i`, one per controller, so n controllers add n−1 equations alongside the single `BUS_TARGET_V`. Split keys come from explicit per-generator reactive keys, falling back to Qmax-range-proportional, then uniform (`Control::createReactiveKeys`); recomputed when a controller is disabled, e.g. by the reactive-limits outer loop | ⚠️ not really: `set_bus_control_voltage` tracks `bus_voltage_used` and logs "Different control voltage set points" on conflict. Its `qshare_per_bus` is a per-bus dispatch of that bus's own aggregate Q across its own devices, `(Q_limited − Qmin)/Qrange` — not a cross-bus split among several controllers of one remote bus | ❌ | ⚠️ **capability and attribution yes, in-solver dispatch no.** Reactive limits **sum** across every machine holding one bus (`cgmes::VoltageControl`), as the injections beside them do. Shared buses are not rare: 62 of RealGrid's 417 voltage-regulated nodes, 2 of FullGrid's 3. A target two controllers disagree on is reported through `VoltageControlReport::target_conflicts` rather than silently resolved — no vendored fixture has one, which is why the last writer still wins there and any rule would be untested. `crates/gridoxide-core/src/dispatch.rs` **attributes** each bus's solved reactive power to the individual machines holding it (`gridox solve --dispatch`, `PowerFlowModel.machine_dispatch()`) — by explicit key, else capability-proportional, else uniform, with clamp-and-redistribute against each machine's own range, checked against RealGrid's own published `SvPowerFlow` per terminal (all 496 machines; the split rule lands within 7.4% on the 62 shared buses, against a 7.5% solve-vs-published backdrop). It changes no answer: **every** shared-control case in the vendored corpus is machines at the bus they regulate, which is an ordinary `PV` bus with one injection, so the split is arithmetic on the result. What is genuinely absent is the **in-solver** dispatch: powsybl solves the *remote* case inside the Newton system with n−1 `DISTR_Q` equations, needed when controllers sit at different buses — a configuration no vendored fixture has, so it is deliberately unbuilt. The tap-side equivalent *is* built — `outerloop` sizes several tap controllers on one bus against each other — but taps sit outside the Newton system, which is what makes that the cheaper half |
| Transformer tap / phase-shifter auto-control | ❌ (fixed at init only) | ✅ `TapChangingStrategy` outer loop | ✅ several outer loops (voltage, reactive power, phase) | ✅ `control_taps_modules`/`control_taps_phase` options | ✅ `control.DiscreteTapControl`/`ContinuousTapControl` (`control/trafo_control.py`) | ✅ `outerloop::TransformerVoltageControl` and `PhaseControl` — powsybl's *incremental* strategy, stepping the discrete position by \\(\\Delta\\rho = (V^{target} - V_c)/(\\partial V_c/\\partial\\rho)\\) from `ac_sensitivity`, with a deadband, an insensitivity filter and a direction-change budget. Several controllers on one bus (or one regulated flow) are sized against each other rather than each against the whole deviation. CGMES supplies both halves — every position of all four `PhaseTapChanger` flavours plus `RatioTapChangerTable`, and `TapChangerControl` in `voltage` and `activePower` modes; IIDM and UCTE supply theirs. On Svedala all eleven controllers go from 2–5% outside their deadbands to inside. Not the two continuous-then-round strategies, not `reactivePower` mode, not shunt-section control, and not inside a contingency or batch sweep — see [Transformer Tap Control](../powerflow/tap_control.md) |
| 3-winding transformers | ❌ absent | ✅ (star-equivalent via 2 legs) | ✅ | ✅ (`Devices/transformer3w.py`, plus a generic N-winding `transformerNw.py`) | ✅ (`create_transformer3w`) | ✅ power-grid-model's own star equivalent — three two-winding legs to a synthesized star node, `pgm::three_winding_legs` assembling them once for the symmetric and phase domains alike. Symmetric against PGM's published output; **asymmetric** against its own `asym_output_batch` over ten tap positions, with each leg's winding configuration asserted separately since a balanced reference cannot see it |
| Switches / node-breaker topology | ❌ (TODO in source) | ⚠️ implicit via `from_status`/`to_status`, no discrete switch component | ✅ full node-breaker + `NodeBreakerTraverser` | ✅ (`Devices/Branches/switch.py`; CIM/IIDM importers also read node-breaker topology directly) | ✅ (`create_switch`/`create_switches` — bus-bus, bus-line, bus-trafo; core, not bolted-on, to pandapower's own topology model) | ✅ `topology::NodeBreakerTopology` over CGMES `ConnectivityNode`s and nine switch classes plus `Junction`, with a per-switch `RetentionPolicy` (merge all / busbar-adjacent / by kind / explicit / retain all) selecting the view. A retained switch is a first-class element: own mRID, own flow, `set_switch_open` between solves, own LODF column (= its bus-split factor). Position is carried as terminal status, so switching does not move the sparsity pattern and `PersistentSolver` keeps its symbolic factorization. Verified on MiniGrid/SmallGrid/Svedala under every policy, up to 1,464 retained switches, at unchanged iteration counts. State estimation consumes the node-breaker view too — a measurement attaches to a retained *switch*, and the bays' zero-injection constraints are what make them observable (`tests/cgmes_node_breaker_se_test.rs`, which also asserts the merged view estimates through the same path). See [Node-Breaker Topology](../cgmes/node_breaker.md) |
| HVDC | ✅ DC lines | ❌ | ✅ VSC/LCC | ✅ (`hvdc_line.py`, `vsc.py`) + UPFC (`upfc.py`) | ✅ `create_dcline` (lossy point-to-point) + `create_vsc`/`create_vsc_stacked`/`create_vsc_bipolar` | ✅ `crates/gridoxide-core/src/dc.rs`: a real DC-side network (`DcBus`/`DcLine`, `solve_dc_network`) with `VsConverter`/`CsConverter` converters and converter losses, resolved by `cgmes_resolve_dc_converters` into AC-side injections. Only reachable via CGMES import — no HVDC element in the PGM-JSON or native-JSON paths |
| SVC (static var compensator) | ❌ | ❌ | ✅ | ✅ (`ControllableShunt`: stepped `Bmin`/`Bmax` regulating a `control_bus`'s voltage to `Vset`) | ✅ `create_svc` + `create_tcsc` (thyristor-controlled series capacitor) + `create_ssc` (static synchronous compensator) — broadest FACTS-device coverage of the six | ⚠️ CGMES `StaticVarCompensator` only: voltage-regulating (pins the controlled bus, incl. remote) when its `RegulatingControl` is voltage-mode and enabled, else a fixed Q injection. No `Bmin`/`Bmax` susceptance limits, no TCSC/SSC |
| Asymmetric / unbalanced power flow | ❌ symmetric only | ✅ | ✅ (`LfAsym*`) | ✅ (dedicated `Simulations/PowerFlow3ph/` driver) | ✅ (`runpp_3ph`) | ✅ phase domain throughout — three buses per node laid out `3·node + phase`, sequence-to-phase transforms for lines, transformers, shunts, links and three-winding transformers. Gated against power-grid-model's own asymmetric fixtures for lines, transformers and three-winding transformers (`tests/pgm_asym_*_test.rs`) |
| **CGMES / CIM import** | ❌ (0 CGMES/CIM-named files in its tree) | ❌ (0 CGMES/CIM-named files in its tree) | ✅ native, the reference implementation here | ✅ (48 CGMES/CIM-named files) | ✅ `converter/cim` (54 CGMES/CIM-named files) | ✅ EQ/EQBD/SSH/TP/SV profile merge by mRID, node-breaker reduction, ratio + all four phase-tap-changer flavors, 3-winding star resolution, HVDC, SVC, `ExternalNetworkInjection`, `EquivalentInjection`/`EquivalentBranch`, conform/non-conform loads, linear + nonlinear shunts, `AsynchronousMachine`, `PowerElectronicsConnection`. 14 fixture test files; benchmarked against pypowsybl on 8 conformance configurations (`scripts/bench/README.md` §6) |
| **Multi-island / disconnected components** | not surveyed | not surveyed | ⚠️ `connected_component_mode=MAIN` solves the largest component, drops the rest (verified directly — it is why pypowsybl's bus counts run below gridoxide's on every CGMES fixture) | not surveyed | not surveyed | ✅ every connected component solved in one call with a per-island `IslandReport`/`IslandStatus` (`Converged`/`MaxIterationsReached`/`Singular`/`NoReferenceBus`/`AmbiguousReferenceBus`); sourceless islands get a zero-voltage placeholder rather than an error |
| **Contingency / N-1 batch analysis** | ✅ `ContingencyAnalysis`, reuses factorization, ~20x speedup claimed | ❌ | ✅ + Woodbury fast-DC path | ✅ linear *and* nonlinear (full AC) contingency analysis, a HELM-based variant, SRAP support, and a time-series variant | ✅ `contingency` module, with a `run_contingency_ls2g` variant that offloads the actual solves to lightsim2grid for speed | ✅ **DC**: `linear::sensitivity::DcSensitivity::outage_flows` gives post-outage flows from one triangular solve with no refactorization, and `multi_outage_flows` generalizes it to N-k via Woodbury (0.40 ms per pair on `case9241pegase` against a 13.4 ms re-solve), including `is_breaking_set` for outage sets that disconnect the network. ✅ **AC**: `batch::BatchSolver::solve_contingencies` — each worker takes an outaged branch off its copy of the intact Y-bus in place (`YBusSparse::set`) and updates only the Jacobian entries it touches (`PersistentSolver::set_admittance`), so the symbolic factorization and the Jacobian's pattern carry across a whole N-1 sweep; in grid-bench, single-threaded, within 3% of lightsim2grid's `ContingencyAnalysisCPP` on case2869pegase and 8% on case9241pegase, 21% behind on case1354pegase. Contingencies that genuinely sever the network fall back to a full rebuild, which is what lets an islanded contingency report `NoReferenceBus` honestly. Note the plain injection-batch path (`BatchSolver::solve`) still refuses `Scenario::branch_outages` with `BatchError::OutagesUnsupported`; contingencies go through the dedicated method above |
| Time-series / batch injections | ✅ `TimeSerie`, ~13x speedup claimed | ✅ batch datasets, parallel via `threading` param | — | ✅ time-series variants of power flow, OPF, linear analysis, *and* contingency analysis | ✅ `timeseries` module (`run_time_series`, pluggable `DataSource`/`OutputWriter`) | ⚠️ `batch::BatchSolver` (`crates/gridoxide-core/src/batch.rs`): many scenarios over one shared topology, parallel across cores via rayon, each worker amortizing one symbolic factorization over its share — 3.5x on 8 physical cores at 256 scenarios (`scripts/bench/README.md` §4b), results identical to a sequential loop and returned in scenario order. Injection overrides only (`BusOverride` deliberately cannot change `bus_type`, since that changes `n_unknowns` and invalidates the shared pattern), and no time-series driver layered on top — no `DataSource`/`OutputWriter` equivalent, no result writer. The deeper gap is **chronology**: scenarios are independent, so nothing carries state from one step to the next — storage state of charge, tap positions, controller memory — which is what separates a batch from a genuine quasi-static time series. simbench ships the profiles such a driver would be validated against |
| Input validation | ❌ | ✅ `validate_input_data`/`validate_batch_data` | — | ❌ no generic equivalent found (only format-specific CIM/FMU import validation) | ✅ `diagnostic()` (disconnected elements, implausible values, wrong reference system, ...) | ❌ |
| Short-circuit calculation | ❌ | ✅ (IEC 60909) | ❌ | ✅ (3-phase, LG, LL, LLG fault types — `Simulations/ShortCircuitStudies/`) | ✅ (IEC 60909-style, `shortcircuit` module) | ✅ IEC 60909, phase-domain (`crates/gridoxide-core/src/shortcircuit/`): all four fault types (3-phase, LG, LL, LLG), `c_max`/`c_min` voltage scaling, bolted and impedance faults, multiple simultaneous faults, de-energized-island handling. Results in both bases — phase quantities *and* symmetrical components (the Fortescue view powsybl's API models, which PGM does not offer). Cross-validated against all 15 of power-grid-model's own short-circuit fixtures (`tests/pgm_short_circuit_test.rs`); CLI (`gridox short-circuit`) and Python (`gridoxide.short_circuit`). No study types/machine reactances, no derived \\(i_p\\)/\\(I_b\\)/\\(I_{th}\\) — see [The Short-Circuit Problem](../short_circuit/index.md) |
| State estimation | ❌ | ✅ (WLS, **sym + asym**, iterative-linear + Newton-Raphson, voltage/power/**current** sensors, **batched** with topology caching and thread-parallelism; no bad-data detection) | ❌ | ✅ (WLS + observability analysis + pseudo-measurement augmentation) | ✅ (WLS, `estimation` module) | ✅ **both domains** (WLS + observability + bad-data detection + zero-injection constraints, both PGM calculation methods, **batched** with thread-parallelism and a shared factorization, voltage/power/**current** sensors in both angle frames). **Symmetric**, one bus per node. And **asymmetric**, in the phase domain: three buses per node laid out `3·node + phase`, with each asym sensor reading its own phase against a line-to-neutral voltage base rather than reducing to a balanced total — which is what makes an unbalanced network estimable rather than approximable, and on a distribution feeder the unbalance is the question. The estimator is the same in both: `Target`, `StateLayout`, the Jacobian, the constraints, both methods and the batch solver are the same code, because a three-phase branch terminal is a six-coefficient `CurrentFunctional` where a scalar one has two. `pgm::se::se_case_from_pgm` / `se_case_from_pgm_3ph` are the single entry point for both, and `gridox estimate [--asymmetric]` reaches them. Gated against power-grid-model's published *asymmetric* answer for `transmission-case` (all 33 phase-buses to 1e-6). Observability, bad-data detection and the batch solver are gated in the phase domain too, the last bit-for-bit against a sequential loop. Gauss-Newton takes an undamped step, so a measurement far enough from consistent diverges — on this fixture at 20σ in the phase domain and 50σ symmetrically — and reports `MaxIterations` rather than a confident answer. The one difference left is in how *sources* are modelled, described in the note below |
| Sensitivity analysis / OPF | ❌ / ❌ | ❌ / ❌ | ✅ / ❌ | ✅ (PTDF/LODF, `Simulations/LinearFactors/`) / ✅ (linear *and* nonlinear AC OPF, `Simulations/OPF/`) | ✅ (PTDF, `pypower/makePTDF.py`) / ✅ native PDIPM AC+DC OPF (`runopp`/`rundcopp`) *plus* an optional external Julia PandaModels.jl bridge (`runpm.py`) for more advanced formulations | ✅ **DC**: PTDF/LODF plus N-k outage factors (`linear::sensitivity::DcSensitivity`, exact because DC is linear) — see [DC power flow](../powerflow/dc.md#sensitivity-factors-ptdf-and-lodf). ✅ **AC**: `ac_sensitivity::AcSensitivity` differentiates a converged operating point against active/reactive injection, transformer ratio and phase-shifter angle, for branch P/Q and bus voltage — both forward (one solve per variable) and adjoint (one solve per monitored quantity), against a single Jacobian factorization. Validated by central-difference re-solve (`tests/ac_sensitivity_test.rs`); CLI (`gridox sensitivity`) and Python (`AcSensitivityModel`). No AC contingency sensitivities and no differentiation through the outer loops — see [AC Sensitivity Analysis](../sensitivity/ac.md). / ⚠️ **DC-OPF** (`opf::dc`): least-cost dispatch as a convex QP over generator active power and load shedding, subject to generator boxes, branch ratings and the DC balance, reporting dispatch, locational marginal prices and binding limits with shadow prices. Solved through a solver-independent `LinearProgram`/`Solution` boundary with **two backends**: gridoxide's own primal-dual interior-point QP solver (`opf` feature — pure Rust, no system libraries, so it is the default and *is* covered by CI) and HiGHS via gridoxide's own bindgen FFI (`opf-highs`, the reference the two are cross-checked against on the fixtures and on 300 randomized convex QPs). Validated by analytic cases, KKT optimality certificates and pglib-opf's published DC objectives (all five cases inside 0.03%). CLI (`gridox opf --dc`) and Python (`dc_opf`). ✅ **AC-OPF** (`opf::ac`): the full nonconvex problem — generator P and Q, voltage magnitudes and angles, apparent-power branch limits — via gridoxide's own nonlinear interior-point method on the injection Hessians of `injection_hessian`. All five pglib cases match the published AC objectives to 0.001%. Locally optimal, as every AC-OPF is; cross-checked against **IPOPT** (opt-in `opf-ipopt`, own bindgen bindings against a system install) to 5e-9 relative on every fixture. CLI and Python. No taps/phase shifters as variables, no unit commitment, no security constraints — see [Optimal Power Flow](../opf/index.md). |
| Pluggable "outer loop" architecture | ❌ | ⚠️ ad hoc (tap optimizer only) | ✅ extensively (14+ outer loops) | ⚠️ ad hoc (boolean control flags in `PowerFlowOptions`, not a modular/registry-based architecture like powsybl's) | ✅ genuine `Controller`/`BasicCtrl` base classes (`control/basic_controller.py`) registered on `net.controller` and driven by `run_control` — third-party code can subclass `Controller` directly, closer in spirit to powsybl's extensibility than to VeraGrid's/PGM's fixed flag sets, though not the same formal outer-loop-convergence architecture | ⚠️ **internal, not extensible**: `outerloop::OuterLoop` plus a driver over an ordered list, with four loops (distributed slack, reactive limits, phase control, transformer voltage control). The schedule is powsybl's — nested, innermost first, each loop run to its own stability before the next is consulted, re-walking on any change and terminating on reaching the last loop that moved something. Deliberately *not* ServiceLoader-style discovery: the list is built by the crate. What the layer gives is composition: any of the loops can run together. See [Outer Loops](../powerflow/outer_loops.md) |
| **RMS / transient stability** (phasor-domain dynamics) | ❌ | ❌ | ❌ | ✅ `Simulations/Rms/` | ❌ | ✅ `src/dynamics/` (`dynamics` feature): the differential-algebraic system solved **simultaneously** — one Newton per step over device states and network voltages together, in rectangular current balance so the network block is the constant real form of the Y-bus, on the same five sparse backends the power flow uses. Trapezoidal with backward-Euler damping after each discontinuity. Machines classical / transient / salient-pole / subtransient, the last two with saturation as Dynawo states it, and a step-up transformer inside the unit; `SEXS` and a proportional regulator; `TGOV1` and a proportional governor; a washout-plus-lead-lag stabilizer; ZIP and exponent loads with a low-voltage cutoff. Bus faults, branch and unit switching, load steps — all **value-only**, so one symbolic factorization serves a whole run — plus **protection relays** on bus voltage, machine speed or angle excursion, whose crossing times are located inside the step rather than rounded to it. Reads gridoxide JSON, PSS/E `.dyr`, a CGMES model with a DY profile (machines, not yet their controls), and a whole Dynawo case — IIDM network plus `.dyd`/`.par` — in one call; CLI (`gridox dynamics simulate`) and Python (`dynamics`). Gated against the equal-area criterion's closed-form critical clearing time (12 µs), a finite-difference Jacobian oracle over every model, and **Dynawo's own published answer** for Kundur's Example 13.2 (`δ₀` to 6e-5 rad, rotor angle through the fault to 9e-4 rad), and for its WSCC 9 and IEEE 14 fault cases (bus voltages to 1.3e-3 pu). Non-windup limits on the exciter's field voltage and the governor's valve, carried through from both readers. Not yet: saturation as PSS/E and CGMES state it. The classical `ω ≈ 1` stator approximation is the default and costs a measured 0.6% of terminal power per 0.9% of speed deviation; Dynawo's fuller form (speed voltages carried, swing equation in torque) is one flag away and removes 96% of the disagreement with it. See [The RMS Simulation Problem](../dynamics/index.md) |
| **EMT** (electromagnetic transients) | ❌ | ❌ | ❌ | ✅ `Simulations/EMT/` | ❌ | ❌ — sub-cycle three-phase time stepping, switching devices, travelling-wave lines. The furthest of the three |
| **Small-signal / modal** (eigenvalue) analysis | ❌ | ❌ | ❌ | ✅ `Simulations/SmallSignalStabilityRms/` + `SmallSignalStabilityEmt/` | ❌ | ⚠️ **the RMS half is complete; the EMT half is absent, and that is the only reason this is not ✅** (`src/dynamics/smallsignal.rs`): the DAE linearized about an equilibrium, the algebraic block eliminated (`A = A_x − A_v·C_v⁻¹·C_x`), eigenvalues, damping ratios, modal frequencies, **participation factors** naming the states each mode belongs to, and **mode shapes** saying how the rotors move relative to one another — which is what separates an inter-area mode from a local one. The four blocks are not re-derived — they are the ones `DaePattern::fill` already assembles for every Newton iteration, so the linearization cannot drift from the simulation it describes. **Two methods, and the result says which answered.** Dense (`analyze`) computes every mode and is the default below two thousand states. Past that, or whenever a shift is named, **sparse shift-invert Arnoldi** (`analyze_near`, `src/dynamics/arnoldi.rs`) computes the `k` modes nearest a point in the complex plane without ever forming `A`: the operator is the Schur complement of the *bordered* pencil, so `(A − σI)⁻¹b` is one sparse complex solve on the same `DaePattern` the simulation uses, and a shift adds no fill-in because the state diagonal is structurally present already (`src/dynamics/shift.rs`). Left eigenvectors — hence participation factors — come from a second Arnoldi pass on the adjoint operator against the same factorization; an ambiguous left/right match is reported *without* participation rather than with a plausible wrong one. **20 480 states (a 4 096-bus ring, 2 048 sixth-order machines with exciters and governors) in under 15 s, every residual under 3e-14** — where the dense method cannot start. Residuals are measured by applying the operator, not by the textbook estimate, which can report `8e-52` where the truth is `1.3e-14`. ✅ **Eigenvalue sensitivities** too: `dλ/dp`, `dζ/dp` and `df/dp` from a quadratic form in the pencil's own left and right eigenvectors, with `∂J/∂p` a central difference of the assembly rather than a second derivation — restricted, on purpose, to parameters the *equilibrium* does not depend on (`h`, `d`), since for a reactance the true derivative carries a `∂J/∂x·dx/dp` term this does not have. Gated against the closed-form swing eigenvalue `±j√(Ω_b·K_s/2H)` and its own derivative `dλ/dH = −λ/2H`; against a difference of two whole analyses; against the time-domain run's observed period (2e-3) and peak-to-peak decay (2%), which the *sparse* path also meets by exciting one mode along its eigenvector; and against **ARPACK** on the identical operator (opt-in `smallsignal-arpack`, own hand-written bindings to arpack-ng's `znaupd_c`/`zneupd_c`), which isolates the eigensolver from everything shared. CLI (`gridox dynamics modes --freq --near --sensitivity`) and Python (`small_signal`). Not here: the EMT half, and block Arnoldi for genuinely degenerate spectra — a ring of identical machines has near-exact repeated modes and a Krylov space finds one vector per invariant direction, which is gated as a limitation rather than left as a footnote — see [Small-Signal Analysis](../dynamics/smallsignal.md) |
| **Remedial action optimization** (CRAC / CNEC, preventive + curative) | ❌ | ❌ | ❌ — this is [powsybl-open-rao](https://github.com/powsybl/powsybl-open-rao)'s job, a separate project, and it is the reference gridoxide is gated against | not surveyed (its contingency row mentions SRAP support, which is adjacent) | not surveyed | ✅ `src/rao/`: CRAC model and readers (every one of the 428 CRACs in the reference checkout imports, across 24 format versions — a recorded sweep, not a standing gate; what CI walks is the subset `tests/data/openrao-fixtures.txt` names), evaluation kernel with Woodbury outage screening, LP over range actions, search tree over network actions, CASTOR perimeter decomposition, automaton simulation, MNEC soft constraints, conditional usage rules, RA usage limits, curative stop criterion, AC re-validation. second preventive with its execution conditions. Gated against the reference's **own** Cucumber suite — 197 scenarios, **1830 of 1862** checkable assertions (180/186 DC, 276/282 + 963/977 AC, **123/123** second preventive, 288/294 costly optimization). Costly optimization (`MIN_COST`) in full: network actions, a range action's movement priced at its `variationCosts`, and its activation as a binary in a MIP. All 32 that differ are **recorded disagreements** measured on the reference's own objective, in none of which gridoxide is worse — including two where it secures the network *more cheaply* than the reference asks. Not yet: loop flows, relative margins, HVDC and counter-trade range actions, an angle/voltage monitoring pass, an integer tap (measured as unjustified — all 24 scenarios asking for `APPROXIMATED_INTEGERS` already match). See [The Remedial Action Problem](../rao/index.md) |
| **Voltage stability / continuation power flow** (P-V and Q-V curves, loadability limit) | ❌ no match for continuation/CPF/loadability in its tree (its `cpf` hits are `dcpf`) | ❌ same | ❌ same | not surveyed | not surveyed | ✅ **both curves and the loadability limit.** `crates/gridoxide-core/src/qv.rs`: Q-V curves and the per-bus reactive margin (`gridox qv`, `PowerFlowModel.qv_curve`) — a fictitious condenser at the bus, its setpoint swept, the minimum interpolated through the three bracketing samples; gated against a **closed-form two-bus Q-V curve** to 1e-5 in Q. Worth knowing, and the opposite of the natural assumption: **Q-V and P-V do not agree on the weakest bus** (on `case14`, one bus in common out of five, and evaluating both at the same loading makes it worse) — they measure a system-wide collapse mode against one bus's local headroom, which is why both exist. See [Q-V Curves](../powerflow/qv.md). And `crates/gridoxide-core/src/continuation/`: **P-V curves and the loadability limit** — tangent predictor, extended-Newton corrector over the bordered `(n+1)` system, three parametrizations (local by default — pseudo-arclength's dense bordering row measures 92x a sparse one at n = 2449), adaptive step, lower-branch tracing. `case9241pegase` traces to its nose in 10 s. Saddle-node *and* limit-induced bifurcations are distinguished; reactive-limit crossings are located exactly (bisection on arclength, matching a brute-force oracle to `1e-6` in λ against `1e-2`–`1e-1` for step-granularity switching); the weakest-bus ranking is the tangent at the nose. Gated against a **closed-form two-bus nose valid including resistance**, since no vendored reference implements continuation at all. Not yet: tap control during a trace (refused by name, `ContinuationError::TapControlUnsupported`), bidirectional PV↔PQ switching, ZIP-load derivatives (refused rather than approximated). See [Continuation Power Flow](../powerflow/continuation.md) |
| **Harmonic analysis / frequency scan** | ❌ no match for harmonic/frequency-scan in its tree | ❌ same | ❌ same | not surveyed | not surveyed | ❌ — needs a per-frequency Y-bus, harmonic source models and frequency-dependent branch data |
| **Reliability / adequacy** (Monte Carlo, LOLE/EENS) | ❌ no match for reliability/monte-carlo/LOLE/EENS in its tree | ❌ same | ❌ same | not surveyed | not surveyed | ❌ — the contingency kernel exists; the outage-rate data, sampling driver and indices do not |
| **Protection coordination** (relay curves, selectivity) | ❌ explicitly not simulated — "ignore the protection, that are NOT simulated" in its own examples | ❌ no match in its tree | ❌ same | not surveyed | not surveyed | ❌ — would sit on the short-circuit engine that does exist |
| **Input formats** beyond CGMES | ⚠️ ingests from pandapower and pypowsybl/IIDM rather than reading files itself | ⚠️ own PGM format only | ✅ IIDM native | ✅ Matpower, PSS/E RAW | ✅ Matpower / PYPOWER | ⚠️ PGM-JSON, own native JSON, **UCTE-DEF** (`src/ucte.rs`), **IIDM** (`src/iidm/mod.rs`), CGMES — the last giving each galvanically-connected group of buses one voltage base, since a tie line joining a Belgian 380 kV bus to a Dutch 400 kV one is one conductor and per-unit across it does not otherwise close (`cgmes::harmonize_voltage_bases`; 5 of 13 lines on MicroGrid-Type1 and FullGrid, none elsewhere). **MATPOWER** `.m` (`src/matpower.rs`), read directly with `runpf`'s bus-type and setpoint rules rather than through the PGM conversion, which puts the slack behind a source impedance and rounds phase shifts to 30°. No PSS/E RAW |
| Sparse solver | KLU/Eigen/NICSLU/CKTSO, pluggable at runtime | hand-rolled 2×2-block LU, pivot perturbation off by default | KLU via JNI (primary path) | SciPy's SuperLU (`scipy.sparse.linalg._dsolve._superlu`), wrapped in a numba-JIT'd custom CSC type (`Utils/Sparse/csc2.py`) — not pluggable | SciPy's `spsolve` (`pypower/newtonpf.py`), with an optional `use_umfpack` flag — UMFPACK is a SuiteSparse sibling of KLU, when `scikit-umfpack` is installed | faer (`Scalar`) / hand-rolled 2×2-block LU (`Block`, matches PGM's own block granularity) / KLU (`Klu`) / from-scratch Rust KLU port (`KluNative`) / Intel oneMKL PARDISO (`Pardiso`) |

## Per-tool notes

### lightsim2grid (C++/Python, KLU-backed)

- Solvers: NR (single-slack and distributed-slack variants), Gauss-Seidel (+ "synch"), DC, fast-decoupled (XB/BX). Linear-solver backend is pluggable (Eigen SparseLU, KLU, NICSLU, CKTSO) via `SolverType`.
- Elements: lines, 2-winding transformers (fixed tap ratio + phase-shift angle, changeable only between solves), shunts, loads, static generators, storage, DC lines/HVDC. No 3-winding transformers, no SVC, no switches (explicit TODO in `SubstationContainer`).
- Its own `docs/disclaimer.rst` is refreshingly explicit about what it doesn't do: no Q-limit enforcement, fixed taps mid-solve, steady-state only, symmetric only.
- `ContingencyAnalysis` and `TimeSerie` batch classes reuse Ybus factorization across many solves rather than rebuilding from scratch — same idea as gridoxide's `PersistentSolver`, just applied to a batch-of-scenarios use case rather than only repeated single-topology solves.
- Ingests grids from pandapower and pypowsybl/IIDM directly (`gridmodel/from_pandapower`, `gridmodel/from_pypowsybl`).

### power-grid-model (C++/Python)

- Calculation types: power flow (sym + asym), state estimation (WLS, with observability checks), short-circuit (IEC 60909, phase-domain). No sensitivity/OPF.
- PF solver algorithms: Newton-Raphson (default), iterative-current, linear/linear-current (auto-selected when all loads are constant-impedance).
- No PV bus type in plain power flow ("not supported yet" per its own docs) — PV-like behavior instead comes from the newer `voltage_regulator` component, which fixes `|U|` and solves for Q; `q_min`/`q_max` exist on it but the automatic PV→PQ switching is explicitly flagged as not fully implemented.
- Same hand-rolled block-sparse LU architecture gridoxide's `Block` backend mirrors: per-bus 2×2 real blocks for NR power flow, full pivoting *within* a block only (no cross-block pivoting), pivot perturbation off by default for ordinary power flow (see the `newton_raphson_pf_solver.hpp` call site), which is what makes it raise `SparseMatrixError` on some networks.
- Batch calculations reuse the prebuilt topology graph and matrix prefactorization across scenarios when only load/gen/source setpoints change (not when topology/tap/shunt status changes) — the same invariant `PersistentSolver::reset()` documents for gridoxide.
- `TapChangingStrategy` outer loop (disabled by default): `any_valid_tap`, `min_voltage_tap`, `max_voltage_tap`, `fast_any_tap`.
- `validate_input_data`/`validate_batch_data` exist but are explicitly *not* run automatically for performance reasons — recommended for debugging, not the hot path.

### powsybl-open-loadflow (Java, RTE)

- Calculation types: AC power flow, DC power flow, sensitivity analysis (AC+DC, incl. post-contingency), security/contingency analysis (N-1/N-k, AC+DC). No short-circuit, no state estimation.
- Solvers: Newton-Raphson (primary), Newton-Krylov, fast-decoupled — all pluggable via `AcSolverFactory` (service-loader based, genuinely extensible). Five voltage-initialization strategies (flat, warm/previous, uniform, DC-angle-based, magnitude-based).
- Most feature-rich of the three on voltage/reactive control: automatic PV→PQ switching with reactive capability curves, remote voltage control (one generator regulating a different bus), shared voltage control among multiple controllers, a priority scheme (generators > transformers > shunts), and even secondary voltage control (research-based).
- Distributed slack: on generators, loads, or "conform" loads; manual or automatic slack-bus selection with multiple strategies (first, largest-generator, most-meshed, named); also area-interchange-based distribution.
- Genuinely modular **outer-loop architecture** — `OuterLoop`/`OuterLoopContext`/`OuterLoopResult` abstractions, extensible via ServiceLoader, with 14+ concrete outer loops (distributed slack, area-interchange, reactive limits, transformer voltage/reactive-power control, phase control, shunt voltage control, secondary voltage control, HVDC AC-emulation limits). This is the architecture responsible for nearly every "extra" feature above the bare NR solve.
- Contingency analysis performance claim is best substantiated for **DC** specifically (Woodbury-formula fast path, `WoodburyEngine`/`WoodburyDcSecurityAnalysis`) — AC contingency/sensitivity analysis is documented as reusing full-resolve-style computation, and its own README's "Contributing" section flags AC performance as an open area, so the tool's reputation for contingency-analysis speed is strongest for DC, not universal.
- Supports asymmetric/unbalanced modeling (`LfAsym*` classes) and full node-breaker topology with connectivity traversal (`NodeBreakerTraverser`).
- Uses `powsybl-math`'s `LUDecomposition`/`MatrixFactory` abstraction; native KLU via JNI is the primary path (same library gridoxide's own `Klu` backend vendors directly).

### VeraGrid (Python, [SanPen/VeraGrid](https://github.com/SanPen/VeraGrid), the GridCal successor)

- By far the broadest *simulation-category* scope of the five — installed as the headless
  `VeraGridEngine` package (not the Qt-GUI-bundled `VeraGrid` package), its `Simulations/` directory alone
  has 25+ top-level categories: beyond power flow, also OPF (linear + nonlinear AC), state estimation,
  short-circuit, contingency analysis, sensitivity (PTDF/LODF), continuation power flow (PV curves),
  stochastic/Monte Carlo analysis, reliability analysis, investment/expansion-planning evaluation,
  net/available transfer capacity (NTC/ATC), topology reduction, and — uniquely among all five — electro-
  magnetic-transient (EMT) and RMS time-domain dynamic simulation with small-signal stability analysis.
  pandapower rivals it in raw feature *count* (see below) but has no equivalent of EMT/RMS dynamic simulation
  at all; lightsim2grid/PGM/powsybl are themselves narrower, purpose-built power-flow-focused engines by
  comparison.
- Solvers: among the most pluggable of the five via `SolverType` — `NR`, Gauss-Seidel, Fast-decoupled,
  Levenberg-Marquardt, Iwamoto-NR, Powell's Dog Leg, HELM (Holomorphic Embedding), Decoupled-LU, plus linear/
  linear-AC modes and dedicated linear/nonlinear OPF solver types, all in one `PowerFlowOptions.solver_type`
  enum — though pandapower's own `algorithm` parameter is comparably broad and additionally offers a
  backward/forward-sweep solver neither VeraGrid nor any of the other four tools here have.
- Voltage/reactive/tap control is a set of independent boolean flags on `PowerFlowOptions`
  (`control_q`, `distributed_slack`, `control_remote_voltage`, `control_taps_modules`,
  `control_taps_phase`, `orthogonalize_controls`) applied inside the NR iteration
  itself, not a modular outer-loop registry the way powsybl's `OuterLoop` abstraction is — closer in spirit
  to power-grid-model's ad hoc tap optimizer than to powsybl's extensible architecture.
- Devices include 3-winding and generic N-winding transformers, switches (with CIM/IIDM node-breaker import),
  HVDC lines, VSC, and UPFC, plus a `ControllableShunt` device (stepped `Bmin`/`Bmax` regulating a bus's
  voltage to a setpoint) filling the SVC role neither lightsim2grid, PGM, nor powsybl have — broad FACTS
  coverage, though pandapower's own dedicated `create_svc`/`create_tcsc`/`create_ssc` set turns out broader
  still (see below).
- MATPOWER import (`parse_matpower_file`) reads each bus's `type` column and each generator's `Vg` setpoint
  directly, so genuine PV-bus modeling comes for free with no PGM-`voltage_regulator`-style conversion step —
  see `scripts/bench/bench_veragrid.py`.
- Its own numerical kernels are numba-JIT-compiled (first call per process pays a multi-second JIT-compilation
  cost unrelated to the power-flow algorithm itself — `scripts/bench/bench_veragrid.py`'s warm-up call
  absorbs this) and its sparse LU solve is SciPy's SuperLU (`scipy.sparse.linalg._dsolve._superlu.gstrf`,
  wrapped in a numba-jitted custom CSC type, `Utils/Sparse/csc2.py`) — not pluggable across multiple sparse
  backends the way lightsim2grid or powsybl are.
- On the 12-case real-MATPOWER benchmark (`scripts/bench/README.md`), converges on 9 of 12 (the same three
  hard RTE cases every tool but gridoxide/pandapower also fails on) and lands roughly on par with pypowsybl —
  markedly slower than the C/Rust-backed solvers here, consistent with being a general-purpose Python
  framework rather than one optimized around raw repeated-solve throughput.

### pandapower (Python, [e2nIEE/pandapower](https://github.com/e2nIEE/pandapower))

- Also very broad in scope, though — unlike VeraGrid's from-scratch simulation engines — pandapower's own
  numerical power-flow/OPF path is largely a thin, numba-accelerated wrapper around PYPOWER
  (`pandapower/pypower/`, itself a Python port of MATPOWER), with pandapower supplying the richer network
  model (switches, controllers, 3-winding transformers, FACTS devices) and everything else (contingency,
  timeseries, estimation, shortcircuit, diagnostic) as sibling top-level packages built on top of that core.
- Solvers (`runpp(algorithm=...)`): `"nr"` (default, PYPOWER's Newton-Raphson, numba-accelerated), Iwamoto-NR
  ("maybe slower... but more robust" per its own docstring), backward/forward sweep (`"bfsw"`, specially
  suited to radial/weakly-meshed networks — a solver category none of the other five tools here offer),
  Gauss-Seidel, and *two* explicitly separate fast-decoupled variants (`"fdbx"`/`"fdxb"`), plus HELM.
- Switches (`create_switch`/`create_switches`, bus-bus/bus-line/bus-trafo) are core to how pandapower
  represents topology at all, not a bolted-on extra the way they are for some other tools here — closest in
  spirit to powsybl's node-breaker model among the tools surveyed.
- FACTS-device coverage (`create_svc`/`create_tcsc`/`create_ssc`/`create_vsc*`) is the broadest of the six
  tools surveyed, including a thyristor-controlled series capacitor (TCSC) none of the others model.
- The generic `Controller`/`BasicCtrl` framework (`control/basic_controller.py`, driven by `run_control=True`)
  is genuinely extensible — any third-party code can subclass `Controller` and register it on `net.controller`
  — closer to powsybl's outer-loop extensibility in spirit than to PGM's/VeraGrid's fixed option flags, even
  though the underlying convergence-loop architecture isn't identical.
- `contingency` module includes a `run_contingency_ls2g` variant that offloads the actual repeated solves to
  lightsim2grid for speed — a real cross-tool dependency between two of the tools surveyed here, not just a
  coincidental feature overlap.
- OPF is two-tiered: a native, no-external-dependency PDIPM-based AC/DC OPF (`runopp`/`rundcopp`, inherited
  from PYPOWER) for standard formulations, plus an optional bridge to Julia's PandaModels.jl (`runpm.py`) for
  more advanced formulations (storage, multi-stage, etc.) when that external toolchain is installed.
- `diagnostic()` (`diagnostic/diagnostic_helpers.py`) is a real, generic input-validation/consistency-check
  function (disconnected elements, implausible parameter values, wrong reference system, ...) — closer to
  PGM's `validate_input_data` than to VeraGrid's format-specific-only import validation.
- Also has a dedicated `protection` package (protection-device/relay-coordination modeling) that none of the
  other five tools here have any equivalent of — outside the scope of this table's rows, but worth noting as
  another area where pandapower's breadth exceeds a pure power-flow-engine comparison.
- This is the same pandapower already used elsewhere in this benchmark suite (`bench_pandapower.py`,
  `bench_lightsim2grid.py`'s and lightsim2grid's own `init_from_pandapower`) — see [Backends and Factorization Reuse](../solvers/backends.md)
  and `scripts/bench/README.md` for its own timing numbers, where it's the
  only tool besides gridoxide to converge on all 12 real MATPOWER cases.

## Where gridoxide exceeds or matches

- **Asymmetric power flow** (matches PGM/powsybl/VeraGrid/pandapower; lightsim2grid doesn't have this at all).
- **3-winding transformers** (matches PGM/powsybl/VeraGrid/pandapower; lightsim2grid doesn't have this at all).
- **Factorization reuse across repeated solves** (`PersistentSolver`): conceptually identical to what lightsim2grid's `ContingencyAnalysis`/`TimeSerie` and PGM's batch-calculation path rely on.
- **Batched solving over one topology** (`batch::BatchSolver`): the API layered on top of that reuse, and the shape time-series/QSTS and Monte Carlo runs actually need — thousands of independent scenarios over an unchanging topology, spread across cores on rayon's own pool, one cached symbolic factorization per worker. Matches PGM's batch-calculation path and lightsim2grid's `TimeSerie` on the injection-scenario case. (`bde::solve_batch_block_diagonal` stacks a batch into one block-diagonal factorization instead, validated bit-exact against independent per-scenario solves in `scripts/bench/README.md` §4d — but it is ~2.7x *slower* on a CPU and exists to validate a future GPU path's architecture, so it is not a batching capability this table should credit.)
- **Block-sparse LU backend granularity**: matches PGM's own per-bus 2×2 block design, and gridoxide's `faer`-backed solve handles pivots PGM's own hand-rolled solver refuses (no pivot perturbation) on the same real transmission-scale data (6 `SparseMatrixError` and 4 `IterationDiverge` among PGM's runs).
- **Sparse-solver breadth**: five backends (`Scalar`/`Block`/`Klu`/`KluNative`/`Pardiso`) exceeds VeraGrid's and pandapower's single fixed-solver paths, though it's still short of lightsim2grid's runtime-pluggable KLU/Eigen/NICSLU/CKTSO selection.
- **CGMES import depth**: one of four tools here with any CGMES/CIM import at all, and the only one of those four that is otherwise a focused AC power-flow library rather than a general-purpose framework. On the 8 conformance configurations benchmarked in `scripts/bench/README.md` §6 it is faster than pypowsybl on every fixture where both actually solve, and solves `MicroGrid-Type2-HVDC-MAS`, which pypowsybl declines to attempt (`iteration_count=0`, "Network has no generator with voltage control enabled").
- **Multi-island solving**: solves every connected component with per-island status rather than only the main one.
- **Remedial action optimization**: the one row where *none* of the five comparison tools competes — the reference is powsybl-open-rao, a separate project. And it is the most externally-validated thing here: the reference publishes its expectations as a Cucumber suite, so 197 of its own scenarios are read unmodified from the `benchmark-grids` submodule and scored assertion by assertion (`tests/rao_cucumber_test.rs`), rather than gridoxide checking its own arithmetic against itself.
- **Solution verification tooling**: `scripts/bench/check_matpower_residual.py` checks a solved case against the MATPOWER file's *own* power-flow equations, and `check_cgmes_sv_consistency.py` checks a CGMES fixture's published `SvVoltage` against its own EQ/SSH data. Neither needs a second tool as a reference. This is a benchmark-harness capability, **not** an input-validation feature — it does not close the "Input validation" row above, which is about validating input before a solve (PGM's `validate_input_data`, pandapower's `diagnostic()`).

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
