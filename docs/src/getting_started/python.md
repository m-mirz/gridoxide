# Python Bindings

`gridoxide` ships as a pip-installable package exposing the solver to Python:

```bash
pip install gridoxide
```

Prebuilt wheels are published for Linux (x86_64), Windows, and macOS (arm64).

```python
import gridoxide

model = gridoxide.Model.load("grid.json")
result = model.power_flow()
print(result.v_pu)    # node id to voltage, per unit
print(result.angle)   # node id to angle, degrees
```

Grids are loaded from [power-grid-model (PGM)](https://github.com/PowerGridModel/power-grid-model)
JSON input files, MATPOWER cases and CGMES profiles. `python/README.md` in the repository is the
package's own PyPI landing page and carries a full worked example of the PGM format.

## One grid, several analyses

`gridoxide.Model` loads a grid once, to be changed by the ids of its equipment and analysed again: see
[The Model](./model.md). For many runs on one grid, `model.compile()` makes a `CompiledModel`, below.
State estimation, short circuits, continuation, AC sensitivities and dynamics each still read a file of
their own.

## `CompiledModel`: many runs on one grid

A `CompiledModel` is the model as the solvers take it: buses and branches by index, values per unit on
`base_mva` and on each bus's base voltage.

```python
model = gridoxide.Model.load("case14.m")
grid = model.compile()
grid.solve()
voltage = dict(zip(grid.bus_ids(), grid.voltage_mag()))
```

It is a snapshot. A later change to the model does not reach it, and nothing done with it changes the
model. To analyse a changed model, compile it again.

- `model.compile(backend="klu_native", retain=None, dc_approximation="ignore_r")` — `backend` is one of
  those [below](#backends-available-from-python), `retain` is for [switches](#switches), and
  `dc_approximation` for [linear methods](#linear-methods).
- `grid.n_buses`, `grid.n_branches`, `grid.base_mva`. A bus is a node, or several joined by closed
  switches. After those come the star points of three-winding transformers, and a bus behind the
  impedance of each external grid that has one.
- `grid.bus_ids()` and `grid.branch_ids()` name what each index is of, and `grid.bus_of(node)` is the
  index of a node, `None` for one out of service.
- `grid.solve(method="newton_raphson", tol=1e-6, max_iter=20, init="linear_impedance", ...)` raises
  `RuntimeError` if it does not converge, or if the matrix of a direct method is singular. The controls
  `enforce_q_limits`, `control_taps`, `distribute_slack` and `slack_weights` are
  [outer loops](../powerflow/outer_loops.md).
- `grid.voltage_mag()`, `grid.voltage_ang()` and `grid.voltage_kv()`: per unit, radians and kV, by bus.
- `grid.branch_flow_p()`: active power into each branch at its `from` end, per unit, by branch.

### Reusing the factorization

Each solve starts afresh, but keeps the symbolic factorization of the one before, as described in
[Backends and Factorization Reuse](../solvers/backends.md), so only the first pays for it. `reset()`
drops what is kept, which is of use to time a first solve again.

Many scenarios of injections are one call, in parallel:

```python
bus = grid.bus_of("bus 9")
results = grid.solve_batch([[(bus, -0.1 * k, 0.0)] for k in range(10)])   # (bus, p, q), per unit
print([r.converged for r in results], results[0].voltage_mag)
```

- `grid.solve_batch(scenarios, threads=None, start="linear", tol=1e-6, max_iter=20)`: what a scenario
  does not name keeps its value. `start="last"` starts each from the last `solve()`.
- `grid.solve_batch_scaled(scales)`: one scenario per factor on every injection.

### Linear methods

`method` selects between three solvers. `"newton_raphson"` is the default and the full nonlinear
solve; `"dc"` is real Bθ; `"linear_impedance"` is the complex constant-admittance linearization
(power-grid-model's `CalculationMethod.linear`). The two are different algorithms rather than two
spellings of one — see [DC (Bθ) Power Flow](../powerflow/dc.md) and
[The Constant-Admittance Linearization](../powerflow/linear_impedance.md).

```python
grid.solve("dc")
flows = grid.branch_flow_p()          # per unit, at each branch's `from` end
pickup = grid.dc_slack_pickup()       # [(buses, p)] per connected part
```

- `grid.dc_slack_pickup()` / `grid.dc_max_residual()` — per-island reference supply, and the
  solve's residual (round-off on a healthy network; large means `B` was ill-conditioned).
- `dc_approximation` is `"ignore_r"` (default, `b = 1/x`, what every other tool computes) or
  `"ignore_g"` (`b = x/(r²+x²)`, the exact coefficient). They differ only where `r/x` varies across
  the network — a uniform ratio makes the difference a pure rescaling of the angles. It is given to
  `compile()`, as the sensitivity factors depend on it too.

### DC sensitivity factors (PTDF and LODF)

PTDF and LODF are properties of the topology, not of an operating point, so these need no `solve()`
first. The factorization behind them is built on first use and kept.

```python
to_every_bus = grid.ptdf_row(branch=12)       # one solve
if not grid.is_radial(7):
    redistribution = grid.lodf_column(7)      # who picks up branch 7's flow if it trips
```

- `grid.ptdf_column(bus)` — `∂P_branch/∂P_bus` over every branch. `None` if the bus is in an
  island with no reference.
- `grid.ptdf_row(branch)` — the same factors over every bus, in **one** solve rather than one per
  bus (the reduced susceptance matrix is symmetric).
- `grid.lodf_column(branch)` — the fraction of that branch's flow each other branch picks up when
  it trips. `None` if the branch is radial.
- `grid.is_radial(branch)` — whether removing it would disconnect the network, in which case no
  redistribution factors exist.
- `grid.transfer_factors(injections)` — branch-flow response to an arbitrary per-bus injection
  pattern; the primitive the others are special cases of.
- `grid.outage_flows(branch, base_flows=None)` — the N-1 primitive: flows *after* that branch
  trips, one solve and no re-solve of the network. Defaults to the last solve's own flows, which then
  has to be a DC one: `grid.solve("dc"); grid.outage_flows(7)`.
- `grid.dc_contingencies(branches)` — the flows and angles of many such outages at once, in parallel.
- `grid.multi_outage_flows(branches, base_flows=None)` — N-2 and N-k, for a whole set tripping at
  once. **Not** the same as calling `outage_flows` repeatedly: each single-branch factor was
  computed on the intact network, so chaining them ignores how the outages interact.
- `grid.is_breaking_set(branches)` — whether removing the whole set would disconnect the network.
  Two individually non-radial lines can be jointly breaking, which is exactly what single-branch
  screening misses.

There is deliberately no dense-matrix accessor here: a full PTDF on `case9241pegase` is 1.19 GB and
a full LODF 2.06 GB. The Rust API offers them (`ptdf_dense`/`lodf_dense`) with those numbers in
their doc comments.

### AC contingency screening

For the full nonlinear answer rather than the DC approximation:

```python
results = grid.solve_contingencies([[b] for b in range(grid.n_branches)])
for id, (status, vm, va) in zip(grid.branch_ids(), results):
    if status != "converged" or min(vm) < 0.9:
        print(f"outage of {id}: {status}, min |V| = {min(vm):.3f}")
```

- `grid.solve_contingencies(contingencies, threads=None, start="linear", tol=1e-6, max_iter=20)` — one
  entry per scenario, each a list of branches to take out. Returns a `ContingencyResult` per
  scenario, in order, which unpacks as `(status, voltage_mag, voltage_ang)` and also has
  `iterations`. `status` is `"converged"`, `"max_iterations"` or `"singular"`; a contingency that
  leaves an unsolvable network is a screening *result*, so it does not raise. `start="last"` starts
  every outage from the last `solve()`, the solved base case.

An outage that keeps the network connected is applied in place: each worker takes the outaged
branches off its copy of the intact Y-bus, updates only the Jacobian entries they touch, solves,
and restores both, so the symbolic factorization and the Jacobian's pattern are shared across the
whole sweep, and kept between calls. Contingencies that sever the network fall back to a full
rebuild, and their orphaned buses come back pinned to zero rather than as a spurious singular
solve.

A contingency may also lose a shunt, a generator, a load or a converter. That is a change of the model:

```python
outage = model.copy()
outage.generators["gen 2"].in_service = False
outage.power_flow(enforce_q_limits=True)
```

### Switches

Closed switches make the nodes they join one bus. Those named in `retain` stay branches instead, of a
very small reactance, so each has a flow and can be opened and closed:

```python
model = gridoxide.Model.load("cgmes_folder")
grid = model.compile(retain=model.switches)      # or a list of ids
grid.solve()
flows = grid.branch_flow_p()
for id, branch, is_open in grid.switches():
    print(id, "open" if is_open else "closed", flows[branch])

grid.set_switch(id, open=True)                   # in this compiled model only
grid.solve()
```

Each one retained adds up to one bus. On SmallGrid, retaining none gives 167 buses and retaining all
gives 1,369, so keep only those you intend to operate. A switch whose two ends are one bus all the same,
by way of others that are merged, is no branch, as its position has no influence.

**A switch is an ordinary branch to everything else.** Its `branch` index works with `lodf_column`,
`outage_flows` and `solve_contingencies`, so a bus split is just a branch outage. See
[Node-Breaker Topology](../cgmes/node_breaker.md) for what that costs in accuracy.

### Whether every component solved

`solve()` raises only for a component that did not converge. One with no angle reference, or
several, is not a failure of Newton's and raises nothing; `grid.islands()` reports each component
of the last solve as a dict of `status` (`"converged"`, `"max_iterations"`, `"singular"`,
`"no_reference"`, `"ambiguous_reference"`), `buses`, `references` and `max_mismatch` (per-unit, `None`
where nothing was solved).

### More of it

- `grid.qv_curve(bus)` — the [Q-V curve](../powerflow/qv.md) of a bus.
- `grid.machine_dispatch()` — the reactive power of each machine, where several hold one bus
  ([Reactive Limits](../powerflow/q_limits.md)).
- `grid.outer_loops()`, `q_limit_switches()`, `slack_shift()`, `tap_controllers()`, `tap_positions()` and
  `remote_voltage_control()` — what the controls of the last solve did.

## Analyses that read a file

### AC sensitivity

The DC factors above are exact but blind to voltage and reactive power. `AcSensitivityModel`
differentiates a converged *AC* operating point instead — so it has a solve behind it, and the
answers are local derivatives rather than global constants. See
[AC Sensitivity Analysis](../sensitivity/ac.md) for the formulation and the trade-off.

It is a class rather than a function because there is something worth keeping between calls: one
Jacobian factorization, arbitrarily many questions.

```python
s = gridoxide.AcSensitivityModel("grid.json")

col = s.column(active_injection=2)   # bus 2 ramps — what responds?
row = s.row(branch=8)                # branch 8 is loaded — what moves it?

# Which tap has the most leverage on branch 8?
best = max(range(s.n_branches), key=lambda b: abs(row.d_transformer_ratio[b]))
```

- `AcSensitivityModel(path, s_base_va=1e6, freq_hz=50.0, tol=1e-8, max_iter=50)` — solves the power
  flow and factorizes its Jacobian. **Raises if the solve does not converge**: a derivative taken at
  a non-converged point is meaningless rather than merely imprecise.
- `s.column(...)` — the *forward* direction, one solve per variable. Pass exactly one of
  `active_injection=bus`, `reactive_injection=bus`, `transformer_ratio=branch` or
  `phase_shift=branch`, plus `terminal="from"|"to"`. Returns `d_branch_active`,
  `d_branch_reactive` (per branch) and `d_voltage_magnitude`, `d_voltage_angle` (per bus).
- `s.row(...)` — the *adjoint* direction, one solve per monitored quantity. Pass either
  `branch=` with `quantity="active"|"reactive"`, or `bus=` with `quantity="magnitude"|"angle"`.
  Returns `d_active_injection`, `d_reactive_injection` (per bus) and `d_transformer_ratio`,
  `d_phase_shift` (per branch).
- `s.n_buses`, `s.n_branches` — branch indices are lines first, then transformers.

Pick the direction by which side is small: forward when few inputs move and many outputs are
watched, adjoint when one output is watched and many inputs could move. Both cost one triangular
solve against the same factorization.

Two contracts worth knowing. A variable the solve itself determines has an identically **zero**
column — a slack bus's injection, or reactive power where the voltage is held — and that is the
correct derivative, not a gap. And a line has no tap, so its `d_transformer_ratio` and
`d_phase_shift` entries are zero rather than an error.

### DC optimal power flow

`dc_opf` answers *what should each generator produce, so demand is met at least cost without
overloading anything*. A plain function rather than a class: each solve builds its own program,
so there is nothing worth keeping between calls.

**Only present when the extension was built with the `opf` feature.** That feature needs nothing
installed — the solver is gridoxide's own interior-point method, pure Rust — so enabling it costs
only build time. Importing `gridoxide` never fails for want of a solver; `dc_opf` is simply
absent, so `hasattr(gridoxide, "dc_opf")` is the check.

```python
import gridoxide

result = gridoxide.dc_opf("grid.json")

print(result.objective)                       # total cost, $/h
for index, mw in zip(result.generator_index, result.dispatch):
    print(index, mw)

# The price spread between buses *is* the congestion.
spread = max(result.lmp) - min(result.lmp)
for b in result.binding:
    print(f"branch {b.branch} at {b.flow:.1f}/{b.rate:.1f} MW, "
          f"worth {abs(b.price):.2f} $/MWh to relieve")
```

- `dc_opf(path, data_path=None, shed_price=10000.0, allow_shedding=True,
  dc_approximation="ignore_g", solver="ipm", freq_hz=50.0)` — costs and limits come from a companion OPF
  document, defaulting to `path` with its extension replaced by `.opf.json`, which is the pair
  `gridoxide-matpower` writes. Raises if no optimal dispatch exists.
- `solver` is `"ipm"` (default), the built-in interior-point method, or `"highs"`, available only
  when the extension was also built with `opf-highs` (which links a local HiGHS). The two are
  cross-checked against each other, so this picks a dependency rather than an answer — see
  [Optimal Power Flow](../opf/index.md#why-keep-both).
- `dc_approximation` defaults to `"ignore_g"` (`b = x/(r²+x²)`), the *opposite* of
  `Model.compile`'s default and deliberately so — each matches what its own
  field's reference tools compute. The choice moves which branch binds, so it is not cosmetic;
  see [Optimal Power Flow](../opf/index.md#which-susceptance--and-why-it-is-not-a-detail).
- `result.objective` — total cost, $/h.
- `result.dispatch` / `result.generator_index` — MW per generator, and the source case's own
  generator index for each, so results match back to the case file.
- `result.lmp` — **locational marginal price** per bus, $/MWh: the cost of serving one more MW
  there. Uniform when nothing is congested.
- `result.flows`, `result.angles` — per branch and per bus.

### AC optimal power flow

`ac_opf` solves the full problem `dc_opf` linearizes — real voltage magnitudes, reactive power
and losses, optimizing generator active *and* reactive output together.

```python
r = gridoxide.ac_opf("grid.json")

print(f"{r.objective:.2f} $/h in {r.iterations} iterations")
print(f"largest violation: {r.violation:.2e} pu")
print(f"voltage range: {min(r.magnitudes):.4f} - {max(r.magnitudes):.4f} pu")

for index, p, q in zip(r.generator_index, r.p_gen, r.q_gen):
    print(f"generator {index}: {p:8.2f} MW  {q:8.2f} MVAr")
```

- `OptimalPowerFlowModel.from_matpower(path, solver="nlp", tol=1e-8, max_iter=3000)` reads a
  MATPOWER `.m` case with its `gencost` directly and solves on `solve(init="proportional")`
  (`init="flat"` starts generators at mid-range, as MATPOWER does); `solver="ipopt"` needs
  the `opf-ipopt` feature. `objective`, `iterations`, `violation`, `voltage_mag()`,
  `voltage_ang()`, `nodes()` (bus number, index) and `dispatch()` (gen row, MW, MVAr). See
  [Optimal Power Flow](../opf/index.md#matpower-cases-read-directly).
- `ac_opf(path, data_path=None, enforce_limits=True, max_iterations=3000, tolerance=1e-8,
  freq_hz=50.0)` — the companion document supplies costs, branch ratings *and* per-bus voltage
  limits. Raises if no first-order point is reached.
- `result.p_gen` / `result.q_gen` — MW and MVAr per generator.
- `result.magnitudes`, `result.angles` — per-unit and radians, per bus.
- `result.lmp_p`, `result.lmp_q` — active and reactive prices, $/MWh and $/MVArh.
- `result.flows` — `(P, Q)` entering each branch at its from-terminal.
- `result.violation` — **part of the answer, not diagnostics.** AC-OPF is nonconvex, so the
  objective is a *local* optimum and a lower cost at an infeasible point is not a better one.
  Reported so a caller can tell the two apart; see
  [Optimal Power Flow](../opf/index.md#ac-opf).
- `result.shed` — MW of unserved demand per load. All zero on a case that can be served; with
  `allow_shedding=False` such a case raises instead, which is sometimes the answer wanted.
- `result.binding` — the branches at their limit, each with `branch`, `flow`, `rate` and
  `price`.

Costs, limits and ratings are not in the PGM network document — it has nowhere to put them — so
`gridoxide-matpower` writes both files from a MATPOWER case:

```bash
python -m gridoxide.matpower case14.m case14.json    # also writes case14.opf.json
```

### Short-circuit calculation

`short_circuit` is a plain function, not a class: it is a single direct solve with nothing worth
caching between calls, because the fault's boundary conditions change the matrix itself. The fault
is declared in the document as power-grid-model's `fault` component. See
[The Short-Circuit Problem](../short_circuit/index.md).

```python
result = gridoxide.short_circuit("grid.json", scaling="max")

for fault in result.faults:
    print(fault.id, fault.i_f)          # per-phase current, amperes

# A two-phase fault clear of ground has no zero-sequence component at all —
# the sharpest available check that a result is sane.
for node in result.nodes:
    zero, positive, negative = node.sequence
```

- `short_circuit(path, scaling="max", s_base_va=1e6, freq_hz=50.0)` — `scaling` picks the IEC 60909
  voltage factor `c`: `"max"` for the largest current (what equipment ratings are sized against),
  `"min"` for the smallest (the protection-sensitivity study).
- `result.nodes` — per node: `u_pu`, `u_angle`, `u` (line-to-neutral volts), `energized`, and
  `sequence` as `(zero, positive, negative)` magnitudes.
- `result.faults` — per fault: `i_f`, `i_f_angle`, per phase.
- `result.sources` — each source's contribution, `i` and `i_angle`.

### Security analysis

`gridoxide.security_analysis(profiles, co_files)` solves a model's base case and each contingency of its CO files,
holds each terminal's current against its limits and writes a SAR: see
[Security Analysis and the SAR](../cgmes/security_analysis.md).

## Backends available from Python

| Backend | Notes |
|---|---|
| `"klu_native"` (default) | From-scratch Rust translation of SuiteSparse KLU, always available in the wheel; about six times faster than `"scalar"` on large networks. |
| `"scalar"` | Sparse LU via `faer`, no special build requirements. |
| `"block"` | Block-structured variant (one 2×2 block per bus); faster on some topologies. |

Two further backends exist in the source tree but are **not** in the published wheel, since they
need extra system dependencies at build time — build from source with the matching Cargo feature:

- `"klu"` — links vendored SuiteSparse C directly (`--features python,klu`).
- `"pardiso"` — Intel oneMKL's PARDISO solver (`--features python,pardiso`, needs `MKLROOT` set).

See [Backends and Factorization Reuse](../solvers/backends.md) for what each one actually does and
how they compare.

## Building input grids

Two helpers produce or convert PGM JSON, so a working grid doesn't require hand-writing one. Both
ship in the pip package itself and are installed as console scripts:

- `gridoxide.generate_grid` — synthetic radial MV/LV distribution grid generator at any scale, pure
  stdlib, no extra dependencies:

  ```python
  from gridoxide.generate_grid import generate
  generate(target_nodes=2200, seed=42, out_path="grid.json")  # ~2,600 nodes
  ```

  or `gridoxide-generate-grid grid.json --target-nodes 2200 --seed 42`.

- `gridoxide.matpower` (needs `pip install gridoxide[matpower]`) — converts a raw MATPOWER `.m`/`.mat`
  case into PGM JSON:

  ```python
  from gridoxide.matpower import convert
  convert("case14.m", "case14.json")
  ```

  or `gridoxide-matpower case14.m case14.json`.

`scripts/bench/generate_grid.py` and `matpower_to_pgm.py` are thin CLI wrappers delegating to these
same package modules, so the conversion logic only lives in one place.

There is deliberately no pandapower-based converter: it would pull in the full pandapower +
power-grid-model-io dependency chain, and `gridoxide.matpower` already covers the same real-world
test-case grids straight from their original MATPOWER sources. If you already have a
`pandapower.pandapowerNet` and pandapower installed, `scripts/bench/convert_pandapower_case.py` in
the main repo is a standalone (not packaged) converter.

## How the extension is built

`src/python.rs` exposes `PersistentSolver` and PGM-JSON loading as `gridoxide._gridoxide`, a private
compiled extension module built with [maturin](https://www.maturin.rs/):

```bash
maturin develop --release --features python,klu
```

It is gated entirely behind the opt-in `python` Cargo feature and compiled by nothing else, so a
plain `cargo build`/`cargo test` never touches it — the feature must never be combined with a plain
`cargo` invocation.

This is a mixed Rust/Python maturin project (`pyproject.toml`'s `python-source = "python"` plus
`module-name = "gridoxide._gridoxide"`): pure-Python code lives in `python/gridoxide/` and ships in
the same wheel as the compiled extension, re-exported through `python/gridoxide/__init__.py` so
callers only ever write `import gridoxide`.

`python/tests/` holds a pytest suite (`scalar`/`block` only — no `klu`, matching what's published)
checked against this project's own committed PGM reference fixtures, run by
`.github/workflows/python.yml` on every push/PR. `.github/workflows/pypi.yml` builds wheels
(Linux/Windows/macOS) plus an sdist and publishes to PyPI via
[trusted publishing](https://docs.pypi.org/trusted-publishers/) on `v*` tags. The published wheel
**deliberately omits the `klu` backend** — LGPL-2.1-or-later vendored SuiteSparse source, plus a C
compiler and libclang needed on every target platform. See
[Provenance and Licensing](../reference/provenance.md).
