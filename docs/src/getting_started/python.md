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
JSON input files, MATPOWER cases, UCTE-DEF and IIDM files, and CGMES profiles. `python/README.md` in the repository is the
package's own PyPI landing page and carries a full worked example of the PGM format.

## One grid, several analyses

`gridoxide.Model` loads a grid once, to be changed by the ids of its equipment and analysed again: see
[The Model](./model.md). Many power flows at once (`power_flows`), the DC power flow and its sensitivity
factors (`dc_power_flow`), Q-V curves and the network as arrays (`arrays`) are there too. Continuation and
AC sensitivities each still read a file of their own, as does `gridoxide.dynamics`, beside
`Model.simulate`.

### The power flow's options

```python
result = model.power_flow(
    enforce_q_limits=True,     # a generator at a reactive limit stops holding its voltage
    control_taps=True,         # tap changers with a `control` move to hold it
    sharing="equal",           # who takes up the imbalance
    init="flat",               # where Newton's method starts
)
result.taps, result.remote, result.notes, result.unsupplied, result.islands, result.q_limited
```

- `sharing` is `"reference"` (the default: what is at the angle reference), `"capability"` (the
  generators in service that participate, by their `p_max`) or `"equal"` (the nodes where a generator
  holds a voltage, each alike).
- `init` is `"linear_impedance"` (the default), `"flat"` (1 per unit and the set-points) or `"dc"` (the
  angles of a DC power flow).
- `method="linear_impedance"` is one linear solve with every load and generator a constant admittance
  (power-grid-model's `CalculationMethod.linear`): a start, not a solution. See
  [The Constant-Admittance Linearization](../powerflow/linear_impedance.md). The DC power flow, which is
  another algorithm, is `model.dc_power_flow()`: see [DC (Bθ) Power Flow](../powerflow/dc.md).
- The controls are [outer loops](../powerflow/outer_loops.md). The result's `taps` says where each tap
  changer went, and `remote` what each generator or converter that holds the voltage of another node
  reached. The model keeps its own positions and set-points.

The model keeps the symbolic factorization of its last power flow, as described in
[Backends and Factorization Reuse](../solvers/backends.md), so after a change of a value only the first
solve pays for it.

A contingency that loses a shunt, a generator, a load or a converter is a change of the model:

```python
outage = model.copy()
outage.generators["gen 2"].in_service = False
outage.power_flow(enforce_q_limits=True)
```

Closed switches make the nodes they join one bus. To open one, set its `open` and solve again: the
buses are made anew. [Node-Breaker Topology](../cgmes/node_breaker.md) says how Rust keeps switches as
branches instead.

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
  `Model.dc_power_flow`'s default and deliberately so — each matches what its own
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

### Security analysis

`Model.security_analysis` solves [a model](./model.md#security-analysis) and each contingency, and holds what flows
against the limits. `gridoxide.read_contingencies` reads the contingencies from CGMES's CO files, and the result's
`to_sar` writes a SAR: see [Security Analysis and the SAR](../cgmes/security_analysis.md).

## Backends available from Python

`model.power_flows(..., backend=...)` takes one of these; `model.power_flow()` uses the default.

| Backend | Notes |
|---|---|
| `"klu_native"` (default) | From-scratch Rust translation of SuiteSparse KLU, always available in the wheel; about six times faster than `"scalar"` on large networks. |
| `"scalar"` | Sparse LU via `faer`, no special build requirements. |
| `"block"` | Block-structured variant (one 2×2 block per bus); faster on some topologies. |

Two further backends exist in the source tree but are **not** in the published wheel, since they
need extra system dependencies at build time — build from source with the matching Cargo feature:

- `"klu"` — links vendored SuiteSparse C directly (`--features python,klu`).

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
