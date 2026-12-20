# gridoxide

Python bindings for [`gridoxide`](https://github.com/m-mirz/gridoxide), a Rust AC power flow and
state estimation solver, both Newton-based with a sparse Jacobian (via
[`faer`](https://crates.io/crates/faer)).

Grids are loaded from [power-grid-model (PGM)](https://github.com/PowerGridModel/power-grid-model) JSON
input files, MATPOWER cases and CGMES profiles. Repeated solves on one grid reuse a cached symbolic
factorization, so scenario sweeps and time-series runs only pay the fill-reducing-ordering cost once.

## Install

```bash
pip install gridoxide
```

Prebuilt wheels are published for Linux (x86_64), Windows, and macOS (arm64).

## Quickstart

```python
import gridoxide

model = gridoxide.Model.load("grid.json")
result = model.power_flow()
print(result.v_pu)    # node id to voltage, per unit
print(result.angle)   # node id to angle, degrees

model.loads["9"].p = 0.5   # MW
print(model.power_flow().v_pu)
```

`grid.json` is a PGM-format input file, e.g.:

```json
{
  "version": "1.0",
  "type": "input",
  "is_batch": false,
  "attributes": {},
  "data": {
    "node": [
      {"id": 1, "u_rated": 10500.0},
      {"id": 2, "u_rated": 10500.0}
    ],
    "line": [
      {"id": 3, "from_node": 1, "to_node": 2, "from_status": 1, "to_status": 1,
       "r1": 0.25, "x1": 0.2, "c1": 1e-06, "tan1": 0.0,
       "r0": 0.25, "x0": 0.2, "c0": 1e-06, "tan0": 0.0, "i_n": 1000.0}
    ],
    "sym_load": [
      {"id": 9, "node": 2, "status": 1, "type": 0, "p_specified": 10000.0, "q_specified": 2000.0}
    ],
    "source": [
      {"id": 4, "node": 1, "status": 1, "u_ref": 1.0, "sk": 1e10, "rx_ratio": 0.1, "z01_ratio": 1.0}
    ]
  }
}
```

## Many runs on one grid

`Model.compile()` makes a `CompiledModel`: the grid as the solvers take it, by index and in per unit. It
is a snapshot, so a later change to the model does not reach it. Only its first solve pays for the
symbolic factorization.

```python
grid = model.compile()
grid.solve()
print(dict(zip(grid.bus_ids(), grid.voltage_mag())))

# One list of (bus, p, q) per scenario, per unit of grid.base_mva. The rest keeps its values.
bus = grid.bus_of("2")
for result in grid.solve_batch([[(bus, -0.01 * k, 0.0)] for k in range(100)]):
    print(result.converged, result.voltage_mag[bus])

# Every outage of one branch.
for id, result in zip(grid.branch_ids(), grid.solve_contingencies([[b] for b in range(grid.n_branches)])):
    print(id, result.status)
```

## Building input grids

Two helpers produce or convert PGM JSON, so a working grid doesn't require hand-writing one:

- `gridoxide.generate_grid` — generates a synthetic radial MV/LV distribution grid at any scale, no
  extra dependencies needed:

  ```python
  from gridoxide.generate_grid import generate
  generate(target_nodes=2200, seed=42, out_path="grid.json")  # ~2,600 nodes
  ```

  or from the shell: `gridoxide-generate-grid grid.json --target-nodes 2200 --seed 42`.

- `Model.load("case14.m")` reads a MATPOWER `.m` case directly, and its power flow is the problem
  MATPOWER's `runpf` solves. See
  [Reading MATPOWER Input](https://github.com/m-mirz/gridoxide/blob/main/docs/src/import/matpower.md).

- `gridoxide.matpower` (needs `pip install gridoxide[matpower]`) — converts a raw MATPOWER case
  (`.m` or `.mat`) into PGM JSON, for tools that read PGM. It cannot carry a case exactly: PGM's
  slack is a source behind an impedance, and its transformers hold phase shifts in 30° steps only:

  ```python
  from gridoxide.matpower import convert
  convert("case14.m", "case14.json")
  ```

  or `gridoxide-matpower case14.m case14.json`.

`gridoxide` deliberately has no pandapower-based converter: it would need the full pandapower +
power-grid-model-io dependency chain, and `gridoxide.matpower` already covers the same real-world
test-case grids straight from their original MATPOWER source files without it. If you already have a
`pandapower.pandapowerNet` object and pandapower installed, see
[`scripts/bench/convert_pandapower_case.py`](https://github.com/m-mirz/gridoxide/blob/main/scripts/bench/convert_pandapower_case.py)
in the main repo for a standalone (not part of this package) converter.

## API

- `Model.load(path)` reads a grid, and `model.power_flow()` and `model.optimal_power_flow()` analyse it.
  Elements are in tables by their ids (`model.lines`, `model.loads`, ...), in MW, kV and ohm.
- `model.compile(backend="klu_native")` makes a `CompiledModel` with `solve()`, batches, contingencies, DC
  sensitivity factors and Q-V curves.

The [Python guide](https://github.com/m-mirz/gridoxide/blob/main/docs/src/getting_started/python.md) has
all of it.

### Backends

`backend` selects the linear solver used inside the Newton-Raphson Jacobian:

| Backend | Notes |
|---|---|
| `"klu_native"` (default) | From-scratch Rust translation of SuiteSparse KLU, always available in this wheel; about six times faster than `"scalar"` on large networks. |
| `"scalar"` | Sparse LU via `faer`, no special build requirements. |
| `"block"` | Block-structured variant of the same solver (one 2×2 block per bus); faster on some topologies. |

Two additional backends exist in the source tree but are **not** included in the published wheel, since
they need extra system dependencies at build time — build gridoxide from source with the matching Cargo
feature to use them:

- `"klu"` — links vendored SuiteSparse C directly (`--features python,klu`).
- `"pardiso"` — Intel oneMKL's PARDISO solver (`--features python,pardiso`, needs `MKLROOT` set).

### Batched power flow on an NVIDIA GPU

Not in the published wheel either: `GpuBatchSolver` needs a build with `--features python,gpu`, with
cuDSS 1.0 or later (`CUDSS_DIR`) and the CUDA 12 toolkit, or the image `docker/gpu/Dockerfile` builds. It
solves `solve_batch`'s scenarios (`solve_sweep`) and `solve_contingencies`' outage lists on the GPU, every scenario to
its own convergence, from the model's last `solve()`:

```python
model = gridoxide.Model.load("case9241pegase.m").compile()
model.solve()
gpu = gridoxide.GpuBatchSolver(model, capacity=1024)  # keeps its analysis for every later call
results = gpu.solve_sweep(scenarios)                 # one BatchResult per scenario, as on the CPU
outages = gpu.solve_contingencies([[b] for b in range(model.n_branches)])
```

Outages that split the network are solved on the CPU. On an A100 the GPU pays only on large networks and
large batches; the CPU's `solve_batch` on all cores is faster on most cases.

## State estimation

`StateEstimationModel` recovers the most likely grid state from measurements, rather than computing
voltages from known injections. Its input is a PGM document carrying `sym_voltage_sensor` and/or
`sym_power_sensor` entries — and notably it does *not* need `p_specified` on its loads or `u_ref` on
its sources, since those are quantities the estimator solves for rather than inputs it consumes.

```python
import gridoxide

model = gridoxide.StateEstimationModel.from_pgm_json("grid_with_sensors.json")
model.solve()

print(model.voltage_mag())      # per-unit magnitude, one entry per bus
print(model.voltage_ang())      # radians
print(model.residuals())        # z - h(x), one per measurement
print(model.objective)          # J(x) = 1/2 r^T W r
```

A converged estimate is not automatically a trustworthy one, so two analyses come with it:

```python
# What the measurements fail to determine, as (bus, "angle" | "magnitude").
# Empty means fully observable. Entries beyond the physical node count are
# gridoxide's own synthesized buses (one virtual slack bus per source), which
# are expected whenever a source's own power is unmeasured.
print(model.observability())

# (chi_squared, degrees_of_freedom, p_value, [(measurement_index, normalized_residual), ...])
# p below 0.05 conventionally means the measurements are not merely noisy;
# a normalized residual above 3 conventionally identifies the culprit.
print(model.bad_data())
```

`from_pgm_json` takes `backend`, `tol`, `max_iter`, `s_base_va` and `freq_hz`. Every backend produces the same estimate — the gain matrix is an ordinary square
sparse system — so the choice is performance only.

### From a MATPOWER case

A `.m` case is read with no conversion to PGM
in between, so phase shifts and transformer line charging are exactly the case's. Measurements are
given in MATPOWER's own terms: buses by number, branches by their 0-based row in `mpc.branch`, values
and sigmas in per unit (|V|) or MW and MVAr.

```python
measurements = [
    ("vm", 1, 1.06, 0.004),          # |V| at bus 1, p.u.
    ("p_inj", 2, 18.3, 0.5),         # injection at bus 2, MW, generation less load
    ("q_inj", 2, 30.9, 0.5),         # MVAr
    ("p_from", 0, 156.9, 3.2),       # flow at the from end of branch row 0, MW
    ("q_to", 0, 27.6, 0.7),          # at its to end, MVAr ("p_to" likewise)
    # ...
]
model = gridoxide.StateEstimationModel.from_matpower("case14.m", measurements)
model.solve()
```

The case's reference bus is the angle reference; its magnitude is estimated like any other bus's. No
bus is held at zero injection: a bus without load or generator injects what its measurements say.

### Options on a PGM document

- `zero_injection=False` drops the constraint that holds every node without a load or generator at
  exactly zero injection, as power-grid-model does. What remains is plain weighted least squares,
  which is what most textbook estimators solve. A node without sensors is then unobservable.
- `ideal_sources=True` makes each `source`'s node the slack, with no impedance behind it, instead of
  power-grid-model's virtual bus behind the source impedance. A sensor on the source then reads part
  of its node's injection. Symmetric only.

## License

gridoxide's own code is Apache-2.0. A default build (and this published wheel) also always bundles
`crates/gridoxide-sparse/src/klu_native/`, a from-scratch Rust translation of vendored SuiteSparse AMD/BTF/KLU source
(BSD-3-Clause for the AMD-derived pieces, LGPL-2.1-or-later for the BTF/KLU-derived pieces) — see the
[main README's License section](https://github.com/m-mirz/gridoxide#license) for the full breakdown.
