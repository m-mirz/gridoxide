# Checks and measurements

How gridoxide compares with other tools, in speed and in accuracy, is measured in
[grid-bench](https://github.com/m-mirz/grid-bench). Here is what checks gridoxide against equations and
reference solutions, and what measures choices inside it:

| Script or example | What it does |
|---|---|
| `check_matpower_residual.py` | a solved MATPOWER case, put into the case's own equations |
| `check_dc_matpower.py` | the DC power flow, against MATPOWER's formulation |
| `check_cgmes_sv_consistency.py` | whether a CGMES grid's published voltages fit its own equipment |
| `cross_validate_cgmes_microgrid_be.py` | a CGMES import and power flow, against pypowsybl's |
| `jax_oracle.py` | the batched power flow, against a second implementation in JAX |
| `ucte_reference.py`, `iidm_reference.py` | write pypowsybl's solutions the Rust tests compare with |
| `bench_batch.py` | a batch over the number of threads |
| `nsys_batch_breakdown.py` | where a GPU batch's time goes, from an Nsight Systems trace |
| `matpower_to_pgm.py` | converts a MATPOWER case to the JSON the examples read |

`bench_network`, `bench_dc`, `bench_contingency` and `bench_se` in `crates/gridoxide/examples/` time one
calculation each; their first lines say how to run them.

The scripts need the Python bindings, `numpy` and `scipy`, and the MATPOWER cases:

```bash
git submodule update --init testdata/benchmark-grids
maturin develop -m crates/gridoxide/Cargo.toml --release
```

They convert the cases on first use and keep them in `scripts/bench/.case-cache/`, which git ignores.
`gridoxide-generate-grid grid.json --target-nodes 2200` makes a radial medium and low voltage grid of any size.

## The power flow against MATPOWER's equations

```bash
python3 scripts/bench/check_matpower_residual.py --all [--zero-phase-shifts]
```

A MATPOWER case is the input of a power flow, not a solution, but it states the equations a solution must
satisfy. The script builds the admittance matrix from the `.m` file as `makeYbus.m` does and evaluates
`V .* conj(Ybus @ V) - S`: P at every PV and PQ bus, Q at every PQ bus.

The residual is 0.0000 MVA on five of the twelve cases. On the other seven it is with
`--zero-phase-shifts`: the conversion rounds a transformer's angle to a multiple of 60 degrees, as the
JSON format has no other, which drops every phase shift of these cases.

## The DC power flow against MATPOWER's formulation

`check_dc_matpower.py` rebuilds the DC system straight from each `.m` file following `makeBdc.m`
and `dcpf.m`, then pushes *both* angle vectors through the same `Pf = (Bf·Va + Pfinj)·baseMVA` so
the comparison lands on branch flows in MW and needs no mapping between MATPOWER's branch rows and
gridoxide's flat branch index. No second tool is used as a reference — this is the same
self-contained approach as `check_matpower_residual.py`, and it is what the in-repo oracle
(`dc_flows_match_the_lossless_ac_limit`, which checks DC against gridoxide's *own* AC branch-flow
code) structurally cannot provide.

```bash
python scripts/bench/check_dc_matpower.py --all --zero-phase-shifts
```

| Case | Buses | Branches | max Δangle | max Δflow | peak flow |
|---|---|---|---|---|---|
| case14 | 14 | 20 | 2.2e-14° | 2.1e-13 MW | 147.8 MW |
| case118 | 118 | 186 | 4.0e-13° | 4.4e-12 MW | 450.0 MW |
| case_illinois200 | 200 | 245 | 3.8e-13° | 4.0e-12 MW | 371.8 MW |
| case300 | 300 | 411 | 1.6e-13° | 5.7e-12 MW | 1292.0 MW |
| case1354pegase | 1,354 | 1,991 | 2.3e-12° | 3.0e-10 MW | 1504.8 MW |
| case1888rte | 1,888 | 2,531 | 1.2e-11° | 2.9e-10 MW | 1456.7 MW |
| case2848rte | 2,848 | 3,776 | 2.1e-12° | 7.1e-11 MW | 1442.0 MW |
| case2869pegase | 2,869 | 4,582 | 6.8e-12° | 1.8e-10 MW | 1585.8 MW |
| case3120sp | 3,120 | 3,693 | 1.8e-11° | 5.1e-10 MW | 850.2 MW |
| case6495rte | 6,495 | 9,019 | 6.9e-12° | 3.7e-10 MW | 1527.0 MW |
| case6515rte | 6,515 | 9,037 | 1.4e-11° | 3.1e-10 MW | 1519.5 MW |
| case9241pegase | 9,241 | 16,049 | 1.6e-10° | 1.1e-9 MW | 1946.0 MW |

**Exact agreement on all twelve** — the worst disagreement across the suite is 1.1e-9 MW against
peak flows of ~1,900 MW, i.e. round-off. gridoxide's Bθ is the same formulation MATPOWER computes,
including the phase-shift and transformer-ratio conventions, and bus shunt conductance as a constant
load at |V| = 1.

`--zero-phase-shifts` is there because `gridoxide.matpower` rounds `angle` to the nearest 60-degree clock
position, which for every shift in these cases means dropping it. Without the flag the
disagreement reaches **5.1e4 MW** on case1888rte — and its max Δangle comes out at 9.92°, which is
that case's known 9.95-degree shifter. This is the same conversion loss `check_matpower_residual.py`
documents for AC, and it bites far harder here, because a phase shift enters the DC right-hand
side directly rather than as a second-order term. It is a limitation of the PGM conversion, not of
the DC solver: `crates/gridoxide/tests/dc_powerflow_test.rs` exercises phase shifters natively and matches the AC
limit to 1e-6.

## CGMES

```bash
python3 scripts/bench/cross_validate_cgmes_microgrid_be.py
```

imports and solves MicroGrid-BE-MAS with gridoxide and with pypowsybl, on the same slack bus and without
reactive limits. They agree to 0.03% in voltage and 0.01 degrees in angle.

```bash
python3 scripts/bench/check_cgmes_sv_consistency.py RealGrid
```

compares the voltage ratio published for each two-winding transformer with its `ratedU` and tap position.
On RealGrid 83 of 1,461 transformers miss that ratio by more than 5%, and four by 70-87%: the low voltage
sides of four 63/20 kV transformers, published at 10.76-11.88 kV. No tap position gives that, so a
solution's largest deviations from RealGrid's published voltages are the data's. Without the 140 buses on
such transformers the largest is 4.3% instead of 93%, and the median stays at 0.02%.

## A batch over the number of threads

```bash
python3 scripts/bench/bench_batch.py scripts/bench/.case-cache/case9241pegase.json klu 256
```

times one grid with many injections, uniform load scalings of ±20% from a fixed seed, and requires the
voltages to agree across thread counts to 1e-12. AMD Ryzen 7 250 (8 cores, 16 threads, 16 MiB shared L3),
256 scenarios, `klu`, the third run in a row:

| threads | case9241pegase ms/solve | speedup | case1354pegase ms/solve | speedup |
|---|---|---|---|---|
| 1 | 28.04 | 1.00x | 2.384 | 1.00x |
| 2 | 15.75 | 1.78x | 1.369 | 1.74x |
| 4 | 10.33 | 2.72x | 0.914 | 2.61x |
| 8 | 7.91 | **3.55x** | 0.680 | **3.51x** |
| 16 | 7.71 | 3.64x (SMT) | 0.721 | 3.30x (SMT, *slower*) |

A laptop's first, cold run is faster than any that follows, so compare two versions by alternating them.

The scaling is the hardware's:

| Factor | Effect | Cumulative ceiling |
|---|---|---|
| 8 physical cores (16 logical is SMT2) | 8x | 8.0x |
| All-core clock throttle (2,977 → 2,236 MHz, from `/proc/cpuinfo` under load) | x0.75 | 6.0x |
| Shared-L3 / memory-bandwidth contention | remainder | **~3.5x observed** |

Eight processes of one thread scale as eight threads of one process do (3.96x and 3.91x), so the threads do
not hold each other up. The batch is bound by memory bandwidth.

## A second implementation in JAX

`jax_oracle.py` is a batched AC power flow in JAX (f64, CPU, dense). It is slow on purpose and no measure of
speed.

```bash
python3 -m venv .venv-jax
.venv-jax/bin/pip install jax numpy maturin
VIRTUAL_ENV=$PWD/.venv-jax .venv-jax/bin/maturin develop -m crates/gridoxide/Cargo.toml --release --features python,klu
.venv-jax/bin/python scripts/bench/jax_oracle.py scripts/bench/.case-cache/case118.json 8
```

It consumes gridoxide's *own* Y-bus and bus arrays (`Model.arrays()`: `ybus`, `bus_spec`, `initial_guess`,
`zip_term_counts`) rather than re-deriving the model. That is the point: if the oracle built its own model, a
disagreement could equally be a converter difference as a solver bug. Max |dVm| against `klu`:

| case | buses | 1. oracle vs klu | 2. **BDE vs independent** | 3. oracle vs the batch by id |
|---|---|---|---|---|
| case14 | 15 | 2.2e-16 | 2.2e-16 | 6.7e-16 |
| case118 | 119 | 1.4e-15 | 6.7e-16 | 1.9e-15 |
| case_illinois200 | 201 | 8.2e-15 | 2.0e-14 | 6.5e-11 |
| case300 | 301 | 2.1e-14 | 1.9e-14 | 1.0e-13 |
| case1354pegase | 1,355 | 3.2e-14 | 7.3e-14 | 8.9e-14 |
| case1888rte | 1,889 | 1.4e-13 | 2.6e-13 | 3.1e-12 |

Check 3 scales every load and every generator's output by id in `Model.power_flows`, and the oracle works
out the same change per bus from those ids on its own, so it also checks how a change by id reaches the
buses. Eight scenarios each, fewer where the dense solve caps them (four on case1354pegase, three on
case1888rte).

**Column 2 is the one that matters.** Stacking B scenarios into one block-diagonal matrix and taking a single
LU should be equivalent to B independent solves — what lets an AMD GPU path work without a batched
refactorization API. The check finds
machine-precision agreement and exactly matching per-scenario iteration counts on every case.

Scope limits: constant-power injections only (ZIP terms asserted absent), dense Jacobian so B is auto-capped
and case9241pegase is out of reach, no Q-limit enforcement or island partitioning.

Check 2 compares two paths that share their indexing, so it says nothing unless check 1 passes.

## DC power flow and sensitivity factors

```bash
python3 scripts/bench/matpower_to_pgm.py testdata/benchmark-grids/matpower/case9241pegase.m /tmp/case9241pegase.json
cargo run --release --example bench_dc -- /tmp/case9241pegase.json 20 solve   # or ptdf, lodf, batch, n2
```

`solve` is one full `dc_power_flow` per repeat — branch reduction, island partition, one
factorization per island, back-substitution and branch flows. The AC column is
`crates/gridoxide/examples/bench_network.rs` in `warm` mode with the `scalar` backend, the slowest of the
four: against `klu_native` the ratio is smaller.

| Case | Buses | Branches | DC solve | AC solve (warm, scalar) | Speedup |
|---|---|---|---|---|---|
| case118 | 119 | 187 | 0.046 ms | 0.197 ms | 4.3x |
| case1354pegase | 1,355 | 1,992 | 1.268 ms | 8.550 ms | 6.7x |
| case9241pegase | 9,242 | 16,050 | 13.40 ms | 106.4 ms | 7.9x |

The gap widens with size, which is what the two methods' structure predicts: DC pays one
factorization while AC pays one *per iteration* (4–5 of them here), and the per-iteration Jacobian
refill grows with the network too.

Sensitivity sweeps produce every column once — `ptdf` over every bus, `lodf` over every branch —
against a single factorization built in `DcSensitivity::new`:

| Case | PTDF sweep | per column | LODF sweep | per column |
|---|---|---|---|---|
| case118 | 0.389 ms (119 cols) | 3.3 µs | 0.609 ms (177 cols) | 3.4 µs |
| case1354pegase | 30.5 ms (1,355 cols) | 23.3 µs | 45.5 ms (1,430 cols) | 31.8 µs |
| case9241pegase | — | — | 2,848 ms (14,384 cols) | 198 µs |

The case9241pegase LODF sweep produces 14,384 columns from 16,050 branches; the remaining 1,666
are radial or carry no DC flow, and return `None` without a back-substitution.

The per-column figure is the one worth quoting, and it is the entire argument for
`sparse::RealFactorization`: these are `n` triangular solves against **one** factorization. Routing
them through `solver::LinearSolver`, whose contract refactorizes on every call, would have made a
PTDF sweep `n` factorizations rather than one — at case1354pegase that is the difference between
23 µs and something on the order of a full DC solve, per column.

Note that neither sweep materializes a dense matrix. At case9241pegase a dense PTDF is 1.19 GB and
a dense LODF 2.06 GB; the column API exists so that cost is optional.

`linear::batch::DcBatchSolver` runs many bus-injection scenarios against **one** numeric
factorization for the whole batch — `B` depends only on topology, so a scenario changes nothing but
the right-hand side. `./target/release/examples/bench_dc <case> 2000 batch`:

| Case | Independent solve | Batched, per scenario | Speedup |
|---|---|---|---|
| case118 | 0.046 ms | 0.0051 ms | 9.0x |
| case1354pegase | 1.268 ms | 0.0373 ms | 34x |
| case9241pegase | 13.40 ms | 0.2423 ms | 55x |

The ratio grows with size because the factorization is what gets hoisted, and it is the part that
scales worst. This is a stronger guarantee than `batch::BatchSolver` can offer on the AC side, which
reuses only the *symbolic* half — Newton's Jacobian changes numerically at every iteration of every
scenario, so the numeric factorization cannot be shared.

N-2 screening via `DcSensitivity::multi_outage_flows`, over every pair drawn from the first 200
branches (`./target/release/examples/bench_dc <case> 200 n2`). Removing `k` branches is a rank-`k`
update, so each pair costs `k` triangular solves plus one `k × k` dense solve — never a
refactorization:

| Case | Pairs screened | Solvable | per solvable pair | Full DC re-solve | Speedup |
|---|---|---|---|---|---|
| case118 | 17,391 | 15,502 | 0.0050 ms | 0.046 ms | 9.2x |
| case1354pegase | 19,900 | 9,017 | 0.0966 ms | 1.268 ms | 13x |
| case9241pegase | 19,900 | 18,432 | 0.3955 ms | 13.40 ms | 34x |

The unsolvable pairs are *breaking sets* — removing both branches disconnects the network, so no
post-outage flow exists and `multi_outage_flows` returns `None` without a solve. They are the case
single-branch screening misses entirely: two parallel lines are each individually non-radial, but
together they may be the only path.

DC has no convergence tolerance — it is a direct solve — so the meaningful quantity is the
factorization residual `max |Σ(flows out of bus) − P_bus|`, reported as
`DcSolution::max_residual`:

| Case | Buses | max residual (p.u.) |
|---|---|---|
| case118 | 119 | 1.3e-12 |
| case1354pegase | 1,355 | 2.8e-10 |
| case9241pegase | 9,242 | 1.3e-9 |

All round-off, growing with problem size as expected. Two observations from this run worth
recording:

- **case9241pegase contains 16 branches with negative reactance** — series capacitors, which
  `dc_power_flow` reports through `DcSolution::negative_reactance_branches` rather than passing over
  in silence. They make `B` indefinite without making it singular. This is the case that justifies
  `dc_branches` guarding the PGM-link sign on the *exact admittance constant* rather than on
  `x < 0` generally: a blanket clamp would have silently corrupted 16 real branches here.
- **Residual is the early-warning signal for clamped zero-impedance branches.** A clamped branch
  carries `b ≈ 2.8e5` against ordinary branches' `b ≈ 5–50`, spreading `B`'s condition number by
  four orders of magnitude — and unlike Newton, DC has no iterative refinement to hide that behind.
  On `testdata/pgm/powerflow/link/dummy-test`, which is full of them, the residual still comes in
  under 1e-9 (asserted in `crates/gridoxide/tests/dc_powerflow_test.rs`).

## AC N-1

`crates/gridoxide/examples/bench_contingency.rs`, sweeping single-branch outages through
`batch::BatchSolver::solve_contingencies` and comparing against solving each outaged network
independently — the same work with no factorization reuse, which is what a naive contingency loop
does.

```bash
cargo build --release --example bench_contingency
./target/release/examples/bench_contingency /tmp/case9241pegase.json 60 klu_native
```

**Both sides run single-threaded**, so this isolates factorization reuse from parallelism; the
`solve_contingencies` sweep parallelizes on top of what is shown here.

| Case | Outages swept | Severing | Batched | Independent | Speedup |
|---|---|---|---|---|---|
| case118 | 187 (all) | 10 | 0.198 ms/outage | 0.393 ms/outage | 1.98x |
| case1354pegase | 200 | 65 | 4.823 ms/outage | 10.008 ms/outage | 2.08x |
| case9241pegase | 60 | 2 | 42.17 ms/outage | 114.50 ms/outage | 2.72x |

The ~2x floor is what the repo's own "symbolic factorization is ~45% of solve time" figure predicts,
and the ratio grows with size because that share does. The reuse here is narrower than an ordinary
batch's: each outage has its own Y-bus, so the Jacobian's cached per-nonzero recipe must be
re-analyzed every scenario (O(nonzeros), `PersistentSolver::invalidate_admittances`). What survives
is the symbolic factorization — the fill-reducing ordering and elimination structure — because
`network::build_ybus_with_outages` keeps the outaged branch's structural entries and so leaves the
sparsity pattern bit-for-bit intact.

The **severing** column counts contingencies that disconnect the network. Those cannot use that
trick, because `connected_components` reads the same structural entries and cannot tell a zeroed one
from a live one; they are detected up front with `network::structural_component_count` and fall back
to a full rebuild with a fresh factorization. That fallback is what lets an islanded contingency come
back as an honest `IslandStatus::NoReferenceBus` rather than a singular solve — and note it is not
rare: 65 of case1354pegase's first 200 branches sever something.

`crates/gridoxide/tests/ac_contingency_test.rs` checks every outage of two grids against a power flow of the
grid built without that branch, on one thread and on four.

## What retaining switches costs

The AC unknown count is roughly two per bus, and a retained switch keeps the buses at its ends apart.

| Config | None retained | All retained |
|---|---|---|
| MiniGrid | 13 buses, ~26 unknowns | 103 buses, 90 switches, ~206 |
| SmallGrid | 167 buses, ~334 | 1,369 buses, 1,266 switches, ~2,738 |
| Svedala | 228 buses, ~456 | 1,179 buses, 1,464 switches, ~2,358 |

Retaining all is an 8x blowup on SmallGrid, so none is the default, and a campaign should name the
switches it operates.

The buses themselves are a partition of the nodes, so there is no tolerance in comparing them with the
`TopologicalNode`s the same files publish. `crates/gridoxide/tests/cgmes_switches_test.rs` does: MiniGrid's are the
same, and where SmallGrid's and Svedala's divide a published node, only open switches are between the
parts.

## GPU batch power flow: where the time goes

`GpuBatchSolver` marks its loop with NVTX ranges (`batch.*`), and
`nsys_batch_breakdown.py` reads the trace; how to run it is at its top. A100
40 GB, cuDSS 1.0.0, Nsight Systems 2024.6, `gpu_bench`, the three solves after
its warm-up, 1e-6. The trace adds about 10-15% to the solve.

| Case, scenarios | cuDSS, of device work | Our kernels | Copies | cuDSS, of wall time | GPU idle |
|---|---|---|---|---|---|
| case1354pegase, sweep 256 | 91.7% | 3.7% | 4.7% | 82.1% | 10.5% |
| case1354pegase, sweep 1024 | 90.4% | 3.4% | 6.1% | 79.8% | 11.7% |
| case1354pegase, N-1 256 | 86.8% | 4.4% | 8.8% | 73.2% | 15.6% |
| case2869pegase, sweep 256 | 91.3% | 3.7% | 4.9% | 80.4% | 12.0% |
| case2869pegase, sweep 1024 | 90.6% | 3.6% | 5.7% | 81.2% | 10.5% |
| case2869pegase, N-1 256 | 88.3% | 4.1% | 7.5% | 74.9% | 15.2% |
| case9241pegase, sweep 256 | 90.8% | 4.0% | 5.2% | 82.0% | 9.7% |
| case9241pegase, N-1 256 | 90.9% | 4.5% | 4.5% | 83.0% | 8.7% |

Of the device's work, factorization is 51-58% and the triangular solves
33-41%; the Jacobian is about 2% and the mismatch 1-2%. The idle time is the
host's `DeviceBatch::load` (6-12% of the wall time) and the results (4-7%).
Not in the table: cuDSS's analysis, once a session, is several times one solve
at 256 scenarios on the smaller cases (about 370 ms against 65 on
case1354pegase, untraced).

`load` fills the scenarios in parallel from `start`'s columns, as filling them
one by one takes 12-26% of the wall time. With cuDSS's default settings, below,
factorization is 64-76% of the device's work.

### cuDSS's settings

`CudssBatch` sets multiblock factorization and six levels of nested dissection
(`CUDSS_FACTORIZATION_ALG_MULTIBLOCK`, `CUDSS_CONFIG_ND_NLEVELS`; the default
is 10). `gpu_bench`, 1024 scenarios, 1e-8, solve in ms:

| Case | Default | Multiblock | Six levels | Both |
|---|---|---|---|---|
| case_ACTIVSg200 | 36.5 | 20.9 | | 13.6 |
| case1354pegase | 258.7 | 173.6 | 142.7 | 113.2 |
| case1888rte | 294.3 | 200.0 | | 152.2 |
| case2869pegase | 396.8 | 276.5 | 287.5 | 246.7 |
| case6495rte | 913.6 | 673.9 | | 659.0 |
| case9241pegase | 1192.7 | 898.7 | 1009.4 | 933.0 |

The same Newton steps on every case and the same difference from the CPU, and
peak device memory on case9241pegase falls from 13.3 GB to 7.1. N-1 with every
branch out gains 1.3-1.6x (case1354pegase 614 to 386 ms, case2869pegase 1833
to 1392), with the same outcomes as the CPU. Eight levels are about the same,
ten are the default's cost on the small cases; four and five are slower on
case9241pegase. No gain or a failure: AMD (4x slower), matching off, the general
solve, superpanels off; `BTF_COLAMD`, `COLAMD` and the other matchings are not
supported here. No pivoting is 5% faster and was left out as a risk on harder
cases.

The AC-OPF's `kkt::CudssSolver` keeps the defaults: its one larger system gains
nothing from these. Six levels are 5-21% slower, multiblock within 5%, 12
levels within 4% either way, AMD about twice as slow (`opf_compare`,
case2869_pegase to case30000_goc).

One outage of case9241pegase fails either way but is reported as not converged
or diverged from run to run: 6 of 12 runs against 2 of 12 with these settings.

### One factorization for a sweep's first step

Scenarios that start from the same voltages on the same network have one
Jacobian at the first step, to the bit, ZIP loads included. It is factorized
once for the session and the step is one solve with a column per scenario,
reading one factor where the uniform batch reads one per system: a column costs
0.012 ms on case9241pegase, 0.0036 on case2869pegase, against about 0.12 of
factorization and 0.075 of solve a system in the batch. `gpu_bench`, 1e-8, the
same steps, solve in ms:

| Case, scenarios | Before | After |
|---|---|---|
| case1354pegase, 1024 | 113.2 | 94.3 |
| case2869pegase, 1024 | 248 | 188 |
| case9241pegase, 1024 | 925 | 772 |
| case9241pegase, 10000 | 7911 | 6437 |

A sweep of fewer than 32 scenarios or on fewer than 32 slots, a sweep with a
scenario that sets a voltage, N-1 and factor reuse keep the batch's own first
step.

`BatchOptions::chord_steps` takes further steps on those factors, each a column
of the same solve, then Newton's: a chord method, linear where Newton is
quadratic, ending on the same mismatch at the same tolerance. A scenario leaves
after that many, or when its mismatch falls by less than `chord_below` in a step.
Off by default. `gpu_bench`, 1e-8, solve in ms, against the table's After:

| Case, scenarios | 12 steps, below 0.9 |
|---|---|
| case1354pegase, 1024 | 64.6 |
| case2869pegase, 1024 | 114.8 |
| case9241pegase, 1024 | 602 |
| case9241pegase, 10000 | 4721 |
| mvlv10616, 1024 | 756, from 697 |

On case9241pegase 8 steps give 630 and 16 give 632. Two or fewer gain little,
and a `chord_below` of 0.2 throws most of it away. grid-bench's oracle accepts
all 15 sweeps. The solve covers the columns up to the last scenario still on
these factors, so a sweep of 100 in a session of 1024 pays for 100.

`reuse_below` costs 3-12% with these settings: its extra Newton steps outweigh the factorizations it saves.
