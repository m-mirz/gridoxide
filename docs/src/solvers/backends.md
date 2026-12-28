# Backends and Factorization Reuse

The Y-bus admittance matrix and Newton-Raphson Jacobian are stored and factored as **sparse**
matrices, not dense ones. This page covers why that matters, how factorization work is reused across
solves, and what the four interchangeable linear-solver backends are.

## Why sparse

A grid is sparse: each bus connects to only a handful of neighbors, whatever the size of the network.
A dense representation does asymptotically unnecessary work, \\(O(n^3)\\) per factorization, however fast
its constant-factor arithmetic is.

Two things make this work beyond a sparse matrix type:

- **Sparse-aware assembly.** Building the Jacobian and the linear initial guess walks each bus's
  actual admittance neighbors instead of looping over every possible bus
  pair. The O(n²)/O(m²) assembly cost has to go too, or a sparse *solve* alone doesn't fix the
  bottleneck.
- **Symbolic factorization reuse.** A Newton-Raphson Jacobian has the same sparsity *pattern* every
  iteration — same bus topology, only numeric values change — so the solver computes
  the symbolic factorization (fill-reducing ordering) once and reuses it for a cheap numeric-only
  refactorization on each iteration, as PGM's own solver does.

[Inside KLU](./klu.md) walks through exactly what "symbolic factorization" and "numeric-only
refactorization" mean, step by step, on a real Jacobian.

## Reusing factorization across repeated solves

A single `newton_raphson`/`newton_raphson_with_backend` call reuses its symbolic factorization
across its own NR iterations, but starts cold on every call — re-deriving the fill-reducing ordering
from scratch. That is fine for a genuinely one-off solve and wasteful for anything that solves the
*same* topology repeatedly: a time series, a batch of scenarios, contingency analysis. In those, only
bus values (`p_spec`, `q_spec`, voltage guess) change between calls, not the topology.

Which buses hold their voltage decides which equations there are, so each assignment of bus types has
a symbolic factorization of its own. The solver keeps those of the last few, because a power flow with
[reactive limits](../powerflow/q_limits.md) goes through several, and the next one mostly through the
same.

`solver::PersistentSolver` extends the reuse *across* calls. Construct one per topology, then solve
as many times as needed; only the first call pays for symbolic factorization.

```rust
use gridoxide::powerflow::solver::{JacobianBackend, PersistentSolver};

let mut solver = PersistentSolver::new(JacobianBackend::Klu);
for scenario in scenarios {
    apply_scenario(&mut buses, scenario); // changes p_spec/q_spec only
    solver.solve(&mut buses, &ybus, 1e-6, 20);
}
```

Call `.reset()` (or construct a new solver) if the topology itself changes between solves. This is a
meaningful win on real-world grids, since a cold solve otherwise redoes COLAMD/AMD/BTF ordering from
scratch every call. See [Benchmarking](../reference/benchmarking.md) for the measured
warm-vs-cold figures.

## The backends

The default backend is `KluNative`, the Rust port of KLU: on the power-flow Jacobians gridoxide is
benchmarked on it is about six times faster than `Scalar` (case9241pegase: 15 ms against 87) and within
15% of SuiteSparse's own KLU, with no build requirement. It scales rows and falls back to a fresh
factorization when a refactor meets a zero pivot, as SuiteSparse's KLU is used. `solver::newton_raphson` uses it, as does every
`Default` that names a backend (`PowerFlowOptions`, `SeOptions`, `DynamicsOptions`, the Python
constructors, the C API's `gridoxide_options_default`). `newton_raphson_with_backend` accepts any of
`solver::JacobianBackend`'s variants: `Scalar`, which uses [`faer`](https://crates.io/crates/faer), and the alternatives below.

### `Block`

No extra build requirements. Groups each bus's own (angle,
voltage-magnitude) unknowns into one dense 2×2 block, mirroring power-grid-model's block-per-bus
matrix structure, with a Gilbert-Peierls sparse block LU.
Symmetric power flow only. Consistently faster than `Scalar`.

### `Klu`

Needs `cargo build --features klu`. The same scalar Jacobian as `Scalar`, solved
by [SuiteSparse's KLU](https://github.com/DrTimothyAldenDavis/SuiteSparse) instead of `faer`,
compiled from source. Needs a C compiler and `libclang` (for `bindgen`) at build time.

**KLU and BTF (one of KLU's own dependencies) are LGPL-2.1-or-later**. See [Provenance and Licensing](../reference/provenance.md).

### `KluNative`

No extra build requirements. A from-scratch Rust *translation* of the same KLU
algorithm `Klu` links over FFI: BTF block-triangular preprocessing, per-block AMD ordering, a
partial-pivoting Gilbert-Peierls LU kernel with Eisenstat-Liu pruning, and cheap numeric-only
refactorization — all faithfully ported, not a simplified reimplementation. No C compiler or
`libclang` needed, so unlike `Klu` it is **always built**.

Validated end-to-end against real KLU on all 13 real MATPOWER benchmark cases (14 to 9,241 buses):
identical iteration counts and identical converged voltages on every case.
[Inside KLU](./klu.md) is a walkthrough of this port specifically.

## How they compare

All four backends produce **identical converged voltages at every scale** — these are purely
performance comparisons, not correctness trade-offs. In rough terms:

- `Block`, `Klu`, and `KluNative` are all meaningfully faster than `Scalar`.
- `Klu` and `KluNative` land close to each other, slightly ahead of `Block`.

PGM is clearly faster than any gridoxide backend on synthetic radial-distribution/LV topology. On
real-world *transmission*-topology grids, gridoxide's `Klu` backend is frequently faster than
lightsim2grid's own KLU-backed C++ solver. The comparison depends on topology, not just
implementation language.

[Benchmarking](../reference/benchmarking.md) points at the full measured numbers, exact ratios, and
how to reproduce them.
