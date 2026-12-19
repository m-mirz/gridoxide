# The Iterative-Linear Method

power-grid-model's default calculation method, and gridoxide's optional one. It trades exactness for
a much cheaper iteration.

## The trick

In terms of the complex voltage vector \\(\underline{U}\\), the awkward part of the measurement model
is that power is *bilinear* in voltage: \\(S = U \overline{I}\\). Current is not — \\(I = YU\\) is
perfectly linear. So if the measurements were currents rather than powers, the whole estimation
problem would be a single linear least-squares solve.

So they are converted. A power measurement \\(S\\) at a terminal whose voltage is \\(U\\) becomes a
current measurement

\\[
\underline{I} = \overline{\left( S / U \right)}
\\]

using the voltage from the previous iterate. A magnitude-only voltage measurement becomes a phasor by
borrowing the previous iterate's angle. Each pass redoes the conversion with better voltages, and the
linearization error shrinks as the angles settle.

Zero-injection buses are markedly simpler here than in the nonlinear formulation: a bus with no
appliance carries no injected current, so \\((YU)_i = 0\\) *exactly*, with no linearization involved.
They enter the same augmented KKT system in complex arithmetic.

## Where the speed comes from

The system matrix is built from admittances and measurement weights. Admittances are fixed. The
weights are *nearly* fixed — converting \\(S\\) to \\(I\\) divides by \\(U\\), so a current's variance
scales as \\(1/\vert U \vert^2\\) — and the method assumes \\(\vert U \vert\\) constant for that
purpose.

Granting that assumption, the matrix never changes. It is factorized **once**, and each iteration
moves only the right-hand side. Newton-Raphson, by contrast, rebuilds and refactorizes its Jacobian
every pass.

## What it costs

The constant-\\(\vert U \vert\\) assumption, plus the interpretation of power measurements as current
measurements, means this method's optimum is not exactly the weighted-least-squares optimum.
power-grid-model documents the same caveat and recommends its Newton-Raphson method when precision
matters. gridoxide keeps both, and defaults to Newton-Raphson on the grounds that a library should be
exact unless asked otherwise.

There is also a capability difference worth knowing: a lone \\(P\\) or \\(Q\\) measurement, without
its partner on the same target, is **dropped**. Half a complex power cannot be converted into a
current. The Newton-Raphson path handles the two independently and keeps it.

## Under-relaxation, and why it is safe here

The linearization inverts the voltage, and that can oscillate: an estimate that is too low produces a
current that is too high, which pushes the next estimate too high, and back. The iteration then sits
in a two-cycle indefinitely rather than converging.

This is not hypothetical. power-grid-model's `transmission-case` fixture does exactly that — the step
parks at \\(5.5 \times 10^{-2}\\) and stays there for hundreds of iterations, neither converging nor
diverging:

```text
iteration:  1     2     3     5     10    20    50    100
step:       6.9e-2 5.2e-2 5.6e-2 5.6e-2 5.6e-2 5.5e-2 5.4e-2 5.3e-2
```

gridoxide backs the step off — halving a relaxation factor whenever an iteration fails to improve on
the last, and letting it grow again by 1.2 whenever progress resumes — which breaks the cycle:

```text
iteration:  1     2     3     5     10    20
step:       6.9e-2 5.2e-2 2.8e-2 6.7e-5 2.8e-6 5.9e-9
```

Damping is a suspicious remedy in general, because it can make a solver *look* convergent while
walking toward the wrong answer. It is safe here for a specific reason: it changes the path and never
the fixed point. `iterative::tests::the_true_state_is_a_fixed_point` pins that down directly — seeded
at a state satisfying the measurements, one iteration leaves the residuals at zero and moves the
state only by the global rotation the estimator normalizes away. So a damped run converges to the
same state an undamped one would reach if it got there at all.

Relaxation engages whenever an iteration fails to improve on the last by 10%, which is not the same
thing as "only on a pathological problem" — a flat start alone can trip it, and on case1354pegase it
does, at iteration 3. That is why the factor has to be able to *recover*: see
[Letting the relaxation recover](#letting-the-relaxation-recover) below.

## Measured cost

`examples/bench_se.rs` runs both methods over the MATPOWER benchmark grids, with measurements
synthesized from a converged power flow — a voltage magnitude at every bus and flows at both ends of
every branch, giving a redundancy around 4x.

| case | buses | measurements | Newton-Raphson | iters | iterative-linear | iters | speedup |
|---|---|---|---|---|---|---|---|
| case14 | 15 | 125 | 0.4 ms | 6 | 0.1 ms | 16 | 4x |
| case118 | 119 | 1,083 | 4.2 ms | 6 | 1.0 ms | 50 | 4x |
| case300 | 301 | 2,419 | 9.9 ms | 6 | 1.9 ms | 29 | 5x |
| case1354pegase | 1,355 | 11,189 | 82.3 ms | 6 | 15.3 ms | 61 | 5x |
| case2869pegase | 2,870 | 25,204 | 233 ms | 6 | 26.1 ms | 26 | 9x |

Both the benefit and the cost show up plainly. Newton-Raphson takes **exactly six iterations at every
scale** — quadratic convergence — while the linearized method takes 16 to 61. It still wins on wall
clock because each of its iterations is so much cheaper, and the margin tends to *widen* with size:
prefactorization amortizes better the larger the matrix.

The accuracy trade is equally visible. Against the state the measurements were read from,
Newton-Raphson lands at ~1e-14 throughout — the data is perfectly consistent here, so it is limited
only by arithmetic. The linearized method runs 8.7e-10, 4.4e-9, 3.6e-8, 6.0e-8, 2.7e-6 down that same
column: still far below any real measurement noise, but degrading with size rather than holding
constant. That is the linearization and the constant-|U| weighting showing through, and it is why
Newton-Raphson remains the default.

### Where the time goes

The two methods spend their time quite differently. On case1354pegase:

| | Newton-Raphson | iterative-linear |
|---|---|---|
| assembly (`h(x)`, `H`, gain) | 22% | — |
| factorization | **78%** | ~30% *including* all setup |
| per-iteration solves | — | **~70%** |

A symmetric factorization is the tempting optimization: `G` is symmetric and a general sparse LU is
used on it, so in principle half of Newton-Raphson's 78% is recoverable. Two things argue against it.

First, zero-injection buses are 9-31% of buses on these grids, so the constrained KKT system is the
normal case, not the exception, and it is symmetric *indefinite* — needing Bunch-Kaufman or a
quasi-definite regularization rather than a Cholesky, which is two code paths and a perturbation of
the constraints.

Second, it would speed up only Newton-Raphson. The iterative-linear method factorizes once, so what
limits it is its **convergence rate**, not its linear algebra.

### Against power-grid-model's iterations

`scripts/bench/se_iterations.py` finds the iteration count of both tools the same way, since neither
reports one through its public API: the smallest `max_iterations` budget that does not fail, by
bisection. The two convergence criteria are the same quantity — power-grid-model's `iterate_unknown`
returns `max over buses of |u_new − u_old|`, phase-normalized, and so does gridoxide — and both
default to `1e-8`. The one asymmetry is that gridoxide tests the step *after* relaxation, where
power-grid-model has no relaxation and always takes the full step.

On the documents `examples/bench_se.rs --emit` writes, which carry voltage magnitudes and branch flows
but no bus injections:

| case | buses | PGM | gridoxide |
|---|---|---|---|
| case14 | 14 | 15 | 19 |
| case118 | 118 | 18 | 21 |
| case300 | 300 | 9 | 18 |
| case1354pegase | 1,354 | 10 | 17 |
| case2869pegase | 2,869 | 10 | 20 |

Both reach the *same answer*: max |Δu| between their solutions is 7.6e-9 to 5.2e-7 across these cases,
agreement at their shared tolerance. A gridoxide iteration costs no more than one of
power-grid-model's, so the difference in time is the difference in iterations. §7 of
`scripts/bench/README.md` has the timings.

### Letting the relaxation recover

The factor moves in both directions. It halves when an iteration fails to improve on the last by 10%,
and grows by 1.2, capped at 1, when the step shrinks by more than 25%. Without the second rule a
flat-start transient would cost the whole run: it trips the first one at iteration 3 on
case1354pegase, before the iteration has settled into anything, and every later step would be taken at
half length for a stumble that has nothing to do with the instability the damping is there for.

The growth rate is measured rather than derived. Forcing a *constant* relaxation shows this map's
optimum near 0.7 — 23 iterations on case300 against 35 at 0.5 — with the map going unstable just above
it: 0.8 costs 36 iterations and 0.9 costs 80. So there is a narrow good range whose location depends on
the network, which is an argument for hunting for it adaptively rather than for hardcoding 0.7. Among
growth factors that all converge, 1.2 has the best worst case: 1.3 costs case2869pegase 30 iterations
and 1.4 costs case14 seventy, where 1.2 needs 20 and 19.

The answer does not depend on any of this: damping changes the path and never the destination.

### The relaxation is load-bearing, not overhead

power-grid-model manages without damping. This iteration does not: forced undamped on these same
documents, it does not converge at all. The step falls for three iterations and then locks onto a
constant, here on case300:

```text
iter        1        2        3        4       ...      58       59       60
step   6.09e-1  2.27e-1  1.77e-1  1.76e-1     ...  1.748610e-1  1.748610e-1  1.748610e-1
```

Constant to seven digits for fifty-odd iterations is a limit cycle, not a floor — the step is not
shrinking at all, so the iterate is circulating rather than settling. That under-relaxation at 0.5
restores convergence places the dominant eigenvalue near −1: damping maps `λ` to `0.5 + 0.5λ`, which
sends `λ ≈ −1` to `≈ 0`.

The rows responsible are the *branch-terminal power* ones. Dropping them takes the undamped step from
1.7e-1 to 7.1e-4 — three orders of magnitude — while dropping the voltage rows changes nothing at all.
That fits their shape: a branch row converts its reading with `I = conj(S/U_at)`, so its right-hand
side depends on the inverse of a voltage the same row solves for, and on these documents the branch
rows outweigh the voltage rows by four orders of magnitude.

Two places where gridoxide visibly departs from power-grid-model are not the cause:

* **The `|U|²` weight scaling.** gridoxide scales a power row's weight by the reference bus's
  starting `|U|²`, where power-grid-model deliberately does not — its
  `iterative_linear_se_solver.hpp` says so directly ("the variance is not scaled as an
  approximation"). Without the scaling the limit cycle's amplitude goes from 1.75e-1 to 1.81e-1.
* **The zero-injection KKT constraints**, which power-grid-model has no equivalent of. Without them
  the amplitude shrinks to 5.7e-2 and the limit cycle remains.

What destabilizes the map is therefore in its core: the power-to-current conversion, the phase
normalization, or the interaction between them. Which of these it is, and why power-grid-model's map is
stable on the identical document, is an open question. An accelerator layered on an unstable map would
inherit the instability.

The measurement set matters too. With bus injections among the measurements, as in the next section,
the undamped iteration decays rather than cycling.

### What ends the iteration

`examples/se_converge.rs` re-runs the estimate at increasing `max_iter` and prints the step, its ratio
to the previous step, and the error against the state the measurements were read from:

```bash
cargo run --release --example se_converge case1354pegase
```

Convergence has three phases:

```text
iter      1       2       3       5      10      20      30      40      50      55      60
step  1.2e0   1.7e0  8.6e-1  9.8e-2  8.3e-3  6.1e-4  3.8e-5  2.4e-6  1.7e-7  2.1e-8  1.3e-8
error 5.0e-1  1.2e0  3.2e-1  2.0e-2  3.6e-3  2.5e-4  1.6e-5  9.8e-7  6.8e-8  6.1e-8  6.0e-8
```

1. **A transient** from the flat start, where the step first grows and the relaxation engages.
2. **A geometric decay** at a strikingly stable ratio, close to 0.76 from iteration 18 to iteration 41:
   a single dominant mode.
3. **A floor.** From about iteration 50 the step stops falling steadily and bounces, and the
   relaxation, which a step that fails to shrink halves, helps it under the 1e-8 tolerance at
   iteration 61.

The error against the true state is at its own floor of 6e-8 by iteration 51. That is the method's
linearization bias, the same figure as in the table above, and no amount of iterating goes below it, so
the last ten iterations buy no accuracy.

Accelerating that mode (Aitken or Anderson) would therefore shorten the second phase and leave the
third. A step floor near 1e-7 on a gain matrix whose weights span 1e4 to 1e6, with exact KKT
constraints augmented in, has the shape of linear-solve accuracy rather than of the fixed-point map.

## Agreement with Newton-Raphson

On every fixture gridoxide checks, the two methods agree to \\(10^{-6}\\) per-unit, bus by bus — a
stricter statement than each agreeing with power-grid-model, since it holds at every bus rather than
only where an expected value was published.

| Fixture | Iterations | Max \\(\Delta \vert V \vert\\) vs power-grid-model |
|---|---|---|
| `1os2msr` | 11 | 3.4e-10 |
| `1os2msr-no-angle` | 11 | 5.7e-10 |
| `inf-measurement-with-injection` | 2 | 4.0e-9 |
| `transmission-case` | 20 | 4.3e-9 |
| `node-injection-sensor-and-zero-injection` | 1 | 4.4e-16 |

Selecting it:

```bash
gridox estimate grid.json --iterative-linear
```

```python
model = gridoxide.StateEstimationModel.from_pgm_json(
    "grid.json", method="iterative_linear", max_iter=100
)
```

The larger iteration budget is deliberate: this method converges linearly where Newton-Raphson
converges quadratically. Spending more iterations to make each one far cheaper is the entire point.
