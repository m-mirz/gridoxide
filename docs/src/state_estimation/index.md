# The State Estimation Problem

## Motivation

[Power flow](../powerflow/index.md) answers a planning question: *given* the injections at every bus,
what are the voltages? Every input is known exactly, and there is one right answer.

Operations does not work that way. What a control room has is a few hundred telemetered readings,
each with its own error, arriving from equipment of varying quality — some quantities measured twice,
many not measured at all, and a handful simply wrong because a transducer has drifted or a sign
convention was mis-wired years ago. No state reproduces all of them, because they contradict each
other.

State estimation asks the question that fits that data: **which grid state best explains these
measurements?** It is the entry point to essentially every operational application, because those
applications need a complete, consistent snapshot of the network and telemetry never provides one.

## Weighted least squares

Let \\(x\\) be the state — every bus's voltage magnitude and angle — and \\(z\\) the vector of
measurements. Each measurement has a *measurement function* \\(h_i(x)\\): what that sensor would read
if the grid were in state \\(x\\). A voltage sensor's is trivial (\\(h = \vert V_k \vert\\)); a branch
power sensor's is the terminal flow; a bus injection's is the familiar power-flow expression.

The estimate is the state minimizing the weighted sum of squared disagreements:

\\[
J(x) = \frac{1}{2} \left( z - h(x) \right)^{T} W \left( z - h(x) \right)
\\]

with \\(W = \Sigma^{-1}\\) diagonal, \\(W_{ii} = 1/\sigma_i^2\\). Weighting by inverse variance is what
makes the estimate *maximum likelihood* under independent Gaussian errors, and it is why a sensor's
declared \\(\sigma\\) matters as much as its value: a reading trusted to 0.1% pulls a hundred times
harder than one trusted to 1%.

Setting \\(\partial J / \partial x = 0\\) and linearizing gives the **normal equations**, solved
repeatedly until the step vanishes:

\\[
G \, \Delta x = H^{T} W r, \qquad G = H^{T} W H, \qquad r = z - h(x)
\\]

where \\(H = \partial h / \partial x\\) is the measurement Jacobian. This is Gauss-Newton.

[A worked example](./worked_example.md) carries all of that through on three buses and three
measurements, with every intermediate — \\(H\\), \\(W\\), \\(G\\), the residuals, the chi-squared
statistic and the normalized residuals — small enough to check by hand.

## How this differs from the power-flow Newton loop

The two loops look alike and are not the same.

**The residual does not go to zero.** `solver::newton_raphson` drives a *mismatch* to zero: an exact
solution exists and Newton converges onto it. Gauss-Newton has no such target — the measurements are
inconsistent by construction, so \\(r\\) stays nonzero at the optimum. Convergence is therefore tested
on the size of the *step*, never on the residual. A converged estimate with a large \\(J(x)\\) has not
failed to converge; it means the data disagrees with itself, which is what
[bad-data analysis](./diagnostics.md) is for.

**There are no PV buses.** A generator's voltage is a quantity to be *estimated*, not asserted. So
every bus contributes a magnitude unknown, and every bus but the angle reference contributes an
angle:

\\[
x = \left[ \theta_0 \ldots \theta_{N-1} \text{ except the reference}, \; V_0 \ldots V_{N-1} \right]
\\]

giving \\(n = 2N - 1\\), against power flow's \\(n_{angle} + n_{pq}\\). Confusing the two layouts is
the easiest way to produce a Jacobian that is subtly and consistently wrong, so `se::jacobian::StateLayout`
owns the mapping and nothing else indexes by hand.

**The angle reference is conditional.** A network measured only in magnitudes and powers is invariant
under a global phase shift, so a reference must be pinned or \\(G\\) is singular however many
measurements there are. But that invariance disappears the moment a *phasor* measurement supplies an
absolute angle — and pinning a reference on top of one is a false constraint that rotates the whole
estimate away from the data. gridoxide pins a reference exactly when no angle is measured.

## Why the normal equations, and what they cost

\\(H\\) is rectangular (\\(m \times n\\)), and every sparse backend gridoxide has is square — they are
power flow's Jacobian solvers. Forming \\(G = H^{T} W H\\) makes the system square *and* symmetric, so
`Scalar`, `Block`, `Klu`, `KluNative` and `Pardiso` all carry state estimation with no new solver
abstraction. That is the single most important reuse in the design.

The price is conditioning: \\(G\\) squares \\(H\\)'s condition number. Two consequences follow, and
both shape the implementation:

- Zero injections are enforced as [hard constraints](./measurements.md#zero-injection-buses) rather
  than as very-high-weight pseudo-measurements, so the weights never span more orders of magnitude
  than the physics requires.
- An orthogonal (QR) formulation, which never forms \\(G\\), remains the escape hatch if a real
  network ever proves too ill-conditioned for this path.

## Validation

gridoxide is checked against power-grid-model's own state-estimation fixtures, committed under
`tests/data/pgm/state_estimation/` with their MPL-2.0 license files. On `transmission-case` — 11
buses, 4 transformers, 59 measurements — the per-unit magnitudes agree to **1.5 × 10⁻⁹**.

Angles are checked in two regimes, because only one of them has an absolute answer. Where an angle is
measured, absolute angles must match. Where none is, the estimate is invariant under a global
rotation and power-grid-model's own fixtures do not agree with each other on the convention
(`transmission-case` reports its source node at exactly 0, `1os2msr-no-angle` reports its source node
at −0.0130). The test then requires gridoxide's angles to match *up to one constant shared by every
bus* — a stronger check than it sounds, since a wrong estimate produces per-bus errors rather than a
uniform offset.

## Two methods

gridoxide implements both of power-grid-model's calculation methods, and they agree with each other
bus by bus on its fixtures.

| | `SeMethod::NewtonRaphson` (default) | `SeMethod::IterativeLinear` |
|---|---|---|
| Solves | the nonlinear problem | a linearized one, re-linearized each pass |
| Per iteration | fresh Jacobian and factorization | right-hand side only |
| Convergence | quadratic | linear |
| Accuracy | the true WLS optimum | approximate — see [the method's own page](./iterative.md) |

The linearized method is faster per iteration and needs more of them. It is power-grid-model's
default; gridoxide's default is Newton-Raphson, on the grounds that a library should be exact unless
asked otherwise.

## Too few meters

Where the meters do not determine the whole state, `se::observability::observable_part` says which
part they do and what to set aside to estimate it alone: the observable islands of Monticelli and
Wu. It asks the unit model, every admittance one, active power with the angles and reactive power
and magnitudes apart, so that the answer is about the graph and the meters rather than about
conditioning. A bus is determined when no null vector of either half's gain matrix moves it. That
is found with a sparse factorization: the projection of a positive random vector on the null space
is nonzero exactly at the buses a null vector moves. Every meter and zero-injection constraint
touching a bus not determined is set aside, and the question asked again until nothing changes.
Estimating with what is kept, the buses left out are held at the start and the rest is determined.
An island no measured angle ties to the reference is left out whole, and so is one without a
magnitude meter. On PEGASE 9,241 with every meter, the analysis takes 0.16 s.

`se::observability::analyze` answers a different question: the rank of the real gain matrix, with
one representative unknown named per dependent group, densely up to 2,000 unknowns.

The Gauss-Newton loop halves a step longer than 0.05 (3°, or 5 % of a magnitude) while the
objective plus the constraints' violation grows, as a weakly determined part can make a full step
overshoot; where no shorter step helps, it damps the gain matrix (Levenberg-Marquardt) until one
does. Short steps are taken as they come.

`se::nr::starts` ranks the plausible starting states by how well the measurements fit them: the
linear solve, the DC state (the schedule's angles at 1 p.u.) and the flat one, each with and
without the measured magnitudes. `linear_start` takes the first; `estimate_from_starts` tries
them in turn until one converges, as the best fit is not always one Gauss-Newton converges from.

## Running it

From the shell:

```bash
gridox estimate tests/data/pgm/state_estimation/1os2msr/input.json
```

From Python:

```python
import gridoxide

model = gridoxide.StateEstimationModel.from_pgm_json("grid_with_sensors.json")
model.solve()
print(model.voltage_mag())          # per-unit, one entry per bus
print(model.observability())        # what the measurements fail to determine
print(model.bad_data())             # chi-squared, p-value, ranked suspects
```

Note the input needs sensors, but does *not* need `p_specified` on its loads or `u_ref` on its
sources — those are quantities state estimation solves for rather than inputs it consumes.

### From a MATPOWER case

A `.m` case is read by the same reader `PowerFlowModel.from_matpower` uses, with no conversion to PGM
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

### From a CGMES model

CGMES places meters (the OP profile's `Analog`s, on a `Terminal`) but carries no measured values, so
they come from a measurement file, as for a MATPOWER case, with each meter placed by mRID: a voltage
or an injection on a `TopologicalNode`, a flow on a `Terminal`, which already says which end of its
branch it is.

```json
{"measurements": [
  {"kind": "v_kv",   "node": "_14da33c2-…",     "value": 145.2,  "sigma": 0.6},
  {"kind": "vm",     "node": "_d495168a-…",     "value": 1.045,  "sigma": 0.004},
  {"kind": "p_inj",  "node": "_d495168a-…",     "value": 18.3,   "sigma": 1.0},
  {"kind": "p_flow", "terminal": "_8a27…",      "value": 156.88, "sigma": 1.5},
  {"kind": "q_flow", "terminal": "_8a27…",      "value": -20.4,  "sigma": 1.5}
]}
```

```bash
gridox estimate path/to/profiles/ --measurements meters.json
```

The same entries can be the `measurements` of the model's [`.gridox.json` file](../cgmes/gridox_json.md).
In the directory of the profiles it is found without `--measurements`.

A flow is positive from the terminal's node into its equipment, as `SvPowerFlow`; an injection is
what the node's loads, machines and sources put in, not its shunts, which are part of the network.
The same file format reads a MATPOWER case's meters, placed by `bus` and `branch_row` instead
(`gridox estimate case14.m --measurements meters.json`); one file places its meters one way.

A model with an OP profile places its own meters, and a file can then give readings by `Analog`
mRID alone, in the `Analog`'s unit and sign as a SCADA system reports them, with or without a
sigma of their own:

```json
{"measurements": [
  {"analog": "_5c1e…", "value": 231.4},
  {"analog": "_8ad6…", "value": -152.3, "sigma": 2.0}
]}
```

`cgmes::analogs` turns each `Analog` into a meter or says why not: an active or reactive power at
a branch's terminal is that flow, signed by `positiveFlowIn`; at a load's, machine's or source's
it is that equipment's own power, and the meters at one node are summed into its injection, any
equipment there left unmetered joining by its SSH schedule as a pseudo-measurement at a sigma of
20 % of it (at least 1 MW or MVAr); a voltage, or a phase voltage times √3, is the node's |V|.
Angles, currents, apparent power, frequency, tap positions, meters on shunts and powers with no
`positiveFlowIn` are skipped. A sigma is the value's `sensorAccuracy` of a full scale from the
equipment (its permanent current limit, a machine's rated power, 1.2 times the nominal voltage)
where both are there and the accuracy is at most 10 %; otherwise the default (0.4 % of the
nominal voltage, 0.8 MW or MVAr for a flow, 1 for an injection); a reading's own sigma beats
either.

Unlike a MATPOWER case, a CGMES model says which nodes can inject nothing at all, with no load,
machine, source or shunt on them, and those are held at exactly zero injection
(`CgmesNetwork::zero_injection`; `--no-zero-injection` drops it). In Rust:
`measurement_file::parse`, then `cgmes::se::measurements` and `cgmes::se::se_case` on the network
`cgmes_to_network` read.

### Options on a PGM document

- `zero_injection=False` drops the constraint that holds every node without a load or generator at
  exactly zero injection, as power-grid-model does. What remains is plain weighted least squares,
  which is what most textbook estimators solve. A node without sensors is then unobservable.
- `ideal_sources=True` makes each `source`'s node the slack, with no impedance behind it, instead of
  power-grid-model's virtual bus behind the source impedance. A sensor on the source then reads part
  of its node's injection. Symmetric only.
