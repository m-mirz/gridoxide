# The RMS Simulation Problem

## Motivation

Everything else gridoxide computes describes the network at one *instant*. A
[power flow](../powerflow/index.md) says where the power goes; a
[short circuit](../short_circuit/index.md) says how much current a fault draws;
[continuation](../powerflow/continuation.md) traces a curve of instants indexed by loading. None of
them can answer the question a planner actually asks about a fault:

> The breaker will clear in 120 milliseconds. Do the machines stay in step?

That is a question about a **trajectory**, and answering it means integrating.

## Why the machines can fall out of step

A synchronous generator holds position against the grid the way a mass on a spring holds position
against gravity. Electrical power out balances mechanical power in, and the rotor sits at whatever
angle makes those equal.

A fault removes the electrical power almost entirely — a short circuit near the terminals means
the machine is pushing current into something that cannot accept work. The mechanical power does
not change; a steam turbine does not notice a fault for several seconds. So the rotor accelerates.

When the fault clears, the electrical power returns and the rotor decelerates. Whether it
decelerates *enough* depends on how far it got: past a certain angle the restoring torque falls
rather than rises, and the machine runs away. That threshold — the last instant at which clearing
still saves it — is the **critical clearing time**, and it is the number transient stability
exists to produce.

## The differential-algebraic form

```text
ẋ = f(x, V)                machines, exciters, governors — the state
Y V − I_inj(x, V) = 0      the network — a constraint, not a state
```

The second line carries **no derivative**. That is what makes this a differential-algebraic system
rather than an ordinary differential one, and it is not a modelling shortcut: it is the statement
that electromagnetic transients in the network settle far faster than the electromechanical ones
being simulated, so they are taken as instantaneous.

That time-scale separation is exactly what "RMS" means. A voltage is represented by a phasor whose
magnitude and angle vary slowly, rather than by the sinusoid itself. It is what an
[EMT](https://en.wikipedia.org/wiki/Electromagnetic_transient) simulation refuses to assume, and it
is why an RMS run can use a five-millisecond step where an EMT run needs microseconds.

## What that costs, stated plainly

The phasor representation is an approximation, and gridoxide makes one more on top of it: the
stator equations here omit the rotor speed, and the swing equation is written in power rather than
torque. The two forms differ by exactly a factor of \\(\omega\\), so they agree at synchronous speed
and part in proportion to the speed deviation.

That is the classical assumption — Kundur §13.3 states it explicitly — and its size is **measured**
rather than assumed: against Dynawo on Kundur's own Example 13.2 it costs 0.6% of terminal power at
a 0.9% speed deviation.

**Both forms are available.** `"speed_voltages": true` switches to the full one, and doing so drives
that 0.6% to 0.026% and the rotor-angle agreement over the first swing from 1.9e-2 to 1.8e-3 rad.
The approximation stays the default because it is what makes the phasor formulation coherent, and
because every closed-form gate here is derived from the power form. See
[Against Dynawo](./validation.md).

## The shape of a run

1. **Solve a power flow.** Every device's initial state is derived from the operating point, so
   there has to be one.
2. **Initialize backwards.** Each machine's states are chosen so its derivatives are *zero*, and
   each control's reference is chosen so that its output is exactly what the machine turned out to
   need. Nothing is read from a file that can be derived from the solve.
3. **Integrate**, stopping exactly on each scheduled event, applying it, re-solving the network
   constraint with the states held fixed, and resuming.

Step 2 is the one that goes wrong, and it has a decisive gate: a run with no disturbance must be a
flat line to machine precision. See [Initialization](./initialization.md).

## Following a run

`run_dynamics` does the whole run in one call and keeps every state and every bus at every step. A
`Simulation` is the same run taken some steps at a time, so that a caller can show it as it goes and
leave it early. How it is cut into pieces changes nothing: the results are the same to the last bit.

```rust
let mut simulation = Simulation::new(system, options)
    .record(Recording::new(vec![Quantity::RotorAngle(0), Quantity::Speed(0)], 0.0))
    .record(Recording::new(voltages, 0.04));
while simulation.advance(10) {
    // simulation.time(), simulation.recordings()
}
let (system, report) = simulation.finish();
```

A `Recording` keeps chosen quantities in single precision, at every step or once in an interval, and
always on both sides of an event. On a ring of 4096 buses, three seconds of every bus and state take
138 MB; every machine's angle and speed at every step and every voltage at 25 points a second take
11 MB.

## Which angle, and when a machine is out of step

A rotor angle says something only next to another. In an island with an infinite bus it is measured
from that bus; in any other from the **centre of inertia**, the machines' mean angle weighted by
their inertia. The island's frequency is their mean speed, weighted the same way. Islands are taken
anew after every event, and a tripped machine, being frozen, counts for nothing in them.

Every run reports the first machine to fall out of step, and when:

- with an infinite bus, the first machine more than half a turn from it;
- without one, the moment two machines are more than half a turn apart, naming the one of the island
  farthest from the centre of inertia.

The angle to the centre of inertia alone would not do: a single machine is its own centre, and a
heavy one takes the centre along. `stop_out_of_step` ends the run there. Two islands drifting apart
after a split are two frequencies, not a loss of synchronism.

## Beyond a single run

[Small-signal analysis](./smallsignal.md) linearizes the same system about its equilibrium and
reports its modes — which oscillations exist, how fast each decays, and which machines take part.
It is the only reliable way to find a negatively damped mode, since a run finds one only if the
disturbance happened to excite it. On a case too large to decompose whole it answers a narrower
question instead — the modes near a named frequency — and says that is what it answered. It will
also say which machine parameter moves a mode, and by how much.

## Scope

| | |
|---|---|
| Machines | classical (2nd order), transient (4th), salient-pole (5th), subtransient (6th); the last two with saturation as Dynawo states it |
| Excitation | `SEXS`, and a purely proportional regulator |
| Governors | `TGOV1`, and a purely proportional governor |
| Stabilizers | washout plus two lead-lag stages |
| Loads | constant admittance by default; ZIP or an exponent each for P and Q, with a low-voltage cutoff, on request |
| Limits | non-windup on the exciter's field voltage and the governor's valve position, a rate limit on the valve's travel, a clamp on the stabilizer's output |
| Events | bus faults, clearings, branch trip and close, unit trip and close, load steps |
| Protection | relays on bus voltage, machine speed or angle excursion, with a delay and a located crossing |
| Input | gridoxide JSON, PSS/E `.dyr`, Dynawo `.dyd`/`.par` |

Deliberately **not** implemented, each for a stated reason:

- **Saturation as PSS/E and CGMES state it**, as two points on a curve. It is not convertible to
  Dynawo's exponential characteristic without committing to a shape, so those readers report a
  nonzero value rather than dropping it silently.
- **Valve rate limits** on a governor. Position limits are implemented; a rate limit constrains a
  derivative rather than a state, which is a different piece of machinery.
