# Validation Against Dynawo and ANDES

Every other check in this module is self-supporting: a closed form, an identity, a reduction, an
oracle. Those catch a great deal, but there is one thing they cannot catch — a formulation that is
internally consistent and physically wrong. For that you need a second implementation.

## Kundur's Example 13.2: the case, and why this one

Kundur's *Power System Stability and Control* Example 13.2, as
[Dynawo](https://github.com/dynawo/dynawo) ships it: a sixth-order machine with **no regulators**, an
infinite bus, two parallel lines, a fixed-ratio transformer, a bolted fault at the line junction and
a line trip on clearing.

It was chosen because every element is something gridoxide models *exactly* — no tap changers, no
limits, no saturation, no fifth-order machine. Nothing has to be excused before the comparison
starts, which is what makes a disagreement mean something.

Dynawo's repository ships its own solver's reference curves alongside the case, so the comparison
needs **no Dynawo install** — the same arrangement `tests/data/ucte/` and `tests/data/iidm/` already
use for pypowsybl.

## What the reference file settles before a single step

Two things, checked first because a disagreement in either would make the rest meaningless:

- **`theta` at `t = 0` is 1.224004 rad.** gridoxide's own initialization, from an entirely
  independent derivation, puts `δ₀` within `6e-5` of it. That is the rotor-frame convention agreeing
  with a second implementation — much stronger evidence than any self-consistency check.
- **`PmPu` is 0.903 while `PGenPu` is 0.900** on the machine base. The difference is exactly the
  0.003 pu stator copper loss, which is the statement that Dynawo's mechanical power, like
  gridoxide's, is the **air-gap** power.

The operating point is checkable by hand against the book, too: `P = 0.9` pu and
`E_t = 1.0∠28.34°`, and gridoxide's power flow reproduces the file's stated terminal angle of
0.49445 rad to `1e-4`.

## The agreement

| | |
|---|---|
| Rotor angle through the fault | 9.1e-4 rad |
| Rotor speed through the fault | 6.6e-5 pu |
| Terminal voltage during the fault | 9.0e-4 pu |
| Rotor angle over the first swing | 1.9e-2 rad |
| The published 70 ms clearing time | survivable in both; 500 ms in neither |

## The disagreement, and what it turned out to be

After clearing the two separate steadily. That was chased rather than absorbed into a tolerance, and
what it is *not* was established first, each by experiment:

- **not step size** — gridoxide's answer is converged to `1e-4` rad between `h = 4 ms` and
  `h = 0.0625 ms`;
- **not the nominal frequency** — at 60 Hz the machine loses synchronism outright;
- **not the tripped branch** — tripping the other line, or neither, gives a wholly different
  trajectory;
- **not the sign of the `q`-axis damper coupling** that the model's derivation left open — flipping
  it moves the answer by under `1e-3` rad, which also means this case does not settle that question
  either way.

Localizing it needed separating the power-angle relation from the accumulated angle. At matched
rotor angle in the first tenth of a second after clearing, gridoxide's terminal power is **0.6%
below** Dynawo's, and the voltage error *steps* at the clearing instant rather than growing
smoothly. So it is algebraic, not numerical.

Reading Dynawo's own Modelica settled it:

```text
udPu = (Ra + RTfo)·idPu − omegaPu·lambdaqPu
uqPu = (Ra + RTfo)·iqPu + omegaPu·lambdadPu
2·H·der(omegaPu) = cmPu·PNomTurb/SNom − cePu − DPu·(omegaPu − omegaRefPu)
PePu = cePu·omegaPu
```

Dynawo keeps `ω` on the speed-voltage terms and writes the swing equation in **torque**. gridoxide
makes the classical RMS approximation in both places: `ω ≈ 1` in the stator, and the swing equation
in power. The two differ by exactly a factor of `ω`, so they agree at synchronous speed and part in
proportion to the speed deviation — which is the observed pattern exactly: nil at `t = 0`, 0.04%
early in the fault where `ω − 1 = 0.0015`, and 0.6% after clearing where `ω − 1 = 0.009`.

**Neither form is wrong.** Kundur §13.3 states the approximation explicitly; Sauer & Pai keep the
terms.

## Acting on the attribution

Both forms are now available — `"speed_voltages": true` in a document, `--speed-voltages` on the
command line, `speed_voltages=True` in Python — and turning the full one on **drives the
discrepancy to nothing**:

| | approximate | full form |
|---|---|---|
| Post-fault power offset at matched angle | −0.611% | **−0.026%** |
| Rotor angle over the first swing | 1.89e-2 rad | **1.76e-3 rad** |
| Rotor angle over the whole 5 s | 2.06e-1 rad | **3.81e-2 rad** |

That is the proof rather than the argument. Measuring a discrepancy and attributing it by reading
the reference's source is one thing; acting on the attribution and watching the number collapse by a
factor of twenty-four is another. Had the `ω ≈ 1` assumption not been the cause, switching it off
would have moved the offset somewhere arbitrary rather than to zero.

What remains — 0.026% — is genuinely unexplained, and is bounded by a gate so it stays visible.

The approximation is still the **default**, for two reasons: it is what makes the phasor formulation
coherent in the first place, and every closed-form gate in this crate, the equal-area criterion above
all, is derived from the power form. A run that wants Dynawo's answer asks for Dynawo's model.

This is what an external gate is for: a difference invisible to every self-consistency check,
because both formulations are internally perfect.

## Two of Dynawo's fault cases, network and all

Kundur's example was chosen for what it leaves out. Dynawo's `WSCC9_Fault` and `IEEE14_Fault` put it
back: three and five machines with saturation, step-up transformers, regulators that reach their
ceilings, and loads that follow the voltage by 1.5 and 2.5. Both are read from Dynawo's own files,
and a bolted fault at bus 2 lasts 100 ms.

The field voltage each machine starts at needs no solver. IEEE 14's five come within 2.3e-3 pu of
the recorded ones, between 1.1 and 1.5 pu. Then the curves,
at a step of 2 ms:

| largest difference | WSCC 9 | IEEE 14 |
|---|---|---|
| Voltages during the fault | 6e-7 pu | 1.7e-4 pu |
| Voltages in the second after it | 6e-4 pu | 5.8e-4 pu |
| Voltages later | 1.3e-3 pu | 1.1e-3 pu |
| Rotor speeds | 1.7e-4 pu | 6.0e-4 pu |

WSCC 9's recording has the voltage of bus 2 and the speed of its generator; IEEE 14's has every bus
and every machine.

What each part of the model is worth, as the largest voltage difference after the fault is cleared
when it alone is left out:

| left out | WSCC 9 | IEEE 14 |
|---|---|---|
| nothing | 1.3e-3 | 1.1e-3 |
| speed voltages | 2.6e-3 | 2.2e-3 |
| the loads' exponents (2 and 2 instead) | 4.3e-3 | 1.1e-3 |
| saturation | 1.7e-2 | 8.6e-3 |
| step-up transformers | 6.2e-2 | 4.4e-2 |

**What remains is mostly Dynawo's step.** Its solver ran at a tolerance of 1e-4, and its steps grow to
65 ms by the fourth second. A second-order method at such steps stretches a 0.7 s swing by some 6 %,
and that is how much slower the recorded swing of IEEE 14's generator 6 gets, at the same amplitude,
while here it keeps its period. Quartering the step here moves none of the figures after the fault.

The same comparison found two errors in how gridoxide read IIDM networks: a ratio tap changer was
applied upside down, and a shunt bank in schema 1.0 was dropped. Neither showed in the power-flow
gates, whose networks have ratio taps at nominal only and state their banks as later schemas do.

## The two-area system, against ANDES

Kundur's two-area system is the second external reference: eleven buses and four classical machines
at 60 Hz, read from CGMES with a DY profile (`tests/data/benchmark-grids/cgmes-dynamics/two_area`).
A fault at the middle bus is cleared after 100 ms by tripping one of the two lines to the second
area, and the machines swing for ten seconds. Largest differences from ANDES 2.0.0, every 50 ms:

| | difference |
|---|---|
| Rotor angles | 1.2e-4 rad |
| Rotor speeds | 1.9e-6 |
| Bus voltages | 7.3e-6 |

ANDES's own angles move by 3e-5 rad when its step is halved. It writes the swing equation in power
and leaves the rotor speed out of the stator equations, so this is the approximate form above, which
Dynawo's is not.
