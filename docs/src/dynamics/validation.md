# Validation Against Dynawo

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

## The difference: the rotor speed in the stator equations

After clearing the two separate steadily. At matched rotor angle in the first tenth of a second after
clearing, gridoxide's terminal power is **0.6% below** Dynawo's, and the voltage difference *steps* at
the clearing instant rather than growing smoothly: it is algebraic, not numerical. gridoxide's answer
is converged to `1e-4` rad between `h = 4 ms` and `h = 0.0625 ms`.

The cause is in Dynawo's Modelica:

```text
udPu = (Ra + RTfo)·idPu − omegaPu·lambdaqPu
uqPu = (Ra + RTfo)·iqPu + omegaPu·lambdadPu
2·H·der(omegaPu) = cmPu·PNomTurb/SNom − cePu − DPu·(omegaPu − omegaRefPu)
PePu = cePu·omegaPu
```

Dynawo keeps `ω` on the speed-voltage terms and writes the swing equation in **torque**. gridoxide
makes the classical RMS approximation in both places: `ω ≈ 1` in the stator, and the swing equation
in power. The two differ by exactly a factor of `ω`, so they agree at synchronous speed and part in
proportion to the speed deviation: nil at `t = 0`, 0.04%
early in the fault where `ω − 1 = 0.0015`, and 0.6% after clearing where `ω − 1 = 0.009`.

**Neither form is wrong.** Kundur §13.3 states the approximation explicitly; Sauer & Pai keep the
terms.

## Both forms

Both forms are available — `"speed_voltages": true` in a document, `--speed-voltages` on the
command line, `speed_voltages=True` in Python — and the full one all but
removes the difference:

| | approximate | full form |
|---|---|---|
| Post-fault power offset at matched angle | −0.611% | **−0.026%** |
| Rotor angle over the first swing | 1.89e-2 rad | **1.76e-3 rad** |
| Rotor angle over the whole 5 s | 2.06e-1 rad | **3.81e-2 rad** |

A gate bounds the 0.026% that remains, whose cause is not known.

The approximation is the **default**, for two reasons: it is what makes the phasor formulation
coherent in the first place, and every closed-form gate in this crate, the equal-area criterion above
all, is derived from the power form. A run that wants Dynawo's answer asks for Dynawo's model.

## IEEE 14 through CGMES, against Dynawo

Dynawo's IEEE 14 fault case is also there as CGMES with a DY profile
(`tests/data/benchmark-grids/cgmes-dynamics/ieee14`), five machines of both rotor types, four of which
saturate, with regulators, governors and loads that follow the voltage. A fault at bus 2 stands for 100 ms.
Largest differences from Dynawo's own curves after it, read from CGMES and from Dynawo's files:

| | CGMES | Dynawo's files |
|---|---|---|
| Bus voltages | 1.1e-3 | 1.1e-3 |
| Rotor speeds | 6.2e-4 | 6.1e-4 |

CGMES cannot state a regulator or governor that acts at once: their classes require time constants
above zero, and the case has 1 ms. With 10 ms, the voltages are up to 2.5e-3 off.

## A round rotor against PSS/E, from its own files

[PowerSimulationsDynamics.jl](https://github.com/NREL-Sienna/PowerSimulationsDynamics.jl) has rotor
angles that PSS/E computed for a machine, an infinite bus and a load on three buses, where the line
between the two trips at 1 s. The `.raw` and the `.dyr` are read as a user's would be, so this
compares the reading as well as the machine. Largest difference of the angle over 20 s:

| Machine | Difference |
|---|---|
| `GENROU`, saturation from 1.0 per unit on | 0.09° of 66° |
| `GENROU`, saturated | 2.5° of 57° |
| `GENROU`, strongly saturated | 0.8° of 49° |
| `GENSAL`, saturated | 3.3° of 36° |

The first has a saturation factor of 0 at 1.0 per unit, which no power of the flux gives, and is
simulated without. The others are apart from the start, by what the saturation curve makes of the same
two points: PSS/E's is quadratic and gridoxide's a power, and with salient poles PSS/E saturates by the
transient voltage and gridoxide by the flux in the air gap.
