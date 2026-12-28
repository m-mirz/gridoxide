# Reading Dynamic Data

There are five ways to give a case, and the simulation is the same for all.

## gridoxide JSON

The native format, and the one the others target. A `dynamics` section alongside the ordinary
`buses` and `lines`:

```json
{
  "buses": [ … ], "lines": [ … ],
  "dynamics": {
    "s_base": 100.0, "f_nom": 50.0,
    "fixed_buses": [2],
    "units": [
      { "id": "G1", "bus": 0,
        "machine": { "model": "gen_round", "h": 5.0, "d": 1.0, "ra": 0.003,
                     "xd": 1.8, "xq": 1.7, "xdp": 0.30, "xqp": 0.55,
                     "xdpp": 0.22, "xqpp": 0.25, "xl": 0.15,
                     "td0p": 8.0, "tq0p": 0.4, "td0pp": 0.03, "tq0pp": 0.05,
                     "mbase": 100.0 },
        "avr": { "model": "sexs", "k": 200.0, "ta": 0.1, "tb": 1.0, "te": 0.05 },
        "gov": { "model": "tgov1", "r": 0.05, "t1": 0.5, "t2": 1.0, "t3": 5.0, "dt": 0.0 } }
    ],
    "loads": [ { "id": "L1", "bus": 1, "zip": [0.3, 0.3, 0.4], "cutoff": 0.5 } ],
    "events": [
      { "kind": "bus_fault",   "t": 1.0, "bus": 1 },
      { "kind": "clear_fault", "t": 1.1, "bus": 1 },
      { "kind": "branch_trip", "t": 1.1, "branch": 1 }
    ],
    "relays": [
      { "id": "uv1", "watch": "bus_voltage", "bus": 1,
        "when": "below", "threshold": 0.7, "delay": 0.2,
        "action": { "kind": "branch_trip", "branch": 1 } }
    ]
  }
}
```

The model parameter blocks **are** the models' own parameter structs. That is deliberate: the file
format cannot drift away from what the models take, because a renamed field is a missing-field parse
error rather than a silently defaulted zero.

A relay's `action` and a scheduled event are spelled the same way — one
vocabulary for *what can happen*, whether a time or a threshold decides *when*. A relay carries no
time at all: see [Events and Discontinuities](./events.md).

`speed_voltages` (default `false`) chooses the machine formulation for the whole case — see
[The Model Library](./models.md).

A load states either `zip` or `exponents`, the latter as `[α, β]` for active and reactive power. A
unit may carry a `step_up` of `{ "r": 0.0, "x": 0.1 }`, per unit on its machine's rating. The
machines `gen_round_saturated` and `gen_salient_saturated` take `md`, `mq`, `nd` and `nq` beside the
parameters of the ones without.

`fixed_buses` names buses held at constant voltage for the whole run — an infinite bus, represented
*exactly* rather than approximated by a large inertia or a small source impedance. It is optional: a
system with no fixed bus is perfectly well posed, since every machine's rotor angle is an absolute
state and the whole system's frequency is free to move.

A device may state its own `p` and `q`; omitting both makes it take whatever its bus's solved
injection has left. See [Initialization](./initialization.md) for why that matters.

## PSS/E `.dyr`

PSS/E keeps the dynamic data of a case in a `.dyr` file beside the power flow data. Give both files the
same name, and loading `grid.raw` reads `grid.dyr` with it. Which models are read is listed under
[Reading PSS/E, PowerFactory and pandapower Input](../import/converted.md#dynamic-data).

A `.dyr` alone is not a complete case: the machines' MVA ratings and armature resistances, and the buses
its numbers mean, are in the `.raw`.

## Dynawo `.dyd` / `.par`

A Dynawo case is a network in [IIDM](../import/iidm.md), a `.dyd` file with the model of each machine and
load, and a `.par` file with their parameters. In Rust, `iidm::dynamics::load_case` reads the three and
returns a system ready to simulate.

| Dynawo library | Model |
|---|---|
| `GeneratorSynchronousFourWindings…` | sixth order |
| `GeneratorSynchronousThreeWindings…` | fifth order, salient poles |
| `…ProportionalRegulations` | proportional voltage regulator and governor |
| `LoadAlphaBeta` | a load that follows its voltage by two exponents |

A machine with other regulators runs without them, at constant excitation and mechanical power, and a
warning names its library.

Per-unit values are on the machine's `generator_SNom`. A machine can have a step-up transformer
(`generator_RTfPu`, `generator_XTfPu`), at its nominal ratio, and [saturation](./models.md) (`md`, `mq`, `nd`,
`nq`). Its regulator then controls the voltage on the machine's side of the transformer.

The governor's gain `KGover` is per unit of the turbine's rating. On the network's base it is

```text
k = KGover · PNomTurb / s_base
```

**The starting point** is the state recorded in the IIDM file, as in Dynawo. A bus held by a generator at
its reactive limit is therefore not at the generator's `targetV`. What a machine puts out is what the
power flow finds for its bus, less the loads the file states there. Two machines on one bus are refused:
the file does not say how they share the reactive power.

**Loads** without a model take the exponents of Dynawo's network model, or are constant impedances where
it has none. Below 1e-3 pu a load with exponents is a constant impedance, a limit that Dynawo does not have
and that no fault reaches. Every other dynamic load, such as one that restores itself or is behind a tap
changer, is a constant admittance, with a warning.

**Other regulators** than the proportional ones are not simulated: the machine keeps its field voltage and
its mechanical power.

## A model

`dynamics::from_model::build` takes a [model](../getting_started/model.md#simulation-over-time), solves its
power flow and returns the system at that operating point. In Python it is `Model.simulate`. What each
generator does is its `dynamics`:

| `kind` | |
|---|---|
| `synchronous_machine` | a `machine` with, if wanted, an `avr`, a `gov`, a `pss` and a `step_up`, spelled as in the JSON above; the governor is per unit on the model's `base_mva` |
| `constant_current` | a current that follows the angle of its voltage |
| `constant_admittance` | what feeds in reactive power as a capacitor does |
| `infinite_bus` | its node's voltage and frequency are held |

An external grid is an infinite bus too, behind its impedance if it has one. So a generator tripped in
a model with either shows no lasting frequency dip.

**Wind and solar units** need no data: behind a converter there is no rotor to swing, and they are
constant currents. So is any other net injection, such as a boundary's or a DC link's. As an admittance,
a source would grow with the square of the voltage.

**Loads** with `exponents` follow their voltage by them, starting from the power they draw at the
operating point. Every other load is a constant admittance.

**Several generators on one node** start from the output each has in the power flow. A power flow finds
only the sum, and [its rules](../getting_started/model.md#results) divide it. A wrong division is
self-consistent and nothing downstream can detect it, so this is an assumption wherever the schedule is
not what the solve found.

**Without dynamic data** a generator is refused, unless `typical_data` is set. It is then the classical
machine that the IEEE Reliability Test System 1996 (table 15) gives as typical of its `source`:

| `source` | `X'd` | `H`, s |
|---|---|---|
| hydro | 0.28 | 3.30 |
| nuclear | 0.40 | 4.25 |
| thermal, or not stated | 0.30 | 2.55 |

Both are on its `rated_mva`, which it needs; the table has the inertia per MW of unit size, converted here
by its own ratio of MW to MVA. An `x_transient` in the model replaces `X'd`. No damping is stated, so none
is assumed, and neither regulators nor damper windings are there to add any. Runs on such data show how a
grid of this shape can swing. They are no statement about the real one.

The result's notes name the generators on typical data, machines at an infinite bus, net injections, and
islands without a machine, whose voltages are held.

The frequency and the [speed voltages](./validation.md) are options.

## CGMES, with a DY profile

The model read from CGMES has the DY profile's data. Machines are matched by
`SynchronousMachineDynamics.SynchronousMachine`:

| DY class | model |
|---|---|
| `SynchronousMachineSimplified` | classical; its reactance is in `statorLeakageReactance`, where that class keeps it |
| `SynchronousMachineTimeConstantReactance`, `roundRotor` | sixth order |
| `SynchronousMachineTimeConstantReactance`, `salientPole` | fifth order |
| `ExcSEXS` | SEXS, unless it has its PI controller (`tc` above zero) |
| `GovSteam0` | TGOV1 |

Everything per unit is on `RotatingMachine.ratedS`. An `ExternalNetworkInjection` is an infinite bus, a
`PowerElectronicsConnection` a constant current and a `StaticVarCompensator` a constant admittance. The
`GeneratingUnit`'s class says what drives a machine, and `satDirectTransX` is its transient reactance. A
load's exponents are those of its `LoadResponseCharacteristic`.

**Saturation** comes as two factors per axis, at 1.0 and 1.2 per unit: by how much more field current
than the air-gap line's the machine needs there, with no load. The model's `m·ψ^n` goes through both, so
`m = S(1.0)` and `n = ln(S(1.2) / S(1.0)) / ln 1.2`. In the quadrature axis of a round rotor, `m` is
that times `(Xq − Xl) / (Xd − Xl)`, as in the block diagram of IEC 61970-302, and factors that are not
given are the direct axis's. With load, programs differ in which flux they take
for `ψ`. Here it is the one in the air gap, as in Dynawo.

**What has no model here** is in the model's notes: every other machine, exciter and governor, all
stabilizers, and saturation factors that give no curve. Without its exciter or governor a machine keeps the
field voltage or mechanical power of its operating point. Without a model for itself it has no `dynamics`.
