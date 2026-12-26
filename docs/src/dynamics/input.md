# Reading Dynamic Data

Four ways in, all producing the same internal representation. Nothing downstream of them knows
which one a case took.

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

The format most published dynamic cases ship in, and the one ANDES reads — so the same file can
drive both gridoxide and a reference, which removes a class of "the two tools were given different
data" disagreement before it starts.

Free-format records terminated by `/`, spanning any number of lines:

```text
     1 'GENROU' '1 '  8.0  0.03  0.4  0.05  5.0  1.0
                      1.8  1.70  0.30  0.55  0.22  0.15  0.1  0.3  /
     1 'SEXS'   '1 '  0.10  1.00  200.0  0.05  -5.0  5.0  /
```

A case with its power flow data is read as one: `grid.dyr` beside `grid.raw` goes with it into
`gridoxide::load::model`, [converted to CGMES in memory](../import/converted.md#dynamic-data). What
follows is of the reader of the `.dyr` alone, for a network that comes from elsewhere.

**A `.dyr` cannot stand alone.** Two things every machine model needs are simply not in it — the MVA
rating and the armature resistance, which are the `.raw`'s `MBASE` and `ZSORCE` — and neither is the
bus numbering. All three are demanded from the caller rather than invented, and the error message
says where they live.

Two parsing details matter. A record ends at the `/`, not at the newline, so a three-line `GENROU`
is one record with fourteen parameters rather than three truncated ones. And a leading `/` is a
comment only when no record is open — mid-record the same character is the terminator, and files do
put it on a line of its own.

`SEXS`'s first field is the **ratio** `T_a/T_b`, not a time constant. Misreading it gives a
plausible exciter an order of magnitude too fast.

## Dynawo `.dyd` / `.par` / `.crv`

Dynawo is MPL-2.0, RTE-maintained, ships validated cases, and reads IIDM — which
[gridoxide's IIDM importer](../import/iidm.md) already handles. A `.dyd` lists `blackBoxModel`
entries naming a Modelica `lib`, a `parId` into a `.par`, and optionally a `staticId` tying it to an
IIDM element; a `.par` holds named parameter sets; a `.crv` says what to record.

Because a `.par` is addressed by parameter **name**, the only real risk is looking up a name no file
uses — and a hand-written fixture would agree with whatever the reader happened to expect. So the
test fixtures are copied verbatim from Dynawo's own repository, and the gates assert against the
file's own literal values.

`GeneratorSynchronousFourWindings*` maps onto the sixth-order machine parameter for parameter, with
`generator_SNom` as the machine base. `...ProportionalRegulations` maps onto the proportional
regulator and governor exactly. `GeneratorSynchronousThreeWindings*` maps onto the fifth-order
salient-pole machine — its parameter set carries no `XpqPu` and no `Tpq0`, so the reader keys on the
**library name** rather than on which parameters happen to be present, which is the difference
between reading a model and guessing one from its data.

A generator's set also states:

- **Its step-up transformer**, `generator_RTfPu` and `generator_XTfPu`. Dynawo has it inside the
  generator, so the network does not, and the regulator controls the voltage on the machine's side.
  Only its nominal ratio is read; another one is reported.
- **Its saturation**, `md`, `mq`, `nd` and `nq`, for which the machine is the saturating one.

`LoadAlphaBeta` keeps its two exponents. Dynawo's has no low-voltage cutoff; one of 1e-3 pu is added
here, below any voltage a fault leaves. A load with no model of its own takes the exponents in the
parameter set of Dynawo's network model, and is a constant impedance without one. The machines carry
their [speed voltages](./validation.md) unless `CaseOptions` says otherwise, as Dynawo's always do.

### A whole case, in one call

`iidm::dynamics::load_case` reads both halves together — the IIDM network through
[gridoxide's IIDM importer](../import/iidm.md), the models through the reader above — and returns a
system ready to integrate. The `staticId` on each `blackBoxModel` is the correspondence between
them. The joining itself is `dyd::case_from_network`, which takes the static network as a
`dyd::StaticNetwork` and so does not care which format it came from.

Each machine's **own** terminal power is recovered exactly rather than apportioned. A power flow
produces a bus's total; the IIDM states every load's `p0` and `q0`, and those are precisely what went
into that bus's specification, so

```text
machine's injection = bus's solved injection − the loads the file states there
```

holds for both active and reactive power, at a `PV` bus as much as a `PQ` one. That closes for a
Dynawo case the one hazard no downstream gate can catch — a wrong device/load split is
self-consistent and therefore silent. **Two machines on one bus** is the case it cannot resolve:
their share of the bus's solved reactive power is genuinely not in the file, only the total is, so
it is refused by name.

Loads that restore themselves or sit behind a tap changer, and anything else attached to a static
element that is not a generator, are treated as static and **named** — the network is right, but
their dynamics are not there.

The governor puts out a per-unit power that the machine reads on its turbine's rating,
`generator_PNomTurb`, so `governor_KGover` is a gain on that rating. The proportional governor wants
one on the network base: `k = KGover · PNomTurb / s_base`.

A line between two nominal voltages is a transformer of their ratio here, as Dynawo has the voltages at
its ends each per unit of their own level.

A bus whose voltage a generator holds starts at the voltage the IIDM file records rather than at the
generator's `targetV`. The two differ where the generator is at a reactive limit, and Dynawo starts
from the recorded state.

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

## Limits are carried through

`SEXS`'s `EMIN`/`EMAX`, `TGOV1`'s `VMIN`/`VMAX`, Dynawo's `voltageRegulator_EfdMinPu`/`MaxPu` and
its `governor_PMin`/`PMax` all reach the models. Two details are worth knowing: `TGOV1` states
**`VMAX` before `VMIN`**, so reading them in field order gives a valve limited upside-down that
therefore never moves; and Dynawo's power limits are in MW, so they divide by the network base while
its field-voltage limits go through unchanged — which is sound because gridoxide's own
initialization reproduces Dynawo's `efdPu` exactly.

## Saturation, stated twice and incompatibly

PSS/E gives two points on a curve, `S(1.0)` and `S(1.2)`. Dynawo gives an exponential
characteristic, `md`/`mq`/`nd`/`nq`. The two are not convertible without committing to a curve
shape. Dynawo's is the one [implemented](./models.md). The PSS/E reader parses its points and **reports a
nonzero value** — because ignoring it changes answers, and a silent drop is exactly what surfaces later as a
small unexplained disagreement with a reference. CGMES gives two points as well, and there Dynawo's shape is
[drawn through them](#cgmes-with-a-dy-profile).
