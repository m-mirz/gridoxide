# Reading CGMES Input

The `cgmes` feature reads CGMES (Common Grid Model Exchange Standard) RDF/XML — the IEC 61970/61968
interchange format ENTSO-E and TSOs use — into the [model](../getting_started/model.md#cgmes), which
every analysis is made from.

It is built on [cimoxide](https://github.com/m-mirz/cimoxide) — a separate Rust project by the same
author — for RDF/XML decoding, via its `cimoxide-model` crate (see
[Provenance and Licensing](../reference/provenance.md)). The feature is opt-in since some users only
need JSON input and shouldn't pay for cimoxide's dependency tree or build time.

```rust
use gridoxide::cgmes::{CgmesTopologyMode, load_profiles, model::to_model};

let ds = load_profiles(&[&eq_path, &ssh_path, &tp_path, &sv_path])?;
let model = to_model(&ds, CgmesTopologyMode::NodeBreakerFromEq)?;
let flow = model.power_flow(Default::default())?;
```

`gridoxide::load::model` does the first two for a directory of profiles.

## What the importer expects

- **EQ and SSH are required**, with the boundary's EQ where the grid has one.
- **The nodes** are the EQ's `ConnectivityNode`s, or with `BusBranchFromTp` the TP's
  `TopologicalNode`s. See [Node-Breaker Topology](./node_breaker.md).
- **The angle reference** is the SV's `TopologicalIsland.AngleRefTopologicalNode`, or without an SV the
  machine of the highest `referencePriority`.
  See [Multi-Island Power Flow](../powerflow/multi_island.md) for how reference buses are picked per
  island.

## What is mapped

**Loads** — `EnergyConsumer`, `ConformLoad`, `NonConformLoad`, `EquivalentInjection`,
`ExternalNetworkInjection`, and `AsynchronousMachine`. The last is converted like a plain load, with
both P and Q negated.

**Branches** — `ACLineSegment` and `SeriesCompensator`, including
[`ACLineSegment.gch`](./shunt_conductance.md), real shunt conductance, not just `bch`'s reactive
charging.

**Transformers** — 2- and 3-winding `PowerTransformer`s, with `RatioTapChanger` (including its
optional [`RatioTapChangerTable`](./ratio_tap_changer_table.md) per-step override, falling back to
the linear `stepVoltageIncrement` formula when absent) and all four `PhaseTapChanger` variants:
[`Linear`](./phase_tap_changer_linear.md), `Symmetrical`, `Asymmetrical`, and `Tabular`.

**Shunts** — `LinearShuntCompensator` and `NonlinearShuntCompensator`.

**Voltage-controlled buses** — `SynchronousMachine` plus `RegulatingControl`, and the same
mechanism for [`StaticVarCompensator`](./static_var_compensator.md) and
[`ExternalNetworkInjection`](./external_network_injection.md), minus the active-power term for the
former.

## Validation

`crates/gridoxide/tests/cgmes_sv_test.rs` solves ENTSO-E's conformity grids and compares every node's voltage, and what
the generators feed in, with the solution published in their SV profiles. It does so with reactive
limits enforced, as the published solutions have them, and from both kinds of nodes, which give the
same. The fixtures are a git submodule (see `testdata/README.md`).

| Grid | Largest difference in voltage, pu | in angle |
|---|---|---|
| MiniGrid, PowerFlow, PST (three variants) | < 1e-5 | < 1e-5° |
| MicroGrid BaseCase, Belgium | 3e-4 | 0.003° |
| MicroGrid BaseCase, merged | 6e-4 | 0.09° |
| MicroGrid Type1, merged | 6e-4 | 0.2° |
| MicroGrid Type2, merged | 0.06 | 1.3° |
| SmallGrid | 4e-3 | 0.6° |
| Svedala, 99% of the nodes | 0.02 | 1.4° |
| RealGrid, 99% of the nodes | 5e-3 | 0.07° |

`scripts/bench/cross_validate_cgmes_microgrid_be.py` compares Belgium with pypowsybl's import and load
flow of the same files.

## Equipment the case leaves out

A terminal on a `ConnectivityNode` the TP places on no `TopologicalNode` gets a bus only beside an
`EquivalentInjection`, which marks a boundary a standalone area ends at. Without one, the node is
part of a substation out of the case (Espheim's 10.5 kV busbar in ReliCapGrid): its terminals get no
bus, and equipment reaching for one is skipped, tap changer included. A bus of its own would be
wrong as well as unneeded, since closed switches would merge it with what it touches and join
islands the topology keeps apart. `Model::notes` says how many pieces of equipment are left out.

`Equipment.inService` false takes equipment out whatever its terminals' `connected` says, a line
included (ReliCapGrid's Espheim line `8-9`, `connected` true at both ends). Across the conformance
models and ReliCapGrid, such equipment carries no flow in the published SV, RealGrid's 228 lines
among it; SmallGrid's five lines, which feed stubs at most 0.8 Mvar of charging, are the exception.

A contingency's `outOfService` equipment takes this route too, whatever its class, and so does
`in_service = False` on an element of the [model](../getting_started/model.md). A converter out of service,
or one whose DC side nothing holds any more because its partner or the line to it is out, transfers
no power, so an HVDC link's loss is felt at both AC ends. A `CsConverter` carrying no DC current has no
reactive demand either; a `VsConverter` keeps its scheduled Q, as it can without DC power.

## Merged models

A component holding several angle references marks IGMs merged by their shared boundary
`TopologicalNode`s: a `TopologicalIsland` names one reference, and an assembled CGM's TP has one per
component. Each IGM's were its own, and holding them all over-determines the component
(`IslandStatus::AmbiguousReferenceBus`), so reading them makes it one network:

- the largest island's reference stays; the others give up the angle, and a machine's keeps holding
  the voltage the SV gave it;
- on a bus holding several `EquivalentInjection`s, IGMs meet and the real ties are there, so they all
  go. One alone faces an IGM not loaded and stays.

What a pair of injections did not cancel is the boundary mismatch, and lands on the reference. A
component with one reference is left alone: in an assembled CGM's SSH, the injections on a tie are
exact opposites. The injections that go are in the model, out of service. This does not read the
boundary files, which merge without changing a bus.

## The per-class pages

The remaining pages in this section each take one CIM class or attribute that needed real modeling
work, and follow the same structure: why it matters, the concepts and formulas involved, where it
sits in gridoxide today, and how other tools handle it.

## One voltage base per galvanic level

An `ACLineSegment` has no ratio. Its two ends are one conductor at one physical
voltage — which means per-unit across it is only meaningful if \\(|V| = 1.0\\)
denotes the same volts at both. That is what a per-unit *base* is for.

CGMES does not guarantee it. The same physical level is declared **380 kV** in
Belgium and **400 kV** in the Netherlands, **220** and **225** either side of
another border, and a tie line between them is one wire carrying two different
`BaseVoltage.nominalVoltage` values on its ends. Per-unitizing that line on one
end's base — all a single base can do — leaves its two ends in different
per-unit systems, so a flat \\(1.0\\) profile already contains a 5% step across a
wire with nothing in it to make one. The solver pushes reactive power to sustain
the step, and the whole area comes out high.

So the [model](../getting_started/model.md) keeps each node's nominal voltage as
declared, and the network made from it gives every galvanically-connected group
of buses one base. The group is the connected component over plain conductors —
lines and retained switches — and the base is the nominal the most of its members
declare, ties going to the larger. This holds for every format.

### Moving a base is safe, and moving a branch is not

A per-unit base is a choice, not a measurement. Moving one changes the per-unit
numbers and leaves the volts alone, because everything that converts between the
two reads the bus's base: a reported voltage is \\(|V| \cdot u_{rated}\\), a voltage
setpoint is \\(target / u_{rated}\\), and — the load-bearing one —
transformers self-correct, because their ratio is

\\[ k = \frac{u_1 / u_2}{u_{1,rated} / u_{2,rated}} \\]

so a moved node base is absorbed by the off-nominal ratio.

### It adjudicates, and the alternative does not

Harmonizing has to **choose** which of two declarations to keep. That is a
judgement about the document, not arithmetic, and it rests on an inference: an
`ACLineSegment` has no ratio, therefore its two ends are one level, therefore a
differing declaration is a naming convention rather than a fact.

For 380/400 and 220/225 that inference is right, and the error figures below say
so. Where it would be wrong is a document that is *itself* wrong — a line
written where a transformer belongs. Then harmonizing forces the two ends onto
one base and the level difference disappears into a model that looks entirely
reasonable, where powsybl's branch-side treatment would carry both declarations
through and let the discrepancy reach the answer. Neither is correct, because
the input is not; the difference is whether to trust the declaration or the
topology.

What this does instead of choosing silently is report: the network's notes name
every nominal it merged and how many buses moved. That is weaker
than not having to choose — it needs someone to look — but it is what makes a
mis-declared nominal noticeable rather than absorbed.

### What it is worth

Measured against the fixtures' own published `SvVoltage`:

| fixture | lines spanning two bases | worst error, bases as declared | one base per level |
|---|---|---|---|
| MicroGrid-Type1 | 5 of 13 | 4.4% | 1.3% |
| SmallGrid, MiniGrid, RealGrid, Svedala | 0 | the same, bit for bit | |

On MicroGrid-Type1 the median error is 0.96% with the bases as declared and 0.01% with one per level. With
[remote voltage control](../powerflow/outer_loops.md) also enabled — the same
fixture needs it — the worst error reaches **0.06%**, and the machine's own
reactive output comes within 2% of the published one. Remote control shows there only with the bases
harmonized, because the base error is larger than the reactive power it moves.

### What powsybl does

The same problem, solved in the branch rather than the bus, and enough of a real
modelling question there to be a configuration option. `LinePerUnitMode` is
either `IMPEDANCE` — per-unitize on the geometric mean \\(n_1 n_2 / S_B\\) and
fold correction terms into the two end shunts — or `RATIO`, an ideal transformer
of \\(n_1/n_2\\) on an otherwise ordinary line (`LfBranchImpl.createLine`).

Both need a branch model with per-terminal shunts or a ratio.
[`types::Line`](../powerflow/index.md) has neither, deliberately: its shunt is
one total split equally, which is what every line in every other fixture needs.
Doing this in the bus base reaches the same coherent per-unit system without
giving every line in the crate a field that ten lines in two fixtures would ever
use — and, unlike `RATIO`, without moving a line into the transformer list and
shifting the flat branch index that ratings, `terminal_branch` and the RAO all
address branches by.
