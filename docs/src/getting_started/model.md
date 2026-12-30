# The Model

A `Model` is a grid as its equipment: loads, generators, lines, transformers, switches. Load it once,
change it, and run several analyses on it.

```python
import gridoxide

m = gridoxide.Model.load("case14.m")
before = m.power_flow()

m.loads["load 9"].p = 50                        # MW
m.lines["branch 1"].in_service = False
after = m.power_flow()
print(after.v_pu["bus 9"] - before.v_pu["bus 9"])

variant = m.copy()                              # changes apart from m
variant.generators["gen 2"].p_max = 60
print(variant.optimal_power_flow().cost)
```

In Rust it is `gridoxide::model::Model`, and `gridoxide::load::model` reads a file into one.

## What it reads

| Format | Ids |
|---|---|
| MATPOWER case, `.m` | the matrix and the bus number or 1-based row: `bus 7`, `load 7`, `gen 3`, `branch 3` |
| power-grid-model input, `.json` | the document's number, as text: `"4"` |
| UCTE-DEF, `.uct` | the node code, and for a branch both codes with the order code: `BBE1AA1  BBE2AA1  1`. See [UCTE-DEF](../import/ucte.md) |
| IIDM, `.xiidm` | the document's. See [IIDM](../import/iidm.md) |
| PSS/E, `.raw` and `.rawx`, PowerFactory, `.dgs`, and pandapower, `.json` | the mRID of the converted object. See [Reading PSS/E, PowerFactory and pandapower Input](../import/converted.md) |
| CGMES, a directory with the profiles or a list of their files | the mRID, as the files write it: `_0f074167-…` |

Each is read with everything it says about the equipment, also what is out of service. What had to
be decided on the way is in `m.notes`, as are the notes of each result. A note has a `kind`, such as
`"past_reactive_limit"`, the `group` the kind is of (`"left_out"`, `"assumed"`, `"held"`,
`"unused"`, `"past_limit"` or `"read"`), the `ids` of the elements it is about, and its `text`,
which `str()` gives too. Of a power-grid-model input, faults are not read.
Its capacitances are taken at 50 Hz, or at the `frequency` given to `load`.

### CGMES

The EQ and SSH profiles are needed. The SV names the angle reference, and the TP has the nodes where
the EQ has no `ConnectivityNode`s.

- **Nodes** are the `ConnectivityNode`s, joined by the switches as the SSH sets them. Opening a switch
  in the model therefore splits a bus as it would in the grid. Without `ConnectivityNode`s they are
  the `TopologicalNode`s, and a switch inside one changes nothing. `load(path, buses="reported")` takes
  the `TopologicalNode`s in any case, to compare with the SV, which gives its voltages by them.
- **Loads** are the `EnergyConsumer`s, `AsynchronousMachine`s and `EquivalentInjection`s.
- **Generators** are the `SynchronousMachine`s, `PowerElectronicsConnection`s,
  `ExternalNetworkInjection`s and `StaticVarCompensator`s, the last without active power.
- **The angle reference** is the one the SV's `TopologicalIsland` names. Without an SV it is the
  machine of the highest `referencePriority`.
- **Merged models** name one reference each. Where they are connected, the one of the largest island is
  kept, and the `EquivalentInjection`s that stood in for the neighbour at their boundary are out of
  service.

Names are in an element's `name`, since they need not be unique:

```python
by_name = {load.name: id for id, load in m.loads.items()}
m.loads[by_name["Load A"]].p = 250
```

- **Limits** of machines come from their `GeneratingUnit`s and capability curves, those of nodes from
  their `VoltageLimit`s or voltage levels, and those of branches from their
  `CurrentLimit`s, the permanent and the temporary ones.
- **Costs** and angle limits come from a [`.gridox.json` file](../cgmes/gridox_json.md) in the
  directory, as CGMES has no place for them.

- **Areas** are the `ControlArea`s. CGMES says where one ends, by its `TieFlow`s, and the nodes that
  are connected up to there are in it. One without any `TieFlow` is left out.
- **HVDC** is read as [DC equipment](#hvdc): the `DCNode`s, the lines and switches between them, and
  the `VsConverter`s and `CsConverter`s. A converter draws the `q` the SSH states, unless it holds a
  voltage. One with a droop control, which the model does not have, keeps its stated power, and
  `notes` names it.

- **Short-circuit data** of machines, networks and transformers, and the zero sequence of lines and
  transformers, are read where the EQ has them. The zero sequence of shunts is not read yet.

A model depends on no format. One can also be built from nothing: `Model()`, then
`m.nodes.add("a", kv=10)` and so on.

## Equipment

`nodes`, `switches`, `lines`, `transformers`, `transformers3` (three windings), `loads`, `generators`,
`external_grids`, `shunts`, `dc_nodes`, `dc_lines`, `converters` and `areas` hold the elements by id.
They work as a `dict` does, with `add(id, ...)` to add an element and `del` to remove one.
`print(m.loads["load 9"])` shows an element's fields.

Values are physical: MW and MVAr, kV line to line, ohm, siemens, degrees. A MATPOWER bus without a
nominal voltage is taken to be at 1 kV, so its voltages read as per unit.

- **A node** is a place equipment connects to. Nodes joined by closed switches are one bus.
- **`in_service`** of a branch is `True` or `False`, or one of them per end. A line open at one end
  still draws its charging current at the other.
- **A generator's `voltage`** is what it holds, with the reactive power that takes. `None` means it
  feeds in `q`. It holds its own node's, or that of `voltage_node`.
- **A tap changer** adds `step_kv` to its winding's voltage per position. Where the steps are not
  equal or turn the voltage, `table` has a `ratio`, an `angle` and, where they change, the resistance `r`
  and the reactance `x` for each position from `low` to `high`.
- **Nodes joined by lines** are solved on one voltage base, also where their nominal voltages differ,
  as 380 and 400 kV do at a border: a line has no ratio, so 1.0 per unit has to be the same kV at both
  its ends. Results are per unit of each node's own nominal voltage.
- **The angle reference** is a node whose `reference` has an angle, while a generator there holds a
  voltage, its own or another node's, or an external grid.
- **An external grid** is a fixed voltage behind the impedance its `short_circuit_mva` gives, or at
  the node itself if that is `None`.
- **Lists and dicts** read from an element cannot be changed in place. Set the field as a whole:
  `t.tap = {**t.tap, "position": 3}`.

## Balanced and three-phase

`p` and `q` of a load or generator are a total, or a value for each of phases a, b and c:

```python
m.loads["4"].p = 0.9                            # 0.3 MW in each phase
m.loads["4"].p = [0.5, 0.2, 0.2]
m.power_flow()                                  # balanced
m.power_flow(three_phase=True)                  # a tuple per value
```

Which analysis runs is independent of how the data is given. The balanced one solves one equivalent
phase and takes the total of a per-phase value. The three-phase one solves the phases with their
coupling, and takes a third of a total in each.

The coupling follows from the **zero sequence**, so the three-phase power flow needs it:

- a line's `zero`, with `r`, `x`, `g` and `b`;
- a shunt's `zero`, its conductance and susceptance;
- a transformer's `windings`: how each is connected decides where zero-sequence current can flow. Its
  zero-sequence impedance is `zero`, or else the positive-sequence one. `neutral` is what is between the
  neutral of a grounded winding and earth, and `clock` the hours of the vector group that `shift` leaves
  out.

An element without it is named in an error. No value is assumed, as the result would depend on it: the
zero-sequence reactance of an overhead line is typically two to four times the positive-sequence one,
and that of a cable can differ more. MATPOWER cases have no zero sequence.

A generator or converter that holds a voltage is refused in a three-phase power flow, since nothing
says which phases' voltage it holds or how its reactive power divides over them.

## Tap changers that hold something

A tap changer's `control` says what it is there to hold, the voltage of a node in kV or the active
power into a line or transformer in MW:

```python
t.tap = {**t.tap, "control": {"holds": "voltage", "node": "b", "target": 20.5, "deadband": 0.3}}
t.tap = {**t.tap, "control": {"holds": "active_power", "branch": "line 4", "end": 0,
                              "target": 100, "deadband": 10}}

result = m.power_flow(control_taps=True)
result.taps     # [{"transformer": "t", "winding": 0, "before": 0, "position": 4, "outcome": ...}]
```

Without `control_taps` every tap changer stays at its position. With it, they move in whole steps until
what they hold is within half the `deadband` of the `target`, or as close as their steps and range
allow: the `outcome` says which. A deadband narrower than a step may have no position within it. The
model keeps its own positions.

## HVDC

A converter is between an AC node and two DC nodes, the positive one first. The second is where its
current returns from: earth, a neutral, or the negative pole.

```python
m.dc_nodes.add("a+")
m.dc_nodes.add("b+")
m.dc_nodes.add("earth", ground=0)                   # ohm; without it a node has no connection to earth
m.dc_lines.add("cable", **{"from": "a+"}, to="b+", r=2)
m.converters.add("a", node="1", dc_nodes=["a+", "earth"], control={"holds": "dc_voltage", "target": 200})
m.converters.add("b", node="2", dc_nodes=["b+", "earth"], control={"holds": "power", "target": -50})
```

A converter's `control` says what it holds with its active power:

- `dc_voltage`: the voltage between its DC nodes, kV. Every DC grid needs a converter that does.
- `power`: what it draws from its AC node, MW. It is negative where the converter feeds in.
- `dc_current`: its DC current, A. It is positive where it feeds the DC side.

It draws `q` from its AC node, or holds the `voltage` there with it, as a generator does. With the DC
current \\(I\\) in kA, its losses in MW are

\\[ P_\text{loss} = \texttt{loss\_idle} + \texttt{loss\_linear} \, |I| + \texttt{loss\_quadratic} \, I^2 \\]

The DC side is solved as one circuit, with the return path in it. In a bipole, the neutral carries the
difference between the poles' currents. With one pole out, it carries all of the other's, and its
voltage drop is added to that of the line. Where nothing is earthed, only the voltages between the
nodes are determined, and the poles are given as far above earth as below.

None of what a converter holds depends on the AC voltages, so the DC side is solved first, and each
converter is then a fixed power in the AC grid. It cannot be the angle reference there: AC grids that
only a DC link joins need one each.

A converter that holds power or a current does not run if no other holds the voltage on its DC side,
as when the line to it is out. `notes` names it, and it draws nothing. One whose AC node has no supply
does not stop, which `notes` says too: take it out of service if it should.

## Control areas

A node's `area` names the area it is in. An area's `export` is the active power it has agreed to send
out, negative for an import:

```python
m.areas.add("west")
m.areas.add("east", export=-10)
m.nodes["n1"].area = "west"

m.power_flow().areas                        # {"west": 31.2, "east": 29.9}: what they do export
result = m.power_flow(control_areas=True)   # moves the generators until each has its export
```

An area's export is the power into its lines and transformers to elsewhere, measured at its own side,
and what its converters draw for DC links to other areas. With `control_areas`, its generators share
what there is to move by their output, and `result.generators` has where they ended. They may pass
their limits, which `notes` says.

Not every area can have its export, as the losses between them belong to none. The one with the angle
reference takes what is left. One without an `export` keeps its generators as they are, unless it has
the angle reference. See [Area Interchange](../powerflow/area_interchange.md) for the method.

## Results

A power flow's results are dicts by id: `v_pu`, `v_kv` and `angle` by node; `lines` and `transformers`
with `(p, q)` into the branch at each end; `generators` and `external_grids` with `(p, q)` fed in;
`converters` with the `p` and `q` drawn from the AC node, `dc_kv`, `dc_current` and `loss`;
`dc_voltages` to earth and the currents of `dc_lines`; `areas` with their export.
`unsupplied` lists the nodes in service that have no connection to a source. Of a balanced power
flow, `islands` has a dict for each part of the grid that nothing joins to the rest: its `nodes`, the `references` among them, the
`mismatch` left and, where the imbalance was shared out, what its generators were moved by together.
`q_limited` lists the nodes that stopped holding their voltage at a reactive limit.

Generators and converters that hold one bus's voltage together share its reactive power in proportion to
their ranges, and the first generator at the reference takes up the active power that balances the grid.
These are MATPOWER's rules. Each one is then as far into its own reactive range as the bus is into theirs
together, so one is past a limit only where all are; `notes` names each generator past one. See
[Reactive Limits](../powerflow/q_limits.md#which-machine-not-just-which-bus).

## Q-V curves

`m.qv_curve(node)` finds how much reactive power it takes to hold a node at each voltage from
`v_max` down to `v_min`, and the margin at the nose of that curve, in MVAr: larger is stronger.
Voltages are per unit of the node's nominal one.

```python
curve = m.qv_curve("bus 14", v_min=0.2)
curve.status            # "nose_found", or "nose_not_reached" where the margin is a lower bound
curve.nose["margin"]    # MVAr
curve.voltage, curve.q  # the curve, from the highest voltage down
```

What holds the node is a condenser without limits. A node that holds the angle reference has no
curve. See [Q-V Curves](../powerflow/qv.md) for the method.

## How far the loads can grow

`m.continuation()` lets all loads grow by one factor, or those whose ids it is given, until the voltage
collapses.

```python
found = m.continuation(enforce_q_limits=True)
found.end               # "fold", "generator_limit", or "stopped" where the margin is a lower bound
found.margin            # MW; found.max_growth is the same as a share of found.load
found.weakest           # the nodes that give way, the fastest first: (node, participation, voltage)
found.growth, found.v_pu["bus 14"]    # the P-V curve of a node
found.at_q_limit        # the generators that stopped holding their voltage, and when
found.power_flow        # the grid at the end
```

The generators feed the growth by their `p_max`, past which nothing stops them: `past_limits` lists those
that go there. Without `enforce_q_limits` the margin is larger than the grid has. A load that depends on
the voltage is refused. See [Continuation Power Flow](../powerflow/continuation.md) for the method.

## DC power flow and sensitivity factors

`m.dc_power_flow()` solves for the angles alone, every voltage at 1 per unit and no losses, as
MATPOWER's `rundcpf` does. The result keeps the factorization of the susceptance matrix, so each
sensitivity factor and each outage after it is one solve against it.

```python
dc = m.dc_power_flow()                 # approximation="ignore_g" for b = x/(r²+x²)
dc.branches, dc.flows                  # MW into each branch at its `from` end
dc.nodes, dc.angles                    # degrees, for the nodes with supply
dc.ptdf_column("bus 7")                # per branch, what one MW more at the node adds
dc.ptdf_row("line 3")                  # per node, the same for one branch, in one solve
dc.lodf_column("line 3")               # per branch, its share of line 3's flow if that goes out
dc.outage_flows(["line 3", "line 5"])  # the flows after both go out together
dc.separates("line 3")                 # whether its outage cuts the grid apart
dc.flow_changes({"bus 7": 10, "bus 9": -10})
angles, flows, solved = dc.contingencies(dc.branches)  # each out on its own, in parallel
```

What is per branch is a list in the order of `branches`, and what is per node one in the order of
`nodes`. A leg of a three-winding transformer is the branch `"{id} winding {w}"`. An outage that cuts
the grid apart has no flows after it: `outage_flows` and `lodf_column` give `None`, and
`contingencies` a row of NaN. `contingencies` gives read-only buffers, which
`numpy.frombuffer(flows).reshape(len(branches), -1)` reads without a copy.

The result is of the model as it was: after a change, call `dc_power_flow()` again. See
[DC Power Flow](../powerflow/dc.md) for the method.

## Short circuits

`m.short_circuit(fault)` finds the currents of a short circuit and what feeds it, by the method of
[IEC 60909](../short_circuit/iec60909.md):

```python
r = m.short_circuit("4")                    # three-phase, at node 4
f = r.faults[0]
f.ik, f.peak, f.breaking                    # A
r.lines["line 4"]                           # phases a, b, c into it at each end, as complex numbers
r.external_grids, r.generators              # what each feeds in

r = m.short_circuit({"node": "4", "type": "single_phase_to_ground", "phase": "b", "r": 0.1})
abs(r.voltages["4"][1])                     # per unit

m.short_circuit_currents("two_phase")       # A, at every node
m.short_circuit("4", scaling="min")         # the smallest current, which protection has to notice
```

The types are `three_phase`, `single_phase_to_ground`, `two_phase` and `two_phase_to_ground`.

External grids feed in by their `short_circuit_mva`. A generator, and a motor among the loads, does so by
its `infeed`:

```python
m.generators["g"].infeed = {"kind": "synchronous_machine", "rated_mva": 50, "x": 0.2}
m.loads["m"].infeed = {"kind": "asynchronous_machine", "rated_mva": 5, "locked_rotor_current": 6}
```

One without it feeds nothing, so the current is too small: the result's `left_out` names it. `assumed`
names what was taken where data is missing, and `corrections` has the standard's correction factors.

`method="sources"` has every external grid behind its own voltage instead, with line charging and shunts,
as power-grid-model does. It takes a list of faults that are there at the same time. Machines feed
nothing. See [The Short-Circuit Problem](../short_circuit/index.md) for both.

## Security analysis

`m.security_analysis()` solves the grid as it is and after each contingency, and holds what flows
against the limits of the branches: `rating_a` at each end, `temporary_a` and `rating_mva`.

```python
m.lines["line 4"].rating_a = [600, 600]
m.lines["line 4"].temporary_a = [[{"amps": 750, "duration": 900}], []]      # 750 A for 15 minutes

a = m.security_analysis()                               # each branch out in turn
a = m.security_analysis({"both": ["line 4", "gen 2"]})  # or what goes out together
a.violations        # [{"contingency": "both", "branch": "line 7", "end": 0, "percent": 112.4, ...}]
a.worst_flows       # by (branch, end), the highest flow after any contingency
a.stalled           # the contingencies whose power flow did not converge
```

An outage of a generator leaves the others to make up for it. `sharing` says how: by their `p_max`
(`"capability"`), by what is at the angle reference (`"reference"`), or by every bus where a generator
holds a voltage alike (`"equal"`). One whose `participates` is `False` takes no share by capability.
Limits do not stop a share, and `past_limits` has the generators that went past theirs. If the
contingency takes the angle reference away, the largest generator left there that holds a voltage
becomes it. See [Security Analysis and the SAR](../cgmes/security_analysis.md) for CGMES's
contingencies and results.

It stops at what an outage overloads. In Rust, `Model::cascade` goes on, with the overloaded branches
out as well, until nothing else trips: see [Cascading Outages](../powerflow/cascade.md).

## Simulation over time

`m.simulate(events)` finds how the machines and voltages move after a disturbance, from the state a power
flow finds. In Rust it needs the `dynamics` feature. It takes what each generator does:

```python
m.generators["g"].dynamics = {
    "kind": "synchronous_machine",
    "machine": {"model": "gen_cls", "h": 4, "d": 10, "ra": 0, "xdp": 0.3, "mbase": 80},
    "avr": {"model": "sexs", "k": 200, "ta": 0.1, "tb": 1, "te": 0.05},
}

r = m.simulate([
    {"t": 1.0, "kind": "fault", "node": "b"},                   # with r and x in ohm, if wanted
    {"t": 1.1, "kind": "clear_fault", "node": "b"},
    {"t": 1.1, "kind": "branch_trip", "branch": "line 4"},
], stop=10)
r.time, r.series("g.omega"), r.series("b.vmag")                 # s, and per unit
```

There are also `branch_close`, `generator_trip` and `load_step`. From CGMES the data comes from the DY
profile. `typical_data=True` takes a typical machine where there is none. A load follows its voltage by
its `exponents`, or is a constant admittance. See [Reading Dynamic Data](../dynamics/input.md#a-model) for
the rest.

## Optimal power flow

`m.optimal_power_flow()` finds the cheapest dispatch within the limits in the model: `p_min` to
`q_max` of the generators, `v_min` and `v_max` of the nodes, `rating_mva` or `rating_a`, `angle_min`
and `angle_max` of the branches. `rating_a` is the current allowed at each end. A generator with a
`cost`, per hour over its output in MW, is dispatched between `p_min` and `p_max`, which it has to have:

```python
g.cost = {"model": "polynomial", "coefficients": [0, 20, 0.01]}      # 20 p + 0.01 p²
g.cost = {"model": "piecewise_linear", "points": [[0, 0], [50, 900], [100, 2100]]}
```

One without a cost keeps its active power, and its reactive power is free within its limits if it holds
a voltage. At least one needs a cost, as any dispatch would be the cheapest otherwise. Nodes without
voltage limits are kept within 0.9 and 1.1 per unit. The result's `notes` say where either was so.

Converters move the active power they do in a power flow.

Everything that feeds in or draws power has to be connected by AC, with one angle reference and no external
grid. See
[Optimal Power Flow](../opf/index.md) for the method.

## Changes and speed

The solvers work on numbered buses in per unit, with the power at each bus as one sum. That network is
made from the model for an analysis, and the balanced one is kept until the model changes, so several
analyses of an unchanged model share it. After any change it is made anew, in memory.

The model also keeps the [symbolic factorization](../solvers/backends.md) of its last balanced power
flow. It depends only on which buses are connected and which hold their voltage, so after a change of
a load, an output or an impedance the next power flow takes about a third to half of the time of the
first one. A copy of a model starts without.

For many scenarios on one grid, `m.power_flows` below is faster: it changes no model, and the
scenarios share the admittance matrix and run in parallel.

## Many power flows

`m.power_flows(scenarios)` solves the power flow with each change of `scenarios`, in parallel, each from
the model as it is. A scenario is a dict of what it changes: `"loads"` by id to `(p, q)`, `"generators"`
by id to `p`, and `"out"`, the branches out of service, named as `dc_power_flow().branches` names them.

```python
found = m.power_flows([{"out": [b]} for b in m.dc_power_flow().branches])   # AC N-1
found = m.power_flows(
    [{"loads": {"load 3": (30 * f, 10 * f)}} for f in (0.8, 0.9, 1.1)],
    start="base",                       # from the solved model, for changes around it
)
found.status            # per scenario: "converged", "max_iterations" or "singular"
found.nodes             # the nodes with supply, the columns of each row
v = numpy.frombuffer(found.v_pu).reshape(len(found), -1)   # and found.angle, degrees
```

A sweep that changes the same loads and generators in every scenario is better given as arrays: one dict,
with the ids once and a float64 array of a row per scenario and a column per id.

```python
found = m.power_flows(
    {"loads": (load_ids, p, q), "generators": (generator_ids, output)},   # MW, MVAr
    start="base",
)
```

The results are those of the same changes as a dict per scenario. `GpuBatchSolver` and `GpuDcSolver`
take both forms too.

It is Newton's method alone, without reactive limits, tap changers or other outer loops, and a load or
generator whose power follows the voltage cannot change in it. A scenario that does not converge is a
result, not an error; a power that is NaN or infinite, as a gap in a time series, is an error. A node that a scenario cuts off from every source has a voltage of zero.

The model keeps the workers, `threads` of them, one per core by default, each with the factorization's
pattern it worked out, for the next call with as many. An outage that leaves the grid in one piece is
taken off each worker's copy of the matrix in place, so the whole sweep shares one pattern. The model
keeps the matrix too, until it changes. On case1354pegase 200 single outages take 720 ms on one thread
and 133 ms on 16. Reading the changes from their dicts takes Python's lock, so it does not run in
parallel: on case9241pegase 64 scalings of every load and generator take 299 ms on 16 threads, 26 ms of
it reading.

Built with the `gpu` feature, `GpuBatchSolver(m)` solves such scenarios on an NVIDIA GPU, and
`GpuDcSolver(m)` the DC outages and sweeps of `dc_power_flow()`: see
[On an NVIDIA GPU](./python.md#on-an-nvidia-gpu).

`security_analysis` gives more for each contingency, and takes longer: it makes the model after it,
with its angle reference moved where the outage took it, shares the imbalance among the generators,
and holds the flows against the limits. Its contingencies run in parallel too: the same 200 take
2.4 s on one thread and 0.6 s on 16.

## The network as arrays

`m.arrays()` is the network as the solvers take it, by bus: the admittance matrix (`ybus()`, as
row, column, conductance and susceptance), what each bus feeds in at constant power and which it holds
(`bus_spec()`), where Newton's method starts (`initial_guess()`), each bus's nominal voltage (`kv`), and
`bus_of(node)`. Values are per unit of `base_mva` and each bus's nominal voltage. It is for an
implementation outside gridoxide to start from exactly what gridoxide solves:
`scripts/bench/jax_oracle.py` solves it again in JAX.
