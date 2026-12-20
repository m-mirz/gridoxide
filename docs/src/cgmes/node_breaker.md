# Node-Breaker Topology

A CGMES model does not describe a network as buses joined by lines. It describes it the way the
substation is actually built: equipment terminates on **connectivity nodes**, and connectivity nodes
are joined by **switching devices** — breakers, disconnectors, load-break switches, fuses. The buses
a power flow needs are a *derived* view, obtained by fusing every group of nodes reachable through
closed switches.

The [model](../getting_started/model.md) has the nodes and the switches as they are, and derives the
buses each time it is solved. Opening a switch in it can therefore split a bus.

```rust
use gridoxide::model::BalancedNetwork;

let mut model = gridoxide::load::model(&["MiniGrid-Merged"], &Default::default())?;
let before = model.power_flow(Default::default())?;

model.switches.get_mut(id).unwrap().open = true;
let after = model.power_flow(Default::default())?;
```

This reading needs no TP: where the EQ has `ConnectivityNode`s, they are the nodes.
With `ReadOptions { buses: Buses::Reported, .. }` the nodes are the TP's `TopologicalNode`s instead,
whose author has fused them already.

A node in no voltage level, as a boundary point's is, takes its nominal voltage from its
`TopologicalNode`.

## Switches that stay branches

Fused, a switch has no flow, and no measurement can be attached to it. And where many switching states
are to be solved, deriving the buses anew for each one changes the size of the system every time.
`BalancedNetwork::retaining` keeps the switches it is given as branches:

```rust
let keep = model.switches.ids().iter().map(String::as_str).collect(); // or a few
let mut network = BalancedNetwork::retaining(&model, &keep)?;
let solved = network.solve(&model, Default::default())?;

// The k-th switch's branch, in the flat numbering of lines and transformers.
let branch = network.switch_branch[k];
network.set_switch(k, true); // open, in this network only
```

From Python it is [`compile(retain=...)`](../getting_started/python.md#switches).

The cost is bus count, and it is not small:

| Model | Connectivity nodes | Switches | Buses, none kept | Buses, all kept |
|---|---|---|---|---|
| MiniGrid | 103 | 90 | 13 | 103 |
| SmallGrid | 1,369 | 1,266 | 167 | 1,369 |
| Svedala | 1,179 | 1,464 | 228 | 1,179 |

All of these converge in the *same iteration count* either way: 3 for MiniGrid, 5 for SmallGrid, 6
for Svedala. Retaining switches at this scale does not wreck the conditioning of the Jacobian. See
[Ideal Switches and Zero-Impedance Branches](../powerflow/zero_impedance_branches.md) for why, and for
what the alternative formulations would have cost.

### How a retained switch is represented

It is stamped as an ordinary branch with a small series reactance, the **regularization** approach.
Two consequences follow:

- **A switch is a branch.** Nothing downstream needs to know it is a switch. It has a flow and a
  PTDF/LODF column, which *is* its bus-split distribution factor. A switching campaign is an ordinary
  contingency sweep.
- **Operating a switch does not move the sparsity pattern.** A switch's position is carried as its
  terminal *status*, not as a change to the node set. Opening one changes Y-bus *values* while the
  structural entries stay in place, which is what lets `PersistentSolver` keep its symbolic
  factorization across states. Merging cannot do this — closing a switch would change `n`.

The series reactance is `switches::switch_reactance()`. It is small enough that the voltage drop
across a closed switch is negligible and large enough not to dominate the matrix. The drops add up
over the switches in a row: with all of Svedala's 1,464 kept and 11 GW of load, voltages are within
2e-4 pu and 0.06° of those with the switches fused.

A retained switch whose two nodes are one bus anyway, by way of a closed switch that is not retained,
would be a self-loop. It has no branch, as its position has no influence.

An angle reference may be at a busbar's node and the machine that holds its voltage at another, with a
closed switch between them. The machine's bus is the reference then, whether or not the switch stays a
branch.

### The exact alternative

`constrained::solve_constrained` puts no admittance in the matrix at all. A closed switch's flow becomes
an unknown and the physics becomes two exact equations, \\(θ_i = θ_j\\) and \\(V_i = V_j\\) — approach
3 of [Ideal Switches and Zero-Impedance Branches](../powerflow/zero_impedance_branches.md). It takes
the switches apart from the branches, as `ConstrainedSwitch`es.

It is not the faster or the more robust of the two. It gives one
thing a stiff branch cannot: an honest answer where the flow is genuinely undetermined. A loop of closed
switches has a free parameter in it — the network does not decide how a bus coupler splits current
with a parallel one — and `solution.indeterminate` names those switches instead of reporting the split
that the chosen stiffness happens to produce.

## State estimation

The measurement model needs no changes at all: a sensor on a breaker is one on a branch's terminal, and
the estimator never learns that any of its branches is a switch.
[`Model::state_estimation`](../state_estimation/index.md#from-a-cgmes-model) keeps a measured switch a
branch by itself.

What *is* different is the constraint set, and it inverts the usual proportions. A bus-branch model
has a handful of zero-injection buses; a node-breaker model is mostly zero-injection buses, since
every internal node of a bay carries switches and nothing else. That is exact, free information — no
sensor, no noise, no weight — and it is why the finer topology is observable without any more sensors
than the coarse one needs. These are hard equality constraints; see
[The State Estimation Problem](../state_estimation/index.md).

They come from the model's structure, not from the snapshot's numbers. A load whose SSH `p` and
`q` happen to be zero this hour is not a bus that injects nothing, and a hard constraint saying
otherwise would bias every estimate around it.

Buses without supply are not an observability gap. `observability::analyze` reports their
unknowns separately, in `de_energized`, and excludes them from the rank test — they are determined
by the network at exactly zero rather than by any sensor. Counting them would report every model
with one switched-out node as unobservable.

## From the command line

```
gridox switches <network>... [--open <id>]... [--solve]
```

```console
$ gridox switches MiniGrid-Merged --solve
90 switches, 0 of them open, join 103 nodes to 13 buses
power flow: converged in 3 iteration(s)

switch            from              to                 state       P (MW)     Q (MVAr)
_1287758d-606d-…  _a9d648ce-5c97-…  _c8dfe7f5-344f-…  closed        5.089        2.192
…
```

Switches are named by their id, in CGMES the **mRID**, and `--open` takes one. It works with every
format that has switches.
