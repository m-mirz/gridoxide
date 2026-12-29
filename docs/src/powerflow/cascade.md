# Cascading Outages

A [security analysis](../cgmes/security_analysis.md) says which branches an outage overloads. In a real
grid their protection then takes them out as well, their flow moves to others, and those may follow. A
cascade works this out in rounds, until nothing else trips.

```rust
let mut cascade = model.cascade(&["line 4".into()], CascadeOptions::default())?;
for round in cascade.by_ref() {
    let round = round?;
    println!("{} tripped, {:.0} MW served", round.tripped.len(), round.served);
}
println!("{:?}", cascade.end());
```

## A round

1. **What is past its trip limit goes out**, all of it together. In the first round it is what was asked
   to go out: branches, generators, or anything else the model has.
2. **Each island gets an angle reference.** One that lost its own takes the node of its largest generator
   that holds a voltage. One without such a generator is dark, and its load with it.
3. **Load is shed** where the generators of an island, all at `p_max`, cannot feed it: every load of the
   island is cut by the same share. An island with an external grid sheds nothing.
4. **The power flow is solved.** The generators share the imbalance by `p_max`, as with `sharing =
   "capability"`. Where none participates, the angle reference takes it.

The rounds are an order, not a time. How long a branch stands its overload is not modelled, nor that the
most loaded one goes first and may relieve the others.

## When a branch trips

At either end, above the highest of its temporary limits. Without one, above `trip_at` percent of its
permanent limit, 120 by default. A limit in MVA is a permanent one, and holds beside temporary limits in
A.

A branch past that before the outage does not trip at once, since the grid runs so: it takes 5 % more
than it carried then.

## How it ends

| End | Meaning |
|---|---|
| `Settled` | nothing else is past its trip limit |
| `Unsolved` | the power flow of the last round has no solution that was found; the nodes of the islands concerned are given |
| `Rounds` | `max_rounds` were not enough |

`Unsolved` often follows a cascade that takes many branches at once. It can stand for a voltage collapse,
as the grid left cannot carry what is asked of it, but a solver that does not converge does not prove
that no solution exists. So no load is counted as lost for it.

The share of cascades that end so depends on the grid. With each branch of `case1354pegase` out in turn:

| `trip_at` | Reactive limits | Trip more | Settled | Unsolved |
|---|---|---|---|---|
| 100 % | no | 198 of 1432 | 1309 | 123 |
| 120 % | no | 58 | 1419 | 13 |
| 100 % | held | 214 | 1287 | 145 |
| 120 % | held | 59 | 1409 | 23 |

An outage can end `Unsolved` in its first round, before anything else trips.

## Limits

- It is steady state: no swings, no frequency, no generator that trips on its own, no voltage relay.
- `p_min` and `p_max` do not stop a generator's share, and a large surplus can push small machines below
  zero. `past_limits` lists them for each round.
- Losses are not counted when load is shed, so an island at its limit has its generators slightly past
  theirs.
- What had no supply before the outages is left as it is, and not counted as dark.
