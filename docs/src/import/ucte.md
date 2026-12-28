# Reading UCTE-DEF Input

UCTE-DEF is the fixed-column text format in which the continental European TSOs exchanged grids
before CGMES. Much of the published test material for remedial actions and capacity calculation is
still in it.

```python
m = gridoxide.Model.load("TestCase12Nodes.uct")
m.power_flow().v_pu["BBE1AA1"]
```

In Rust it is `gridoxide::ucte::read`, behind the `ucte` feature. The result is a
[model](../getting_started/model.md).

## Ids

| Equipment | Id |
|---|---|
| node | its code, without blanks at the end: `BBE1AA1` |
| line, coupler, transformer | both codes and the order code, as in the file: `BBE1AA1  BBE2AA1  1` |
| generator, load | `BBE1AA1_generator`, `BBE1AA1_load` |

A line and a transformer may have the same id, as each is in a table of its own. Two lines may not.

## What each record becomes

- **Nodes.** Character 7 of the code is the voltage level: `1` is 380 kV, `2` is 220 kV. The voltage
  in the record is what a regulating node holds, often 400 kV at a node of 380 kV, so 1.0526 per unit.
- **Generation is negative in the file**, and its limits are too. In the model a generator feeds in a
  positive power.
- **Lines** out of operation are in the model, out of service.
- **Busbar couplers** (status 2, or 7 when open) are switches. A closed one makes its two nodes one
  bus, so it has no flow of its own. An impedance the file states for one is left out, which
  `notes` says.
- **Transformers** are turned round. The format has the impedance seen from node 1 and the tap changer
  at node 2, the model the impedance seen from `to`, so `from` is node 2. The current limit is
  the one of node 1.
- **`##R` records** are tap changers. A ratio regulation has equal steps of its voltage. An angle
  regulation has a table, symmetrical (the voltage is turned and keeps its size) or not. Where a
  record has both, the angle is what moves, at the position the ratio has. The voltage or the power
  to hold, where there is one, becomes the tap changer's `control`.
- **Countries**, from the `##Z` lines, are a node's `country` and its `area`. The format has no
  place for an agreed exchange, so an area's `export` is `None`.
- **X-nodes**, in the middle of a tie line, are nodes as any other, and a tie line is two lines.

The angle reference is the node of type 3. Where the file has none, it is the node with the largest
generation, of those that hold their voltage, and of equal ones the first by its code. `notes` says
which it is.

Files are Latin-1 and the columns are bytes: read as UTF-8, an accent in a name would move every field
after it. Blocks other than `##N`, `##L`, `##T` and `##R` are skipped, which `notes` says.

## How it is checked

`crates/gridoxide/tests/ucte_test.rs` compares voltages and flows with pypowsybl's, for networks with 400/225 kV
transformers, X-nodes and phase shifters, one at its last tap. Without magnetizing admittances they
agree to what the solvers converge to. With one, angles differ by about 2e-4 degrees and reactive flows
by a few tenths of a MVAr, as IIDM has that admittance at the second winding and the model half of it at
each.

`crates/gridoxide/tests/ucte_via_cgmes_test.rs` solves every file once as read here and once converted to CGMES.
