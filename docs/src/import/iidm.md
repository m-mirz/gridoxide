# Reading IIDM Input

IIDM is powsybl's own network format, in `.xiidm` files.

```python
m = gridoxide.Model.load("nordic32.xiidm")
m.power_flow()
```

In Rust it is `gridoxide::iidm::read`, behind the `iidm` feature. The result is a
[model](../getting_started/model.md), with the ids of the file.

## Versions

Any `1_*` schema is read. The versions name some things differently: a limit is a `currentLimits1` or
a `currentLimits` within an `operationalLimitsGroup1`, a `danglingLine` became a `boundaryLine`, and a
`shunt` a `shuntCompensator`. Both names are read. An element that is not known is skipped, and `notes`
has its name and how many there were.

## What each element becomes

- **Nodes** are the buses of a `busBreakerTopology`. Those of a `nodeBreakerTopology` have numbers,
  and the id is the voltage level's with the number: `VL1_3`. Its switches are the model's switches, so
  opening one splits a bus. Voltage limits are those of the voltage level, the country that of the
  substation.
- **Disconnected equipment** is in the model, out of service, at the node it can be connected to.
- **Dangling lines** end at a node of their own, which the file does not have: the X-node of
  [UCTE](./ucte.md). Its id is the pairing key, so the two halves of a tie line meet at it. Its
  nominal voltage is that of the line's other end.
- **Tap changers** are at the second winding. One that regulates has a `control`, a voltage or an active
  power. A phase tap changer that limits a current stays where it is, which `notes` says.
- **Reactive limits** of a generator are read. Where they depend on the active power, the widest ones
  are taken, since the model has one pair.
- **Areas** are those of the type `ControlArea`, with the voltage levels they list. The file states
  what an area imports (`interchangeTarget`), the model what it exports.
- **Current limits** are the permanent and the temporary ones, for each end.

The angle reference is chosen, as the one a file may have is in an extension: the bus with the largest
generation, of those where a generator holds the voltage. `notes` says which it is.

## Lines between two voltage levels

Data in per unit can have a branch between two nominal voltages without a ratio, as the IEEE test cases
do between 14 and 20 kV. What is meant is the ratio of the nominal voltages. In ohms such a branch is a
transformer, and IIDM, whose lines have no ratio, has it as a line with the π of that transformer: for
the ratio \\(a = V_1/V_2\\) of the nominal voltages and the series admittance \\(y\\), shunt admittances

\\[ y_1 = y\left(\frac{1}{a} - 1\right), \qquad y_2 = y\,(a - 1) \\]

at its ends. They are of the size of \\(y\\) itself and of opposite signs. A line of which this is true is
read as the transformer. Without such admittances a line between two nominal voltages is a line, and
solved as one.

## Not read

- **HVDC**: `hvdcLine` and the converter stations, so what they transfer is missing.
- **Extensions**, such as the slack and reference terminals.
- **Shunt admittances that differ between the ends** of a line, other than above. Half of their sum is
  taken at each end, and `notes` has how many lines that was done for.

## How it is checked

Three of the files in `crates/gridoxide/tests/iidm_test.rs` are pypowsybl's exports of UCTE files. Read by two readers
that share no code, each network has the same solution, the same limits and the same areas. What UCTE
cannot express is compared with pypowsybl's own solution. `nordic32`, with 52 buses and 80 branches,
agrees to 1.2e-3 MVAr.
