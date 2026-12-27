# Reading PSS/E, PowerFactory and pandapower Input

| Program | Files |
|---|---|
| PSS/E | power flow data, `.raw` or `.rawx`, with sequence data, `.seq`, and dynamic data, `.dyr` |
| PowerFactory | DGS export, `.dgs` |
| pandapower 3 or later | `.json`, from its `to_json` |

```python
m = gridoxide.Model.load("grid.raw")
m.power_flow().v_pu
```

On the command line it is `gridox solve grid.raw`, and the other commands that take a network read these
files as well.

The file is converted to a [CGMES model](../cgmes/index.md), so everything said there about nodes,
switches and equipment holds here too. The model's `notes` of kind `"conversion"` say what was assumed
and what CGMES has no place for, such as a FACTS device in series or transfers between areas. No analysis
uses what was left out.

## Sequence data

`grid.seq` beside `grid.raw` is read with it. Without it the
[short-circuit currents](../short_circuit/iec60909.md) of faults to ground rest on assumptions, which the
result lists.

Of the transformers' connection codes, 1 to 5 and those of a digit per winding (`113`) are read. The
windings of a transformer with another code are open in the zero sequence, and a note counts them.

## Dynamic data

`grid.dyr` beside `grid.raw` is read with it, and the model can be [simulated](../dynamics/index.md).

| | Read | Simulated |
|---|---|---|
| Machines | `GENCLS`, `GENROU`, `GENROE`, `GENSAL`, `GENSAE` | all |
| Exciters | `SEXS`, `SCRX`, `EXPIC1`, `ESST4B`, `ESAC1A`, `ESAC6A`, `ESST1A`, `ESST3A`, `EXST1`, `ESDC1A`, `ESDC2A`, `EXAC2`, `IEEEX1`, `IEEET1` | `SEXS` |
| Governors | `TGOV1`, `GAST`, `HYGOV`, `IEEEG1`, `IEESGO`, `GGOV1` | `TGOV1` |
| Stabilizers | `IEEEST`, `ST2CUT`, `STAB2A` | none |

A machine whose exciter or governor is not simulated keeps its field voltage or its mechanical power,
which a note says. A `GENCLS` without inertia, PSS/E's infinite bus, gets one of 10⁶ s.

## pandapower

Loads and generators given phase by phase are read with their whole power, as balanced ones. Costs and
measurements are not read.

Voltages agree with `pandapower.runpp`, with transformers as π circuits (`trafo_model="pi"`):

| Network | Buses | Largest difference, pu |
|---|---|---|
| `case9`, `case118`, `case1888rte` | 9 to 1888 | 1.4e-10 |
| `case300` | 300 | 8.0e-5 |
| `mv_oberrhein` | 179 | 7.3e-7 |
| `create_cigre_network_mv`, `create_kerber_landnetz_freileitung_1` | 15 | 4.4e-10 |

`case300` has 18 transformers with a magnetising current. pandapower's own two transformer models differ by
3.1e-4 on it.

## Ids

The ids are mRIDs, and `name` is what the file calls an element. Reading a file again gives the same ids;
renaming it gives others.

```python
by_name = {node.name: id for id, node in m.nodes.items()}
```

## Costs and measurements

Both are given in a file of their own that refers to the mRIDs: a
[`.gridox.json`](../cgmes/gridox_json.md) file for `gridox opf --gridox`, a
[measurement file](../state_estimation/index.md) for `gridox estimate --measurements` or
`Model.load(path, measurements=...)`.

## Keeping the CGMES model

`gridox import grid.raw --out model/` writes the model as CGMES files, with what CGMES cannot hold
[beside them](../cgmes/gridox_json.md#what-a-conversion-left-out). The ids are the same either way, so a
file of costs or measurements made for one fits the other.
