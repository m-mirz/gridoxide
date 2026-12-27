# Reading PSS/E, PowerFactory and pandapower Input

PSS/E's power flow data (`.raw`, and its JSON form `.rawx`), PowerFactory's DGS export (`.dgs`) and
pandapower's networks (`.json`, from its `to_json`) are read by converting them to a [CGMES model](../cgmes/index.md) with cimoxide's `cimoxide-import`.
The conversion happens in memory: its objects go straight into the reader, and no CGMES file is
written.

```python
m = gridoxide.Model.load("grid.raw")
m.power_flow().v_pu
```

From the command line, `gridox solve grid.raw`; the other commands that take a network read these files
as well. In Rust it is `gridoxide::load::model`, behind the `import` feature, or
`gridoxide::load::converted` for the CGMES objects and, as a
[`source` section](../cgmes/gridox_json.md#what-a-conversion-left-out), what CGMES cannot hold of the file.

## Sequence data

What PSS/E knows of the negative and the zero sequence is in a file of its own, `.seq`. One beside
`grid.raw` and called `grid.seq` is read with it, which a note says. Without it the
[short-circuit currents](../short_circuit/iec60909.md) of faults to ground rest on assumptions, and the
result lists them.

A transformer's connection code is read as the paths it gives the zero sequence current. Codes 1 to 5
and those of a digit per winding (`113`) are; the notes count transformers with others, whose windings
are then open in the zero sequence.

## Dynamic data

`grid.dyr` beside `grid.raw` is read with it too, and the model can be
[simulated](../dynamics/index.md) as one from CGMES with a DY profile. Converted are the machines
(`GENCLS`, `GENROU`, `GENROE`, `GENSAL`, `GENSAE`) and the controls whose blocks a CGMES class has:

| | |
|---|---|
| Exciters | `SEXS`, `SCRX`, `EXPIC1`, `ESST4B`, `ESAC1A`, `ESAC6A`, `ESST1A`, `ESST3A`, `EXST1`, `ESDC1A`, `ESDC2A`, `EXAC2`, `IEEEX1`, `IEEET1` |
| Governors | `TGOV1`, `GAST`, `HYGOV`, `IEEEG1`, `IEESGO`, `GGOV1` |
| Stabilizers | `IEEEST`, `ST2CUT`, `STAB2A` |

Other records are in the `source` section, by the machine they are of. So are DC exciters
(`ESDC1A`, `ESDC2A`, `IEEEX1`, `IEEET1`) with a `VRMAX` of 0, which PSS/E computes, and stabilizers
whose exciter is not converted. The simulation has models for `SEXS` and `TGOV1` of these. A machine
with another exciter or governor keeps its field voltage or its mechanical power, which the model's
notes say.

A `GENCLS` without inertia, PSS/E's infinite bus, has one of 10⁶ s.

## pandapower

A `.json` file is taken for pandapower's by how it begins, and for a
[power-grid-model](../getting_started/model.md#what-it-reads) document otherwise. Networks saved by
pandapower 3 or later are read; load an older one there and save it again.

Loads and generators given phase by phase are read with their whole power, as balanced ones.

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

The ids are the mRIDs of the converted objects, and `name` is what the file calls them. An mRID is a
UUID computed from the file's name without its extension and the object's place in the file, so
reading a file again gives the same ids, and renaming it gives others.

```python
by_name = {node.name: id for id, node in m.nodes.items()}
```

`buses` works as for CGMES: by default the switches join the nodes, and with `"reported"` the buses are
the file's own.

## What the conversion decides

The model's `notes` of kind `"conversion"` say what the conversion assumed and what it had no place for:
machines whose limits the file leaves open, a FACTS device in series, transfers between areas. They
are counts, not lists; the values are in the `source` section. No analysis uses what was left out.

The formats can hold a voltage or a flow in ways CGMES has no attribute for. The note then says what
the control was written as.

## Costs and measurements

PSS/E and PowerFactory files have neither, and of a pandapower network its costs and measurements are not
read. Both can be given in a file of their own that refers to the mRIDs: a
[`.gridox.json`](../cgmes/gridox_json.md) file for `gridox opf --gridox`, a
[measurement file](../state_estimation/index.md) for `gridox estimate --measurements` or
`Model.load(path, measurements=...)`.

## Keeping the CGMES model

`gridox import grid.raw --out model/` writes the same model as CGMES files, for other programs or to
work on. What CGMES cannot hold goes [beside them](../cgmes/gridox_json.md#what-a-conversion-left-out).
The mRIDs are the same either way, so a file of costs or measurements made for one fits the other.
