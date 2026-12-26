# Reading PSS/E and PowerFactory Input

PSS/E's power flow data (`.raw`, and its JSON form `.rawx`) and PowerFactory's DGS export (`.dgs`) are
read by converting them to a [CGMES model](../cgmes/index.md) with cimoxide's `cimoxide-import`.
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

Both formats can hold a voltage or a flow in ways CGMES has no attribute for. The note then says what
the control was written as.

## Costs and measurements

Neither format has them, and both can be given in a file of their own that refers to the mRIDs: a
[`.gridox.json`](../cgmes/gridox_json.md) file for `gridox opf --gridox`, a
[measurement file](../state_estimation/index.md) for `gridox estimate --measurements` or
`Model.load(path, measurements=...)`.

## Keeping the CGMES model

`gridox import grid.raw --out model/` writes the same model as CGMES files, for other programs or to
work on. What CGMES cannot hold goes [beside them](../cgmes/gridox_json.md#what-a-conversion-left-out).
The mRIDs are the same either way, so a file of costs or measurements made for one fits the other.
