# What CGMES Cannot Hold: the `.gridox.json` File

Some calculations on a CGMES model need data that none of its profiles has a place for: cost
curves, limits on angle differences, measured values and their standard deviations. A
`.gridox.json` file holds them beside the model and refers to its objects by mRID.

```json
{
  "format": "gridox",
  "version": 1,
  "models": ["urn:uuid:0f3c…"],
  "costs": [
    {"machine": "_3f1c…", "model": "polynomial", "coefficients": [0, 21.3, 0.011]},
    {"machine": "_8a27…", "model": "piecewise_linear", "points": [[0, 0], [100, 2400]]}
  ],
  "angle_limits": [
    {"branch": "_c91e…", "min": -30, "max": 30}
  ],
  "measurements": [
    {"kind": "v_kv", "node": "_14da…", "value": 145.2, "sigma": 0.6},
    {"kind": "p_flow", "terminal": "_77b0…", "value": 156.9, "sigma": 1.5}
  ],
  "series": [
    {"kind": "state", "format": "parquet", "path": "europe_day.parquet"}
  ],
  "source": {
    "format": "matpower",
    "file": "case14.m",
    "values": {"baseMVA": 100},
    "records": [
      {"table": "gen", "key": "3", "objects": ["_8a27…"], "fields": {"RAMP_10": 50}}
    ]
  },
  "currency": "EUR"
}
```

`format` and `version` are required, everything else is optional.

| Section | What it says |
|---|---|
| `models` | The `FullModel`s the entries were made for |
| `costs` | What a `SynchronousMachine` or an `ExternalNetworkInjection` costs: MW in, currency per hour out. A polynomial's coefficients are in ascending order and at most quadratic, a piecewise-linear curve's points in ascending output. For the [optimal power flow](../opf/index.md#cgmes-models) |
| `currency` | A label for the costs |
| `angle_limits` | The degrees a line's or two-winding transformer's voltage angle may differ from its first terminal to its second. A side left out is unlimited |
| `measurements` | Meters at a `TopologicalNode` or a `Terminal`, or readings of the model's own `Analog`s. For the [state estimation](../state_estimation/index.md#from-a-cgmes-model) |
| `series` | Where values over time are. gridoxide does not read them |
| `source` | What the file the model was converted from says and CGMES cannot, [uninterpreted](#what-a-conversion-left-out) |

## What belongs in it

Apart from `source`, data goes here only if a calculation reads it and no standard profile holds it. Ratings, voltage
limits and regulation are in EQ and SSH, dynamic models in DY, contingencies and remedial actions
in the Network Code profiles, the meters themselves in OP. How a calculation is run, its solver or
tolerance, belongs to the run and not to the grid.

## What a conversion left out

A MATPOWER, UCTE-DEF, PSS/E or PowerFactory file says things CGMES has no place for: ramp rates, the
series part of a FACTS device, a machine's droop. [`gridox import`](../import/matpower.md#optimal-power-flow)
keeps them in `source`, so that they are not lost with the conversion.

A record is some fields of one row of the file, under the file's own names, units and signs. `table`
and `key` say which row, `objects` which objects of the model it became, if any. With `reversed` the
object's first terminal is at the row's second side, so that a value with a direction, such as an
angle, has the other sign seen from the object. `values` holds for the whole file: per-unit fields
cannot be read without its `baseMVA`. A number JSON has not is text, `"inf"`.

No calculation reads `source`. What one needs is moved into a section of its own, whose meaning does
not depend on the format, and is then not in `source`: two copies would contradict each other after
an edit. Of a MATPOWER case `matpower::take_from_source` moves the costs of active power and the
limits on angle differences. Costs of starting, stopping and reactive power stay. Costs move together
or not at all: if one cannot be read, such as a cubic one, all stay, since a grid priced in part has
another optimum.

## Which model it belongs to

mRIDs are compared as UUIDs, so `_x`, `#_x` and `urn:uuid:x` are one object. `models` lets a
reader notice a file made for another model: it fits if one of the headers it names is loaded or is
superseded by one that is (`Model.Supersedes`). Not fitting is a note, not an error. A model
exported anew has a new header, while its objects keep their mRIDs.

`cgmes::gridox::fit` gives the file with every mRID as the model spells it, whether the model fits,
and the entries whose object the model does not have.

## Several files

One file can have everything, or costs and measurements a file each: costs hold for months, measured
values for minutes. In a directory of profiles, `gridox opf` takes the one file with costs and
`gridox estimate` the one with measurements, and says which. If several have the section, none is
chosen and the command asks for a name (`--gridox`, `--measurements`).

`gridox import` writes one beside the profiles it converts a file to, unless CGMES holds all of it. A
MATPOWER case's has its [costs and angle limits](../import/matpower.md#optimal-power-flow).

## Series

An entry links a dataset and says nothing about its contents: start, step and units are in the
dataset. `kind` is `state` or `measurements`, `format` is `parquet` for a single file or
`gridox-store` for the manifest of a store. `path` is relative to the `.gridox.json` file and below
its folder, or an `http(s)` address. Following an address contacts a server, so a program should ask
first (`SeriesLink::is_remote`).

## Versions

A new optional section does not raise `version`; a section that comes to mean something else does. A
file of a later version is refused. Sections a reader does not know are kept and written back, so
changing the costs in one program does not delete what another put there.
