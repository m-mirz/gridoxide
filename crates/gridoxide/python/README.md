# gridoxide

Python bindings of [gridoxide](https://github.com/m-mirz/gridoxide), which calculates electrical grids in
Rust: power flow, state estimation, optimal power flow, short circuits, dynamics and sensitivities.

```bash
pip install gridoxide
```

There are wheels for Python 3.11 and later on Linux (x86_64), Windows and macOS (arm64).

```python
import gridoxide

model = gridoxide.Model.load("SmallGrid-Merged")   # a folder of CGMES profiles
result = model.power_flow()
print(result.v_pu)    # node id to voltage, per unit
print(result.angle)   # node id to angle, degrees

# Equipment is in tables by its id, in CGMES the mRID.
load = {load.name: id for id, load in model.loads.items()}["Turner LD"]
model.loads[load].p = 70   # MW
print(model.power_flow().v_pu)

# Many changes at once, in parallel.
found = model.power_flows([{"loads": {load: (61 * f, 28 * f)}} for f in (0.8, 0.9, 1.1)])
print(found.status)
```

SmallGrid is one of ENTSO-E's
[test configurations](https://github.com/m-mirz/CGMES-Test-Configurations). gridoxide also reads MATPOWER,
UCTE-DEF, IIDM, PSS/E, PowerFactory, pandapower and power-grid-model files.

## Documentation

- [Python guide](https://m-mirz.github.io/gridoxide/getting_started/python.html): the options, the
  solver backends, building from source, NVIDIA GPUs
- [The model](https://m-mirz.github.io/gridoxide/getting_started/model.html): the formats, the equipment
  and the analyses
- [Everything else](https://m-mirz.github.io/gridoxide/): the methods and how they are validated

## License

gridoxide's own code is Apache-2.0. The wheel includes a Rust translation of SuiteSparse's KLU
(BSD-3-Clause and LGPL-2.1-or-later): see
[Provenance and Licensing](https://m-mirz.github.io/gridoxide/reference/provenance.html).
