# gridoxide

`gridoxide` calculates electrical grids. It is written in Rust, with bindings for Python and C, a
command line and an MCP server.

**[Documentation](https://m-mirz.github.io/gridoxide/)**

## What it does

- [Power flow](https://m-mirz.github.io/gridoxide/powerflow/index.html), AC and DC, balanced and
  unbalanced, with reactive limits, distributed slack and tap control; batches and contingencies in
  parallel
- [State estimation](https://m-mirz.github.io/gridoxide/state_estimation/index.html), with
  observability and bad data
- [Optimal power flow](https://m-mirz.github.io/gridoxide/opf/index.html), AC and DC
- [Short circuits](https://m-mirz.github.io/gridoxide/short_circuit/index.html) by IEC 60909
- [Dynamics](https://m-mirz.github.io/gridoxide/dynamics/index.html) (RMS) and small-signal analysis
- [Sensitivities](https://m-mirz.github.io/gridoxide/sensitivity/ac.html), P-V and Q-V curves
- [Remedial action optimization](https://m-mirz.github.io/gridoxide/rao/index.html)

It [reads](https://m-mirz.github.io/gridoxide/getting_started/model.html#what-it-reads) CGMES,
MATPOWER, power-grid-model, UCTE-DEF, IIDM, PSS/E, PowerFactory and pandapower files.

See how it [compares with other tools](https://m-mirz.github.io/gridoxide/reference/feature_comparison.html)
in features and in [speed](https://m-mirz.github.io/gridoxide/reference/benchmarking.html).

## Getting started

[Python](https://m-mirz.github.io/gridoxide/getting_started/python.html):

```bash
pip install gridoxide
```

```python
import gridoxide

model = gridoxide.Model.load("SmallGrid-Merged")   # a folder of CGMES profiles
result = model.power_flow()
print(result.v_pu, result.angle)
```

[Command line](https://m-mirz.github.io/gridoxide/getting_started/building.html#running):

```bash
cargo install gridoxide-cli
gridox solve case118.m
```

[MCP server](https://m-mirz.github.io/gridoxide/getting_started/mcp.html), for an LLM chat to work with
the grids in a directory: install the
[VS Code extension](https://marketplace.visualstudio.com/items?itemName=m-mirz.gridoxide), or register it
with another client:

```bash
claude mcp add gridoxide -- uvx --from gridoxide-mcp gridmcp
```

Rust: `cargo add gridoxide`. Most of the library is behind
[features](https://m-mirz.github.io/gridoxide/getting_started/building.html). There is a
[C and C++ API](https://m-mirz.github.io/gridoxide/getting_started/c_api.html) too.

## License

gridoxide's own code is Apache-2.0. Every build includes a Rust translation of SuiteSparse's KLU, so the
whole is `Apache-2.0 AND BSD-3-Clause AND LGPL-2.1-or-later`. See
[Provenance and Licensing](https://m-mirz.github.io/gridoxide/reference/provenance.html).
