# Feature comparison

What gridoxide has, and which of five other open source tools have it too:
[lightsim2grid](https://github.com/Grid2op/lightsim2grid),
[power-grid-model](https://github.com/PowerGridModel/power-grid-model) (PGM),
[powsybl-open-loadflow](https://github.com/powsybl/powsybl-open-loadflow) (powsybl),
[VeraGrid](https://github.com/SanPen/VeraGrid) and [pandapower](https://github.com/e2nIEE/pandapower).
Their entries come from reading their source and documentation, and age as they develop.

| Feature | gridoxide | Also in |
|---|---|---|
| **Power flow** | | |
| Newton-Raphson | yes | all five |
| DC | [yes](../powerflow/dc.md) | lightsim2grid, powsybl, VeraGrid, pandapower |
| Linear, constant admittance | [yes](../powerflow/linear_impedance.md) | PGM, VeraGrid |
| Gauss-Seidel | no | lightsim2grid, VeraGrid, pandapower |
| Fast-decoupled | no | lightsim2grid, powsybl, VeraGrid, pandapower |
| Unbalanced | yes | PGM, powsybl, VeraGrid, pandapower |
| Every island solved | [yes](../powerflow/multi_island.md) | not checked; powsybl solves only the largest by default |
| **Controls** | | |
| Reactive limits | [yes](../powerflow/q_limits.md) | powsybl, VeraGrid, pandapower |
| Distributed slack | [yes](../powerflow/distributed_slack.md) | lightsim2grid, powsybl, VeraGrid, pandapower |
| Area interchange | [yes](../powerflow/area_interchange.md) | powsybl |
| Voltage control at another bus | [from CGMES, one machine per bus held](../powerflow/outer_loops.md) | powsybl, VeraGrid |
| Voltage control shared between buses | no | powsybl |
| Tap changers and phase shifters | [yes](../powerflow/tap_control.md) | PGM, powsybl, VeraGrid, pandapower |
| **Equipment** | | |
| Three-winding transformers | yes | PGM, powsybl, VeraGrid, pandapower |
| Switches, node-breaker | [yes](../cgmes/node_breaker.md) | powsybl, VeraGrid, pandapower |
| HVDC | from CGMES | lightsim2grid, powsybl, VeraGrid, pandapower |
| Static var compensators | [from CGMES, without slope](../cgmes/static_var_compensator.md) | powsybl, VeraGrid, pandapower |
| **Analyses** | | |
| Contingencies | [yes](../powerflow/dc.md) | lightsim2grid, powsybl, VeraGrid, pandapower |
| Batches of scenarios | yes | lightsim2grid, PGM, VeraGrid, pandapower |
| Time series | no | lightsim2grid, VeraGrid, pandapower |
| Sensitivities | [yes](../sensitivity/ac.md) | powsybl, VeraGrid, pandapower |
| Optimal power flow, DC and AC | [yes](../opf/index.md) | VeraGrid, pandapower |
| Remedial action optimization | [yes](../rao/index.md) | [OpenRAO](https://github.com/powsybl/powsybl-open-rao), a sister project of powsybl |
| State estimation | [yes](../state_estimation/index.md) | PGM, VeraGrid, pandapower |
| Short circuits | [yes](../short_circuit/index.md) | PGM, VeraGrid, pandapower |
| P-V curves, loadability limit | [yes](../powerflow/continuation.md) | VeraGrid |
| Dynamics, RMS | [yes](../dynamics/index.md) | VeraGrid |
| Small-signal stability | [yes](../dynamics/smallsignal.md) | VeraGrid |
| Electromagnetic transients | no | VeraGrid |
| Reliability | no | VeraGrid |
| Protection | no | VeraGrid, pandapower |
| Harmonics | no | VeraGrid |
| **Input** | | |
| CGMES | [yes](../cgmes/index.md) | powsybl, VeraGrid, pandapower |
| MATPOWER | [yes](../import/matpower.md) | powsybl, VeraGrid, pandapower |
| PSS/E | [yes](../import/converted.md) | powsybl, VeraGrid |
| IIDM | [yes](../import/iidm.md) | powsybl, VeraGrid, and through pypowsybl lightsim2grid and pandapower |
| UCTE-DEF | [yes](../import/ucte.md) | powsybl, VeraGrid, pandapower |
| PowerFactory | [its DGS export](../import/converted.md) | powsybl, VeraGrid, pandapower |
| pandapower | [yes](../import/converted.md) | lightsim2grid |
| Check of the input before a calculation | no | PGM, pandapower |

## What each is known for

- **lightsim2grid:** speed in repeated power flows, as in time series and contingencies.
- **power-grid-model:** large batches on distribution grids, balanced and unbalanced.
- **powsybl-open-loadflow:** the most complete voltage control of the five, on node-breaker grids of
  transmission operators.
- **VeraGrid:** the widest range of studies, from reliability to investment planning.
- **pandapower:** the richest equipment model in Python, and a backward/forward sweep for radial grids.

How fast they are is in [Benchmarking](./benchmarking.md).
