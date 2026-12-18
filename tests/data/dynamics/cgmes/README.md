# Two small CGMES grids with dynamic data

Each is an EQ, SSH, TP and DY file, written by `generate.py`. `tests/cgmes_dynamics_test.rs`
reads them.

| | Grid | Data from | Checked against |
|---|---|---|---|
| `kundur13/` | Kundur's Example 13.2: one machine, an infinite bus | Dynawo, `examples/DynaSwing/Kundur_Example13` (SetPoint) | the same case in gridoxide's own format, which `dynamics_reference_test.rs` checks against Dynawo |
| `two_area/` | Kundur's two-area system: 11 buses, four classical machines | VeraGrid, `benchmarks/dynamics_andes/kundur_ieee_no_shunt.json` | `two_area_andes.csv`, written with ANDES by `two_area_andes.py` |

The grids' data comes from [Dynawo](https://github.com/dynawo/dynawo) (Copyright (c) RTE and
others) and [VeraGrid](https://github.com/SanPen/VeraGrid), both under the Mozilla Public
License 2.0. The files here are derived from theirs and stay under it:
<https://mozilla.org/MPL/2.0/>.
