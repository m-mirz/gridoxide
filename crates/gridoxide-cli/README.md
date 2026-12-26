# gridoxide-cli

`gridox` is the command line of [gridoxide](https://github.com/m-mirz/gridoxide): AC and DC power
flow, state estimation, short circuit, AC sensitivity, QV curves and continuation, dynamics, DC and
AC optimal power flow, security analysis and remedial-action optimisation, over MATPOWER (`.m`),
UCTE-DEF (`.uct`), PowSyBl IIDM (`.xiidm`), PSS/E (`.raw`, `.rawx`), PowerFactory (`.dgs`), power-grid-model
JSON and CGMES. `gridox import` turns a MATPOWER, UCTE-DEF, PSS/E or PowerFactory (`.dgs`) file into a CGMES model.

```bash
cargo install gridoxide-cli
gridox --help
gridox solve case118.m
```

Every feature that needs no system
library is on by default; `opf-highs`, `opf-ipopt`, `klu`, `smallsignal-arpack` and
`gpu` are forwarded to gridoxide under the same names. See the
[book](https://m-mirz.github.io/gridoxide/getting_started/building.html#running) for each
subcommand.
