# AGENTS.md

Guidance for AI coding agents (Claude Code, Codex, Cursor and others) working in this repository.

## What this project does

gridoxide calculates electrical grids in Rust: power flow, state estimation, optimal power flow,
short circuits, dynamics, sensitivities and remedial action optimization. It has bindings for Python
and C, a command line (`gridox`), an MCP server and a VS Code extension.

It reads CGMES and converted formats through [cimoxide](https://github.com/m-mirz/cimoxide)'s
crates. [cimlens](https://github.com/m-mirz/cimlens) runs it in the browser as WebAssembly, and
[grid-bench](https://github.com/m-mirz/grid-bench) compares it with other tools.

## Commands

```bash
git submodule update --init testdata/benchmark-grids   # most tests need it
cargo test                                               # the library, default features
cargo test --features ucte,iidm,opf,rao,dynamics,capi,matpower   # as CI does
cargo test --features rao,ucte --test all rao_           # the integration tests of one area
cargo test -p gridoxide-cli --no-default-features --features parallel,ucte,iidm,opf,rao,dynamics,matpower
cargo test --workspace --exclude gridoxide --exclude gridoxide-cli   # the other crates
cargo run -p gridoxide-cli -- solve case118.m            # `gridox`
```

- **`cargo test` needs a Python with numpy:** set `PYTHON` to one. It converts the PGLib cases;
  tests get them through `crates/gridoxide/tests/pglib/mod.rs`, never by path.
- Most of the library is behind features. Tests of a feature that is off do not run, and nothing
  says so.
- The tests of `cgmes` also need the submodules `CGMES-Test-Configurations` and `relicapgrid`. CI
  does not run the Rust ones: run them locally after a change to the importer.
- Integration tests are one binary: list a new file in `crates/gridoxide/tests/all.rs`.
- Python: `maturin develop -m crates/gridoxide/Cargo.toml --release --features
  python,opf,cgmes,ucte,iidm,import,dynamics`, then `pytest crates/gridoxide/python/tests/`.
- CI also checks the library for `wasm32-unknown-unknown`, and that
  `crates/gridoxide/include/gridoxide.h` is what the `capi` feature generates.

## Crates

| Directory | Role |
|---|---|
| `crates/gridoxide/` | the library: importers, optimal power flow, dynamics, remedial actions, bindings |
| `crates/gridoxide-core/` | the model, power flow, state estimation, short circuit |
| `crates/gridoxide-sparse/` | sparse linear solvers |
| `crates/gridoxide-gpu/` | solvers on NVIDIA GPUs (CUDA) |
| `crates/gridoxide-cli/` | `gridox` |
| `crates/gridoxide-mcp/` | the MCP server `gridmcp`; VS Code extension in `editors/` |

## Where explanations go

Each kind of explanation has one place:

| What | Where |
|---|---|
| What changed: the bug found, what was wrong before, what was tried, how the work went | The commit message or pull request description |
| Why the code does something in a certain way | A comment in the code, next to it |
| The theory: concepts, equations, assumptions, limits, how to use it | Markdown in `docs/src/` |

The docs are for people who use gridoxide or check its methods. How a file is parsed, which function does
what and how data moves through the code belongs in code comments.

The docs and the code comments describe how things are now. Leave out phrases like "used to", "no
longer", "this was a bug", "an earlier version", "now fixed" and "found while building". When a bug
taught something that still holds, state that as a property of the method ("a split step length breaks a
quadratic program") and leave the story to the commit message.

Code examples in the docs are files in `docs/examples/`, included with
`{{#include ../../examples/<file>:<anchor>}}`, so that CI runs them. List a `.rs` file in
`docs/examples/mod.rs`; `test_docs_examples.py` finds a `.py` file, and has the grids that these name.

Validation results belong in the docs as they stand: what was compared, how closely it agrees, and what
explains the rest. When a number is measured again, replace it; do not keep the old one beside it.

## Example grids

Test data is in `testdata/`, shared by all crates. Keep example files in this repository few and
small: most example grids belong in [benchmark-grids](https://github.com/m-mirz/benchmark-grids)
(`testdata/benchmark-grids`), with their origin and licence in its `PROVENANCE.md`. A file whose licence does not allow that is for
comparing locally and is not committed anywhere.

## Commits and pull requests

- Sign commits off (`git commit -s`), and add no attribution lines for tools.
- Descriptions are short, plain prose: the problem, the change, how it was checked. No headings or
  lists, lines of at most 72 characters.
- Commit, push and open pull requests only when asked to.
