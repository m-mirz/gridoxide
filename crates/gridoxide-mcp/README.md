# gridoxide-mcp

`gridmcp` is a [Model Context Protocol](https://modelcontextprotocol.io) server that lets an LLM chat
find, summarise and solve the power networks in a directory, with
[gridoxide](https://github.com/m-mirz/gridoxide). Ask, for instance, which bus of a network has the
lowest voltage, or whether it still converges with reactive limits enforced.

It reads MATPOWER (`.m`), UCTE-DEF (`.uct`), IIDM (`.xiidm`), PSS/E (`.raw`, `.rawx`), PowerFactory
(`.dgs`) and pandapower (`.json`) files and directories of CGMES profiles. It writes no files.

## Install

On Linux x86_64, with [uv](https://docs.astral.sh/uv/), there is nothing to install. For Claude Code:

```bash
claude mcp add gridoxide -- uvx --from gridoxide-mcp gridmcp
```

Most other clients take an `mcpServers` block:

```json
{
  "mcpServers": {
    "gridoxide": {
      "command": "uvx",
      "args": ["--from", "gridoxide-mcp", "gridmcp", "--dir", "/path/to/networks"]
    }
  }
}
```

Elsewhere, use the
[VS Code extension](https://marketplace.visualstudio.com/items?itemName=m-mirz.gridoxide), which bundles
the server, or `cargo install gridoxide-mcp` and `gridmcp` as the command.

The [documentation](https://m-mirz.github.io/gridoxide/getting_started/mcp.html) has the tools and their
options, and the configuration of other clients.

## License

gridmcp's own code is Apache-2.0. The binary includes a Rust translation of SuiteSparse's KLU
(BSD-3-Clause and LGPL-2.1-or-later): see
[Provenance and Licensing](https://m-mirz.github.io/gridoxide/reference/provenance.html).
