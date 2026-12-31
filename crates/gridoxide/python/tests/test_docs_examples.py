"""Runs the examples that the book includes from `docs/examples/`, and those in the READMEs.

Each runs in a directory of its own with the files that the examples name. One that needs a build with
a feature says so in its first line, `# needs: <feature>`, and is skipped without it.
"""

import re
import runpy
from pathlib import Path

import pytest

import gridoxide
from _pglib import fixtures

ROOT = Path(__file__).resolve().parents[4]
EXAMPLES = sorted((ROOT / "docs/examples").glob("*.py"))
GRIDS = ROOT / "testdata/benchmark-grids"
OPEN_RAO = GRIDS / "powsybl-open-rao"
PGLIB14 = fixtures() / "pglib_opf_case14_ieee"

FILES = {
    "grid.json": PGLIB14.with_suffix(".json"),
    "grid.opf.json": PGLIB14.with_suffix(".opf.json"),
    "grid.raw": ROOT / "docs/examples/grid.raw",
    "measured.json": ROOT / "testdata/pgm/state_estimation/1os2msr/input.json",
    "pglib_opf_case118_ieee.m": GRIDS / "pglib/pglib_opf_case118_ieee.m",
    "relicapgrid": ROOT / "testdata/relicapgrid/Instance",
    "SmallGrid-Merged":
        ROOT / "testdata/CGMES-Test-Configurations/v3.0/SmallGrid/SmallGrid-Merged",
    "TestCase12Nodes.uct": OPEN_RAO / "files/cases/common/TestCase12Nodes.uct",
    "TestCase12Nodes.xiidm": next(OPEN_RAO.rglob("TestCase12Nodes.xiidm"), OPEN_RAO / "missing"),
    **{f.name: f for f in (GRIDS / "matpower").glob("case*.m")},
}


def has(feature):
    if feature == "gpu":
        return hasattr(gridoxide, "GpuBatchSolver")
    if feature == "opf-ipopt":
        try:
            gridoxide.OptimalPowerFlowModel.from_matpower(
                str(FILES["pglib_opf_case118_ieee.m"]), solver="ipopt")
        except Exception as error:
            if "opf-ipopt" in str(error):
                return False
            raise
        return True
    raise ValueError(f"no such feature: {feature}")


def provide(text, folder):
    """Puts the files that `text` names, and all others there are, into `folder`."""
    for name, path in FILES.items():
        if path.exists():
            (folder / name).symlink_to(path)
        elif f'"{name}"' in text:
            pytest.skip(f"{path} is not there")


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda p: p.stem)
def test_an_example_of_the_book_runs(example, tmp_path, monkeypatch):
    text = example.read_text()
    first = text.split("\n", 1)[0]
    if first.startswith("# needs: ") and not has(needed := first.removeprefix("# needs: ")):
        pytest.skip(f"built without the `{needed}` feature")
    provide(text, tmp_path)
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(example))


@pytest.mark.parametrize("readme", ["README.md", "crates/gridoxide/python/README.md"])
def test_the_code_of_a_readme_runs(readme, tmp_path, monkeypatch):
    blocks = re.findall(r"^```python\n(.*?)^```$", (ROOT / readme).read_text(), re.M | re.S)
    assert blocks
    text = "\n".join(blocks)
    provide(text, tmp_path)
    monkeypatch.chdir(tmp_path)
    exec(compile(text, readme, "exec"), {})
