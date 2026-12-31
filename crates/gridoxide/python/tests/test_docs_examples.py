"""Runs the examples that the book includes from `docs/examples/`.

They find the MATPOWER cases of benchmark-grids in their working directory.
"""

import runpy
from pathlib import Path

import pytest

pytest.importorskip("gridoxide")

ROOT = Path(__file__).resolve().parents[4]
EXAMPLES = sorted((ROOT / "docs" / "examples").glob("*.py"))
CASES = ROOT / "testdata" / "benchmark-grids" / "matpower"


def test_there_are_examples():
    assert EXAMPLES


@pytest.mark.skipif(not CASES.is_dir(), reason="benchmark-grids submodule not initialized")
@pytest.mark.parametrize("example", EXAMPLES, ids=lambda p: p.name)
def test_an_example_of_the_book_runs(example, monkeypatch):
    monkeypatch.chdir(CASES)
    runpy.run_path(str(example))
