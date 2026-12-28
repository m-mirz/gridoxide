"""Transformer tap control, and the outer loops generally, through Python.

Needs the `cgmes` feature as well as `python`:
`maturin develop -m crates/gridoxide/Cargo.toml --features python,cgmes`. Skipped otherwise, and skipped when
the CGMES conformance submodule is not checked out — the conformity fixtures
are the only material anywhere that declares tap regulating controls.

The physics is checked in `tests/tap_control_test.rs`; what is checked here is
that the binding reaches it — including the composition that no single entry
point could express before the outer-loop layer existed.
"""
from pathlib import Path

import pytest

import gridoxide

CONFIGS = Path(__file__).resolve().parents[4] / "testdata/CGMES-Test-Configurations/v3.0"


def profiles(name):
    if not hasattr(gridoxide, "read_contingencies"):
        pytest.skip("built without the cgmes feature")
    directory = CONFIGS / name
    if not directory.exists():
        pytest.skip(f"{directory} not found; CGMES submodule not checked out")
    return directory


def svedala():
    return gridoxide.Model.load(profiles("Svedala/Svedala-Merged"), buses="reported")


def changers(model):
    return {id: t.tap for id, t in model.transformers.items() if t.tap}


def test_a_model_has_the_controls_it_read():
    controlled = [id for id, tap in changers(svedala()).items() if tap["control"]]
    assert len(controlled) == 11


def test_a_plain_solve_reports_no_tap():
    assert svedala().power_flow(tol=1e-8, max_iter=30).taps == []


def test_tap_control_brings_every_controller_into_its_deadband():
    model = svedala()
    taps = model.power_flow(tol=1e-8, max_iter=30, control_taps=True).taps
    assert len(taps) == 11
    assert all(t["outcome"] == "in_deadband" for t in taps), taps
    # Svedala's own published solution sits 2-5% outside these deadbands, so a
    # loop that changed nothing would be the defective one — see
    # `svedalas_published_solution_violates_its_own_deadbands` in
    # `tests/tap_control_test.rs`.
    assert any(t["position"] != t["before"] for t in taps)
    tap_of = changers(model)
    for t in taps:
        changer = tap_of[t["transformer"]]
        assert t["winding"] == changer["winding"]
        assert changer["low"] <= t["position"] <= changer["high"]


def test_all_three_controls_compose():
    """Shared imbalance, reactive limits and tap changers in one solve."""
    model = svedala()
    plain = model.power_flow(tol=1e-8, max_iter=30, control_taps=True)
    found = model.power_flow(
        tol=1e-8, max_iter=30, control_taps=True, enforce_q_limits=True, sharing="equal"
    )
    assert all(t["outcome"] == "in_deadband" for t in found.taps)
    moved = [id for id, (p, _) in found.generators.items() if abs(p - plain.generators[id][0]) > 1e-3]
    assert moved, "something should have been shared out"


def test_the_model_keeps_its_positions():
    """The result says where the changers went; the model is not changed."""
    model = svedala()
    before = {id: tap["position"] for id, tap in changers(model).items()}
    taps = model.power_flow(tol=1e-8, max_iter=30, control_taps=True).taps
    assert {id: tap["position"] for id, tap in changers(model).items()} == before
    for t in taps:
        assert t["before"] == before[t["transformer"]]


def test_control_taps_is_a_no_op_without_controls():
    model = gridoxide.Model.load(profiles("SmallGrid/SmallGrid-Merged"), buses="reported")
    assert model.power_flow(tol=1e-8, max_iter=30, control_taps=True).taps == []


def test_a_solve_without_loops_reports_no_tap():
    model = svedala()
    assert model.power_flow(tol=1e-8, max_iter=30, control_taps=True).taps
    assert model.power_flow(tol=1e-8, max_iter=30).taps == [], "a stale report must not be served"
