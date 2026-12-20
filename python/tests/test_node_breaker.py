"""Switches that stay branches, `Model.compile(retain=...)`, on a CGMES node-breaker model.

Skipped without the `cgmes` feature or the CGMES conformance submodule. The
point is that a switch is *addressable*: by its own id, with a flow of its own,
and openable without compiling again. Every calculation takes it for an
ordinary branch, so what is checked here is the binding, not the physics.
"""
from pathlib import Path

import pytest

import gridoxide

MINIGRID = (
    Path(__file__).resolve().parent.parent.parent
    / "tests/data/CGMES-Test-Configurations/v3.0/MiniGrid/MiniGrid-Merged"
)


@pytest.fixture(scope="module")
def grid():
    if not hasattr(gridoxide, "read_contingencies"):
        pytest.skip("built without the cgmes feature")
    if not MINIGRID.exists():
        pytest.skip(f"{MINIGRID} not found; CGMES submodule not checked out")
    return gridoxide.Model.load(MINIGRID)


@pytest.fixture
def model(grid):
    return grid.compile(retain=grid.switches)


def test_switches_are_reported_with_identity_and_state(grid, model):
    switches = model.switches()
    assert len(switches) >= 20, f"only {len(switches)} switches retained"
    ids = model.branch_ids()
    for switch, branch, is_open in switches:
        assert ids[branch] == switch
        assert is_open is grid.switches[switch].open is False, "MiniGrid has no open switches"
    assert len({switch for switch, _, _ in switches}) == len(switches)


def test_the_switches_kept_are_those_asked_for(grid, model):
    merged = grid.compile()
    assert merged.switches() == []
    chosen = [switch for switch, _, _ in model.switches()][:3]
    some = grid.compile(retain=chosen)
    assert {switch for switch, _, _ in some.switches()} <= set(chosen)
    assert merged.n_buses < some.n_buses < model.n_buses

    with pytest.raises(ValueError, match="stays a branch"):
        merged.set_switch(chosen[0], True)
    with pytest.raises(ValueError, match="no switch"):
        grid.compile(retain=["no such switch"])
    with pytest.raises(ValueError, match="several ids"):
        grid.compile(retain=chosen[0])


def test_a_retained_switch_changes_no_voltage(grid, model):
    merged = grid.compile()
    merged.solve(tol=1e-8)
    model.solve(tol=1e-8)
    for node in grid.nodes:
        a, b = merged.bus_of(node), model.bus_of(node)
        if a is not None:
            assert model.voltage_kv()[b] == pytest.approx(merged.voltage_kv()[a], rel=1e-5), node


def test_switches_have_flows_after_a_solve(model):
    model.solve()
    flows = model.branch_flow_p()
    carried = [flows[branch] for _, branch, _ in model.switches()]
    assert all(f == f for f in carried), "a switch flow came back NaN"
    assert any(abs(f) > 1e-3 for f in carried), "every switch reported zero flow"


def test_opening_a_switch_changes_the_answer_and_can_be_undone(grid, model):
    model.solve()
    before = model.voltage_ang()

    # The switch carrying the most power, so opening it must matter.
    flows = model.branch_flow_p()
    switch, branch, _ = max(model.switches(), key=lambda s: abs(flows[s[1]]))

    model.set_switch(switch, True)
    assert [s for s in model.switches() if s[2]] == [(switch, branch, True)]
    assert not grid.switches[switch].open, "the model it was compiled from is not changed"
    model.solve()
    assert model.branch_flow_p()[branch] == 0
    assert max(abs(a - b) for a, b in zip(before, model.voltage_ang())) > 1e-9

    # As if the model had been compiled with it open.
    opened = grid.copy()
    opened.switches[switch].open = True
    fresh = opened.compile(retain=opened.switches)
    fresh.solve()
    assert fresh.voltage_mag() == pytest.approx(model.voltage_mag(), abs=1e-9)

    model.set_switch(switch, False)
    model.solve()
    assert max(abs(a - b) for a, b in zip(before, model.voltage_ang())) < 1e-9


def test_a_switch_is_an_ordinary_branch_to_the_sensitivities(model):
    """The payoff of representing a switch as a branch: LODF at its branch
    index *is* its bus-split distribution factor, with no new machinery."""
    with_factors = 0
    for _, branch, _ in model.switches():
        column = model.lodf_column(branch)
        # A radial switch has no redistribution factors — opening it islands
        # whatever sits behind it, which is a result, not a failure.
        assert (column is None) == model.is_radial(branch)
        if column is not None:
            assert column[branch] == -1.0
            with_factors += 1

    assert with_factors > 0, "no switch has redistribution factors"
