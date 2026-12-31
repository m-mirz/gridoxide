"""How far the loads of a model can grow.

The method is gated in `tests/continuation_test.rs`, and what it finds from a
model in `tests/model_continuation_test.rs`. What is checked here is what
`Model.continuation` hands to Python.
"""

import pytest

import gridoxide
from _pglib import fixtures


@pytest.fixture(scope="module")
def model():
    return gridoxide.Model.load(fixtures() / "pglib_opf_case14_ieee.json")


def test_it_finds_the_margin_and_the_curve_to_it(model):
    found = model.continuation(sharing="reference")

    assert found.end == "fold"
    assert found.limit_node is None
    assert found.margin == pytest.approx(found.max_growth * found.load)
    assert found.margin > 0
    assert found.growth[0] == 0 and found.growth[-1] == found.max_growth
    assert found.growth == sorted(found.growth)
    assert all(len(v) == len(found.growth) for v in found.v_pu.values())

    node, participation, voltage = found.weakest[0]
    assert participation == pytest.approx(1.0)
    assert voltage == pytest.approx(found.v_pu[node][-1])
    # The curve starts at the power flow as it is and ends at the one given.
    assert found.v_pu[node][0] == pytest.approx(model.power_flow().v_pu[node], abs=1e-6)
    assert found.power_flow.v_pu[node] == pytest.approx(voltage)
    assert found.at_q_limit == []


def test_reactive_limits_lower_the_margin_and_are_listed(model):
    free = model.continuation(sharing="reference")
    held = model.continuation(sharing="reference", enforce_q_limits=True)

    assert held.margin < free.margin
    first = held.at_q_limit[0]
    assert set(first) == {"node", "generators", "limit", "growth", "until"}
    assert first["limit"] in ("max", "min")


def test_the_loads_that_grow_can_be_chosen(model):
    load = max(model.loads, key=lambda id: model.loads[id].p)
    found = model.continuation([load], sharing="reference")
    assert found.load == pytest.approx(model.loads[load].p)

    few = model.continuation([load], sharing="reference", max_steps=2)
    assert few.end == "stopped"
    assert few.margin < found.margin and few.weakest == []

    with pytest.raises(ValueError, match="no load"):
        model.continuation(["nothing"], sharing="reference")
