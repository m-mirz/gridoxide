"""What small changes do to a solved power flow, by the model's ids.

The answers are checked against solved power flows in
`tests/model_ac_sensitivity_test.rs`. What is checked here is what
`Model.ac_sensitivity` hands to Python.
"""

import pytest

import gridoxide


@pytest.fixture
def model():
    m = gridoxide.Model()
    m.nodes.add("a", kv=110)
    m.nodes.add("b", kv=20)
    m.nodes.add("apart", kv=20)
    m.external_grids.add("grid", node="a", voltage=110)
    m.transformers.add(
        "t", **{"from": "a", "to": "b"}, r=0.05, x=2, rated_kv=[110, 20],
        tap={"winding": 0, "position": 1, "low": -2, "high": 2, "neutral": 0,
             "step_kv": 1.1, "on_load": True},
    )
    m.loads.add("load", node="b", p=20, q=5)
    return m


def test_a_change_does_what_a_power_flow_of_it_finds(model):
    ac = model.ac_sensitivity(tol=1e-11)
    assert ac.power_flow.v_kv == model.power_flow(tol=1e-11).v_kv
    found = ac.response(p={"b": 0.01}, q={"b": 0.02})
    model.loads["load"].p -= 0.01
    model.loads["load"].q -= 0.02
    after = model.power_flow(tol=1e-11)
    for node in ac.nodes:
        assert found.v_kv[node] == pytest.approx(
            after.v_kv[node] - ac.power_flow.v_kv[node], abs=1e-6)
    p, _ = found.flows["t", 0]
    # What the reference feeds in less is what is fed in elsewhere, and the losses.
    assert p == pytest.approx(-0.01 + found.losses)


def test_tap_changers_are_by_transformer_and_winding(model):
    ac = model.ac_sensitivity()
    assert ac.taps == {("t", 0): (1, -2, 2)}
    found = ac.response(taps={("t", 0): 1})
    # More turns on the side of the grid lower the voltage on the other.
    assert found.v_kv["b"] < 0
    effects = ac.effects_on_voltage("b")
    assert effects.per_tap["t", 0] == pytest.approx(found.v_kv["b"])
    assert effects.per_mvar["b"] > 0 and effects.per_mvar["a"] == 0
    with pytest.raises(ValueError, match="cannot move by 2"):
        ac.response(taps={("t", 0): 2})


def test_what_is_not_there_raises(model):
    ac = model.ac_sensitivity()
    assert ac.nodes == ["a", "b"]
    with pytest.raises(ValueError, match="apart"):
        ac.response(p={"apart": 1})
    with pytest.raises(ValueError, match="end 2"):
        ac.effects_on_flow("t", 2)
    model.loads["load"].p = 1e5
    with pytest.raises(ValueError, match="does not converge"):
        model.ac_sensitivity()
