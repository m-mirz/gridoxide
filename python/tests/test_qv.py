"""Q-V curves of a model's nodes.

The physics is gated in `tests/qv_test.rs`, against a closed-form two-bus
curve. What is checked here is that `Model.qv_curve` reaches it by node id, in
MVAr and per unit of the node's voltage.
"""

import pytest

import gridoxide
from _pglib import fixtures

# Three buses, the first holding the angle reference.
THREE = """function mpc = three
mpc.version = '2';
mpc.baseMVA = 100;
mpc.bus = [
  1 3 0  0  0 0 1 1 0 110 1 1.1 0.9;
  2 2 0  0  0 0 1 1 0 110 1 1.1 0.9;
  3 1 90 30 0 5 1 1 0 110 1 1.1 0.9;
];
mpc.gen = [
  1 0  0 80 -80 1.02 100 1 200 0;
  2 40 0 60 -60 1.01 100 1 100 0;
];
mpc.branch = [
  1 2 0.01 0.08 0.02 0  0 0 0 0 1 -360 360;
  2 3 0.02 0.10 0.02 60 0 0 0 0 1 -360 360;
  1 3 0.02 0.12 0.02 0  0 0 0 0 1 -360 360;
];
"""


@pytest.fixture(scope="module")
def model():
    return gridoxide.Model.load(fixtures() / "pglib_opf_case14_ieee.json")


def test_it_traces_a_curve_and_finds_a_margin(model):
    curve = model.qv_curve("14", v_min=0.20)

    assert curve.node == "14"
    assert curve.status == "nose_found"
    assert curve.nose["margin"] > 0
    assert curve.nose["margin"] == pytest.approx(-curve.nose["q"])
    assert 0.2 < curve.nose["voltage"] < 1.1
    assert curve.nose["refined"] is True
    assert not curve.already_controlled

    assert len(curve.voltage) == len(curve.q) == len(curve.iterations) > 50
    # Swept downward, and every voltage held distinct.
    assert curve.voltage == sorted(curve.voltage, reverse=True)
    # The nose is the bottom of what was swept, give or take the parabola.
    assert curve.nose["q"] <= min(curve.q) + 1e-6


def test_the_curve_crosses_zero_at_the_nodes_own_voltage(model):
    curve = model.qv_curve("14", v_min=0.20, step=0.005)
    base = curve.base_voltage
    assert base == pytest.approx(model.power_flow().v_pu["14"], abs=1e-6)
    points = list(zip(curve.voltage, curve.q))
    above = [q for v, q in points if v > base + 0.02]
    below = [q for v, q in points if base - 0.20 < v < base - 0.02]
    assert all(q > 0 for q in above), "holding a node above where it sits needs support"
    assert all(q < 0 for q in below), "holding it below needs absorption"


def test_a_truncated_sweep_reports_a_bound_not_a_margin(model):
    truncated = model.qv_curve("14", v_min=0.85)
    full = model.qv_curve("14", v_min=0.20)
    assert truncated.status == "nose_not_reached"
    assert full.status == "nose_found"
    assert truncated.nose["margin"] < full.nose["margin"]
    assert truncated.nose["refined"] is False


def test_the_weakest_node_can_be_found_by_ranking(model):
    margins = {}
    for node in model.nodes:
        curve = model.qv_curve(node, v_min=0.20)
        if curve.status == "nose_found":
            margins[node] = curve.nose["margin"]
    assert len(margins) == 14
    # Node 8 is case14's weakest by this measure: recorded, not derived.
    assert min(margins, key=margins.get) == "8"
    # A generator holds it, so its curve moves that one's set-point.
    assert model.qv_curve("8", v_min=0.20).already_controlled


def test_what_has_no_curve_is_refused(tmp_path):
    path = tmp_path / "three.m"
    path.write_text(THREE)
    three = gridoxide.Model.load(path)
    assert three.qv_curve("bus 3").status == "nose_found"
    with pytest.raises(ValueError, match="angle reference"):
        three.qv_curve("bus 1")
    with pytest.raises(ValueError, match="no node"):
        three.qv_curve("bus 9")
    with pytest.raises(ValueError, match="v_min below v_max"):
        three.qv_curve("bus 3", v_min=1.2)
    three.nodes["bus 3"].in_service = False
    with pytest.raises(ValueError, match="out of service"):
        three.qv_curve("bus 3")
