"""`Model.compile`: a snapshot of a model for many runs, by index."""

from pathlib import Path

import pytest

import gridoxide

PGM = Path(__file__).resolve().parents[2] / "tests/data/pgm/powerflow/symmetric"


def model():
    """Two lines in a row, a double line, and a transformer of three windings."""
    m = gridoxide.Model()
    for node, kv in {"a": 110, "b": 110, "c": 110, "d": 20, "e": 10, "b2": 110, "off": 110}.items():
        m.nodes.add(node, kv=kv)
    m.nodes["off"].in_service = False
    m.external_grids.add("grid", node="a", voltage=112, short_circuit_mva=5000)
    m.lines.add("a-b", **{"from": "a", "to": "b"}, r=1, x=8)
    m.switches.add("coupler", **{"from": "b", "to": "b2"}, open=False)
    m.lines.add("b-c 1", **{"from": "b", "to": "c"}, r=1, x=8)
    m.lines.add("b-c 2", **{"from": "b2", "to": "c"}, r=1, x=8)
    m.generators.add("gen", node="c", p=20, q=0, voltage=111, q_min=-30, q_max=30)
    m.loads.add("load", node="b", p=40, q=10)
    return m


def test_buses_and_branches_have_the_ids_of_the_model():
    c = model().compile()
    assert c.bus_ids() == ["a", "b", "c", "d", "e", "grid source"]
    assert c.branch_ids() == ["a-b", "b-c 1", "b-c 2", "grid"]
    assert (c.n_buses, c.n_branches, c.base_mva) == (6, 4, 100)
    assert c.bus_of("b2") == c.bus_of("b") == 1
    assert c.bus_of("off") is None
    with pytest.raises(KeyError, match="nowhere"):
        c.bus_of("nowhere")


def test_it_solves_as_the_model_does():
    m = model()
    c, result = m.compile(), m.power_flow()
    c.solve()
    kv, flows, ids = c.voltage_kv(), c.branch_flow_p(), c.branch_ids()
    for node, expected in result.v_kv.items():
        assert kv[c.bus_of(node)] == pytest.approx(expected, rel=1e-9)
    for line, ((p, _), _) in result.lines.items():
        assert flows[ids.index(line)] * c.base_mva == pytest.approx(p, abs=1e-6)
    # Nothing supplies these two.
    assert kv[c.bus_of("d")] == 0 and "d" in result.unsupplied


def test_it_is_a_snapshot():
    m = model()
    c = m.compile()
    c.solve()
    before = c.voltage_mag()
    m.loads["load"].p = 80
    c.solve()
    assert c.voltage_mag() == before
    changed = m.compile()
    changed.solve()
    assert changed.voltage_mag() != pytest.approx(before, abs=1e-6)


def test_an_outage_is_the_model_without_the_element():
    m = model()
    c = m.compile()
    [(status, vm, _)] = c.solve_contingencies([[c.branch_ids().index("b-c 1")]], tol=1e-10)
    assert status == "converged"
    m.lines["b-c 1"].in_service = False
    out = m.compile()
    out.solve(tol=1e-10)
    assert vm == pytest.approx(out.voltage_mag(), abs=1e-9)


def test_a_parallel_switch_that_makes_no_difference_is_no_branch():
    """Its ends are one bus by way of the other, which is merged."""
    m = model()
    m.switches.add("bypass", **{"from": "b", "to": "b2"}, open=False)
    c = m.compile(retain=["bypass"])
    assert c.switches() == []
    with pytest.raises(ValueError, match="one bus all the same"):
        c.set_switch("bypass", True)
    assert [switch for switch, _, _ in m.compile(retain=m.switches).switches()] == ["coupler", "bypass"]


def test_opening_a_switch_can_take_the_supply_away():
    m = gridoxide.Model()
    for node in "ab":
        m.nodes.add(node, kv=10)
    m.external_grids.add("grid", node="a", voltage=10)
    m.loads.add("load", node="b", p=1, q=0)
    m.switches.add("s", **{"from": "a", "to": "b"}, open=False)
    c = m.compile(retain=m.switches)
    c.solve()
    assert c.branch_flow_p() == pytest.approx([0.01], abs=1e-6)
    c.set_switch("s", True)
    c.solve()
    assert c.voltage_mag() == [1, 0]
    c.set_switch("s", False)
    c.solve()
    assert c.voltage_mag() == pytest.approx([1, 1], abs=1e-6)


def test_the_frequency_of_the_capacitances():
    path = PGM / "line/input.json"
    at50, at60 = (gridoxide.Model.load(path, frequency=f) for f in (50, 60))
    charged = [i for i, line in at50.lines.items() if line.b]
    for line in charged:
        assert at60.lines[line].b == pytest.approx(1.2 * at50.lines[line].b)
    assert charged


def test_slack_weights_put_the_imbalance_where_they_say():
    c = model().compile()
    weights = [0.0] * c.n_buses
    weights[c.bus_of("c")] = 1.0
    c.solve(slack_weights=weights)
    assert [i for i, moved in enumerate(c.slack_shift()) if moved] == [c.bus_of("c")]


def test_slack_weights_are_one_per_bus_and_exclude_equal_sharing():
    c = model().compile()
    with pytest.raises(ValueError, match="one per bus"):
        c.solve(slack_weights=[1.0])
    with pytest.raises(ValueError, match="give one"):
        c.solve(distribute_slack=True, slack_weights=[0.0] * c.n_buses)


def test_what_it_cannot_do_is_said():
    m = model()
    with pytest.raises(ValueError, match="unknown backend"):
        m.compile(backend="nonsense")
    with pytest.raises(ValueError, match="unknown buses"):
        gridoxide.Model.load(PGM / "line/input.json", buses="nonsense")
    m.lines["a-b"].to = "nowhere"
    with pytest.raises(ValueError, match="nowhere"):
        m.compile()
