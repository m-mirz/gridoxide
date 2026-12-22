"""Many runs of one model: the network as arrays, a batch of power flows, and the options of
`Model.power_flow`."""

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


def test_the_arrays_have_the_ids_of_the_model():
    a = model().arrays()
    assert a.bus_ids == ["a", "b", "c", "d", "e", "grid source"]
    assert a.branch_ids == ["a-b", "b-c 1", "b-c 2", "grid"]
    assert (a.n_buses, a.base_mva) == (6, 100)
    assert a.bus_of("b2") == a.bus_of("b") == 1
    assert a.bus_of("off") is None
    with pytest.raises(KeyError, match="nowhere"):
        a.bus_of("nowhere")


def test_the_arrays_are_of_the_model_as_it_was():
    m = model()
    a = m.arrays()
    before = a.bus_spec()
    m.loads["load"].p = 80
    assert a.bus_spec() == before
    assert m.arrays().bus_spec() != before


def test_an_outage_is_the_model_without_the_element():
    m = model()
    found = m.power_flows([{"out": ["b-c 1"]}], tol=1e-10)
    assert found.status == ["converged"]
    m.lines["b-c 1"].in_service = False
    alone = m.power_flow(tol=1e-10)
    assert dict(zip(found.nodes, memoryview(found.v_pu))) == pytest.approx(alone.v_pu, abs=1e-9)


def test_opening_a_switch_can_take_the_supply_away():
    m = gridoxide.Model()
    for node in "ab":
        m.nodes.add(node, kv=10)
    m.external_grids.add("grid", node="a", voltage=10)
    m.loads.add("load", node="b", p=1, q=0)
    m.switches.add("s", **{"from": "a", "to": "b"}, open=False)
    assert m.power_flow().v_pu == pytest.approx({"a": 1, "b": 1}, abs=1e-6)
    m.switches["s"].open = True
    assert m.power_flow().unsupplied == ["b"]


def test_the_frequency_of_the_capacitances():
    path = PGM / "line/input.json"
    at50, at60 = (gridoxide.Model.load(path, frequency=f) for f in (50, 60))
    charged = [i for i, line in at50.lines.items() if line.b]
    for line in charged:
        assert at60.lines[line].b == pytest.approx(1.2 * at50.lines[line].b)
    assert charged


def test_sharing_puts_the_imbalance_where_it_says():
    """With the angle reference taking it up, the generator keeps its 20 MW;
    shared equally, it takes up its part too."""
    m = model()
    alone = m.power_flow()
    assert alone.generators["gen"][0] == pytest.approx(20)
    equal = m.power_flow(sharing="equal")
    assert equal.generators["gen"][0] > 25
    total = lambda r: r.generators["gen"][0] + r.external_grids["grid"][0]
    assert total(equal) == pytest.approx(total(alone), abs=0.1)
    with pytest.raises(ValueError, match="p_max"):
        m.power_flow(sharing="capability")
    with pytest.raises(ValueError):
        m.power_flow(sharing="nobody")


def test_every_start_reaches_the_same_solution():
    m = model()
    found = [m.power_flow(init=init, tol=1e-10) for init in ("linear_impedance", "flat", "dc")]
    for other in found[1:]:
        assert other.v_pu == pytest.approx(found[0].v_pu, abs=1e-8)
    linear = m.power_flow(method="linear_impedance")
    assert linear.iterations == 0
    assert linear.v_pu != pytest.approx(found[0].v_pu, abs=1e-6)
    with pytest.raises(ValueError, match="unknown init"):
        m.power_flow(init="nowhere")
    with pytest.raises(ValueError, match="dc_power_flow"):
        m.power_flow(method="dc")


def test_what_it_cannot_do_is_said():
    m = model()
    with pytest.raises(ValueError, match="unknown backend"):
        m.power_flows([{}], backend="nonsense")
    with pytest.raises(ValueError, match="unknown buses"):
        gridoxide.Model.load(PGM / "line/input.json", buses="nonsense")
    m.lines["a-b"].to = "nowhere"
    with pytest.raises(ValueError, match="nowhere"):
        m.arrays()


def test_scenarios_name_what_they_change_in_any_order():
    """Whether the ids of two scenarios are the same objects or only equal, and in what order."""
    m = model()
    m.loads.add("other", node="c", p=5, q=1)
    ids = ["load", "other"]
    values = {"load": (60.0, 15.0), "other": (9.0, 2.0)}

    def scenarios():
        yield {"loads": {i: (1.0, 1.0) for i in ids}, "generators": {"gen": 5.0}}
        yield {"loads": {i: values[i] for i in ids}}
        yield {"loads": {i: values[i] for i in reversed(ids)}}
        yield {"loads": {"".join(list(i)): values[i] for i in ids}}
        yield {"loads": {"other": values["other"]}, "generators": {"gen": 5.0}}

    found = m.power_flows(scenarios(), tol=1e-10)
    v = memoryview(found.v_pu)
    n = len(found.nodes)
    for k in (2, 3):
        assert v[k * n:(k + 1) * n].tolist() == v[n:2 * n].tolist()
    for k, scenario in enumerate(scenarios()):
        alone = m.copy()
        for i, (p, q) in scenario["loads"].items():
            alone.loads[i].p, alone.loads[i].q = p, q
        for i, p in scenario.get("generators", {}).items():
            alone.generators[i].p = p
        expected = alone.power_flow(tol=1e-10).v_pu
        assert dict(zip(found.nodes, v[k * n:(k + 1) * n])) == pytest.approx(expected, abs=1e-9)


def test_a_result_read_late_is_of_the_model_as_it_was_solved():
    """What a result has is worked out when it is read, also after the model changed."""
    fields = ["v_pu", "v_kv", "angle", "unsupplied", "lines", "transformers", "generators",
              "external_grids", "areas", "taps", "remote", "islands", "q_limited", "notes"]

    def solved():
        m = model()
        m.lines["b-c 2"].in_service = False
        return m, m.power_flow(tol=1e-10)

    _, now = solved()
    expected = {f: getattr(now, f) for f in fields}
    m, late = solved()
    del m.lines["b-c 1"]
    del m.generators["gen"]
    m.nodes.add("more", kv=110)
    m.loads["load"].p = 1
    m.power_flow()
    assert {f: getattr(late, f) for f in fields} == expected
    assert late.lines is late.lines and late.islands is late.islands
    assert "b-c 1" in late.lines and "gen" in late.generators and late.unsupplied == ["d", "e"]


def test_an_estimate_read_late_is_of_the_model_as_it_was():
    fields = ["v_pu", "angle", "injections", "lines", "chi_squared", "undetermined", "unused", "notes"]

    def estimated():
        m = model()
        m.measurements.add("u", at={"node": "a"}, voltage=111, sigma=0.1)
        m.measurements.add("u 2", at={"node": "b"}, voltage=110.5, sigma=0.1)
        for node, p, q in (("b", -40, -10), ("c", 20, 0)):
            m.measurements.add(f"s {node}", at={"node": node}, p=p, q=q, sigma=0.1)
        return m, m.state_estimation()

    _, now = estimated()
    expected = {f: getattr(now, f) for f in fields}
    worst = [(r.measurements, r.value) for r in now.residuals]
    m, late = estimated()
    del m.measurements["u 2"]
    m.measurements["u"].voltage = 100
    del m.lines["b-c 1"]
    assert {f: getattr(late, f) for f in fields} == expected
    assert [(r.measurements, r.value) for r in late.residuals] == worst
    assert expected["chi_squared"] is not None and "b-c 1" in late.lines
