"""State estimation of a `Model` from Python.

The numbers are gated in `tests/state_estimation_test.rs`; what is checked here is
that the binding reaches them, with the fixtures under
`tests/data/pgm/state_estimation/`. `1os2msr` is power-grid-model's canonical
worked example; `node-injection-sensor-and-zero-injection` is its
conflicting-sensor case, which exists to be rejected.
"""
import json
from pathlib import Path

import pytest

import gridoxide

FIXTURES = Path(__file__).resolve().parent.parent.parent / "tests/data/pgm/state_estimation"


def model(name):
    return gridoxide.Model.load(FIXTURES / name / "input.json")


def test_an_estimate_is_power_grid_models():
    got = model("1os2msr").state_estimation()
    data = json.loads((FIXTURES / "1os2msr/sym_output.json").read_text())["data"]
    assert len(got.v_pu) == len(data["node"])
    for node in data["node"]:
        id = str(node["id"])
        assert got.v_pu[id] == pytest.approx(node["u_pu"], abs=1e-6)
        assert got.v_kv[id] == pytest.approx(node["u"] / 1e3, rel=1e-6)
        assert got.angle[id] == pytest.approx(node["u_angle"] * 57.29577951308232, abs=1e-4)
    for line in data["line"]:
        (p, q), _ = got.lines[str(line["id"])]
        assert p == pytest.approx(line["p_from"] / 1e6, abs=1e-5)
        assert q == pytest.approx(line["q_from"] / 1e6, abs=1e-5)
    assert got.converged and not got.unused and not got.undetermined
    assert got.objective == pytest.approx(0.0, abs=1e-12)
    assert got.residuals and all(abs(r.residual) < 1e-5 * r.sigma for r in got.residuals)
    _, _, p_value = got.chi_squared
    assert p_value > 0.05


def test_methods_and_backends_agree():
    m = model("transmission-case")
    reference = m.state_estimation().v_pu
    for options in (
        {"backend": "scalar"},
        {"backend": "block"},
        {"method": "iterative_linear"},
    ):
        assert m.state_estimation(**options).v_pu == pytest.approx(reference, abs=1e-6)
    with pytest.raises(ValueError, match="unknown method"):
        m.state_estimation(method="bogus")


def test_the_conflicting_sensor_is_the_suspect():
    """It measures an injection at a node with nothing attached."""
    m = model("node-injection-sensor-and-zero-injection")
    held = m.state_estimation()
    value, degrees_of_freedom, p_value = held.chi_squared
    assert value > 1e3 and degrees_of_freedom > 0 and p_value < 0.05
    worst = held.suspects()[0]
    assert abs(worst.normalized) > 3.0
    assert m.measurements[worst.measurements[0]].at == {"node": "2"}
    assert worst.measurements[0] in repr(worst)
    assert m.state_estimation(suspects=0).suspects() == []

    fitted = m.state_estimation(zero_injection=False)
    assert fitted.objective == pytest.approx(0.0, abs=1e-12)
    assert fitted.v_pu != pytest.approx(held.v_pu, abs=1e-6)


def test_a_measurement_can_be_added_changed_and_removed():
    m = model("transmission-case")
    before = m.state_estimation()
    extra = m.measurements.add(
        "extra", at={"node": "1"}, voltage=before.v_kv["1"] * 1.1, sigma=1e-3
    )
    got = m.state_estimation()
    # The power sensors are far more accurate, and say otherwise.
    assert got.v_kv["1"] == pytest.approx(before.v_kv["1"], rel=1e-3)
    assert "extra" in got.suspects()[0].measurements
    extra.voltage = before.v_kv["1"]
    assert m.state_estimation().v_pu == pytest.approx(before.v_pu, abs=1e-6)
    del m.measurements["extra"]
    assert m.state_estimation().v_pu == before.v_pu


def test_three_phases():
    m = model("transmission-case")
    one, three = m.state_estimation(), m.state_estimation(three_phase=True)
    assert set(one.v_pu) == set(three.v_pu)
    for id, phases in three.v_pu.items():
        assert phases == pytest.approx([one.v_pu[id]] * 3, abs=1e-6)
        turns = [three.angle[id][k] - one.angle[id] - turn for k, turn in enumerate((0, -120, 120))]
        assert [(t + 180) % 360 - 180 for t in turns] == pytest.approx([0, 0, 0], abs=1e-4)
    for id, ends in three.lines.items():
        assert sum(ends[0][0]) == pytest.approx(one.lines[id][0][0], abs=1e-4)
    assert {r.phase for r in three.residuals} == {0, 1, 2}
    assert len(m.state_estimation(three_phase=True, suspects=5).suspects()) <= 5


def test_every_document_with_sensors_is_read_in_three_phases():
    for d in sorted(FIXTURES.iterdir()):
        if (d / "input.json").is_file():
            m = model(d.name)
            if m.measurements:
                try:
                    m.observability(three_phase=True)
                except ValueError as e:
                    assert "needs the zero sequence" in str(e)
                    assert any(x.zero is None for x in m.lines.values())


def test_observability():
    m = model("transmission-case")
    for three_phase in (False, True):
        seen = m.observability(three_phase)
        assert seen.observable and not seen.partial and seen.undetermined == []
    # Node 6 is all that connects the first five to the rest.
    lines = [id for id, x in m.lines.items() if "6" in (getattr(x, "from"), x.to)]
    for id, x in m.measurements.items():
        if x.at.get("node") == "6" or x.at.get("branch", {}).get("id") in lines:
            del m.measurements[id]
    seen = m.observability()
    assert not seen.observable
    node, phase, quantity = seen.undetermined[0]
    assert node in m.nodes and phase is None and quantity in ("angle", "magnitude")
    got = m.state_estimation(partial=True)
    assert got.undetermined == ["1", "2", "3", "4", "5", "6"]
    assert set(got.v_pu) == set(m.nodes) - set(got.undetermined)
    assert got.unused and not set(got.lines) & set(lines)


def test_a_model_without_measurements_is_refused():
    path = FIXTURES.parent / "powerflow/symmetric/line/input.json"
    with pytest.raises(ValueError, match="no measurements"):
        gridoxide.Model.load(path).state_estimation()


def test_a_batch_has_a_result_for_each_scenario():
    m = model("transmission-case")
    single = m.state_estimation().v_pu
    id = next(id for id, x in m.measurements.items() if x.voltage is not None)
    scenarios = [{}, {id: {"sigma": 5.0}}, {id: None}]
    for three_phase in (False, True):
        reference = m.state_estimation_batch(scenarios, three_phase, threads=1)
        assert [r.converged for r in reference] == [True] * 3
        assert len(reference[2].residuals) < len(reference[0].residuals)
        for threads in (2, 4):
            got = m.state_estimation_batch(scenarios, three_phase, threads=threads)
            assert [r.v_pu for r in got] == [r.v_pu for r in reference]
        if not three_phase:
            assert reference[0].v_pu == pytest.approx(single, abs=1e-9)
    # The model keeps its own.
    assert id in m.measurements

    with pytest.raises(KeyError, match="no measurement"):
        m.state_estimation_batch([{"nowhere": {"sigma": 1.0}}])
    with pytest.raises(ValueError, match='has no "value"'):
        m.state_estimation_batch([{id: {"value": 1.0}}])
