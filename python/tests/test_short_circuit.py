"""`Model.short_circuit` and `Model.short_circuit_currents`.

The currents themselves are checked in Rust, against power-grid-model's results
in `tests/pgm_short_circuit_test.rs` and IEC 60909-4's example in
`tests/cgmes_short_circuit_test.rs`. Here it is what Python sees of them, and
the laws a caller would recognise.
"""

import os

import pytest

import gridoxide

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIXTURES = os.path.join(REPO, "tests", "data", "pgm", "short_circuit")


def load(name="three_phase_c_maximum"):
    """Nodes 0 to 3, sources 4 and 5, transformers 6 and 7, line 8, shunt 9."""
    return gridoxide.Model.load(os.path.join(FIXTURES, name, "input.json"))


def one_node():
    """10 kV, fed with 100 MVA."""
    m = gridoxide.Model()
    m.nodes.add("a", kv=10)
    m.external_grids.add("grid", node="a", voltage=10, short_circuit_mva=100, z0_over_z1=3)
    return m


def test_a_current_by_hand():
    """Both methods have the source's impedance in series with the fault's. By IEC 60909 it is
    c * Un^2 / Sk'', so that a bolted fault draws Sk''."""
    m = one_node()
    r = m.short_circuit("a")
    (fault,) = r.faults
    assert (fault.node, fault.type) == ("a", "three_phase")
    assert fault.ik == pytest.approx(100e3 / (3**0.5 * 10), rel=1e-9)
    assert fault.power_mva == pytest.approx(100, rel=1e-9)
    assert fault.breaking == pytest.approx(fault.ik)
    assert 1.02 * 2**0.5 < fault.peak / fault.ik < 2 * 2**0.5
    z0, z1, z2 = fault.impedance
    assert abs(z1) == pytest.approx(1.1, rel=1e-9)
    assert abs(z0) == pytest.approx(3.3, rel=1e-9)
    assert z2 == z1

    at = {"node": "a", "type": "three_phase", "r": 0.1, "x": 0.1}
    (fault,) = m.short_circuit(at, method="sources").faults
    assert fault.ik == pytest.approx(5705.7468249952872, rel=1e-9)
    assert fault.peak is None


@pytest.mark.parametrize("method", ["iec60909", "sources"])
def test_the_types_of_fault(method):
    m = one_node()

    def currents(**fault):
        (f,) = m.short_circuit({"node": "a", **fault}, method=method).faults
        assert f.earth == pytest.approx(abs(sum(f.current)), abs=1e-6)
        return f, [abs(i) for i in f.current]

    three, (a, b, c) = currents(type="three_phase")
    assert a == pytest.approx(b) and b == pytest.approx(c)
    assert three.earth == pytest.approx(0, abs=1e-6)

    one, (a, b, c) = currents(type="single_phase_to_ground", phase="b")
    assert (a, c) == pytest.approx((0, 0), abs=1e-6)
    # 3 / (1 + 1 + 3) of the three-phase one.
    assert b == pytest.approx(0.6 * three.ik)
    assert one.earth == pytest.approx(b)

    two, (a, b, c) = currents(type="two_phase")
    assert a == pytest.approx(0, abs=1e-6)
    assert b == pytest.approx(c) and b == pytest.approx(3**0.5 / 2 * three.ik)
    assert two.earth == pytest.approx(0, abs=1e-6)


def test_the_line_to_the_fault_carries_it():
    m = load()
    r = m.short_circuit("3", method="sources")
    (fault,) = r.faults
    into, out = r.lines["8"]
    # A current is counted into the line, so what leaves it is negative.
    assert [-i for i in out] == pytest.approx(list(fault.current), rel=1e-9)
    # The line's charging draws the difference.
    assert abs(into[0]) != pytest.approx(abs(out[0]), rel=1e-6)
    assert set(r.external_grids) == {"4", "5"}
    assert set(r.voltages) == {"0", "1", "2", "3"}
    assert abs(r.voltages["3"][0]) < 1e-9


def test_a_shunt_for_the_zero_sequence_alone():
    m = load()
    (i, *_) = m.short_circuit("3", method="sources").shunts["9"]
    assert abs(i) == pytest.approx(0, abs=1e-9)
    earth = {"node": "3", "type": "single_phase_to_ground"}
    (i, *_) = m.short_circuit(earth, method="sources").shunts["9"]
    assert abs(i) > 1


def test_the_smallest_current_is_smaller():
    m = load()
    big, small = (
        m.short_circuit("3", method="sources", scaling=s).faults[0].ik for s in ("max", "min")
    )
    assert small / big == pytest.approx(1.00 / 1.10, rel=1e-3)


def test_several_faults():
    m = load()
    faults = m.short_circuit(["2", "3"], method="sources").faults
    assert [f.node for f in faults] == ["2", "3"]
    with pytest.raises(ValueError, match="one fault at a time"):
        m.short_circuit(["2", "3"])


def test_the_currents_at_every_node():
    m = load()
    currents = m.short_circuit_currents()
    assert set(currents) == set(m.nodes)
    for node, ik in currents.items():
        assert ik == pytest.approx(m.short_circuit(node).faults[0].ik, rel=1e-9)
    assert m.short_circuit_currents("two_phase")["3"] == pytest.approx(
        3**0.5 / 2 * currents["3"], rel=1e-9
    )


def test_a_machine_feeds_in_and_says_what_was_assumed():
    m = one_node()
    m.generators.add("g", node="a", p=0)
    r = m.short_circuit("a")
    assert r.left_out == [("generator", "g", "no short-circuit data")]
    assert r.corrections == []

    m.generators["g"].infeed = {"kind": "synchronous_machine", "rated_mva": 50, "x": 0.2}
    with_machine = m.short_circuit("a")
    assert with_machine.left_out == []
    assert {(kind, id) for kind, id, _ in with_machine.assumed} == {("generator", "g")}
    ((id, factor, value),) = with_machine.corrections
    assert (id, factor) == ("g", "K_G")
    assert value == pytest.approx(1.1 / (1 + 0.2 * (1 - 0.85**2) ** 0.5))
    fed = with_machine.generators["g"][0] + with_machine.external_grids["grid"][0]
    assert fed == pytest.approx(with_machine.faults[0].current[0])
    assert with_machine.faults[0].breaking < with_machine.faults[0].ik


def test_a_motor_is_left_out_of_the_smallest_current():
    m = one_node()
    motor = {"kind": "asynchronous_machine", "rated_mva": 5, "locked_rotor_current": 6}
    m.loads.add("m", node="a", p=4, infeed=motor)
    assert set(m.short_circuit("a").loads) == {"m"}
    assert set(m.short_circuit("a", scaling="min").loads) == set()


def test_what_it_refuses():
    m = load()
    with pytest.raises(ValueError, match="'max' or 'min'"):
        m.short_circuit("3", scaling="sideways")
    with pytest.raises(ValueError, match="'iec60909' or 'sources'"):
        m.short_circuit("3", method="guess")
    with pytest.raises(ValueError, match="nowhere"):
        m.short_circuit("nowhere")
    with pytest.raises(ValueError, match="three_phase"):
        m.short_circuit({"node": "3", "type": "four_phase"})
    with pytest.raises(ValueError, match="phases are not those"):
        m.short_circuit({"node": "3", "type": "two_phase", "phase": "a"})
    with pytest.raises(ValueError, match="unknown field"):
        m.short_circuit({"node": "3", "type": "two_phase", "ohm": 1})
