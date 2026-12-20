"""Per-machine reactive dispatch through the binding.

The physics is gated in `tests/cgmes_dispatch_test.rs`, against RealGrid's own
published per-terminal solution. What is checked here is that the binding
reaches it and that the shapes are what the docstring promises.
"""

from pathlib import Path

import pytest

import gridoxide

ROOT = Path(__file__).resolve().parent.parent.parent
REALGRID = ROOT / "tests/data/CGMES-Test-Configurations/v3.0/RealGrid/RealGrid-Merged"


pytestmark = pytest.mark.skipif(
    not hasattr(gridoxide, "read_contingencies"), reason="built without the cgmes feature"
)


@pytest.fixture(scope="module")
def solved():
    if not REALGRID.exists():
        pytest.skip(f"missing fixture: {REALGRID}")
    model = gridoxide.Model.load(REALGRID, buses="reported").compile()
    model.solve(enforce_q_limits=True, max_outer=60, max_iter=60)
    return model


def test_it_attributes_each_bus_to_its_machines(solved):
    split = solved.machine_dispatch()
    assert split, "RealGrid has voltage-controlled buses"

    shared = [b for b in split if len(b["machines"]) > 1]
    assert len(shared) >= 62, "RealGrid's shared-control buses"

    for bus in split:
        assert bus["basis"] in ("explicit", "capability", "uniform")
        summed = sum(m["q"] for m in bus["machines"])
        assert summed == pytest.approx(bus["attributed"], abs=1e-12)
        assert bus["attributed"] + bus["unattributed"] == pytest.approx(bus["required"], abs=1e-12)
        for m in bus["machines"]:
            assert m["q_min"] - 1e-9 <= m["q"] <= m["q_max"] + 1e-9
            assert 0.0 <= m["share"] <= 1.0
        assert sum(m["share"] for m in bus["machines"]) == pytest.approx(1.0)


def test_shares_are_proportional_to_capability(solved):
    """RealGrid states a usable reactive range, so the split has a real basis."""
    shared = [b for b in solved.machine_dispatch() if len(b["machines"]) > 1]
    by_capability = [b for b in shared if b["basis"] == "capability"]
    assert len(by_capability) >= 60

    bus = by_capability[0]
    ranges = [m["q_max"] - m["q_min"] for m in bus["machines"]]
    total = sum(ranges)
    for m, r in zip(bus["machines"], ranges):
        assert m["share"] == pytest.approx(r / total)


def test_no_reactive_power_is_left_unattributed(solved):
    """Every regulated bus's machines account for what the solve put there.

    RealGrid used to leave some unattributed where a load shared the bus: the
    clamp bounded the *net* injection by the machines' own capability. The
    importer now shifts the bound by the load.
    """
    split = solved.machine_dispatch()
    short = [(b["bus"], b["unattributed"]) for b in split if abs(b["unattributed"]) > 1e-6]
    assert short == []


def test_a_model_without_machines_returns_nothing():
    """No generator of this grid holds a voltage, so there is nothing to attribute."""
    m = gridoxide.Model.load(ROOT / "tests/data/pgm/powerflow/symmetric/line/input.json").compile()
    m.solve()
    assert m.machine_dispatch() == []


REMOTE = ROOT / "tests/data/CGMES-Test-Configurations/v3.0/MicroGrid/MicroGrid-Type1/MicroGrid-Type1-Merged"


def test_remote_voltage_control_moves_the_control_onto_the_machine():
    """The physics is gated in tests/remote_voltage_test.rs and
    tests/cgmes_remote_test.rs; this checks the binding reaches it."""
    if not REMOTE.exists():
        pytest.skip(f"missing fixture: {REMOTE}")
    m = gridoxide.Model.load(REMOTE, buses="reported")
    model = m.compile()
    model.solve(enforce_q_limits=True, max_outer=60, max_iter=60)

    reports = model.remote_voltage_control()
    assert len(reports) == 1
    r = reports[0]
    assert r["outcome"] == "held"
    assert r["controller_bus"] != r["controlled_bus"]
    assert r["reached"] == pytest.approx(r["target"], abs=2e-4)
    assert r["moves"] >= 1
    assert m.generators[r["machine"]].voltage_node == model.bus_ids()[r["controlled_bus"]]
