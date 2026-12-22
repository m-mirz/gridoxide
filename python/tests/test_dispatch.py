"""How the generators that hold one node share its reactive power, on RealGrid.

`tests/cgmes_sv_test.rs` holds each generator's reactive power against
RealGrid's published solution. What is checked here is that the shares are
within each generator's own limits and in the proportion of their ranges.
"""

import collections
from pathlib import Path

import pytest

import gridoxide

ROOT = Path(__file__).resolve().parent.parent.parent
REALGRID = ROOT / "tests/data/CGMES-Test-Configurations/v3.0/RealGrid/RealGrid-Merged"


pytestmark = pytest.mark.skipif(
    not hasattr(gridoxide, "read_contingencies"), reason="built without the cgmes feature"
)


@pytest.fixture(scope="module")
def realgrid():
    if not REALGRID.exists():
        pytest.skip(f"missing fixture: {REALGRID}")
    return gridoxide.Model.load(REALGRID, buses="reported")


@pytest.fixture(scope="module")
def solved(realgrid):
    return realgrid.power_flow(enforce_q_limits=True, max_iter=60)


def holding(model, result):
    """The generators that hold each node's voltage, by node."""
    by_node = collections.defaultdict(list)
    for id, g in model.generators.items():
        if g.voltage is not None and id in result.generators:
            by_node[g.node].append(id)
    return by_node


def test_each_generator_stays_within_its_own_limits(realgrid, solved):
    shared = {n: ids for n, ids in holding(realgrid, solved).items() if len(ids) > 1}
    assert len(shared) >= 62, "RealGrid's nodes that several generators hold"
    for ids in shared.values():
        for id in ids:
            g = realgrid.generators[id]
            assert g.q_min - 1e-6 <= solved.generators[id][1] <= g.q_max + 1e-6
    assert not [n for n in solved.notes if n.kind == "past_reactive_limit"]


def test_shares_are_as_far_into_each_range(realgrid, solved):
    """Each generator at a node is as far into its own reactive range as the
    node is into theirs together."""
    shared = [ids for ids in holding(realgrid, solved).values() if len(ids) > 1]
    for ids in shared:
        gens = [realgrid.generators[id] for id in ids]
        into = [(solved.generators[id][1] - g.q_min) / (g.q_max - g.q_min) for id, g in zip(ids, gens)]
        assert into == pytest.approx([into[0]] * len(into), abs=1e-9)


def test_a_generator_past_its_limit_is_noted(realgrid):
    """Without the limits held, the result says which generators are past
    them."""
    result = realgrid.power_flow(max_iter=60)
    past = [n for n in result.notes if n.kind == "past_reactive_limit"]
    assert past and all(n.group == "past_limit" for n in past)
    for note in past:
        [id] = note.ids
        g = realgrid.generators[id]
        assert not g.q_min <= result.generators[id][1] <= g.q_max


REMOTE = ROOT / "tests/data/CGMES-Test-Configurations/v3.0/MicroGrid/MicroGrid-Type1/MicroGrid-Type1-Merged"


def test_remote_voltage_control_moves_the_control_onto_the_machine():
    """The physics is gated in tests/remote_voltage_test.rs; this checks the
    binding reaches it."""
    if not REMOTE.exists():
        pytest.skip(f"missing fixture: {REMOTE}")
    m = gridoxide.Model.load(REMOTE, buses="reported")
    found = m.power_flow(enforce_q_limits=True, max_iter=60)

    assert len(found.remote) == 1
    r = found.remote[0]
    assert r["outcome"] == "held"
    assert r["reached"] == pytest.approx(r["target"], rel=2e-4)
    assert r["moves"] >= 1
    machine = m.generators[r["machine"]]
    assert r["node"] == machine.voltage_node != machine.node
    assert r["reached"] == pytest.approx(found.v_kv[r["node"]], rel=1e-9)
