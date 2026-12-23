"""`Model.power_flows` with a sweep as arrays, against the same changes as a dict per scenario."""
from pathlib import Path

import pytest

import gridoxide

np = pytest.importorskip("numpy")
CASE = Path(__file__).resolve().parents[2] / "tests/data/benchmark-grids/matpower/case118.m"
pytestmark = pytest.mark.skipif(not CASE.exists(), reason="benchmark-grids submodule not checked out")


def sweep(model, count=5):
    loads, generators = list(model.loads), list(model.generators)
    scale = np.random.default_rng(1).uniform(0.8, 1.1, (count, len(loads)))
    p = np.array([model.loads[i].p for i in loads]) * scale
    q = np.array([model.loads[i].q for i in loads]) * scale
    output = np.array([model.generators[i].p for i in generators]) * scale[:, :1]
    dicts = [
        {"loads": dict(zip(loads, zip(a, b))), "generators": dict(zip(generators, c))}
        for a, b, c in zip(p.tolist(), q.tolist(), output.tolist())
    ]
    return {"loads": (loads, p, q), "generators": (generators, output)}, dicts


@pytest.mark.parametrize("start", ["linear", "base"])
def test_arrays_give_what_dicts_give(start):
    model = gridoxide.Model.load(str(CASE))
    arrays, dicts = sweep(model)
    a, b = (model.power_flows(s, start=start, threads=2) for s in (arrays, dicts))
    assert len(a) == 5 and a.nodes == b.nodes
    assert a.status == b.status == ["converged"] * 5
    assert bytes(a.v_pu) == bytes(b.v_pu) and bytes(a.angle) == bytes(b.angle)


def test_any_layout_of_the_arrays():
    model = gridoxide.Model.load(str(CASE))
    arrays, _ = sweep(model)
    ids, p, q = arrays["loads"]
    expected = bytes(model.power_flows({"loads": (ids, p, q)}).v_pu)
    wide = np.zeros((p.shape[0], 2 * p.shape[1]))
    wide[:, ::2] = p
    found = model.power_flows({"loads": (np.array(ids), np.asfortranarray(q * 0 + p), q)})
    assert bytes(found.v_pu) == expected
    assert bytes(model.power_flows({"loads": (ids, wide[:, ::2], q)}).v_pu) == expected


def test_what_a_sweep_cannot_be():
    model = gridoxide.Model.load(str(CASE))
    arrays, _ = sweep(model)
    ids, p, q = arrays["loads"]
    for wrong, why in [
        ({"loads": (ids, p.astype(np.float32), q)}, "float64"),
        ({"loads": (ids, p[0], q)}, "dimensions"),
        ({"loads": (ids[1:], p, q)}, "columns"),
        ({"loads": (ids, p, q[1:])}, "rows"),
        ({"loads": (ids, p)}, "ids, p, q"),
        ({"loads": (["nothing"] + ids[1:], p, q)}, "no load"),
        ({"loads": (ids[:1] + ids[:-1], p, q)}, "twice"),
        ({"out": [["line 1"]]}, "not \"out\""),
        ({"loads": (ids, np.where(np.arange(len(p))[:, None] == 3, np.nan, p), q)}, "NaN .* in scenario 3"),
    ]:
        with pytest.raises(ValueError, match=why):
            model.power_flows(wrong)
