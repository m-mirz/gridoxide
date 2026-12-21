"""DC (Bθ) power flow and its sensitivity factors, through the Python bindings.

Build the extension first: `maturin develop --release --features python`.

These are correctness checks rather than smoke tests. Because DC is exactly
linear, PTDF and LODF can be verified against the solver itself — perturb an
injection or take a branch out of the model, solve again, and the predicted
change must match to round-off. That oracle is used here as it is on the Rust
side (`tests/dc_sensitivity_test.rs`), so the bindings are held to the same
standard as the code beneath them, not merely checked for returning plausible
numbers.
"""
import json
from pathlib import Path

import pytest

import gridoxide

FIXTURE_DIR = (
    Path(__file__).resolve().parent.parent.parent / "tests/data/pgm/powerflow/symmetric"
)
TRANSMISSION = FIXTURE_DIR / "transmission-case/input.json"
DISTRIBUTION = FIXTURE_DIR / "distribution-case/input.json"


def dc(path=TRANSMISSION, **kwargs):
    return gridoxide.Model.load(path).dc_power_flow(**kwargs)


def compiled(path=TRANSMISSION):
    return gridoxide.Model.load(path).compile()


def test_dc_solves_and_conserves_power():
    flow = dc()
    assert len(flow.flows) == len(flow.branches)
    assert len(flow.angles) == len(flow.nodes)

    # Per bus, what flows out equals what is injected — round-off, not a
    # convergence tolerance, because nothing iterated.
    assert flow.max_residual < 1e-7

    # DC is lossless, so each island's reference supplies exactly the rest: 62 MW net of what
    # generates, and the shunts at nominal voltage.
    grid = gridoxide.Model.load(TRANSMISSION)
    shunts = sum(s.g * grid.nodes[s.node].kv ** 2 for s in grid.shunts.values() if s.in_service)
    assert shunts > 0.1
    assert sum(flow.slack_pickup) == pytest.approx(62.0 + shunts, abs=1e-7)


def test_the_two_dc_approximations_are_both_reachable():
    """`approximation` must reach the solver, not be silently accepted.

    This fixture has a uniform r/x, which makes the two choices a pure
    rescaling of B — so the flows agree while the *angles* differ. That is
    exactly what makes angles the right probe here.
    """
    angles = {a: dc(approximation=a).angles for a in ("ignore_r", "ignore_g")}
    worst = max(abs(a - b) for a, b in zip(angles["ignore_r"], angles["ignore_g"]))
    assert worst > 1e-7, "approximation did not reach the solver"

    with pytest.raises(ValueError, match="unknown approximation"):
        dc(approximation="nonsense")


def test_method_selection_and_validation():
    model = compiled()
    for method in ("newton_raphson", "dc", "linear_impedance"):
        model.solve(method)
        assert len(model.voltage_mag()) == model.n_buses

    with pytest.raises(ValueError, match="unknown method"):
        model.solve("nonsense")
    with pytest.raises(ValueError, match="newton_raphson"):
        model.solve("dc", enforce_q_limits=True)


def test_dc_flows_are_the_ac_ones_but_for_the_losses():
    model = gridoxide.Model.load(TRANSMISSION)
    ac = model.power_flow()
    flow = model.dc_power_flow()
    pairs = []
    for branch, p in zip(flow.branches, flow.flows):
        ends = ac.lines.get(branch) or ac.transformers.get(branch)
        if ends is not None:
            pairs.append((ends[0][0], p))
    assert len(pairs) == len(model.lines) + len(model.transformers)
    largest = max(abs(p) for _, p in pairs)
    assert 0 < max(abs(a - d) for a, d in pairs) < 0.1 * largest


def test_ptdf_matches_a_finite_difference_of_the_solve():
    """PTDF against the solver itself.

    DC is linear, so a finite difference is the derivative, not an
    approximation of it. The step size cancels exactly.
    """
    model = gridoxide.Model.load(TRANSMISSION)
    flow = model.dc_power_flow()
    load = next(iter(model.loads))

    step = 10.0
    model.loads[load].p += step
    after = model.dc_power_flow()
    assert after.branches == flow.branches
    column = flow.ptdf_column(model.loads[load].node)
    for k, (before, now) in enumerate(zip(flow.flows, after.flows)):
        assert now - before == pytest.approx(-step * column[k], abs=1e-9)

    checked = 0
    for node in flow.nodes:
        column = flow.ptdf_column(node)
        if column is None:
            continue
        response = flow.flow_changes({node: step})
        for predicted, measured in zip(column, response):
            assert abs(predicted * step - measured) < 1e-9
        checked += 1
    assert checked > 2, f"only {checked} nodes had PTDF columns"


def test_ptdf_row_is_the_transpose_of_the_columns():
    """The row shortcut is one solve instead of n, and rests on B's symmetry."""
    flow = dc()
    columns = [flow.ptdf_column(node) for node in flow.nodes]

    checked = 0
    for k, branch in enumerate(flow.branches):
        row = flow.ptdf_row(branch)
        if row is None:
            continue
        assert len(row) == len(flow.nodes)
        for value, column in zip(row, columns):
            if column is not None:
                assert abs(value - column[k]) < 1e-12
        checked += 1
    assert checked > 2, f"only {checked} branches had PTDF rows"


def test_lodf_and_branches_that_separate():
    """A branch whose outage cuts the grid apart has no redistribution
    factors, and says so."""
    flow = dc()
    radial, meshed = 0, 0
    for k, branch in enumerate(flow.branches):
        column = flow.lodf_column(branch)
        if flow.separates(branch):
            assert column is None, f"{branch} separates but returned a column"
            radial += 1
        else:
            assert column is not None
            # The outaged branch loses all of its own flow, by definition.
            assert column[k] == -1.0
            meshed += 1
    assert radial > 0, "fixture exercises no radial branch"
    assert meshed > 0, "fixture exercises no meshed branch"


def test_what_is_not_there_is_refused():
    flow = dc()
    with pytest.raises(ValueError, match='no node "nowhere"'):
        flow.ptdf_column("nowhere")
    with pytest.raises(ValueError, match='no branch "nothing"'):
        flow.lodf_column("nothing")
    with pytest.raises(ValueError, match="no node"):
        flow.flow_changes({"nowhere": 1.0})
    with pytest.raises(ValueError, match="flows for"):
        flow.outage_flows(flow.branches[0], [0.0])


def test_dc_on_a_distribution_feeder():
    """DC is at its weakest where r/x is large; it must still return a
    power-conserving answer rather than failing or producing nonsense."""
    assert dc(DISTRIBUTION).max_residual < 1e-7


def test_outage_flows_are_those_of_the_model_without_the_branch():
    """LODF predicts the flows after an outage from those before. The oracle
    is the model with the branch out of service, solved again."""
    model = gridoxide.Model.load(TRANSMISSION)
    flow = model.dc_power_flow()

    checked = 0
    for k, branch in enumerate(flow.branches):
        after = flow.outage_flows(branch)
        if flow.separates(branch):
            assert after is None
            continue
        assert after[k] == 0.0
        outage = model.copy()
        table = outage.lines if branch in outage.lines else outage.transformers
        table[branch].in_service = False
        again = outage.dc_power_flow()
        solved = dict(zip(again.branches, again.flows))
        for other, p in zip(flow.branches, after):
            if other != branch:
                assert p == pytest.approx(solved[other], abs=1e-9), (branch, other)
        checked += 1
    assert checked > 0, "no branch that leaves the grid whole was checked"


def test_several_outages_at_once_and_what_separates():
    """N-2 screening, and the reason it is not just N-1 applied twice."""
    flow = dc()
    branches = flow.branches
    assert flow.outage_flows([]) == flow.flows
    assert flow.outage_flows([branches[0], branches[0]]) is None

    checked, separating = 0, 0
    for i, a in enumerate(branches):
        for j in range(i + 1, len(branches)):
            b = branches[j]
            after = flow.outage_flows([a, b])
            if after is None:
                assert flow.separates([a, b])
                separating += 1
                continue
            assert after[i] == 0.0 and after[j] == 0.0
            # A set of one is the single outage.
            assert flow.outage_flows([a]) == flow.outage_flows(a)
            checked += 1
    assert checked > 0, "no pair that leaves the grid whole was screened"
    assert separating > 0, "no separating pair was found, so separates is untested"


def test_ac_contingency_sweep():
    """AC N-1 screening by `Model.power_flows`, which a test in Rust holds to
    the model's own power flow with the branch out of service."""
    model = gridoxide.Model.load(TRANSMISSION)
    branches = model.dc_power_flow().branches
    scenarios = [{"out": [b]} for b in branches]

    found = model.power_flows(scenarios)
    assert len(found) == len(branches)
    assert set(found.status) <= {"converged", "max_iterations", "singular"}
    assert len(found.v_pu) == len(branches) * len(found.nodes)

    # The thread count does not change the answer.
    single = model.power_flows(scenarios, threads=1)
    assert single.status == found.status
    assert memoryview(single.v_pu).tolist() == pytest.approx(memoryview(found.v_pu).tolist(), abs=1e-6)

    # No change is the model's own power flow.
    unchanged = model.power_flows([{}])
    assert unchanged.status == ["converged"]
    by_node = dict(zip(unchanged.nodes, memoryview(unchanged.v_pu).tolist()))
    assert by_node == pytest.approx(model.power_flow().v_pu, abs=1e-6)


def test_a_scenario_names_what_the_model_has():
    model = gridoxide.Model.load(TRANSMISSION)
    with pytest.raises(ValueError, match='no branch "nothing"'):
        model.power_flows([{"out": ["nothing"]}])
    with pytest.raises(ValueError, match="several ids"):
        model.power_flows([{"out": "12"}])
    with pytest.raises(ValueError, match='not "outages"'):
        model.power_flows([{"outages": ["12"]}])


def test_contingencies_are_outage_flows_with_angles():
    """Every outage at once: its flows are `outage_flows`', one that cuts the
    grid apart comes back unsolved, and the thread count changes nothing."""
    np = pytest.importorskip("numpy")
    flow = dc()
    branches = flow.branches
    n = len(branches)
    angles, flows, solved = flow.contingencies(branches, threads=2)
    angles = np.frombuffer(angles).reshape(n, -1)
    flows = np.frombuffer(flows).reshape(n, -1)
    assert angles.shape == (n, len(flow.nodes))
    for k, b in enumerate(branches):
        expected = flow.outage_flows(b)
        assert solved[k] == (expected is not None)
        if expected is None:
            assert np.isnan(flows[k]).all() and np.isnan(angles[k]).all()
        else:
            assert flows[k].tolist() == pytest.approx(expected, abs=1e-9)
    assert not all(solved) and any(solved)
    again = flow.contingencies(branches, threads=1)
    assert np.array_equal(np.frombuffer(again[0]), angles.ravel(), equal_nan=True)
    with pytest.raises(ValueError, match="no branch"):
        flow.contingencies(["nothing"])


def test_contingency_buffers_are_read_only_float64():
    flow = dc()
    angles, _, _ = flow.contingencies(flow.branches[:2])
    view = memoryview(angles)
    assert view.format == "d" and view.itemsize == 8 and view.readonly
    assert len(angles) == 2 * len(flow.nodes) == view.shape[0]
