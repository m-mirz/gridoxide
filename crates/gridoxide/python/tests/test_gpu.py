"""`GpuBatchSolver` and `GpuDcSolver`, many power flows of a model on an NVIDIA GPU, against
`Model.power_flows` and `Model.dc_power_flow` on the CPU.

Skipped unless the extension was built with the `gpu` feature
(`maturin develop -m crates/gridoxide/Cargo.toml --release --features python,gpu`, with `CUDSS_DIR` set);
it then needs a GPU. Every scenario agrees with the CPU to 1e-8 per unit.
"""
import math
import random
from pathlib import Path

import pytest

import gridoxide

pytestmark = pytest.mark.skipif(
    not hasattr(gridoxide, "GpuBatchSolver"), reason="built without the `gpu` feature"
)
np = pytest.importorskip("numpy")

MATPOWER = Path(__file__).resolve().parents[4] / "testdata/benchmark-grids/matpower"
CASE1354 = MATPOWER / "case1354pegase.m"
needs_case1354 = pytest.mark.skipif(
    not CASE1354.exists(), reason="benchmark-grids submodule not checked out"
)
TOL = 1e-8
# 1e-8 rad, in degrees.
DEG = 1e-6


def sweep(model, count, seed=1):
    """grid-bench's kind of sweep: a daily load curve between 0.6 and 1.0,
    5% noise per load."""
    rng = random.Random(seed)
    loads = [(id, load.p, load.q) for id, load in model.loads.items()]
    scenarios = []
    for k in range(count):
        scale = 0.6 + 0.4 * (0.5 - 0.5 * math.cos(2 * math.pi * k / count))
        changed = {}
        for id, p, q in loads:
            f = scale * (1 + 0.05 * rng.gauss(0, 1))
            changed[id] = (p * f, q * f)
        scenarios.append({"loads": changed})
    return scenarios


def rows(found, buffer):
    return np.frombuffer(buffer).reshape(len(found), -1)


def assert_same_batch(gpu, cpu, v=1e-8, angle=DEG, iterations=True):
    assert gpu.nodes == cpu.nodes
    assert len(gpu) == len(cpu)
    gv, cv, ga, ca = rows(gpu, gpu.v_pu), rows(cpu, cpu.v_pu), rows(gpu, gpu.angle), rows(cpu, cpu.angle)
    for s, (g, c) in enumerate(zip(gpu.status, cpu.status)):
        assert (g == "converged") == (c == "converged"), f"scenario {s}"
        if c != "converged":
            continue
        if iterations:
            assert gpu.iterations[s] == cpu.iterations[s], f"scenario {s}"
        assert gpu.max_mismatch[s] <= TOL
        np.testing.assert_allclose(gv[s], cv[s], atol=v, rtol=0, err_msg=f"scenario {s}")
        np.testing.assert_allclose(ga[s], ca[s], atol=angle, rtol=0, err_msg=f"scenario {s}")


@needs_case1354
def test_a_sweep_matches_the_cpu_scenario_for_scenario():
    model = gridoxide.Model.load(CASE1354)
    scenarios = sweep(model, 300)
    cpu = model.power_flows(scenarios, start="base", tol=TOL)
    gpu = gridoxide.GpuBatchSolver(model, capacity=300, tol=TOL).solve_sweep(scenarios)
    assert set(cpu.status) == {"converged"}
    assert_same_batch(gpu, cpu)


@needs_case1354
def test_the_base_case_of_a_session_starts_where_init_says():
    """With every limit on the iterations, a session can be made where
    `Model.power_flow` converges from the same `init`, and its scenarios match
    the CPU's from there."""
    model = gridoxide.Model.load(CASE1354)
    needed = {}
    for init in ("flat", "linear_impedance"):
        needed[init] = model.power_flow(init=init, tol=TOL).iterations
        for max_iter in range(1, needed[init] + 1):
            try:
                model.power_flow(init=init, tol=TOL, max_iter=max_iter)
            except RuntimeError:
                with pytest.raises(ValueError, match="does not converge"):
                    gridoxide.GpuBatchSolver(model, capacity=1, tol=TOL, max_iter=max_iter, init=init)
            else:
                gridoxide.GpuBatchSolver(model, capacity=1, tol=TOL, max_iter=max_iter, init=init)
    assert needed["flat"] != needed["linear_impedance"]   # or the limits above tell nothing

    scenarios = sweep(model, 20, seed=4)
    cpu = model.power_flows(scenarios, start="base", init="flat", tol=TOL)
    gpu = gridoxide.GpuBatchSolver(model, capacity=20, tol=TOL, init="flat").solve_sweep(scenarios)
    assert_same_batch(gpu, cpu)
    with pytest.raises(ValueError, match="unknown init"):
        gridoxide.GpuBatchSolver(model, init="last")


@needs_case1354
def test_a_session_solves_in_chunks_and_again():
    """More scenarios than the capacity are solved in chunks of it, the last
    one short; a second call on the same session reuses its analysis and
    gives the same answers, stored scenarios as given ones, though not to
    the bit: cuDSS is not deterministic by default, and the same call twice
    differs by up to 1e-13."""
    model = gridoxide.Model.load(CASE1354)
    scenarios = sweep(model, 250, seed=2)
    cpu = model.power_flows(scenarios, start="base", tol=TOL)
    session = gridoxide.GpuBatchSolver(model, capacity=64, tol=TOL)
    assert session.capacity == 64
    assert session.nodes == cpu.nodes
    first = session.solve_sweep(scenarios)
    assert_same_batch(first, cpu)
    session.set_scenarios(scenarios[:10])
    again = session.solve_sweep()
    assert len(again) == 10
    np.testing.assert_allclose(rows(again, again.v_pu), rows(first, first.v_pu)[:10], atol=1e-11, rtol=0)
    assert again.iterations == first.iterations[:10]


@needs_case1354
def test_a_session_is_of_the_model_as_it_was():
    model = gridoxide.Model.load(CASE1354)
    scenarios = sweep(model, 5, seed=4)
    session = gridoxide.GpuBatchSolver(model, capacity=8, tol=TOL)
    before = session.solve_sweep(scenarios)
    for load in model.loads.values():
        load.p *= 1.1
    after = session.solve_sweep(scenarios)
    np.testing.assert_allclose(rows(after, after.v_pu), rows(before, before.v_pu), atol=1e-11, rtol=0)


@needs_case1354
def test_every_outage_of_case1354pegase_matches_the_cpu():
    """N-1 over every branch: the outages that keep the grid whole on the
    device, those that cut it apart on the CPU, all in the order asked for."""
    model = gridoxide.Model.load(CASE1354)
    contingencies = [[b] for b in model.dc_power_flow().branches]
    cpu = model.power_flows([{"out": c} for c in contingencies], start="base", tol=TOL)
    gpu = gridoxide.GpuBatchSolver(model, capacity=1024, tol=TOL).solve_contingencies(contingencies)
    assert len(gpu) == len(cpu)
    for b, (g, c) in enumerate(zip(gpu.status, cpu.status)):
        if c != "converged":
            # A hopeless outage runs out of steps on both: the device may
            # call it diverged, never converged.
            assert g in ("max_iterations", "diverged", c), contingencies[b]
    agree = sum(g == c == "converged" for g, c in zip(gpu.status, cpu.status))
    assert agree >= len(cpu) - 5
    assert_same_batch(gpu, cpu)


@needs_case1354
def test_the_cpu_handoff_finishes_the_stragglers_alike():
    model = gridoxide.Model.load(CASE1354)
    contingencies = [[b] for b in model.dc_power_flow().branches[::5]]
    cpu = model.power_flows([{"out": c} for c in contingencies], start="base", tol=TOL)
    gpu = gridoxide.GpuBatchSolver(model, cpu_handoff=20, tol=TOL).solve_contingencies(contingencies)
    assert_same_batch(gpu, cpu, iterations=False)


@needs_case1354
def test_factor_reuse_converges_within_the_tolerance():
    """With `reuse_below` a scenario ends at another iterate than the CPU's,
    but within the tolerance and close to the CPU's voltages."""
    model = gridoxide.Model.load(CASE1354)
    scenarios = sweep(model, 100, seed=3)
    cpu = model.power_flows(scenarios, start="base", tol=TOL)
    gpu = gridoxide.GpuBatchSolver(model, reuse_below=0.1, tol=TOL).solve_sweep(scenarios)
    assert set(gpu.status) == {"converged"}
    assert_same_batch(gpu, cpu, v=1e-6, angle=1e-4, iterations=False)


@needs_case1354
def test_bad_input_raises():
    model = gridoxide.Model.load(CASE1354)
    session = gridoxide.GpuBatchSolver(model, capacity=4, tol=TOL)
    with pytest.raises(ValueError, match="no load"):
        session.solve_sweep([{"loads": {"nothing": (0.0, 0.0)}}])
    with pytest.raises(ValueError, match="no branch"):
        session.solve_contingencies([["nothing"]])


@needs_case1354
def test_dc_n1_on_the_device_matches_the_cpu():
    """`GpuDcSolver` against `ModelDcPowerFlow.contingencies` on every branch
    of case1354pegase: the same outages solved, angles and flows to 1e-8, in
    one chunk and in several."""
    model = gridoxide.Model.load(CASE1354)
    dc = model.dc_power_flow()
    branches = dc.branches
    n = len(branches)
    a, f, s = dc.contingencies(branches)
    want_a, want_f = np.frombuffer(a).reshape(n, -1), np.frombuffer(f).reshape(n, -1)
    for capacity in (1024, 100):
        gpu = gridoxide.GpuDcSolver(model, capacity=capacity)
        assert gpu.nodes == dc.nodes and gpu.branches == branches
        ga, gf, gs = gpu.solve_contingencies(branches)
        assert gs == s and not all(s)
        ga, gf = np.frombuffer(ga).reshape(n, -1), np.frombuffer(gf).reshape(n, -1)
        np.testing.assert_allclose(ga, want_a, atol=1e-8, rtol=0)
        np.testing.assert_allclose(gf, want_f, atol=1e-8, rtol=0)
    with pytest.raises(ValueError, match="no branch"):
        gpu.solve_contingencies(["nothing"])


@needs_case1354
def test_a_dc_sweep_on_the_device_matches_the_cpu():
    """`GpuDcSolver.solve_sweep` against the CPU's DC power flow and PTDF
    columns: an empty scenario is the base case, and 25 MW more at one load
    moves every flow by -25 times the PTDF column of its node and the
    reference's pickup by 25 MW. In one chunk and in several."""
    model = gridoxide.Model.load(CASE1354)
    dc = model.dc_power_flow()
    base_a, base_f, base_pickup = (np.array(x) for x in (dc.angles, dc.flows, dc.slack_pickup))
    loads = list(model.loads.items())[:: len(model.loads) // 40]
    scenarios = [{}] + [{"loads": {id: (load.p + 25.0, load.q)}} for id, load in loads]
    n = len(scenarios)
    for capacity in (1024, 7):
        gpu = gridoxide.GpuDcSolver(model, capacity=capacity)
        a, f, s = (np.frombuffer(x).reshape(n, -1) for x in gpu.solve_sweep(scenarios))
        np.testing.assert_allclose(a[0], base_a, atol=1e-10, rtol=0)
        np.testing.assert_allclose(f[0], base_f, atol=1e-8, rtol=0)
        np.testing.assert_allclose(s[0], base_pickup, atol=1e-8, rtol=0)
        for k, (_, load) in enumerate(loads, start=1):
            ptdf = np.array(dc.ptdf_column(load.node))
            np.testing.assert_allclose(f[k], base_f - 25.0 * ptdf, atol=1e-8, rtol=0)
            np.testing.assert_allclose(s[k], base_pickup + 25.0, atol=1e-8, rtol=0)
    with pytest.raises(ValueError, match="no load"):
        gpu.solve_sweep([{"loads": {"nothing": (0.0, 0.0)}}])
    # As `GpuBatchSolver`: stored scenarios, solved without being passed again.
    gpu.set_scenarios(scenarios)
    stored, _, _ = gpu.solve_sweep()
    np.testing.assert_array_equal(np.frombuffer(stored).reshape(n, -1), a)


@needs_case1354
def test_a_single_power_flow_on_the_device_matches_the_cpu():
    """`GpuBatchSolver.solve_single` from the linear start against
    `Model.power_flow`, which starts there too: converged, voltages to
    1e-8."""
    model = gridoxide.Model.load(CASE1354)
    gpu = gridoxide.GpuBatchSolver(model, capacity=1, tol=TOL)
    got = gpu.solve_single(model, start="linear")
    want = model.power_flow(tol=TOL)
    assert got.status == ["converged"]
    assert got.max_mismatch[0] <= TOL
    v = dict(zip(got.nodes, memoryview(got.v_pu).tolist()))
    angle = dict(zip(got.nodes, memoryview(got.angle).tolist()))
    assert v == pytest.approx({n: want.v_pu[n] for n in got.nodes}, abs=1e-8)
    assert angle == pytest.approx({n: want.angle[n] for n in got.nodes}, abs=DEG)
    flat = gpu.solve_single(model, start="flat")
    assert flat.status == ["converged"]
    assert flat.iterations[0] > 1
    np.testing.assert_allclose(np.frombuffer(flat.v_pu), np.frombuffer(got.v_pu), atol=1e-8, rtol=0)
    with pytest.raises(ValueError, match="unknown start"):
        gpu.solve_single(model, start="base")


@needs_case1354
def test_a_single_dc_power_flow_on_the_device_matches_the_cpu():
    """`GpuDcSolver.solve_single` against `Model.dc_power_flow`: angles, flows and pickups."""
    model = gridoxide.Model.load(CASE1354)
    dc = model.dc_power_flow()
    angles, flows, pickups = gridoxide.GpuDcSolver(model, capacity=1).solve_single(model)
    assert angles == pytest.approx(dc.angles, abs=1e-9)
    assert flows == pytest.approx(dc.flows, abs=1e-7)
    assert pickups == pytest.approx(dc.slack_pickup, abs=1e-7)


@needs_case1354
def test_a_sweep_as_arrays_is_the_dicts():
    model = gridoxide.Model.load(str(CASE1354))
    loads, generators = list(model.loads), list(model.generators)
    scale = np.random.default_rng(1).uniform(0.9, 1.0, (4, len(loads)))
    p = np.array([model.loads[i].p for i in loads]) * scale
    q = np.array([model.loads[i].q for i in loads]) * scale
    output = np.array([model.generators[i].p for i in generators]) * scale[:, :1]
    arrays = {"loads": (loads, p, q), "generators": (generators, output)}
    dicts = [
        {"loads": dict(zip(loads, zip(a, b))), "generators": dict(zip(generators, c))}
        for a, b, c in zip(p.tolist(), q.tolist(), output.tolist())
    ]
    ac = gridoxide.GpuBatchSolver(model, capacity=4, tol=TOL)
    a, b = ac.solve_sweep(arrays), ac.solve_sweep(dicts)
    assert a.status == b.status == ["converged"] * 4
    for x, y in ((a.v_pu, b.v_pu), (a.angle, b.angle)):
        assert np.abs(np.frombuffer(x) - np.frombuffer(y)).max() < DEG
    dc = gridoxide.GpuDcSolver(model, capacity=4)
    for x, y in zip(dc.solve_sweep(arrays), dc.solve_sweep(dicts)):
        assert np.allclose(np.frombuffer(x), np.frombuffer(y), rtol=0, atol=1e-6)
