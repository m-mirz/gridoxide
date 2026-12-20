"""`GpuBatchSolver`, the batched power flow on an NVIDIA GPU, against the CPU
`solve_batch` and `solve_contingencies` from the same start.

Skipped unless the extension was built with the `gpu` feature
(`maturin develop --release --features python,gpu`, with `CUDSS_DIR` set);
it then needs a GPU. Every scenario agrees with the CPU to 1e-8.
"""
import math
import random
from pathlib import Path

import pytest

import gridoxide

pytestmark = pytest.mark.skipif(
    not hasattr(gridoxide, "GpuBatchSolver"), reason="built without the `gpu` feature"
)

MATPOWER = Path(__file__).resolve().parents[2] / "tests/data/benchmark-grids/matpower"
CASE1354 = MATPOWER / "case1354pegase.m"
needs_case1354 = pytest.mark.skipif(
    not CASE1354.exists(), reason="benchmark-grids submodule not checked out"
)
TOL = 1e-8


def solved(path):
    """The model of `path` with its base case solved: the start of every
    scenario on both sides."""
    model = gridoxide.Model.load(path).compile()
    model.solve(tol=TOL)
    return model


def sweep(model, count, seed=1):
    """grid-bench's kind of sweep: a daily load curve between 0.6 and 1.0,
    5% noise per bus."""
    rng = random.Random(seed)
    _, p, q = model.bus_spec()
    loaded = [i for i in range(len(p)) if p[i] != 0.0 or q[i] != 0.0]
    scenarios = []
    for k in range(count):
        scale = 0.6 + 0.4 * (0.5 - 0.5 * math.cos(2 * math.pi * k / count))
        scenario = []
        for i in loaded:
            f = scale * (1 + 0.05 * rng.gauss(0, 1))
            scenario.append((i, p[i] * f, q[i] * f))
        scenarios.append(scenario)
    return scenarios


def assert_same_batch(gpu, cpu):
    assert len(gpu) == len(cpu)
    for s, (g, c) in enumerate(zip(gpu, cpu)):
        assert g.converged == c.converged, f"scenario {s}"
        if not c.converged:
            continue
        assert g.iterations == c.iterations, f"scenario {s}"
        assert g.max_mismatch <= TOL
        assert g.voltage_mag == pytest.approx(c.voltage_mag, abs=1e-8), f"scenario {s}"
        assert g.voltage_ang == pytest.approx(c.voltage_ang, abs=1e-8), f"scenario {s}"


@needs_case1354
def test_a_sweep_matches_the_cpu_scenario_for_scenario():
    model = solved(CASE1354)
    scenarios = sweep(model, 300)
    cpu = model.solve_batch(scenarios, start="last", tol=TOL)
    gpu = gridoxide.GpuBatchSolver(model, capacity=300, tol=TOL).solve_sweep(scenarios)
    assert all(c.converged for c in cpu)
    assert_same_batch(gpu, cpu)


@needs_case1354
def test_voltages_come_back_whole():
    """`voltages()` is every result's voltages, scenario after scenario."""
    np = pytest.importorskip("numpy")
    model = solved(CASE1354)
    session = gridoxide.GpuBatchSolver(model, capacity=8, tol=TOL)
    for solve in (lambda: session.solve_sweep(sweep(model, 20)),
                  lambda: session.solve_contingencies([[3], [10], [40]])):
        results = solve()
        vm, va = (np.frombuffer(b).reshape(len(results), -1) for b in session.voltages())
        assert vm.tolist() == [r.voltage_mag for r in results]
        assert va.tolist() == [r.voltage_ang for r in results]


@needs_case1354
def test_a_session_solves_in_chunks_and_again():
    """More scenarios than the capacity are solved in chunks of it, the last
    one short; a second call on the same session reuses its analysis and
    gives the same answers, stored scenarios as given ones, though not to
    the bit: cuDSS is not deterministic by default, and the same call twice
    differs by up to 1e-13."""
    model = solved(CASE1354)
    scenarios = sweep(model, 250, seed=2)
    cpu = model.solve_batch(scenarios, start="last", tol=TOL)
    session = gridoxide.GpuBatchSolver(model, capacity=64, tol=TOL)
    assert session.capacity == 64
    first = session.solve_sweep(scenarios)
    assert_same_batch(first, cpu)
    session.set_scenarios(scenarios[:10])
    again = session.solve_sweep()
    for a, b in zip(again, first):
        assert a.voltage_mag == pytest.approx(b.voltage_mag, abs=1e-11)
        assert a.iterations == b.iterations


@needs_case1354
def test_every_outage_of_case1354pegase_matches_the_cpu():
    """N-1 over every branch: the connected outages on the device, those that
    split the network on the CPU, all in the order asked for."""
    model = solved(CASE1354)
    contingencies = [[b] for b in range(model.n_branches)]
    cpu = model.solve_contingencies(contingencies, start="last", tol=TOL)
    gpu = gridoxide.GpuBatchSolver(model, capacity=1024, tol=TOL).solve_contingencies(contingencies)
    assert len(gpu) == len(cpu)
    agree = 0
    for b, (g, c) in enumerate(zip(gpu, cpu)):
        if c.status != "converged":
            # The hopeless outages (branches 75 and 1754 run out of steps
            # on both): the device may call one diverged, never converged.
            assert g.status in ("max_iterations", "diverged", c.status), f"branch {b}"
            continue
        assert g.status == "converged", f"branch {b}"
        assert g.iterations == c.iterations, f"branch {b}"
        assert g.voltage_mag == pytest.approx(c.voltage_mag, abs=1e-8), f"branch {b}"
        assert g.voltage_ang == pytest.approx(c.voltage_ang, abs=1e-8), f"branch {b}"
        agree += 1
    assert agree >= len(cpu) - 5


@needs_case1354
def test_the_cpu_handoff_finishes_the_stragglers_alike():
    model = solved(CASE1354)
    contingencies = [[b] for b in range(0, model.n_branches, 5)]
    cpu = model.solve_contingencies(contingencies, start="last", tol=TOL)
    gpu = gridoxide.GpuBatchSolver(model, cpu_handoff=20, tol=TOL).solve_contingencies(contingencies)
    for b, (g, c) in enumerate(zip(gpu, cpu)):
        if c.status == "converged":
            assert g.status == "converged", f"outage {b}"
            assert g.voltage_mag == pytest.approx(c.voltage_mag, abs=1e-8), f"outage {b}"


@needs_case1354
def test_factor_reuse_converges_within_the_tolerance():
    """With `reuse_below` a scenario ends at another iterate than the CPU's,
    but within the tolerance and close to the CPU's voltages."""
    model = solved(CASE1354)
    scenarios = sweep(model, 100, seed=3)
    cpu = model.solve_batch(scenarios, start="last", tol=TOL)
    gpu = gridoxide.GpuBatchSolver(model, reuse_below=0.1, tol=TOL).solve_sweep(scenarios)
    for s, (g, c) in enumerate(zip(gpu, cpu)):
        assert g.converged, f"scenario {s}"
        assert g.max_mismatch <= TOL
        assert g.voltage_mag == pytest.approx(c.voltage_mag, abs=1e-6), f"scenario {s}"


@needs_case1354
def test_bad_input_raises():
    model = solved(CASE1354)
    session = gridoxide.GpuBatchSolver(model, capacity=4, tol=TOL)
    with pytest.raises(ValueError):
        session.solve_sweep([[(10**6, 0.0, 0.0)]])
    with pytest.raises(ValueError):
        session.solve_contingencies([[model.n_branches]])


@needs_case1354
def test_dc_n1_on_the_device_matches_the_cpu():
    """`GpuDcSolver` against `dc_contingencies` on every branch of
    case1354pegase: the same outages solved, angles and flows to 1e-10, in
    one chunk and in several."""
    np = pytest.importorskip("numpy")
    model = gridoxide.Model.load(CASE1354).compile()
    model.solve("dc")
    branches = list(range(model.n_branches))
    n, nb, nn = len(branches), model.n_branches, model.n_buses
    a, f, s = model.dc_contingencies(branches)
    want_a, want_f = np.frombuffer(a).reshape(n, nn), np.frombuffer(f).reshape(n, nb)
    for capacity in (1024, 100):
        gpu = gridoxide.GpuDcSolver(model, capacity=capacity)
        ga, gf, gs = gpu.solve_contingencies(branches)
        assert gs == s and not all(s)
        ga, gf = np.frombuffer(ga).reshape(n, nn), np.frombuffer(gf).reshape(n, nb)
        np.testing.assert_allclose(ga, want_a, atol=1e-10, rtol=0)
        np.testing.assert_allclose(gf, want_f, atol=1e-10, rtol=0)
    with pytest.raises(ValueError):
        gpu.solve_contingencies([nb])


@needs_case1354
def test_a_dc_sweep_on_the_device_matches_the_cpu():
    """`GpuDcSolver.solve_sweep` against the CPU's DC solve and PTDF
    columns: an empty scenario is the base case, and a change of `d` at one
    bus moves every flow by `d` times its PTDF column and the reference's
    pickup by `-d`. In one chunk and in several."""
    np = pytest.importorskip("numpy")
    model = gridoxide.Model.load(CASE1354).compile()
    model.solve("dc")
    nb, nn = model.n_branches, model.n_buses
    base_a = np.array(model.voltage_ang())
    base_f = np.array(model.branch_flow_p())
    base_pickup = np.array([p for _, p in model.dc_slack_pickup()])
    kinds, p, _ = model.bus_spec()
    buses = [i for i in range(nn) if kinds[i] != 0][:: nn // 40]
    scenarios = [[]] + [[(i, p[i] - 0.25, 0.0)] for i in buses]
    n = len(scenarios)
    for capacity in (1024, 7):
        gpu = gridoxide.GpuDcSolver(model, capacity=capacity)
        a, f, s = gpu.solve_sweep(scenarios)
        a, f = np.frombuffer(a).reshape(n, nn), np.frombuffer(f).reshape(n, nb)
        s = np.frombuffer(s).reshape(n, -1)
        np.testing.assert_allclose(a[0], base_a, atol=1e-12, rtol=0)
        np.testing.assert_allclose(f[0], base_f, atol=1e-10, rtol=0)
        np.testing.assert_allclose(s[0], base_pickup, atol=1e-10, rtol=0)
        for k, i in enumerate(buses, start=1):
            ptdf = np.array(model.ptdf_column(i))
            np.testing.assert_allclose(f[k], base_f - 0.25 * ptdf, atol=1e-10, rtol=0)
            np.testing.assert_allclose(s[k], base_pickup + 0.25, atol=1e-10, rtol=0)
    with pytest.raises(ValueError):
        gpu.solve_sweep([[(nn, 0.0, 0.0)]])
    # As `GpuBatchSolver`: stored scenarios, solved without being passed again.
    gpu.set_scenarios(scenarios)
    stored, _, _ = gpu.solve_sweep()
    np.testing.assert_array_equal(np.frombuffer(stored).reshape(n, nn), a)


@needs_case1354
def test_a_single_power_flow_on_the_device_matches_the_cpu():
    """`GpuBatchSolver.solve_single` from the linear start against
    `model.solve()`, which starts there too: converged, voltages to
    1e-8."""
    model = gridoxide.Model.load(CASE1354).compile()
    gpu = gridoxide.GpuBatchSolver(model, capacity=1, tol=TOL)
    got = gpu.solve_single(model, start="linear")
    model.solve(tol=TOL)
    assert got.converged
    assert got.max_mismatch <= TOL
    assert got.voltage_mag == pytest.approx(model.voltage_mag(), abs=1e-8)
    assert got.voltage_ang == pytest.approx(model.voltage_ang(), abs=1e-8)
    # From the solved state there is nothing left to do.
    assert gpu.solve_single(model).iterations == 1
    flat = gpu.solve_single(model, start="flat")
    assert flat.converged
    assert flat.iterations > 1
    assert flat.voltage_mag == pytest.approx(model.voltage_mag(), abs=1e-8)
    with pytest.raises(ValueError):
        gpu.solve_single(model, start="base")


@needs_case1354
def test_a_single_dc_power_flow_on_the_device_matches_the_cpu():
    """`GpuDcSolver.solve_single` against a DC `solve`: angles, flows and pickups."""
    model = gridoxide.Model.load(CASE1354).compile()
    model.solve("dc")
    angles, flows, pickups = gridoxide.GpuDcSolver(model, capacity=1).solve_single(model)
    assert angles == pytest.approx(model.voltage_ang(), abs=1e-11)
    assert flows == pytest.approx(model.branch_flow_p(), abs=1e-9)
    assert pickups == pytest.approx([p for _, p in model.dc_slack_pickup()], abs=1e-9)
