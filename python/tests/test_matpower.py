"""Smoke tests for `gridoxide.matpower` (needs the `matpower` extra — see
that module's docstring). Confirms the MATPOWER `.m` -> PGM JSON converter,
now packaged inside `gridoxide` itself rather than only living in
`scripts/bench/`, works end to end: parse a `.m` case, convert it, and feed
the result straight into `gridoxide.Model.load`.
"""
import cmath
import json
import math
from pathlib import Path

import pytest

import gridoxide
from gridoxide.matpower import convert

CASE_M = """
function mpc = test_case
mpc.version = '2';
mpc.baseMVA = 1;
mpc.bus = [
\t1\t3\t0\t0\t0\t0\t1\t1.0\t0\t1\t1\t1.1\t0.9;
\t2\t1\t0.05\t0.01\t0\t0\t1\t1.0\t0\t1\t1\t1.1\t0.9;
];
mpc.branch = [
\t1\t2\t0.02\t0.06\t0\t250\t250\t250\t0\t0\t1\t-360\t360;
];
"""


def test_convert_matpower_m_to_pgm_json(tmp_path):
    m_path = tmp_path / "test_case.m"
    m_path.write_text(CASE_M)
    out_path = tmp_path / "test_case.json"

    convert(m_path, out_path)

    data = json.loads(out_path.read_text())["data"]
    assert [n["id"] for n in data["node"]] == [1, 2]
    assert len(data["line"]) == 1
    assert len(data["source"]) == 1
    assert data["source"][0]["node"] == 1
    assert len(data["sym_load"]) == 1
    assert data["sym_load"][0]["node"] == 2
    assert data["sym_load"][0]["p_specified"] == pytest.approx(0.05e6)
    assert data["sym_load"][0]["q_specified"] == pytest.approx(0.01e6)


def test_convert_then_solve_converges(tmp_path):
    m_path = tmp_path / "test_case.m"
    m_path.write_text(CASE_M)
    out_path = tmp_path / "test_case.json"
    convert(m_path, out_path)

    model = gridoxide.Model.load(out_path)
    # The two nodes, and the voltage behind the source's impedance.
    bus_ids = model.arrays().bus_ids
    assert bus_ids[:2] == ["1", "2"] and bus_ids[2].endswith("source")
    assert set(model.power_flow().v_pu) == {"1", "2"}


def test_repeated_convert_calls_do_not_share_id_state(tmp_path):
    """Two `convert()` calls in the same process must each produce
    self-consistent output (this used to be backed by a shared
    module-level id counter in scripts/bench/matpower_to_pgm.py; the
    packaged version uses a fresh counter per call instead)."""
    m_path = tmp_path / "test_case.m"
    m_path.write_text(CASE_M)
    out_path_1 = tmp_path / "out1.json"
    out_path_2 = tmp_path / "out2.json"

    convert(m_path, out_path_1)
    convert(m_path, out_path_2)

    data1 = json.loads(out_path_1.read_text())["data"]
    data2 = json.loads(out_path_2.read_text())["data"]
    assert data1["source"][0]["id"] == data2["source"][0]["id"]


# The native reader, no PGM conversion.

CASE14 = Path(__file__).resolve().parents[2] / "tests/data/benchmark-grids/matpower/case14.m"
CASE33BW = CASE14.with_name("case33bw.m")

needs_case14 = pytest.mark.skipif(not CASE14.exists(), reason="benchmark-grids submodule not checked out")


@needs_case14
def test_the_case_setpoints_are_held():
    found = gridoxide.Model.load(CASE14).power_flow(init="flat", tol=1e-8)
    assert list(found.v_pu) == [f"bus {n}" for n in range(1, 15)]
    vm = {int(node.split()[1]): v for node, v in found.v_pu.items()}
    va = {int(node.split()[1]): a for node, a in found.angle.items()}
    # The generators' Vg, which case14's Vm column happens to round to.
    for bus, vg in {1: 1.06, 2: 1.045, 3: 1.01, 6: 1.07, 8: 1.09}.items():
        assert vm[bus] == pytest.approx(vg, abs=1e-12)
    assert va[1] == 0.0
    # MATPOWER's runpf answer for bus 14.
    assert vm[14] == pytest.approx(1.0355, abs=1e-4)


@needs_case14
def test_a_batch_starts_from_the_solved_base_case():
    """`start="base"` starts every scenario from the model's power flow: the
    voltages the linear start reaches, and no Newton step for a scenario
    that is the base case itself."""
    model = gridoxide.Model.load(CASE14)
    scenarios = [
        {"loads": {id: (l.p * f, l.q * f) for id, l in model.loads.items()}}
        for f in (0.6, 0.8, 1.0)
    ]
    linear = model.power_flows(scenarios, threads=2, tol=1e-10)
    from_base = model.power_flows(scenarios, threads=2, start="base", tol=1e-10)
    assert from_base.status == ["converged"] * 3
    for a, b in [(linear.v_pu, from_base.v_pu), (linear.angle, from_base.angle)]:
        assert memoryview(b).tolist() == pytest.approx(memoryview(a).tolist(), abs=1e-8)
    assert from_base.iterations[2] == 1   # one mismatch evaluation, no step
    with pytest.raises(ValueError, match="unknown start"):
        model.power_flows(scenarios, start="last")


@needs_case14
def test_the_base_case_of_a_batch_starts_where_init_says():
    """`init` is `power_flow`'s: with every limit on the iterations, the base
    case of a batch converges where that power flow does, and the scenarios
    start from the same solution."""
    model = gridoxide.Model.load(CASE14.with_name("case1354pegase.m"))
    needed = {}
    for init in ("flat", "linear_impedance", "dc"):
        needed[init] = model.power_flow(init=init, tol=1e-8).iterations
        for max_iter in range(1, needed[init] + 1):
            try:
                model.power_flow(init=init, tol=1e-8, max_iter=max_iter)
            except RuntimeError:
                with pytest.raises(ValueError, match="does not converge"):
                    model.power_flows([{}], start="base", init=init, tol=1e-8, max_iter=max_iter)
            else:
                found = model.power_flows([{}], start="base", init=init, tol=1e-8, max_iter=max_iter)
                assert found.status == ["converged"] and found.iterations == [1]
    assert needed["flat"] != needed["linear_impedance"]   # or the limits above tell nothing

    default, linear, flat = (
        memoryview(model.power_flows([{}], start="base", tol=1e-10, **init).v_pu).tolist()
        for init in ({}, {"init": "linear_impedance"}, {"init": "flat"})
    )
    assert default == linear
    assert flat != linear and flat == pytest.approx(linear, abs=1e-9)
    with pytest.raises(ValueError, match="unknown init"):
        model.power_flows([{}], start="base", init="last")
    with pytest.raises(ValueError, match="only start='base'"):
        model.power_flows([{}], init="flat")


@needs_case14
def test_an_outage_is_named_after_its_row():
    """Every branch in service is named after its row of `mpc.branch`, so an N-1 sweep by row
    reaches the right branch."""
    model = gridoxide.Model.load(CASE14)
    branches = model.dc_power_flow().branches
    assert sorted(int(i.split()[-1]) for i in branches) == list(range(1, 21))
    # Row 1 (buses 1-2) is a plain line, row 8 (buses 4-7) a transformer;
    # neither outage islands a bus.
    found = model.power_flows([{"out": ["branch 1"]}, {"out": ["branch 8"]}], start="base", tol=1e-10)
    assert found.status == ["converged", "converged"]
    base = model.power_flow(tol=1e-10)
    first = dict(zip(found.nodes, memoryview(found.v_pu).tolist()))
    assert first != pytest.approx(base.v_pu, abs=1e-6)


@needs_case14
def test_dc_counts_shunt_conductance_as_load(tmp_path):
    """MATPOWER's DC model (`rundcpf`) takes a bus's shunt conductance as a
    constant load at 1 p.u., and so does every DC solve here. DC is
    lossless, so the slack picks up exactly the added conductance."""
    text = CASE14.read_text()
    # Bus 9's row: Gs is the fifth column, 0 in case14.
    row = next(line for line in text.splitlines() if line.split()[:2] == ["9", "1"])
    cols = row.split()
    cols[4] = "5.0"
    path = tmp_path / "case14_gs.m"
    path.write_text(text.replace(row, "\t" + "\t".join(cols)))

    def pickup(p):
        return sum(gridoxide.Model.load(p).dc_power_flow().slack_pickup)

    assert pickup(path) - pickup(CASE14) == pytest.approx(5.0, abs=1e-9)


@needs_case14
def test_refuses_a_case_that_edits_its_matrices():
    with pytest.raises(ValueError, match="modified by MATLAB code"):
        gridoxide.Model.load(CASE33BW)


def test_reads_a_written_case(tmp_path):
    path = tmp_path / "test_case.m"
    path.write_text(CASE_M.replace("mpc.branch", "mpc.gen = [\n\t1\t0\t0\t0\t0\t1.0\t1\t1;\n];\nmpc.branch"))
    found = gridoxide.Model.load(path).power_flow()
    assert list(found.v_pu) == ["bus 1", "bus 2"]
    assert found.v_pu["bus 2"] < 1.0


THREE_BUS_M = """
function mpc = three_bus
mpc.version = '2';
mpc.baseMVA = 100;
mpc.bus = [
\t1\t3\t0\t0\t0\t0\t1\t1.02\t0\t110\t1\t1.1\t0.9;
\t2\t1\t60\t20\t0\t10\t1\t1.0\t0\t110\t1\t1.1\t0.9;
\t3\t2\t30\t10\t0\t0\t1\t1.0\t0\t110\t1\t1.1\t0.9;
];
mpc.gen = [
\t1\t0\t0\t300\t-300\t1.02\t100\t1\t250\t10;
\t3\t40\t0\t300\t-300\t1.01\t100\t1\t250\t10;
];
mpc.branch = [
\t1\t2\t0.01\t0.08\t0.02\t250\t250\t250\t0\t0\t1\t-360\t360;
\t2\t3\t0.02\t0.10\t0.01\t250\t250\t250\t0.98\t2.0\t1\t-360\t360;
];
"""


def test_state_estimation_reads_the_case_directly(tmp_path):
    """|V|, injections and both end flows taken at the power-flow state with
    MATPOWER's formulas determine that state; the estimate recovers it."""
    path = tmp_path / "three_bus.m"
    path.write_text(THREE_BUS_M)
    pf = gridoxide.Model.load(path).power_flow(tol=1e-12)
    vm = list(pf.v_pu.values())
    va = [math.radians(a) for a in pf.angle.values()]
    v = [cmath.rect(m, a) for m, a in zip(vm, va)]

    base = 100.0
    branches = [(0, 1, 0.01, 0.08, 0.02, 1.0, 0.0), (1, 2, 0.02, 0.10, 0.01, 0.98, 2.0)]
    current = [0j, 1j * 0.10 * v[1], 0j]  # bus 2's shunt, Bs = 10 MVAr
    measurements = []
    for row, (f, t, r, x, b, ratio, shift) in enumerate(branches):
        ys = 1 / complex(r, x)
        tap = cmath.rect(ratio, math.radians(shift))
        ytt = ys + 0.5j * b
        i_from = ytt / ratio**2 * v[f] - ys / tap.conjugate() * v[t]
        i_to = -ys / tap * v[f] + ytt * v[t]
        current[f] += i_from
        current[t] += i_to
        for end, s in (("from", v[f] * i_from.conjugate()), ("to", v[t] * i_to.conjugate())):
            for kind, value in ((f"p_{end}", s.real), (f"q_{end}", s.imag)):
                measurements.append({"kind": kind, "branch_row": row, "value": value * base, "sigma": 0.01})
    for i in range(3):
        s = v[i] * current[i].conjugate()
        for kind, value in (("vm", abs(v[i])), ("p_inj", s.real * base), ("q_inj", s.imag * base)):
            measurements.append({"kind": kind, "bus": i + 1, "value": value, "sigma": 0.01})

    meters = tmp_path / "meters.json"
    meters.write_text(json.dumps({"measurements": measurements}))
    se = gridoxide.Model.load(path, measurements=meters).state_estimation()
    assert se.objective == pytest.approx(0.0, abs=1e-12)
    assert se.unused == {}
    assert list(se.v_pu) == ["bus 1", "bus 2", "bus 3"]
    assert list(se.v_pu.values()) == pytest.approx(vm, abs=1e-8)
    angles = [math.radians(a) for a in se.angle.values()]
    shift = angles[0] - va[0]
    assert [a - shift for a in angles] == pytest.approx(va, abs=1e-8)


def test_state_estimation_refuses_what_the_case_does_not_have(tmp_path):
    path = tmp_path / "three_bus.m"
    path.write_text(THREE_BUS_M)
    meters = tmp_path / "meters.json"
    for place, why in (
        ({"kind": "vm", "bus": 9}, "no bus 9"),
        ({"kind": "p_from", "branch_row": 5}, "mpc.branch has 2 rows"),
        ({"kind": "va", "bus": 1}, "va"),
    ):
        meters.write_text(json.dumps({"measurements": [{**place, "value": 1.0, "sigma": 0.01}]}))
        with pytest.raises(ValueError, match=why):
            gridoxide.Model.load(path, measurements=meters)


@needs_case14
def test_the_arrays_are_the_equations_the_power_flow_solves():
    """The admittance matrix and injections of `Model.arrays()`, at the
    voltages `power_flow` finds, balance at every bus where they are given:
    P where a bus holds its voltage, P and Q where it does not."""
    np = pytest.importorskip("numpy")
    model = gridoxide.Model.load(CASE14)
    arrays = model.arrays()
    n = arrays.n_buses
    assert len(arrays.bus_ids) == len(arrays.kv) == n
    assert arrays.branch_ids == model.dc_power_flow().branches
    assert arrays.zip_term_counts() == [0] * n

    rows, cols, g, b = arrays.ybus()
    y = np.zeros((n, n), dtype=complex)
    y[rows, cols] = np.array(g) + 1j * np.array(b)
    kind, p, q = (np.array(x) for x in arrays.bus_spec())

    found = model.power_flow(tol=1e-10)
    v = np.zeros(n, dtype=complex)
    for node, pu in found.v_pu.items():
        bus = arrays.bus_of(node)
        v[bus] = pu * model.nodes[node].kv / arrays.kv[bus] * np.exp(1j * np.deg2rad(found.angle[node]))
    s = v * np.conj(y @ v)
    assert np.abs(s.real - p)[kind != 0].max() < 1e-8
    assert np.abs(s.imag - q)[kind == 2].max() < 1e-8

    vm, va = arrays.initial_guess()
    assert len(vm) == len(va) == n
    with pytest.raises(KeyError):
        arrays.bus_of("nothing")
