"""Smoke tests for the `gridoxide` Python extension module (src/python.rs).
Build it first: `maturin develop -m crates/gridoxide/Cargo.toml --release --features python` (from the
repo root; no `klu` needed — these tests only exercise `scalar`/`block`,
which every build has).

Uses `testdata/pgm/powerflow/symmetric/line/input.json`, one of this
project's own committed PGM test fixtures (same one the Rust integration
tests solve), with its known-correct converged voltages from the
neighboring `sym_output.json` — so this is a real correctness check, not
just an import/smoke check.
"""
import json
from pathlib import Path

import pytest

import gridoxide

FIXTURE_DIR = Path(__file__).resolve().parents[4] / "testdata/pgm/powerflow/symmetric/line"
INPUT_JSON = FIXTURE_DIR / "input.json"

# Expected u_pu per node id, from sym_output.json.
EXPECTED_U_PU = {"1": 1.0000134893760249, "2": 1.000207096167134, "5": 1.0002750640565956}


def by_node(found, row=0):
    n = len(found.nodes)
    return dict(zip(found.nodes, memoryview(found.v_pu).tolist()[row * n:(row + 1) * n]))


@pytest.mark.parametrize("backend", ["scalar", "block"])
def test_solve_matches_reference_output(backend):
    model = gridoxide.Model.load(INPUT_JSON)
    # The 3 nodes of the document, and the voltage behind the source's impedance.
    assert model.arrays().n_buses == 4
    found = model.power_flows([{}], backend=backend)
    assert by_node(found) == pytest.approx(EXPECTED_U_PU, abs=1e-5)
    assert model.power_flow().v_pu == pytest.approx(EXPECTED_U_PU, abs=1e-5)


def test_a_kept_solver_gives_the_same_answer():
    """The model keeps the batch's worker and its symbolic factorization
    between calls; that must not change the answer, to the bit."""
    model = gridoxide.Model.load(INPUT_JSON)
    first = by_node(model.power_flows([{}], backend="scalar"))
    assert by_node(model.power_flows([{}], backend="scalar")) == first


def test_an_external_grid_without_an_impedance_has_no_bus_of_its_own():
    """It holds its node at its voltage, and a very stiff one tends to it."""
    m = gridoxide.Model.load(INPUT_JSON)
    for grid in m.external_grids.values():
        grid.short_circuit_mva = 1e5
    stiff_buses, stiff = m.arrays().n_buses, m.power_flow(tol=1e-10)
    for grid in m.external_grids.values():
        grid.short_circuit_mva = None
    ideal_buses, ideal = m.arrays().n_buses, m.power_flow(tol=1e-10)
    assert ideal_buses == len(m.nodes) == stiff_buses - len(m.external_grids)
    assert ideal.v_pu == pytest.approx(stiff.v_pu, abs=1e-5)
    assert ideal.angle == pytest.approx(stiff.angle, abs=1e-3)


def test_missing_file_raises():
    with pytest.raises(ValueError, match="does/not/exist"):
        gridoxide.Model.load("/nonexistent/path/does/not/exist.json")


def test_invalid_json_raises(tmp_path):
    path = tmp_path / "input.json"
    path.write_text("no JSON")
    with pytest.raises(ValueError, match="not a power-grid-model input"):
        gridoxide.Model.load(path)


def test_block_backend_matches_scalar_on_pv_bus(tmp_path):
    """JacobianBackend::Block handles PV buses by replacing their (absent)
    Q-mismatch row with a dummy `ΔVmag = 0` equation rather than reducing
    the system's dimension like Scalar does (crates/gridoxide-core/src/powerflow/solver.rs's
    `build_jacobian_blocks`); the two formulations must converge to the
    same solution. The Rust-side equivalent is
    tests/block_jacobian_test.rs::block_backend_matches_scalar_backend_with_pv_bus
    — this checks the same property through the Python bindings. A real PV
    bus needs a sym_gen with a voltage_regulator pointing at it (PGM's
    actual PV mechanism — see src/pgm/mod.rs's PgmVoltageRegulator)."""
    data = json.loads(INPUT_JSON.read_text())
    data["data"]["sym_gen"] = [
        {"id": 20, "node": 2, "status": 1, "type": 0, "p_specified": 0.0, "q_specified": 0.0}
    ]
    data["data"]["voltage_regulator"] = [
        {"id": 21, "regulated_object": 20, "status": 1, "u_ref": 1.0}
    ]
    pv_input = tmp_path / "pv_input.json"
    pv_input.write_text(json.dumps(data))

    model = gridoxide.Model.load(pv_input)
    scalar, block = (model.power_flows([{}], backend=b) for b in ("scalar", "block"))

    # Node 2 is the regulated (PV) one: its magnitude pinned to the
    # regulator's u_ref is what makes it one at all, so assert it before
    # comparing the two backends.
    assert by_node(scalar)["2"] == pytest.approx(1.0, abs=1e-12)
    assert memoryview(block.v_pu).tolist() == pytest.approx(memoryview(scalar.v_pu).tolist(), abs=1e-9)
    assert memoryview(block.angle).tolist() == pytest.approx(memoryview(scalar.angle).tolist(), abs=1e-7)


# A fixture a flat start cannot solve inside the default 20 iterations while
# both warm starts can (tests/power_flow_methods_test.rs,
# both_warm_starts_rescue_a_case_flat_start_cannot_solve), so each `init`
# visibly reaches the solver rather than being accepted and ignored.
DISTRIBUTION_CASE = INPUT_JSON.parent.parent / "distribution-case" / "input.json"


def test_init_picks_the_starting_point():
    model = gridoxide.Model.load(DISTRIBUTION_CASE)
    with pytest.raises(RuntimeError, match="converge"):
        model.power_flow(init="flat")
    default = model.power_flow().v_pu
    assert model.power_flow(init="dc").v_pu == pytest.approx(default, abs=1e-6)
    assert model.power_flow(init="linear_impedance").v_pu == default


def test_flat_start_solves_what_it_can():
    model = gridoxide.Model.load(INPUT_JSON)
    assert model.power_flow(init="flat").v_pu == pytest.approx(EXPECTED_U_PU, abs=1e-5)


def test_unknown_init_raises():
    with pytest.raises(ValueError, match="unknown init"):
        gridoxide.Model.load(INPUT_JSON).power_flow(init="warm")
