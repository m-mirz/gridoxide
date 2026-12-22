"""`gridoxide.Model`: load once, change, and analyse again."""

import json
import shutil
from pathlib import Path

import pytest

import gridoxide

PGM = Path(__file__).parents[2] / "tests/data/pgm/powerflow"

# A MATPOWER case of three buses: two generators with costs, one line with a rating.
CASE = """function mpc = three
mpc.version = '2';
mpc.baseMVA = 100;
mpc.bus = [
  1 3 0  0  0 0 1 1 0 110 1 1.1 0.9;
  2 2 0  0  0 0 1 1 0 110 1 1.1 0.9;
  3 1 90 30 0 5 1 1 0 110 1 1.1 0.9;
];
mpc.gen = [
  1 0  0 80 -80 1.02 100 1 200 0;
  2 40 0 60 -60 1.01 100 1 100 0;
];
mpc.branch = [
  1 2 0.01 0.08 0.02 0  0 0 0 0 1 -360 360;
  2 3 0.02 0.10 0.02 60 0 0 0 0 1 -360 360;
  1 3 0.02 0.12 0.02 0  0 0 0 0 1 -360 360;
];
mpc.gencost = [
  2 0 0 3 0.01 20 0;
  2 0 0 3 0.02 10 0;
];
"""


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "three.m"
    path.write_text(CASE)
    return gridoxide.Model.load(path)


def test_a_change_is_in_the_next_power_flow(model):
    before = model.power_flow()
    assert before.v_pu["bus 1"] == pytest.approx(1.02)
    assert before.v_kv["bus 1"] == pytest.approx(1.02 * 110)

    model.loads["load 3"].p = 150
    after = model.power_flow()
    assert after.v_pu["bus 3"] < before.v_pu["bus 3"]
    # The generator at the reference covers it, and what more is lost.
    assert after.generators["gen 1"][0] - before.generators["gen 1"][0] > 60
    assert after.generators["gen 2"][0] == pytest.approx(40)


def test_a_copy_is_a_model_of_its_own(model):
    variant = model.copy()
    variant.lines["branch 2"].in_service = False
    assert model.lines["branch 2"].in_service is True
    assert variant.power_flow().lines["branch 2"] == ((0.0, 0.0), (0.0, 0.0))
    assert model.power_flow().lines["branch 2"][0][0] > 10


def test_equipment_is_added_and_removed(model):
    with pytest.raises(ValueError, match="missing field `node`"):
        model.loads.add("new", p=10)
    load = model.loads.add("new", node="bus 2", p=10, q=2)
    assert load.id == "new" and load.q == 2
    with pytest.raises(ValueError, match="there is one already"):
        model.loads.add("new", node="bus 2")
    assert list(model.loads) == ["load 3", "new"]
    more = model.power_flow().generators["gen 1"][0]
    del model.loads["new"]
    assert "new" not in model.loads
    assert more - model.power_flow().generators["gen 1"][0] == pytest.approx(10, abs=0.5)
    with pytest.raises(RuntimeError, match="no longer in the model"):
        load.p


def test_what_is_wrong_is_said(model):
    load = model.loads["load 3"]
    with pytest.raises(AttributeError, match='a load has no "power"; it has .*node'):
        load.power = 3
    with pytest.raises(ValueError, match='load "load 3": p'):
        load.p = "much"
    with pytest.raises(ValueError, match="not a value"):
        load.p = float("nan")
    with pytest.raises(KeyError, match="load 4"):
        model.loads["load 4"]
    assert load.p == 90

    load.node = "bus 9"
    with pytest.raises(ValueError, match='load "load 3": there is no node "bus 9"'):
        model.power_flow()


def test_nested_values_cannot_be_changed_in_place(model):
    cost = model.generators["gen 1"].cost
    with pytest.raises(TypeError):
        cost["coefficients"] = [0, 1]
    model.generators["gen 1"].cost = {**cost, "coefficients": [0, 1]}
    assert model.generators["gen 1"].cost["coefficients"] == (0, 1)


def test_the_optimal_power_flow_follows_a_change(model):
    if not hasattr(gridoxide, "ac_opf"):
        with pytest.raises(RuntimeError, match="`opf` feature"):
            model.optimal_power_flow()
        return
    before = model.optimal_power_flow()
    assert sum(p for p, _ in before.generators.values()) > 90
    # The cheap generator is behind this line, and has to give way to the other.
    model.lines["branch 2"].rating_mva = 50
    after = model.optimal_power_flow()
    assert after.cost > before.cost
    assert after.generators["gen 2"][0] < before.generators["gen 2"][0] - 5
    assert max(abs(complex(*end)) for end in after.lines["branch 2"]) < 50.001

    # Without a cost it keeps the 40 MW it has, and without any there is nothing to find.
    model.generators["gen 2"].cost = None
    held = model.optimal_power_flow()
    assert held.generators["gen 2"][0] == pytest.approx(40, abs=1e-3)
    assert [note.ids for note in held.notes if note.kind == "no_cost"] == [["gen 2"]]
    model.generators["gen 1"].cost = None
    with pytest.raises(ValueError, match='costs.*generator "gen 1"'):
        model.optimal_power_flow()


def test_costs_are_read_beside_the_cgmes_files(tmp_path):
    folder = Path(__file__).parents[2] / "tests/data/benchmark-grids/cgmes-dynamics/ieee14"
    if not folder.exists():
        pytest.skip("the benchmark-grids submodule is not there")
    if not hasattr(gridoxide, "ac_opf"):
        pytest.skip("built without the opf feature")
    for file in folder.glob("*.xml"):
        shutil.copy(file, tmp_path)
    try:
        machines = list(gridoxide.Model.load(tmp_path).generators)
    except ValueError as e:
        if "a model is read from" in str(e):
            pytest.skip("built without the cgmes feature")
        raise
    costs = [
        {"machine": id.lstrip("_"), "model": "polynomial", "coefficients": [0, 10 + k]}
        for k, id in enumerate(machines)
    ]
    document = {"format": "gridox", "version": 1, "costs": costs}
    (tmp_path / "costs.gridox.json").write_text(json.dumps(document))
    m = gridoxide.Model.load(tmp_path)
    assert m.generators[machines[1]].cost["coefficients"] == (0, 11)
    assert m.optimal_power_flow().cost > 0

    (tmp_path / "more.gridox.json").write_text(json.dumps(document))
    with pytest.raises(ValueError, match="2 .gridox.json files"):
        gridoxide.Model.load(tmp_path)


def test_phases_are_solved_apart():
    model = gridoxide.Model.load(PGM / "asymmetric/asym_load/input.json")
    loads = [load for load in model.loads.values() if isinstance(load.p, tuple)]
    assert loads
    result = model.power_flow(three_phase=True)
    assert all(len(v) == 3 for v in result.v_pu.values())
    one = model.power_flow()
    assert all(isinstance(v, float) for v in one.v_pu.values())

    loads[0].p = [5 * p for p in loads[0].p]
    assert model.power_flow(three_phase=True).v_pu != result.v_pu
    with pytest.raises(ValueError, match="balanced"):
        model.power_flow(three_phase=True, tol=1e-9)


def test_three_phases_need_the_zero_sequence(model):
    model.generators["gen 1"].voltage = None
    model.generators["gen 2"].voltage = None
    model.external_grids.add("grid", node="bus 1", voltage=112)
    with pytest.raises(ValueError, match='missing for line "branch 1"'):
        model.power_flow(three_phase=True)
    for line in model.lines.values():
        line.zero = {"r": 3 * line.r, "x": 3 * line.x}
    model.shunts["shunt 3"].zero = [0, 0]
    result = model.power_flow(three_phase=True)
    assert result.v_kv["bus 1"] == pytest.approx((112, 112, 112))


def test_a_cgmes_folder_is_a_model():
    folder = Path(__file__).parents[2] / "tests/data/benchmark-grids/cgmes-dynamics/ieee14"
    if not folder.exists():
        pytest.skip("the benchmark-grids submodule is not there")
    try:
        m = gridoxide.Model.load(folder)
    except ValueError as e:
        if "a model is read from" in str(e):
            pytest.skip("built without the cgmes feature")
        raise
    before = m.power_flow()
    name = {load.name: id for id, load in m.loads.items()}
    load = m.loads[next(iter(name.values()))]
    load.in_service = False
    after = m.power_flow()
    assert after.v_pu[load.node] > before.v_pu[load.node]


def test_a_tap_changer_holds_a_voltage(model):
    model.nodes.add("town", kv=20)
    model.loads.add("town", node="town", p=30, q=10)
    tap = {"winding": 0, "position": 0, "low": -9, "high": 9, "neutral": 0, "step_kv": 1.1}
    held = {"holds": "voltage", "node": "town", "target": 20.5, "deadband": 0.3}
    model.transformers.add(
        "t", **{"from": "bus 3"}, to="town", rated_kv=(110, 20), r=0.02, x=1.0,
        tap={**tap, "control": held},
    )
    assert model.power_flow().taps == []
    assert abs(model.power_flow().v_kv["town"] - 20.5) > 0.15

    result = model.power_flow(control_taps=True)
    (moved,) = result.taps
    assert (moved["transformer"], moved["before"], moved["outcome"]) == ("t", 0, "in_deadband")
    assert result.v_kv["town"] == pytest.approx(20.5, abs=0.15)
    assert model.transformers["t"].tap["position"] == 0

    model.transformers["t"].tap = {**tap, "position": moved["position"]}
    assert model.power_flow().v_kv["town"] == pytest.approx(result.v_kv["town"], abs=1e-4)


def test_a_dc_link_is_equipment(model):
    model.nodes.add("island", kv=110)
    model.external_grids.add("grid", node="island", voltage=110)
    for pole, ground in (("a+", None), ("b+", None), ("earth", 0)):
        model.dc_nodes.add(pole, ground=ground)
    model.dc_lines.add("cable", **{"from": "a+"}, to="b+", r=2)
    held = {"holds": "dc_voltage", "target": 200}
    model.converters.add("a", node="bus 3", dc_nodes=["a+", "earth"], control=held)
    power = {"holds": "power", "target": -50}
    model.converters.add("b", node="island", dc_nodes=["b+", "earth"], control=power)

    result = model.power_flow()
    a, b = result.converters["a"], result.converters["b"]
    assert b["p"] == pytest.approx(-50)
    assert a["p"] == pytest.approx(50 + 2 * (a["dc_current"] / 1e3) ** 2)
    assert result.dc_lines["cable"] == pytest.approx(a["dc_current"])
    assert result.dc_voltages["a+"] == pytest.approx(200)
    assert result.external_grids["grid"][0] == pytest.approx(-50)

    model.dc_lines["cable"].in_service = False
    result = model.power_flow()
    assert result.converters["b"]["p"] == 0
    [idle] = [note for note in result.notes if note.kind == "converter_idle"]
    assert "does not run" in str(idle)


def test_areas_hold_their_export(model):
    model.areas.add("west")
    model.areas.add("east", export=20)
    for node in model.nodes.values():
        node.area = "west"
    model.nodes.add("far", kv=110, area="east")
    model.generators.add("far", node="far", p=50, voltage=110)
    model.lines.add("tie", **{"from": "bus 1"}, to="far", r=1, x=8)
    before = model.power_flow()
    assert before.areas["east"] == pytest.approx(50, abs=1e-3)

    after = model.power_flow(control_areas=True)
    assert after.areas["east"] == pytest.approx(20, abs=2e-3)
    assert after.generators["far"][0] == pytest.approx(20, abs=2e-3)
    assert model.generators["far"].p == 50

    model.areas["east"].export = None
    with pytest.raises(ValueError, match='missing for area "west"'):
        model.power_flow(control_areas=True)


def test_ucte_and_iidm_are_read():
    """One network in both formats, where the submodule is there."""
    root = Path(__file__).parents[2] / "tests/data/benchmark-grids/powsybl-open-rao"
    files = [next(root.rglob(f"TestCase12Nodes.{kind}"), None) for kind in ("uct", "xiidm")]
    if None in files:
        pytest.skip("benchmark-grids is not checked out")
    try:
        ucte, iidm = (gridoxide.Model.load(str(path)) for path in files)
    except ValueError as error:
        if "feature" in str(error):
            pytest.skip(str(error))
        raise
    assert ucte.nodes["BBE1AA1"].country == "BE"
    assert ucte.areas["BE"].export is None
    ours, theirs = ucte.power_flow(), iidm.power_flow()
    for end in (0, 1):
        ours_there, theirs_there = (r.lines["BBE1AA1  BBE2AA1  1"][end] for r in (ours, theirs))
        assert ours_there == pytest.approx(theirs_there, abs=1e-6)


def test_each_branch_is_taken_out_in_turn(model):
    for branch in [*model.lines.values(), *model.transformers.values()]:
        branch.rating_mva = None
    line = model.lines["branch 1"]
    flow = max(abs(complex(*end)) for end in model.power_flow().lines["branch 1"])
    line.rating_mva = 1.01 * flow
    found = model.security_analysis(sharing="reference")
    branches = len(model.lines) + len(model.transformers)
    assert found.solved + len(found.stalled) == branches and found.absent == []
    assert found.violations, "some outage loads it more"
    for v in found.violations:
        assert (v["branch"], v["kind"], v["limit"]) == ("branch 1", "power", line.rating_mva)
        assert v["contingency"] not in (None, "branch 1")
        assert v["percent"] == pytest.approx(100 * abs(complex(v["p"], v["q"])) / line.rating_mva)

    # The worst is the power flow of that outage.
    worst = found.worst_flows["branch 1", 0]
    out = worst["contingency"]
    after = model.copy()
    (after.lines if out in after.lines else after.transformers)[out].in_service = False
    assert after.power_flow().lines["branch 1"][0] == pytest.approx((worst["p"], worst["q"]), abs=1e-6)

    two = model.security_analysis({"both": [out, "branch 1"], "elsewhere": ["no such line"]}, sharing="reference")
    assert (two.solved + len(two.stalled), two.absent) == (1, ["elsewhere"])
    with pytest.raises(ValueError, match="list of ids"):
        model.security_analysis({"one": "branch 1"})
    with pytest.raises(ValueError, match="sharing"):
        model.security_analysis(sharing="nonsense")
