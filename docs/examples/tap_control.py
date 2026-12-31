import gridoxide

m = gridoxide.Model.load("case14.m")
m.nodes.add("b", kv=20)
m.loads.add("town", node="b", p=10, q=4)
m.transformers.add(
    "t", **{"from": "bus 4"}, to="b", rated_kv=(m.nodes["bus 4"].kv, 20), r=0, x=0.05,
    tap={"winding": 0, "position": 0, "low": -9, "high": 9, "neutral": 0,
         "step_kv": 0.01 * m.nodes["bus 4"].kv},
)
t = m.transformers["t"]

# ANCHOR: voltage
t.tap = {**t.tap, "control": {"holds": "voltage", "node": "b", "target": 21.0, "deadband": 0.3}}

result = m.power_flow(control_taps=True)
result.taps     # [{"transformer": "t", "winding": 0, "before": 0, "position": ..., "outcome": ...}]
# ANCHOR_END: voltage

(moved,) = result.taps
assert moved["transformer"] == "t" and moved["position"] != 0
assert moved["outcome"] == "in_deadband"
assert abs(result.v_kv["b"] - 21.0) <= 0.15

# ANCHOR: power
t.tap = {**t.tap, "control": {"holds": "active_power", "branch": "branch 4", "end": 0,
                              "target": 100, "deadband": 10}}
# ANCHOR_END: power

assert t.tap["control"]["holds"] == "active_power"
