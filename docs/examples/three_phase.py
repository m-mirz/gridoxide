import gridoxide

m = gridoxide.Model()
for node in ("1", "2"):
    m.nodes.add(node, kv=10)
m.external_grids.add("grid", node="1", voltage=10)
m.lines.add("3", **{"from": "1"}, to="2", r=0.5, x=0.4, zero={"r": 2, "x": 1.2})
m.loads.add("4", node="2", p=1, q=0.2)

# ANCHOR: phases
m.loads["4"].p = 0.9                            # 0.3 MW in each phase
m.loads["4"].p = [0.5, 0.2, 0.2]
m.power_flow()                                  # balanced
m.power_flow(three_phase=True)                  # a tuple per value
# ANCHOR_END: phases

a, b, c = m.power_flow(three_phase=True).v_pu["2"]
assert a < min(b, c)
