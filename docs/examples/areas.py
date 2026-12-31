import gridoxide

m = gridoxide.Model()
for node in ("n1", "n2"):
    m.nodes.add(node, kv=110)
m.nodes["n1"].reference = 0
m.lines.add("tie", **{"from": "n1"}, to="n2", r=1, x=8)
m.generators.add("g1", node="n1", p=20, voltage=110)
m.generators.add("g2", node="n2", p=30, voltage=110)
m.loads.add("load", node="n1", p=50)

# ANCHOR: areas
m.areas.add("west")
m.areas.add("east", export=20)
m.nodes["n1"].area = "west"
m.nodes["n2"].area = "east"

m.power_flow().areas                        # {"west": -29.9, "east": 30.0}: what they do export
result = m.power_flow(control_areas=True)   # moves the generators until each has its export
# ANCHOR_END: areas

before = m.power_flow().areas
assert (round(before["west"], 1), round(before["east"], 1)) == (-29.9, 30.0), before
assert abs(result.areas["east"] - 20) < 2e-3
