import gridoxide

m = gridoxide.Model()
for node in ("1", "2"):
    m.nodes.add(node, kv=110)
    m.external_grids.add(f"grid {node}", node=node, voltage=110)

# ANCHOR: link
m.dc_nodes.add("a+")
m.dc_nodes.add("b+")
m.dc_nodes.add("earth", ground=0)                   # ohm; without it a node has no connection to earth
m.dc_lines.add("cable", **{"from": "a+"}, to="b+", r=2)
m.converters.add("a", node="1", dc_nodes=["a+", "earth"], control={"holds": "dc_voltage", "target": 200})
m.converters.add("b", node="2", dc_nodes=["b+", "earth"], control={"holds": "power", "target": -50})
# ANCHOR_END: link

result = m.power_flow()
assert abs(result.converters["b"]["p"] + 50) < 1e-6
assert result.converters["a"]["p"] > 50
