# ANCHOR: cgmes
import gridoxide

model = gridoxide.Model.load("SmallGrid-Merged")   # a folder of CGMES profiles
result = model.power_flow()
print(result.v_pu)    # node id to voltage, per unit
print(result.angle)   # node id to angle, degrees
# ANCHOR_END: cgmes

assert result.v_pu

# ANCHOR: iidm
m = gridoxide.Model.load("TestCase12Nodes.xiidm")
m.power_flow()
# ANCHOR_END: iidm

# ANCHOR: ucte
m = gridoxide.Model.load("TestCase12Nodes.uct")
m.power_flow().v_pu["BBE1AA1"]
# ANCHOR_END: ucte

# ANCHOR: psse
m = gridoxide.Model.load("grid.raw")
m.power_flow().v_pu
# ANCHOR_END: psse

# ANCHOR: names
by_name = {node.name: id for id, node in m.nodes.items()}
# ANCHOR_END: names

assert {"ONE", "TWO"} <= set(by_name)
