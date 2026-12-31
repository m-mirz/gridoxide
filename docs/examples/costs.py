import gridoxide

m = gridoxide.Model.load("case14.m")
g = m.generators["gen 1"]

# ANCHOR: costs
g.cost = {"model": "polynomial", "coefficients": [0, 20, 0.01]}      # 20 p + 0.01 p²
g.cost = {"model": "piecewise_linear", "points": [[0, 0], [50, 900], [100, 2100]]}
# ANCHOR_END: costs

g.cost = {"model": "piecewise_linear", "points": [[0, 0], [100, 2000], [400, 14000]]}
assert m.optimal_power_flow().cost > 0
