import numpy

import gridoxide

m = gridoxide.Model.load("case14.m")

# ANCHOR: scenarios
found = m.power_flows([{"out": [b]} for b in m.dc_power_flow().branches])   # AC N-1
found = m.power_flows(
    [{"loads": {"load 3": (30 * f, 10 * f)}} for f in (0.8, 0.9, 1.1)],
    start="base",                       # from the solved model, for changes around it
)
found.status            # per scenario: "converged", "max_iterations" or "singular"
found.nodes             # the nodes with supply, the columns of each row
v = numpy.frombuffer(found.v_pu).reshape(len(found), -1)   # and found.angle, degrees
# ANCHOR_END: scenarios

assert list(found.status) == ["converged"] * 3
assert v.shape == (3, len(found.nodes))

load_ids = ["load 3", "load 4"]
p = numpy.array([[80.0, 40.0], [90.0, 50.0]])
q = p / 4
generator_ids = ["gen 2"]
output = numpy.array([[40.0], [50.0]])

# ANCHOR: arrays
found = m.power_flows(
    {"loads": (load_ids, p, q), "generators": (generator_ids, output)},   # MW, MVAr
    start="base",
)
# ANCHOR_END: arrays

assert list(found.status) == ["converged"] * 2
