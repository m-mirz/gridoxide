import gridoxide

m = gridoxide.Model.load("case14.m")

# ANCHOR: margin
found = m.continuation(enforce_q_limits=True)
found.end               # "fold", "generator_limit", or "stopped" where the margin is a lower bound
found.margin            # MW; found.max_growth is the same as a share of found.load
found.weakest           # the nodes that give way, the fastest first: (node, participation, voltage)
found.growth, found.v_pu["bus 14"]    # the P-V curve of a node
found.at_q_limit        # the generators that stopped holding their voltage, and when
found.power_flow        # the grid at the end
# ANCHOR_END: margin

assert found.end in ("fold", "generator_limit")
assert found.margin > 0
assert len(found.growth) == len(found.v_pu["bus 14"])
assert found.weakest and found.at_q_limit
assert found.power_flow.v_pu["bus 14"] < m.power_flow().v_pu["bus 14"]
