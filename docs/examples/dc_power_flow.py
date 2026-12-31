import gridoxide

m = gridoxide.Model.load("case14.m")

# ANCHOR: factors
dc = m.dc_power_flow()                 # approximation="ignore_g" for b = x/(r²+x²)
dc.branches, dc.flows                  # MW into each branch at its `from` end
dc.nodes, dc.angles                    # degrees, for the nodes with supply
dc.ptdf_column("bus 7")                # per branch, what one MW more at the node adds
dc.ptdf_row("branch 3")                # per node, the same for one branch, in one solve
dc.lodf_column("branch 3")             # per branch, its share of branch 3's flow if that goes out
dc.outage_flows(["branch 3", "branch 5"])  # the flows after both go out together
dc.separates("branch 3")               # whether its outage cuts the grid apart
dc.flow_changes({"bus 7": 10, "bus 9": -10})
angles, flows, solved = dc.contingencies(dc.branches)  # each out on its own, in parallel
# ANCHOR_END: factors

assert not dc.separates("branch 3")
assert len(solved) == len(dc.branches) == len(dc.lodf_column("branch 3"))
