# ANCHOR: change
import gridoxide

m = gridoxide.Model.load("case14.m")
before = m.power_flow()

m.loads["load 9"].p = 50                        # MW
m.lines["branch 1"].in_service = False
after = m.power_flow()
print(after.v_pu["bus 9"] - before.v_pu["bus 9"])

variant = m.copy()                              # changes apart from m
variant.generators["gen 2"].p_max = 60
print(variant.optimal_power_flow().cost)
# ANCHOR_END: change

assert after.v_pu["bus 9"] < before.v_pu["bus 9"]
assert m.generators["gen 2"].p_max == 140

m.loads["load 9"].name = "Load A"

# ANCHOR: names
by_name = {load.name: id for id, load in m.loads.items()}
m.loads[by_name["Load A"]].p = 250
# ANCHOR_END: names

assert m.loads["load 9"].p == 250
