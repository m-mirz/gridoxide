import gridoxide

m = gridoxide.Model.load("case14.m")

# ANCHOR: factors
ac = m.ac_sensitivity()                # takes the options of m.power_flow()
ac.power_flow                          # the power flow the changes are to
ac.taps                                # (transformer, winding): (position, lowest, highest)

# What does a change do? MW and MVAr fed in, and tap changers by positions with taps={...}
change = ac.response(p={"bus 14": 5}, q={"bus 14": 2})
change.v_kv["bus 14"]                  # kV; change.angles are in degrees
change.flows["branch 1", 0]            # (MW, MVAr) more into the branch at its first end
change.losses                          # MW

# What moves a flow, or a voltage?
on = ac.effects_on_flow("branch 1", 0)  # MW; reactive=True for MVAr
on.per_mw["bus 14"], on.per_mvar["bus 14"], on.per_tap
ac.effects_on_voltage("bus 14").per_mvar["bus 13"]     # kV per MVAr
# ANCHOR_END: factors

assert change.v_kv["bus 14"] > 0
assert change.losses < 0
both = 5 * on.per_mw["bus 14"] + 2 * on.per_mvar["bus 14"]
assert abs(change.flows["branch 1", 0][0] - both) < 1e-9
