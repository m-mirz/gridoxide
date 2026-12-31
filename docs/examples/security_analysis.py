import gridoxide

m = gridoxide.Model.load("case14.m")

# ANCHOR: outages
m.lines["branch 4"].rating_a = [600, 600]
m.lines["branch 4"].temporary_a = [[{"amps": 750, "duration": 900}], []]    # 750 A for 15 minutes

a = m.security_analysis()                                 # each branch out in turn
a = m.security_analysis({"both": ["branch 1", "gen 2"]})  # or what goes out together
a.violations        # a dict for each: "contingency", "branch", "end", "percent" of the limit, ...
a.worst_flows       # by (branch, end), the highest flow after any contingency
a.stalled           # the contingencies whose power flow did not converge
# ANCHOR_END: outages

assert a.solved == 1 and not a.stalled
for v in a.violations:
    assert {"contingency", "branch", "end", "percent"} <= v.keys()
