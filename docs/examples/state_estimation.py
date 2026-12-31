# ANCHOR: estimate
import gridoxide

m = gridoxide.Model.load("measured.json")
r = m.state_estimation()
print(r.v_pu)                # by node
print(r.lines)               # what flows in at each end, MW and MVAr
print(r.chi_squared)         # value, degrees of freedom, p-value
print(r.suspects())          # the values that fit worst
print(r.unused)              # the measurements without influence, and why
print(m.observability().undetermined)
# ANCHOR_END: estimate

# ANCHOR: linear
m.state_estimation(method="iterative_linear")
# ANCHOR_END: linear

count = len(m.measurements)

# ANCHOR: add
m.measurements.add("U 1", at={"node": "1"}, voltage=10.7, sigma=0.1)
m.measurements.add("S 1", at={"branch": {"id": "4", "end": 0}}, p=1.2, q=0.3, sigma=0.05)
# ANCHOR_END: add

assert len(m.measurements) == count + 2
assert m.state_estimation().v_pu
