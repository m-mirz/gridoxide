import gridoxide

m = gridoxide.Model()
for node in ("1", "4"):
    m.nodes.add(node, kv=10)
m.external_grids.add("grid", node="1", voltage=10, short_circuit_mva=500, r_over_x=0.1, z0_over_z1=1)
m.lines.add("line 4", **{"from": "1"}, to="4", r=0.5, x=0.4, zero={"r": 2, "x": 1.2})
m.generators.add("g", node="4", p=20)
m.loads.add("m", node="4", p=4)

# ANCHOR: infeed
m.generators["g"].infeed = {"kind": "synchronous_machine", "rated_mva": 50, "x": 0.2}
m.loads["m"].infeed = {"kind": "asynchronous_machine", "rated_mva": 5, "locked_rotor_current": 6}
# ANCHOR_END: infeed

# ANCHOR: faults
r = m.short_circuit("4")                    # three-phase, at node 4
f = r.faults[0]
f.ik, f.peak, f.breaking                    # A
r.lines["line 4"]                           # phases a, b, c into it at each end, as complex numbers
r.external_grids, r.generators              # what each feeds in

r = m.short_circuit({"node": "4", "type": "single_phase_to_ground", "phase": "b", "r": 0.1})
abs(r.voltages["4"][1])                     # per unit

m.short_circuit_currents("two_phase")       # A, at every node
m.short_circuit("4", scaling="min")         # the smallest current, which protection has to notice
# ANCHOR_END: faults

assert f.peak > f.ik > f.breaking > 0
assert m.short_circuit("4", scaling="min").faults[0].ik < f.ik
