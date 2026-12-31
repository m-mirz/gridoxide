import gridoxide

m = gridoxide.Model()
for node in "abc":
    m.nodes.add(node, kv=110)
m.external_grids.add("grid", node="a", voltage=110)
m.lines.add("line 3", **{"from": "a"}, to="b", r=0.5, x=12)
m.lines.add("line 4", **{"from": "a"}, to="b", r=0.5, x=12)
m.lines.add("line 5", **{"from": "b"}, to="c", r=0.5, x=12)
m.loads.add("load", node="b", p=40, q=10)
m.generators.add("g", node="c", p=60, voltage=111)

# ANCHOR: fault
m.generators["g"].dynamics = {
    "kind": "synchronous_machine",
    "machine": {"model": "gen_cls", "h": 4, "d": 10, "ra": 0, "xdp": 0.3, "mbase": 80},
    "avr": {"model": "sexs", "k": 200, "ta": 0.1, "tb": 1, "te": 0.05},
}

r = m.simulate([
    {"t": 1.0, "kind": "fault", "node": "b"},                   # with r and x in ohm, if wanted
    {"t": 1.1, "kind": "clear_fault", "node": "b"},
    {"t": 1.1, "kind": "branch_trip", "branch": "line 4"},
], stop=10)
r.time, r.series("g.omega"), r.series("b.vmag")                 # s, and per unit
# ANCHOR_END: fault

assert r.completed() and r.events_applied == 3
assert min(r.series("b.vmag")) < 1e-3
