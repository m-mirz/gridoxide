import gridoxide

# ANCHOR: options
model = gridoxide.Model.load("case14.m")
result = model.power_flow(
    enforce_q_limits=True,     # a generator at a reactive limit stops holding its voltage
    control_taps=True,         # tap changers with a `control` move to hold it
    sharing="equal",           # who takes up the imbalance
    init="flat",               # where Newton's method starts
)
result.taps, result.remote, result.notes, result.unsupplied, result.islands, result.q_limited
# ANCHOR_END: options

# ANCHOR: outage
outage = model.copy()
outage.generators["gen 2"].in_service = False
outage.power_flow(enforce_q_limits=True)
# ANCHOR_END: outage

assert model.generators["gen 2"].in_service

# ANCHOR: tolerance
result = gridoxide.Model.load("case118.m").power_flow(tol=1e-8)
result.v_pu["bus 118"]
# ANCHOR_END: tolerance

assert 0.9 < result.v_pu["bus 118"] < 1.1
