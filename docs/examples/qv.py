import gridoxide

m = gridoxide.Model.load("case14.m")

# ANCHOR: curve
curve = m.qv_curve("bus 14", v_min=0.2)
curve.status            # "nose_found", or "nose_not_reached" where the margin is a lower bound
curve.nose["margin"]    # MVAr
curve.voltage, curve.q  # the curve, from the highest voltage down
# ANCHOR_END: curve

assert curve.status == "nose_found"
assert curve.nose["margin"] > 0
assert curve.voltage == sorted(curve.voltage, reverse=True)
