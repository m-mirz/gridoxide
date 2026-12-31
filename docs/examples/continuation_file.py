# ANCHOR: curve
import gridoxide

curve = gridoxide.continuation("grid.json", enforce_q_limits=True)
print(curve.lambda_max, curve.critical_kind, curve.margin_mw)
for event in curve.events:
    print(f"bus {event.bus} hit q_{event.limit} at lambda {event.lambda_:.6f}")
# ANCHOR_END: curve

assert curve.lambda_max > 0 and curve.events
