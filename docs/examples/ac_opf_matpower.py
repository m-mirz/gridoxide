# needs: opf-ipopt
import gridoxide

# ANCHOR: model
model = gridoxide.OptimalPowerFlowModel.from_matpower(
    "pglib_opf_case118_ieee.m", solver="ipopt", tol=1e-6, max_iter=200)
model.solve()                # or solve(init="flat"): generators at mid-range
print(model.objective, model.iterations, model.violation)
for row, p_mw, q_mvar in model.dispatch():   # row in mpc.gen, 0-based
    print(row, p_mw, q_mvar)
voltages = {bus: model.voltage_mag()[i] for bus, i in model.nodes()}
# ANCHOR_END: model

assert len(voltages) == 118
