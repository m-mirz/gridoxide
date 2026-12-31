# needs: gpu
import gridoxide

scenarios = [{"loads": {"load 1": (10.0 * f, 0.0)}} for f in (0.8, 0.9, 1.0)]

# ANCHOR: batch
model = gridoxide.Model.load("case9241pegase.m")
gpu = gridoxide.GpuBatchSolver(model, capacity=1024)  # keeps its analysis for every later call
found = gpu.solve_sweep(scenarios)                    # as model.power_flows gives
outages = gpu.solve_contingencies([[b] for b in model.dc_power_flow().branches])
# ANCHOR_END: batch

assert len(found) == len(scenarios)
