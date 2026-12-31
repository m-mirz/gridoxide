# ANCHOR: dispatch
import gridoxide

r = gridoxide.ac_opf("grid.json")

print(f"{r.objective:.2f} $/h in {r.iterations} iterations")
print(f"largest violation: {r.violation:.2e} pu")   # read this with the objective
print(f"voltage range: {min(r.magnitudes):.4f} - {max(r.magnitudes):.4f} pu")

for index, p, q in zip(r.generator_index, r.p_gen, r.q_gen):
    print(f"generator {index}: {p:8.2f} MW  {q:8.2f} MVAr")
# ANCHOR_END: dispatch

assert r.objective > 0 and r.violation < 1e-6
