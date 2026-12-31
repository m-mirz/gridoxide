# ANCHOR: factors
import gridoxide

s = gridoxide.AcSensitivityModel("grid.json")

col = s.column(active_injection=2)   # bus 2 ramps — what responds?
row = s.row(branch=8)                # branch 8 is loaded — what moves it?

# Which tap has the most leverage on branch 8?
best = max(range(s.n_branches), key=lambda b: abs(row.d_transformer_ratio[b]))
# ANCHOR_END: factors

assert len(col.d_branch_active) == s.n_branches
assert row.d_transformer_ratio[best] != 0
