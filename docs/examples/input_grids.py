# ANCHOR: generate
from gridoxide.generate_grid import generate

generate(target_nodes=2200, seed=42, out_path="generated.json")  # ~2,600 nodes
# ANCHOR_END: generate

# ANCHOR: convert
from gridoxide.matpower import convert

convert("case14.m", "case14.json")
# ANCHOR_END: convert

import gridoxide

assert len(gridoxide.Model.load("generated.json").nodes) > 2200
assert len(gridoxide.Model.load("case14.json").nodes) == 14
