"""The MATPOWER cases check_matpower_residual.py and check_dc_matpower.py run on.

Mirrors the case list in lightsim2grid's own benchmark:
https://github.com/m-mirz/lightsim2grid/blob/master/benchmarks/benchmark_grid_size.py

`GBnetwork` (2,224 buses) is commented out in lightsim2grid's own list too
and is excluded here for the same reason.

The files are in the `benchmark-grids` submodule
(`testdata/benchmark-grids/matpower/`); its PROVENANCE.md says where they are
from.
"""

CASE_NAMES = [
    "case14",
    "case118",
    "case_illinois200",
    "case300",
    "case1354pegase",
    "case1888rte",
    "case2848rte",
    "case2869pegase",
    "case3120sp",
    "case6495rte",
    "case6515rte",
    "case9241pegase",
]

# MATPOWER's own filename, where it differs from the case name above.
# case_illinois200 is Texas A&M's ACTIVSg200 synthetic grid, bundled in
# MATPOWER under that name instead.
MATPOWER_FILENAMES = {
    "case_illinois200": "case_ACTIVSg200",
}


def matpower_filename(case_name: str) -> str:
    return MATPOWER_FILENAMES.get(case_name, case_name) + ".m"
