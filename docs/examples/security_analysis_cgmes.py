from pathlib import Path

grid = Path("relicapgrid")
own = grid / "Jotunheim"
profiles = [
    *own.glob("ChangeSet/cimxml/*.xml"),
    *own.glob("Grid/cimxml/*_SV_*.xml"),
    *own.glob("Grid/cimxml/*_TP_*.xml"),
    *(p for p in grid.glob("*/Grid/cimxml/*_EQ_*.xml") if p.parts[1] != "Jotunheim"),
    *grid.glob("boundaryData/Grid/cimxml/*.xml"),
    *grid.glob("commonData/Grid/cimxml/*.xml"),
]
profiles = sorted(set(map(str, profiles)))
co_files = sorted(map(str, grid.glob("*/NetworkCode/cimxml/*_CO*.xml")))

# ANCHOR: sar
import gridoxide

m = gridoxide.Model.load(profiles, buses="reported")
analysis = m.security_analysis(gridoxide.read_contingencies(co_files))
print(analysis.solved, analysis.stalled, analysis.violations[:1])
xml = analysis.to_sar(
    profiles, co_files,
    publisher="https://example.org/operator",
    is_version_of="https://example.org/dataset/security-analysis",
    rights_holder="Example Operator",
    generated_at="2026-01-01T10:30:00Z",
    title="Security analysis",
    description="Each contingency of the CO files",
)
# ANCHOR_END: sar

assert analysis.solved > 0 and "PowerFlowResult" in xml
