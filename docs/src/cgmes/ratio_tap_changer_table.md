# RatioTapChanger.RatioTapChangerTable

## Motivation

An ordinary (voltage-magnitude-only, non-phase-shifting) tap changer's simplest CGMES representation is
`RatioTapChanger`'s own `stepVoltageIncrement` — a single percentage, giving a ratio linear in tap step:
\\(\text{ratio} = 1 + (\text{step} - \text{neutralStep}) \cdot \text{stepVoltageIncrement}/100\\). Real
transformers don't always tap this uniformly, though — non-uniform winding turns per step, or step-
dependent leakage reactance, are both real physical effects a single linear coefficient can't capture.
CGMES accommodates this with an *optional* `RatioTapChanger.RatioTapChangerTable` reference: a plain
`RatioTapChanger` may carry this alongside its own `stepVoltageIncrement`, pointing to a table of
`RatioTapChangerTablePoint` rows giving each step's ratio (and optionally r/x/g/b deviation) explicitly,
rather than via the linear formula.

ENTSO-E's Svedala conformance fixture (national-scale substation-area model, 53 `PowerTransformer`s) uses
this extensively: all 11 of its `RatioTapChanger`s reference a table.

## The concepts

### 1. An optional table alongside a formula — not a separate class

This is architecturally different from `PhaseTapChangerTabular`, and the difference drives everything else
on this page. `PhaseTapChangerTabular` is its own distinct CGMES *class*: if its table lookup fails there
is nothing else to fall back on, so a failed lookup is a genuine data error. `RatioTapChangerTable` is
just an optional *reference* that a `RatioTapChanger` may or may not carry — the same object always has
`stepVoltageIncrement` sitting right there.

The consequence is a precedence rule rather than an error path: **try the table, fall back to the formula**
when the reference is absent, the table is empty, or the table is invalid. A missing or unusable table is
a normal, expected condition, not a failure.

### 2. What a table point can override

Each `RatioTapChangerTablePoint` carries `ratio` plus optional `r`, `x`, `g`, `b` deviations (in percent)
for its step — the same `TapChangerTablePoint` shape `PhaseTapChangerTabular`'s own points use. A tool can
therefore honor anywhere from just the ratio up to the full impedance deviation, which is a scope choice
independent of concept 1's precedence rule.

### 3. Full step table vs. current step only

Whether a converter needs to materialize the whole table depends on what it does downstream. A tool that
exports models, or that moves taps during the solve, needs every step. A tool that only ever solves the
snapshot it was handed needs exactly one row — the one matching the SSH `step` — and can look it up
directly.

## Where this fits in gridoxide today

`ratio_tap_table` (`crates/gridoxide/src/cgmes/taps.rs`) looks up the point of one step. It returns `None` where the
table or the point is missing, and the caller falls back to the linear formula, as concept 1 has it. A
missing point of a `PhaseTapChangerTabular` is an error instead. All steps from `lowStep` to `highStep`
are read, so that a control or a remedial action can move the tap.

Of concept 2, `ratio`, `r` and `x` are read; `g` and `b` are not. The deviations are percentages of the
nominal values of "the associated power transformer end or ends". Of two windings the impedance is all at
end 1, wherever the tap changer is, so a table at end 2 changes the impedance of end 1. A table on a
winding of three changes that winding's own.

RealGrid has phase tap changers at end 2 whose tables change the impedance by up to 736%. Its published
state is that of the changed impedance: with it, the angle across those in service is within 0.003° of
the published one, and without it up to 0.14° off.

### Validated against Svedala, whose tables are linear

Solving ENTSO-E's Svedala conformance case end-to-end (191 buses)
converges cleanly in 6 Newton-Raphson iterations, matching 108 published `SvVoltage` values with a mean
absolute error of ~0.53% and a worst case of ~4.35%.

Forcing every `RatioTapChanger` onto its linear fallback barely moves either number, because this
fixture's tables hold ratios that are *exactly* linear: table step 1 gives ratio 0.88, matching
\\(1 + (1-13)\times 1/100 = 0.88\\), and so on through step 25. So Svedala checks that a table is read,
not that a table diverging from the linear formula is applied correctly.

## Tool reference

| Tool | Precedence (§1) | Fields read (§2) | Table scope (§3) |
|---|---|---|---|
| **gridoxide** | table first, linear formula on absent/missing point (`ratio_tap_table` returns `None`) | `ratio`, `r`, `x` | every step |
| powsybl-core | table first, formula on absent/empty/invalid table — `CgmesRatioTapChangerBuilder.addSteps()` dispatches to `addStepsFromTable` or `addStepsFromLowHighIncrement`, with an explicit `isTableValid()` check between | `ratio`, `r`, `x`, `g`, `b` per row | full step table, materialized for export |

Of the tools surveyed, only these two have a CGMES `RatioTapChangerTable` path at all: power-grid-model
and lightsim2grid have no CGMES import, and VeraGrid's and pandapower's CIM importers weren't surveyed for
this specific reference.
