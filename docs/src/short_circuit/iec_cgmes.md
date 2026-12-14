# IEC 60909 from a CGMES Model

The calculation the rest of this chapter describes is power-grid-model's: every source behind its
own EMF, scaled by \\(c\\), solved in the phase domain. IEC 60909 itself works differently, and a
CGMES model carries the data for the standard's own method, so gridoxide has that too:
`shortcircuit::iec` for the calculation and `cgmes::sc` for the network.

## The equivalent voltage source

IEC 60909 puts **one** source in the network: \\(c \cdot U_n / \sqrt{3}\\) at the fault. Every
other source, generators and external networks included, is replaced by its internal impedance.
What is left is the Thévenin impedance at the fault in each sequence, and the fault types of
[Symmetrical Components and the Fault Equations](./sequence.md) connect them:

| fault | \\(I_k''\\) |
|---|---|
| three-phase | \\(c U_n / (\sqrt{3} \lvert Z_1 \rvert)\\) |
| two-phase | \\(c U_n / \lvert Z_1 + Z_2 \rvert\\) |
| single-phase to earth | \\(\sqrt{3} c U_n / \lvert Z_1 + Z_2 + Z_0 \rvert\\) |

and two-phase to earth from the same three impedances.

This is not the same as every source at its own EMF. The two agree when every transformer's rated
ratio equals the ratio of its buses' nominal voltages. They do not in general: a 400/120 kV
transformer between a 380 and a 110 kV bus is the ordinary case, and with an EMF at both ends a
current circulates through it before any fault. The standard's correction factors are calibrated
against its own method, so that is the one they are applied with.

The three sequence networks are factored once each. A fault at a node takes that node's column of
each inverse: its diagonal entry is the Thévenin impedance, the rest give how much the fault moves
the voltage at every other node, and so the current in every branch and from every source.
Nothing else enters: IEC 60909 has no operating point, so a branch's current is the fault's own
contribution and nothing besides.

A part of a sequence network with nothing to earth in it is open in that sequence. A
single-phase fault in an unearthed network draws no current, and the phase domain's tiny
artificial susceptance to ground is not needed.

## What is read from the model

Short-circuit data is in the EQ profile:

- **Lines** (`ACLineSegment`, `SeriesCompensator`): `r`, `x`, `r0`, `x0`. No charging: IEC 60909
  leaves line capacitances out.
- **Transformers**: each end's `r`, `x`, `r0`, `x0`, `ratedU`, `ratedS`, `connectionKind`,
  `grounded`, `rground`, `xground` and `phaseAngleClock`. A winding conducts zero-sequence current
  if it is a star or zigzag earthed; the current passes to the other side only if that side is
  earthed too, and goes to earth through a delta. At the rated ratio, whatever the tap position.
- **Synchronous machines**: `ratedS`, `ratedU`, `ratedPowerFactor`, `satDirectSubtransX`, `r`
  (in ohms), `r2`/`x2`, and `r0`/`x0` with the star point earthing if `earthing` is set.
- **Asynchronous machines**: the locked-rotor current `iaIrRatio` and `rxLockedRotorRatio`. Rated
  apparent power from mechanical power, efficiency and power factor, as the standard defines it,
  else `ratedS`.
- **External networks** (`ExternalNetworkInjection`): the initial short-circuit current, its
  `R1ToX1Ratio`, and the zero sequence as `Z0ToZ1Ratio` and `R0ToX0Ratio`; maximum or minimum.
- **Equivalent injections** with an impedance.

Loads, shunts and static var compensators are left out, as the standard leaves them out.
Converter-connected generation (`PowerElectronicsConnection`) is a current source the
equivalent-source method has no place for; it is left out and listed in the report.

The buses are the power flow's, from the TP's `TopologicalNode`s or from the switches.

## Correction factors

- **Network transformers**: \\(K_T = 0.95\, c_{max} / (1 + 0.6\, x_T)\\). For three windings
  one per winding pair; the star legs are turned into pair impedances, corrected, and turned back.
- **Generators connected directly**: \\(K_G = \frac{U_n}{U_{rG}} \frac{c_{max}}{1 + x_d'' \sin\varphi_{rG}}\\).
- **Power station units** (`PowerTransformer.isPartOfGeneratorUnit`, with the largest machine on
  its low-voltage side): \\(K_S\\) with an on-load tap changer (`ltcFlag`), \\(K_{SO}\\) without,
  applied to the generator and its transformer together.

They correct the positive, negative and zero sequence, never a neutral earthing impedance, and are
always computed with \\(c_{max}\\). Each one applied is listed in the import report.

For the **minimum** current the import also takes the external networks' minimum short-circuit
currents, leaves motors out, and raises line resistances to their `shortCircuitEndTemperature`.

## Missing data

The report says what was done about data the model leaves out: assumed (a line without zero
sequence gets three times its positive sequence; a machine without `r` gets the standard's
fictitious resistance) or left out (a machine without a subtransient reactance).

## Peak and breaking currents

**The peak current** \\(i_p = \kappa \sqrt{2} I_k''\\) takes \\(\kappa = 1.02 + 0.98\,e^{-3R/X}\\) from
the standard's method C. The network is built a second time at the equivalent frequency
\\(f_c = 0.4 f\\) (`CgmesScOptions::equivalent_frequency`): every reactance times 0.4, and
generators with their fictitious resistance \\(R_{Gf}\\) whatever resistance the model gives. Its
positive-sequence Thévenin impedance \\(Z_c\\) at the fault gives
\\(R/X = (R_c/X_c) \cdot f_c/f\\). A two-phase fault has the three-phase \\(\kappa\\).

For the earth faults there is no peak current. The standard's example gives values that fit
neither the three-phase \\(\kappa\\) nor one from the impedances the fault connects, and a number
that does not reproduce the standard is not printed.

**The breaking current** of a three-phase fault is \\(I_k''\\) less what each machine's
contribution decays by before the breaker opens, \\(t_{min}\\) after the fault:

\\[ I_b = I_k'' - \sum_i \frac{\Delta U''_i}{c U_n / \sqrt{3}} (1 - \mu_i q_i)\, I''_{ki} \\]

with \\(\Delta U''_i = X''_i I''_{ki}\\) the drop at the machine's terminals, \\(\mu\\) from its
\\(I''_k/I_r\\) and \\(t_{min}\\), and \\(q\\) (1 for a synchronous machine) from a motor's power per
pole pair. Between the minimum time delays the standard tabulates, 0.02, 0.05, 0.1 and 0.25 s, the
factors are interpolated. A machine feeding no more than twice its rated current does not decay,
motors included. For the unbalanced faults \\(I_b = I_k''\\).

**A sweep** gives \\(I_k''\\) at every node at once (`IecShortCircuit::sweep`): only the diagonal
of each inverse, solved a block of nodes at a time.

**The voltages during a fault** come with each fault's currents (`IecFaultResult::voltages`),
by sequence and in p.u. of \\(U_n/\sqrt{3}\\). They take every node at \\(c\\) before the fault,
as the equivalent voltage source does, so they show how far the fault pulls each node down, not
the voltages of an operating point.

## Validation

MiniGrid is the test network of IEC TR 60909-4, and ENTSO-E's results for it are the standard's.
The three-phase \\(I_k''\\) agree at all eight nodes to the four decimals printed, and the
correction factors to the six the standard prints. Single-phase faults agree to 0.06%. The
three-phase peak currents agree at all eight nodes to the four decimals printed, the breaking
currents (\\(t_{min}\\) = 0.1 s) to 0.012%, except at the two 10 kV nodes, which generator G3 and
the motors feed directly: there they are 0.17% low.

One datum of the model is not the standard's: generator G2 is 100 MVA in IEC 60909-4 and 150 MVA in
the model. The test puts 100 back; with 150 the 110 kV nodes are about 1% high.

## Using it

```rust
use gridoxide::cgmes::sc::{CgmesScOptions, cgmes_to_sc_network};
use gridoxide::shortcircuit::{
    FaultType, IecFault, IecShortCircuit, VoltageScaling, breaking_current, peak_current,
};

let sc = cgmes_to_sc_network(&ds, &CgmesScOptions::default())?;
let solver = IecShortCircuit::new(&sc.network)?;
let node = sc.node_bus["_b3d3b4ad-02af-4490-8748-70f6c9a23734"];
let fault = IecFault { node, fault_type: FaultType::ThreePhase, z_fault: 0.0.into() };
let r = solver.fault(&fault, VoltageScaling::Maximum);
println!("I_k'' = {:.2} kA, S_k'' = {:.0} MVA", r.ik / 1e3, r.sk / 1e6);

let fc = cgmes_to_sc_network(&ds, &CgmesScOptions { equivalent_frequency: true, ..Default::default() })?;
let z1_fc = IecShortCircuit::new(&fc.network)?.thevenin_pu(node)[1];
let ip = peak_current(r.ik, FaultType::ThreePhase, z1_fc);
let ib = breaking_current(&sc.network, &r, &sc.decaying, 0.1);
```

The thermal equivalent current \\(I_{th}\\) is not computed: nothing in this tree gives a value to
check it against.
