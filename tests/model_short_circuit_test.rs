//! Short circuits of small models against the sequence networks written out by hand, by both methods:
//! what earths a transformer, and which way the zero sequence passes it.

use gridoxide::model::{
    ExternalGrid, Fault, Load, Model, ModelError, Node, ShortCircuitMethod, ShortCircuitOptions,
    Transformer, Winding,
};
use gridoxide::shortcircuit::{FaultType, SequenceValue};
use num_complex::Complex;

type C = Complex<f64>;

const METHODS: [ShortCircuitMethod; 2] =
    [ShortCircuitMethod::Iec60909, ShortCircuitMethod::Sources];
/// The transformer's positive and zero sequence, ohm on its 10 kV side.
const Z: C = C::new(0.1, 1.0);
const Z0: C = C::new(0.08, 0.9);
/// Between its neutrals and earth, ohm.
const NEUTRAL: [C; 2] = [C::new(30.0, 5.0), C::new(2.0, 0.5)];

fn model(windings: [Winding; 2]) -> Model {
    let mut m = Model::new(100.0);
    m.nodes.insert("hv", Node::new(110.0));
    m.nodes.insert("mv", Node::new(10.0));
    let grid = ExternalGrid {
        short_circuit_mva: Some(2000.0),
        r_over_x: 0.1,
        z0_over_z1: 2.0,
        ..ExternalGrid::ideal("hv", 110.0)
    };
    m.external_grids.insert("grid", grid);
    let t = Transformer {
        windings: Some(windings),
        clock: 5,
        zero: Some([Z0.re, Z0.im]),
        neutral: NEUTRAL.map(|z| [z.re, z.im]),
        ..Transformer::new("hv", "mv", [110.0, 10.0], Z.re, Z.im)
    };
    m.transformers.insert("t", t);
    m
}

/// The external grid's impedance on the 110 kV side, which IEC 60909 takes `c` times.
fn grid(method: ShortCircuitMethod) -> C {
    let z = 110.0 * 110.0 / 2000.0;
    let c = match method {
        ShortCircuitMethod::Iec60909 => 1.1,
        ShortCircuitMethod::Sources => 1.0,
    };
    C::new(0.1, 1.0) * (c * z / 1.01f64.sqrt())
}

/// `3·c·Un/√3` over the three sequences in series, A.
fn to_earth(kv: f64, z1: C, z0: C) -> f64 {
    3f64.sqrt() * 1.1 * kv * 1e3 / (2.0 * z1 + z0).norm()
}

fn solved(m: &Model, node: &str, method: ShortCircuitMethod) -> gridoxide::model::ShortCircuit {
    let options = ShortCircuitOptions {
        method,
        ..Default::default()
    };
    let fault = Fault::bolted(node, FaultType::SinglePhaseToGround);
    m.short_circuit(&[fault], options).unwrap()
}

#[track_caller]
fn close(got: f64, want: f64) {
    // The method of sources ties a winding without a path to earth weakly to it.
    assert!((got / want - 1.0).abs() < 1e-5, "{got} A, by hand {want} A");
}

#[test]
fn a_delta_earths_the_star_opposite() {
    let m = model([Winding::Delta, Winding::WyeGrounded]);
    for method in METHODS {
        let z1 = grid(method) / 121.0 + Z;
        let r = solved(&m, "mv", method);
        let ik = r.faults[0].ik;
        close(ik, to_earth(10.0, z1, Z0 + 3.0 * NEUTRAL[1]));
        close(r.faults[0].earth, ik);
        // All of it comes out of the transformer, and none of the zero sequence into its delta.
        let [from, to] = r.transformers.get("t").unwrap();
        close(to[0].norm(), ik);
        assert!(from.iter().sum::<C>().norm() < 1e-5 * ik);
    }
    // And the other way round, where the neutral is on the side that is not the impedance's.
    let m = model([Winding::WyeGrounded, Winding::Delta]);
    for method in METHODS {
        let of_grid = grid(method);
        let through = Z0 * 121.0 + 3.0 * NEUTRAL[0];
        let z0 = (through.inv() + (2.0 * of_grid).inv()).inv();
        let r = solved(&m, "hv", method);
        close(r.faults[0].ik, to_earth(110.0, of_grid, z0));
        // What is not from the grid comes through the transformer.
        let sum: C =
            r.external_grids.get("grid").unwrap()[0] - r.transformers.get("t").unwrap()[0][0];
        close(sum.norm(), r.faults[0].ik);
    }
}

#[test]
fn two_earthed_stars_let_the_zero_sequence_through() {
    let mut m = model([Winding::WyeGrounded; 2]);
    // A vector group with two stars has an even hour.
    m.transformers.get_mut("t").unwrap().clock = 6;
    for method in METHODS {
        let of_grid = grid(method) / 121.0;
        let z0 = 2.0 * of_grid + Z0 + 3.0 * (NEUTRAL[0] / 121.0 + NEUTRAL[1]);
        let r = solved(&m, "mv", method);
        close(r.faults[0].ik, to_earth(10.0, of_grid + Z, z0));
    }
}

#[test]
fn without_an_earthed_winding_there_is_no_current_to_earth() {
    let m = model([Winding::Delta, Winding::Wye]);
    for method in METHODS {
        let ik = solved(&m, "mv", method).faults[0].ik;
        assert!(ik < 1.0, "{ik} A");
    }
}

/// The hours that `shift` leaves out turn the phases, but not a balanced power flow.
#[test]
fn the_hours_a_shift_leaves_out_are_for_the_phases() {
    let mut m = model([Winding::Delta, Winding::WyeGrounded]);
    m.loads.insert("load", Load::new("mv", 5.0, 2.0));
    let mut shifted = m.clone();
    let t = shifted.transformers.get_mut("t").unwrap();
    (t.shift, t.clock) = (150.0, 0);

    let angle = |m: &Model| {
        let r = m.power_flow(Default::default()).unwrap();
        r.voltages.get("mv").unwrap().angle
    };
    assert!((angle(&m) - angle(&shifted) - 150.0).abs() < 1e-6);
    let (a, b) = (
        m.power_flow_3ph().unwrap(),
        shifted.power_flow_3ph().unwrap(),
    );
    let (a, b) = (a.voltages.get("mv").unwrap(), b.voltages.get("mv").unwrap());
    for p in 0..3 {
        assert!((a.kv[p] - b.kv[p]).abs() < 1e-9);
        assert!((a.angle[p] - b.angle[p]).abs() < 1e-6, "{a:?} {b:?}");
    }
}

/// Not a current of zero, which reads like a safe one.
#[test]
fn the_method_of_sources_needs_a_source() {
    let mut m = model([Winding::Delta, Winding::WyeGrounded]);
    m.external_grids.get_mut("grid").unwrap().in_service = false;
    let options = ShortCircuitOptions {
        method: ShortCircuitMethod::Sources,
        ..Default::default()
    };
    let fault = [Fault::bolted("mv", FaultType::ThreePhase)];
    let e = m.short_circuit(&fault, options).unwrap_err();
    assert!(e.to_string().contains("external grids"), "{e}");
}

#[test]
fn the_method_of_sources_needs_the_zero_sequence() {
    let mut m = model([Winding::Delta, Winding::WyeGrounded]);
    let t = m.transformers.get_mut("t").unwrap();
    t.windings = None;
    let options = ShortCircuitOptions {
        method: ShortCircuitMethod::Sources,
        ..Default::default()
    };
    let fault = [Fault::bolted("mv", FaultType::ThreePhase)];
    let e = m.short_circuit(&fault, options).unwrap_err();
    assert!(matches!(e, ModelError::Missing { .. }), "{e}");
    // IEC 60909's does without, and says so.
    let r = m.short_circuit(&fault, Default::default()).unwrap();
    assert!((r.assumed.iter()).any(|d| d.id == "t" && d.what.contains("windings")));
}

/// Right at a source whose zero sequence is not its positive one: the healthy phases' voltages reach
/// the faulted one's current. Of several faults at the node it is the sum.
#[test]
fn every_type_of_fault_at_a_source() {
    let mut m = Model::new(100.0);
    m.nodes.insert("a", Node::new(10.0));
    let grid = ExternalGrid {
        short_circuit_mva: Some(100.0),
        r_over_x: 0.1,
        z0_over_z1: 3.0,
        ..ExternalGrid::ideal("a", 10.0)
    };
    m.external_grids.insert("grid", grid);
    for method in METHODS {
        let c = match method {
            ShortCircuitMethod::Iec60909 => 1.1,
            ShortCircuitMethod::Sources => 1.0,
        };
        let z1 = C::new(0.1, 1.0) * c / 1.01f64.sqrt();
        let z0 = 3.0 * z1;
        let e = 1.1e4 / 3f64.sqrt();
        let by_hand = |kind, zf: C| {
            let nothing = C::new(0.0, 0.0);
            let (zero, positive, negative) = match kind {
                FaultType::ThreePhase => (nothing, e / (z1 + zf), nothing),
                FaultType::SinglePhaseToGround => {
                    let i = e / (2.0 * z1 + z0 + 3.0 * zf);
                    (i, i, i)
                }
                FaultType::TwoPhase => {
                    let i = e / (2.0 * z1 + zf);
                    (nothing, i, -i)
                }
                FaultType::TwoPhaseToGround => {
                    let z = z0 + 3.0 * zf;
                    let i = e / (z1 + z1 * z / (z1 + z));
                    (-i * z1 / (z1 + z), i, -i * z / (z1 + z))
                }
            };
            SequenceValue {
                zero,
                positive,
                negative,
            }
            .to_phase()
        };
        for kind in [
            FaultType::ThreePhase,
            FaultType::SinglePhaseToGround,
            FaultType::TwoPhase,
            FaultType::TwoPhaseToGround,
        ] {
            for (r, x) in [(0.0, 0.0), (0.1, 0.1), (0.5, 0.0)] {
                for count in [1, 2, 3] {
                    if count > 1 && method == ShortCircuitMethod::Iec60909 {
                        continue;
                    }
                    let fault = Fault {
                        r,
                        x,
                        ..Fault::bolted("a", kind)
                    };
                    let options = ShortCircuitOptions {
                        method,
                        ..Default::default()
                    };
                    let result = m.short_circuit(&vec![fault; count], options).unwrap();
                    let want = by_hand(kind, C::new(r, x) / count as f64);
                    let fed = result.external_grids.get("grid").unwrap();
                    for p in 0..3 {
                        let got: C = result.faults.iter().map(|f| f.current[p]).sum();
                        let at = format!("{method:?} {kind:?} {r} + j{x} ohm, {count}, phase {p}");
                        assert!((got - want[p]).norm() < 1e-6, "{at}: {got}, {}", want[p]);
                        assert!((fed[p] - want[p]).norm() < 1e-6, "{at}: fed {}", fed[p]);
                    }
                }
            }
        }
    }
}
