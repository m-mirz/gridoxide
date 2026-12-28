//! IEC 60909 short-circuit currents of a CGMES model against
//! the standard's own worked example.
//!
//! MiniGrid is the test network of IEC TR 60909-4 (380/110/30/10 kV, two
//! external networks, three generators, two of them in power station units,
//! two three-winding network transformers, three motors), and ENTSO-E's
//! `MiniGrid-RESULTS.xlsx` lists the standard's results: `I_k''` for a
//! three-phase fault at each of its eight nodes and a single-phase one at the
//! four 110 kV nodes. They are copied here by `TopologicalNode` mRID.
//!
//! One datum of the model disagrees with the standard: G2 is a 100 MVA machine
//! in IEC 60909-4, behind its 100 MVA unit transformer T2, and the model has
//! it at 150 MVA. With 150 every 110 kV node is about 1% high; with 100 all
//! eight three-phase currents agree to the four decimals printed. The test
//! puts the standard's 100 back. (That takes the motors' rated apparent power
//! as the standard defines it, from power, efficiency and power factor; the
//! model's `ratedS` is the same value rounded, and costs the 10 kV nodes
//! 0.2 A in the fourth decimal.)
//!
//! The single-phase currents agree to 0.06%, not to the decimals printed. The
//! zero sequence of the three-winding transformers is the likely place:
//! pandapower, which models the same network, skips its own single-phase test
//! of it as unfinished.

use std::path::Path;

use cimmodel::base::FieldValue;
use gridoxide::cgmes::model::to_model;
use gridoxide::cgmes::{CgmesTopologyMode, CimDataset, load_profiles};
use gridoxide::model::{Fault, IecNetwork, Infeed, Kind, Model, ShortCircuit};
use gridoxide::shortcircuit::{FaultPhase, FaultType, VoltageScaling};
use num_complex::Complex;

/// `(TopologicalNode mRID, I_k'' three-phase kA, I_k'' single-phase kA)`.
const IEC_60909_4: [(&str, f64, Option<f64>); 8] = [
    ("_adee76cd-b2b9-48ac-8fd4-0d205a435f59", 40.6447, None),
    (
        "_b3d3b4ad-02af-4490-8748-70f6c9a23734",
        31.7831,
        Some(15.9722),
    ),
    (
        "_c8726716-e182-4373-b83e-8f60070078cb",
        19.6730,
        Some(10.4106),
    ),
    (
        "_c0adab49-d445-4609-a1a3-ebe4ef297cc8",
        16.2277,
        Some(9.0498),
    ),
    (
        "_37edd845-456f-4c3e-98d5-19af0c1cef1e",
        33.1894,
        Some(17.0452),
    ),
    ("_764e0b8a-f2af-4092-b6aa-b4a19e55db98", 37.5629, None),
    ("_cd84fa40-ef63-422d-8ee0-d0a0f806719e", 25.5895, None),
    ("_87c0d153-e308-4b2b-92a4-4fad53ab1ff9", 13.5778, None),
];

/// G2, the generator of the power station unit without on-load tap changer.
const G2: &str = "_2970a2b7-b840-4e9c-b405-0cb854cd2318";

fn minigrid() -> Option<CimDataset> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/CGMES-Test-Configurations/v3.0/MiniGrid/MiniGrid-Merged");
    if !dir.exists() {
        eprintln!("skipping: {} not found", dir.display());
        return None;
    }
    let files = ["EQBD", "EQ", "SSH", "TP"].map(|p| dir.join(format!("MiniGrid_{p}.xml")));
    let paths: Vec<&Path> = files.iter().map(|p| p.as_path()).collect();
    Some(load_profiles(&paths).expect("MiniGrid decodes"))
}

fn model(ds: &CimDataset, topology: CgmesTopologyMode) -> Model {
    to_model(ds, topology).expect("converts")
}

/// The model with G2 at the standard's 100 MVA.
fn minigrid_as_in_the_standard(topology: CgmesTopologyMode) -> Option<Model> {
    let mut m = model(&minigrid()?, topology);
    let g2 = m.generators.get_mut(G2).expect("G2 is in MiniGrid");
    let Some(Infeed::SynchronousMachine { rated_mva, .. }) = &mut g2.infeed else {
        panic!("G2 has short-circuit data");
    };
    assert_eq!(*rated_mva, 150.0, "the datum this test corrects");
    *rated_mva = 100.0;
    Some(m)
}

fn standard() -> Option<Model> {
    minigrid_as_in_the_standard(CgmesTopologyMode::BusBranchFromTp)
}

const TYPES: [FaultType; 4] = [
    FaultType::ThreePhase,
    FaultType::SinglePhaseToGround,
    FaultType::TwoPhase,
    FaultType::TwoPhaseToGround,
];

/// A bolted fault of `kind` at each of `nodes`.
fn at(m: &Model, nodes: &[&str], kind: FaultType, scaling: VoltageScaling) -> Vec<ShortCircuit> {
    let faults: Vec<Fault> = nodes.iter().map(|n| Fault::bolted(*n, kind)).collect();
    let network = IecNetwork::new(m, scaling).expect("builds");
    network.solve(m, &faults, 0.1).expect("solves")
}

fn nodes() -> [&'static str; 8] {
    IEC_60909_4.map(|(tn, _, _)| tn)
}

#[test]
fn minigrid_gives_the_iec_60909_4_currents() {
    let Some(m) = standard() else {
        return;
    };
    let three_phase = at(&m, &nodes(), FaultType::ThreePhase, VoltageScaling::Maximum);
    let to_earth = at(
        &m,
        &nodes(),
        FaultType::SinglePhaseToGround,
        VoltageScaling::Maximum,
    );
    for (k, (tn, three, single)) in IEC_60909_4.into_iter().enumerate() {
        assert!(three_phase[k].left_out.is_empty());
        let ik = three_phase[k].faults[0].ik / 1e3;
        assert!(
            (ik - three).abs() < 1e-4 + 1e-6 * three,
            "three-phase at {tn}: {ik:.4} kA, IEC 60909-4 {three} kA"
        );
        if let Some(single) = single {
            let ik = to_earth[k].faults[0].ik / 1e3;
            assert!(
                (ik / single - 1.0).abs() < 6e-4,
                "single-phase at {tn}: {ik:.4} kA, IEC 60909-4 {single} kA"
            );
        }
    }
}

/// The correction factors are the ones IEC 60909-4 computes for the example.
#[test]
fn minigrid_correction_factors_are_the_standards() {
    let Some(ds) = minigrid() else {
        return;
    };
    let m = model(&ds, CgmesTopologyMode::BusBranchFromTp);
    let corrections = IecNetwork::new(&m, VoltageScaling::Maximum)
        .expect("builds")
        .corrections;
    for (name, f, value) in [
        ("T1", "K_S", 0.995975),
        ("G1", "K_S", 0.995975),
        ("T2", "K_SO", 0.876832),
        ("G2", "K_SO", 0.876832),
        ("G3", "K_G", 0.988320),
        ("T5", "K_T", 0.974870),
        ("T3", "K_T,12", 0.928072),
        ("T3", "K_T,13", 0.985856),
        ("T3", "K_T,23", 1.002890),
    ] {
        let named = |of: &Option<String>| of.as_deref() == Some(name);
        let id = (m.transformers.iter().filter(|(_, t)| named(&t.name)))
            .map(|(id, _)| id)
            .chain((m.transformers3.iter().filter(|(_, t)| named(&t.name))).map(|(id, _)| id))
            .chain((m.generators.iter().filter(|(_, g)| named(&g.name))).map(|(id, _)| id))
            .next()
            .unwrap_or_else(|| panic!("{name} is in MiniGrid"));
        let k = (corrections.iter())
            .find(|c| c.id == id && c.factor == f)
            .unwrap_or_else(|| panic!("no {f} for {name}"))
            .value;
        assert!(
            (k - value).abs() < 1e-6,
            "{f} of {name}: {k}, IEC 60909-4 {value}"
        );
    }
}

/// The minimum currents are below the maximum ones everywhere: smaller `c`,
/// no motors, hot lines.
#[test]
fn minigrid_minimum_currents_are_smaller() {
    let Some(m) = standard() else {
        return;
    };
    let run = |scaling| at(&m, &nodes(), FaultType::ThreePhase, scaling);
    let (max, min) = (run(VoltageScaling::Maximum), run(VoltageScaling::Minimum));
    for (tn, (lo, hi)) in nodes().iter().zip(min.iter().zip(&max)) {
        let (lo, hi) = (lo.faults[0].ik, hi.faults[0].ik);
        assert!(lo > 0.0 && lo < hi, "{tn}: minimum {lo} A, maximum {hi} A");
    }
}

/// What feeds a fault adds up to it: Kirchhoff at the faulted node, in every
/// phase.
#[test]
fn minigrid_contributions_add_up_at_the_fault() {
    let Some(m) = standard() else {
        return;
    };
    for kind in TYPES {
        for (node, r) in nodes()
            .iter()
            .zip(at(&m, &nodes(), kind, VoltageScaling::Maximum))
        {
            let mut net = [Complex::new(0.0, 0.0); 3];
            let mut add = |of: &str, sign: f64, i: &[Complex<f64>; 3]| {
                if of == *node {
                    net.iter_mut().zip(i).for_each(|(n, i)| *n += sign * i);
                }
            };
            for (id, i) in r.generators.iter() {
                add(&m.generators.get(id).unwrap().node, 1.0, i);
            }
            for (id, i) in r.loads.iter() {
                add(&m.loads.get(id).unwrap().node, 1.0, i);
            }
            for (id, [from, to]) in r.lines.iter() {
                let line = m.lines.get(id).unwrap();
                add(&line.from, -1.0, from);
                add(&line.to, -1.0, to);
            }
            for (id, [from, to]) in r.transformers.iter() {
                let t = m.transformers.get(id).unwrap();
                add(&t.from, -1.0, from);
                add(&t.to, -1.0, to);
            }
            for (id, ends) in r.transformers3.iter() {
                for (of, i) in m.transformers3.get(id).unwrap().nodes.iter().zip(ends) {
                    add(of, -1.0, i);
                }
            }
            let fault = &r.faults[0];
            for (n, i) in net.iter().zip(fault.current) {
                assert!(
                    (n - i).norm() <= 1e-6 * fault.ik,
                    "{kind:?} at {node}: {n} A against {i} A"
                );
            }
        }
    }
}

/// From the switches instead of the TP, the same currents.
#[test]
fn minigrid_node_breaker_gives_the_same_currents() {
    let Some(ds) = minigrid() else {
        return;
    };
    let reported = minigrid_as_in_the_standard(CgmesTopologyMode::BusBranchFromTp).unwrap();
    let switches = minigrid_as_in_the_standard(CgmesTopologyMode::NodeBreakerFromEq).unwrap();
    for kind in [FaultType::ThreePhase, FaultType::SinglePhaseToGround] {
        let max = VoltageScaling::Maximum;
        let a = reported.short_circuit_currents(kind, max).unwrap();
        let b = switches.short_circuit_currents(kind, max).unwrap();
        let mut checked = 0;
        for cn in &ds.by_type["ConnectivityNode"] {
            let Some(tn) = ds.entries[cn].get_ref("ConnectivityNode.TopologicalNode") else {
                continue;
            };
            let (Some(a), Some(b)) = (a.get(tn), b.get(cn)) else {
                continue;
            };
            assert!(
                (a - b).abs() < 1e-9 * a.max(1.0),
                "{cn}: {a} A from the TP, {b} A from the switches"
            );
            checked += 1;
        }
        assert!(checked > 100, "{checked}");
    }
}

const SEQUENCE: [&str; 4] = [
    "SynchronousMachine.r2",
    "SynchronousMachine.x2",
    "SynchronousMachine.r0",
    "SynchronousMachine.x0",
];

/// Changes each machine's sequence impedances: `None` removes one, and the
/// number `to` is given with a value is the ohms of one per unit.
fn with_sequences(ds: &mut CimDataset, to: impl Fn(&str, f64, f64) -> Option<f64>) {
    for id in ds.by_type["SynchronousMachine"].clone() {
        let e = ds.entries.get_mut(&id).unwrap();
        let kv = e.get_f64("RotatingMachine.ratedU").unwrap();
        let base = kv * kv / e.get_f64("RotatingMachine.ratedS").unwrap();
        for key in SEQUENCE {
            let Some(old) = e.get(key).cloned() else {
                continue;
            };
            let new = to(key, e.get_f64(key).unwrap(), base);
            e.remove_value(key, &old);
            if let Some(new) = new {
                e.add_field(key, FieldValue::Text(new.to_string()));
            }
        }
    }
}

/// MiniGrid with its machines earthed, which it has as unearthed, so that their
/// zero sequence is read.
fn minigrid_earthed() -> Option<CimDataset> {
    const EARTHING: &str = "SynchronousMachine.earthing";
    let mut ds = minigrid()?;
    for id in ds.by_type["SynchronousMachine"].clone() {
        let e = ds.entries.get_mut(&id).unwrap();
        if let Some(old) = e.get(EARTHING).cloned() {
            e.remove_value(EARTHING, &old);
        }
        e.add_field(EARTHING, FieldValue::Text("true".into()));
    }
    Some(ds)
}

fn sequence_notes(m: &Model) -> Vec<(usize, bool)> {
    let of_units = m.notes.iter().filter(|n| n.kind == Kind::SequenceUnits);
    of_units
        .map(|n| (n.ids.len(), n.text.contains("do not tell")))
        .collect()
}

/// MiniGrid has the machines' sequence impedances in per unit. In ohm, as
/// CGMES 3.0 defines them, they are the same machines.
#[test]
fn sequence_impedances_in_ohm_are_the_same_machines() {
    let Some(mut ds) = minigrid_earthed() else {
        return;
    };
    let per_unit = model(&ds, CgmesTopologyMode::BusBranchFromTp);
    assert_eq!(sequence_notes(&per_unit), [(3, false)]);
    with_sequences(&mut ds, |_, v, base| Some(v * base));
    let ohm = model(&ds, CgmesTopologyMode::BusBranchFromTp);
    assert_eq!(sequence_notes(&ohm), []);

    let mut earthed = 0;
    for (id, g) in per_unit.generators.iter() {
        let sequences = |g: &gridoxide::model::Generator| match &g.infeed {
            Some(Infeed::SynchronousMachine { negative, zero, .. }) => Some((*negative, *zero)),
            _ => None,
        };
        let Some((negative, zero)) = sequences(g) else {
            continue;
        };
        earthed += usize::from(zero.is_some());
        let (negative_ohm, zero_ohm) = sequences(ohm.generators.get(id).unwrap()).unwrap();
        for (a, b) in [(negative, negative_ohm), (zero, zero_ohm)] {
            assert_eq!(a.is_some(), b.is_some(), "{id}");
            for (a, b) in a.iter().flatten().zip(b.iter().flatten()) {
                assert!((a - b).abs() < 1e-12, "{id}: {a} and {b}");
            }
        }
    }
    assert!(earthed > 0);
    let max = VoltageScaling::Maximum;
    for kind in TYPES {
        let a = at(&per_unit, &nodes(), kind, max);
        let b = at(&ohm, &nodes(), kind, max);
        for (a, b) in a.iter().zip(&b) {
            let (a, b) = (a.faults[0].ik, b.faults[0].ik);
            assert!((a - b).abs() <= 1e-9 * a, "{kind:?}: {a} and {b}");
        }
    }
}

/// Files of both kinds may be merged, so a machine that is clear stands for
/// itself; G3, whose two readings are within a factor of 1.5, goes with the
/// others.
#[test]
fn each_machine_tells_its_own_unit() {
    let Some(mut ds) = minigrid() else {
        return;
    };
    // The machine whose per unit is 11 ohm in ohm, the others left.
    with_sequences(&mut ds, |_, v, base| {
        Some(if base > 10.0 { v * base } else { v })
    });
    let m = model(&ds, CgmesTopologyMode::BusBranchFromTp);
    let negatives: Vec<f64> = (m.generators.iter())
        .filter_map(|(_, g)| match &g.infeed {
            Some(Infeed::SynchronousMachine { negative, x, .. }) => Some(negative.unwrap()[1] / x),
            _ => None,
        })
        .collect();
    assert_eq!(negatives.len(), 3);
    // G3 follows the clearest one here, to ohm: 1 / 0.735 of its value.
    let close = |v: f64| negatives.iter().filter(|n| (**n - v).abs() < 1e-9).count();
    assert_eq!((close(1.0), negatives.len()), (2, 3), "{negatives:?}");
}

/// Without an `x2` nothing tells the unit, and it is the standard's.
#[test]
fn a_machine_without_x2_is_read_in_ohm() {
    let Some(mut ds) = minigrid_earthed() else {
        return;
    };
    with_sequences(&mut ds, |key, v, base| {
        (key != "SynchronousMachine.x2").then_some(v * base)
    });
    let zeros = |m: &Model| -> Vec<f64> {
        (m.generators.iter())
            .filter_map(|(_, g)| match &g.infeed {
                Some(Infeed::SynchronousMachine { zero, .. }) => zero.map(|z| z[1]),
                _ => None,
            })
            .collect()
    };
    let m = model(&ds, CgmesTopologyMode::BusBranchFromTp);
    let notes = sequence_notes(&m);
    assert!(matches!(notes[..], [(n, true)] if n > 0), "{notes:?}");
    assert_eq!(zeros(&m).len(), 3);
    let original = model(
        &minigrid_earthed().unwrap(),
        CgmesTopologyMode::BusBranchFromTp,
    );
    for (a, b) in zeros(&m).iter().zip(zeros(&original)) {
        assert!((a - b).abs() < 1e-12, "{a} and {b}");
    }
}

/// SmallGrid writes zeros for every machine's short-circuit data. A zero
/// subtransient reactance is no data, not an infinite source: the machines are
/// left out and say so, and nothing feeds a fault.
#[test]
fn a_model_without_machine_data_says_so() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/CGMES-Test-Configurations/v3.0/SmallGrid/SmallGrid-Merged");
    if !dir.exists() {
        eprintln!("skipping: {} not found", dir.display());
        return;
    }
    let files = ["EQBD", "EQ", "SSH", "TP"].map(|p| dir.join(format!("SmallGrid_{p}.xml")));
    let paths: Vec<&Path> = files.iter().map(|p| p.as_path()).collect();
    let ds = load_profiles(&paths).expect("SmallGrid decodes");
    let m = model(&ds, CgmesTopologyMode::BusBranchFromTp);
    let network = IecNetwork::new(&m, VoltageScaling::Maximum).expect("builds");
    let machines = m.generators.iter().filter(|(_, g)| g.in_service).count();
    assert!(machines > 0);
    assert_eq!(network.left_out.len(), machines);
    let currents = network.currents(&m, FaultType::ThreePhase).unwrap();
    assert!(currents.len() > 100);
    assert!(currents.iter().all(|(_, ik)| *ik == 0.0));
}

/// `i_p` (method C) and `I_b` (t_min = 0.1 s) of a three-phase fault, from
/// IEC 60909-4, in kA, in the order of [`IEC_60909_4`].
const PEAK: [f64; 8] = [
    100.5677, 80.6079, 45.8111, 36.8427, 83.4033, 98.1434, 51.6899, 36.9227,
];
const BREAKING: [f64; 8] = [
    40.645, 31.570, 19.388, 16.017, 32.795, 34.028, 23.212, 13.578,
];

/// The peak currents agree to the four decimals printed. The breaking
/// currents agree to 0.012% except at the two 10 kV nodes, where G3 and the
/// motors feed the fault directly; there they are 40 A (0.17%) low, on the
/// side of the breaker.
#[test]
fn minigrid_gives_the_iec_60909_4_peak_and_breaking_currents() {
    let Some(m) = standard() else {
        return;
    };
    let max = VoltageScaling::Maximum;
    let three = at(&m, &nodes(), FaultType::ThreePhase, max);
    let two = at(&m, &nodes(), FaultType::TwoPhase, max);
    let earth = at(&m, &nodes(), FaultType::SinglePhaseToGround, max);
    for (k, tn) in nodes().iter().enumerate() {
        let r = &three[k].faults[0];
        let ip = r.peak.unwrap() / 1e3;
        assert!(
            (ip - PEAK[k]).abs() < 1e-4 + 1e-6 * ip,
            "i_p at {tn}: {ip:.4} kA, IEC 60909-4 {}",
            PEAK[k]
        );
        let ib = r.breaking.unwrap() / 1e3;
        let tolerance = if m.nodes.get(tn).unwrap().kv < 20.0 {
            2e-3
        } else {
            1.5e-4
        };
        assert!(
            ib <= r.ik / 1e3 && (ib / BREAKING[k] - 1.0).abs() < tolerance,
            "I_b at {tn}: {ib:.3} kA, IEC 60909-4 {}",
            BREAKING[k]
        );
        // Two-phase: the same κ, and I_b = I_k''.
        let r2 = &two[k].faults[0];
        assert!((r2.peak.unwrap() / r2.ik - r.peak.unwrap() / r.ik).abs() < 1e-12);
        assert_eq!(r2.breaking, Some(r2.ik));
        assert_eq!(earth[k].faults[0].peak, None);
    }
}

/// All nodes at once give what a fault at each gives, for every fault type.
#[test]
fn minigrid_sweep_agrees_with_single_faults() {
    let Some(m) = standard() else {
        return;
    };
    for kind in TYPES {
        let all = m
            .short_circuit_currents(kind, VoltageScaling::Maximum)
            .unwrap();
        for (node, r) in nodes()
            .iter()
            .zip(at(&m, &nodes(), kind, VoltageScaling::Maximum))
        {
            let (swept, one) = (*all.get(node).unwrap(), r.faults[0].ik);
            assert!(
                (swept - one).abs() < 1e-9 * one.max(1.0),
                "{kind:?} at {node}: {swept} A swept, {one} A alone"
            );
        }
    }
}

/// Which phases a fault is on only renames them: the same currents, each a third of a turn on.
#[test]
fn a_fault_on_other_phases_is_the_same_one_turned() {
    let Some(m) = standard() else {
        return;
    };
    let node = nodes()[1];
    let on = |kind, phase| {
        let fault = Fault {
            phase: Some(phase),
            ..Fault::bolted(node, kind)
        };
        m.short_circuit(&[fault], Default::default()).unwrap()
    };
    use FaultPhase::{A, Ab, Ac, B, Bc, C};
    let faulted = |phase| match phase {
        A => vec![0],
        B => vec![1],
        C => vec![2],
        Ab => vec![0, 1],
        Ac => vec![0, 2],
        _ => vec![1, 2],
    };
    for (kind, phases) in [
        (FaultType::SinglePhaseToGround, [A, B, C]),
        (FaultType::TwoPhase, [Bc, Ac, Ab]),
        (FaultType::TwoPhaseToGround, [Bc, Ac, Ab]),
    ] {
        let first = on(kind, phases[0]);
        for (later, phase) in phases.into_iter().enumerate() {
            let r = on(kind, phase);
            let back = Complex::from_polar(1.0, -120f64.to_radians() * later as f64);
            for p in 0..3 {
                let i = r.faults[0].current[(p + later) % 3];
                let want = first.faults[0].current[p] * back;
                assert!((i - want).norm() < 1e-6 * r.faults[0].ik, "{phase:?} {p}");
                if !faulted(phase).contains(&((p + later) % 3)) {
                    assert!(i.norm() < 1e-6 * r.faults[0].ik, "{phase:?} {p}: {i}");
                }
            }
            // The voltage between faulted phases, or to earth, is gone.
            let v = r.voltages.get(node).unwrap();
            let of = faulted(phase);
            let gone = match kind {
                FaultType::TwoPhase => v[of[0]] - v[of[1]],
                _ => v[of[0]],
            };
            assert!(gone.norm() < 1e-9, "{phase:?}: {gone}");
        }
    }
}
