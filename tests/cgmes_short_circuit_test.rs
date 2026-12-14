//! IEC 60909 short-circuit currents of a CGMES model (`cgmes::sc`), against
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
use gridoxide::cgmes::sc::{CgmesScOptions, cgmes_to_sc_network};
use gridoxide::cgmes::{CgmesTopologyMode, CimDataset, load_profiles};
use gridoxide::shortcircuit::{
    FaultType, IecFault, IecShortCircuit, VoltageScaling, breaking_current, peak_current,
};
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
        .join("tests/data/CGMES-Test-Configurations/v3.0/MiniGrid/MiniGrid-Merged");
    if !dir.exists() {
        eprintln!("skipping: {} not found", dir.display());
        return None;
    }
    let files = ["EQBD", "EQ", "SSH", "TP"].map(|p| dir.join(format!("MiniGrid_{p}.xml")));
    let paths: Vec<&Path> = files.iter().map(|p| p.as_path()).collect();
    Some(load_profiles(&paths).expect("MiniGrid decodes"))
}

/// The model with G2 at the standard's 100 MVA.
fn minigrid_as_in_the_standard() -> Option<CimDataset> {
    let mut ds = minigrid()?;
    let g2 = ds.entries.get_mut(G2).expect("G2 is in MiniGrid");
    let key = "RotatingMachine.ratedS";
    assert_eq!(g2.get_f64(key), Some(150.0), "the datum this test corrects");
    let old = FieldValue::Text(g2.get_str(key).unwrap().to_string());
    assert!(g2.remove_value(key, &old));
    g2.add_field(key, FieldValue::Text("100".into()));
    Some(ds)
}

fn bolted(node: usize, fault_type: FaultType) -> IecFault {
    IecFault {
        node,
        fault_type,
        z_fault: Complex::new(0.0, 0.0),
    }
}

#[test]
fn minigrid_gives_the_iec_60909_4_currents() {
    let Some(ds) = minigrid_as_in_the_standard() else {
        return;
    };
    let sc = cgmes_to_sc_network(&ds, &CgmesScOptions::default()).expect("converts");
    assert!(sc.report.left_out.is_empty(), "{:?}", sc.report.left_out);
    let solver = IecShortCircuit::new(&sc.network).expect("factors");

    for (tn, three, single) in IEC_60909_4 {
        let node = sc.node_bus[tn];
        let r = solver.fault(
            &bolted(node, FaultType::ThreePhase),
            VoltageScaling::Maximum,
        );
        let ik = r.ik / 1e3;
        assert!(
            (ik - three).abs() < 1e-4 + 1e-6 * three,
            "three-phase at {tn}: {ik:.4} kA, IEC 60909-4 {three} kA"
        );
        if let Some(single) = single {
            let r = solver.fault(
                &bolted(node, FaultType::SinglePhaseToGround),
                VoltageScaling::Maximum,
            );
            let ik = r.ik / 1e3;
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
    let sc = cgmes_to_sc_network(&ds, &CgmesScOptions::default()).expect("converts");
    let factor = |name: &str, factor: &str| {
        let mrid = ds
            .entries
            .values()
            .find(|e| {
                e.get_str("IdentifiedObject.name") == Some(name)
                    && matches!(e.type_name(), "PowerTransformer" | "SynchronousMachine")
            })
            .map(|e| e.mrid().to_string())
            .unwrap_or_else(|| panic!("{name} is in MiniGrid"));
        sc.report
            .corrections
            .iter()
            .find(|c| c.mrid == mrid && c.factor == factor)
            .unwrap_or_else(|| panic!("no {factor} for {name}"))
            .value
    };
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
        let k = factor(name, f);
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
    let Some(ds) = minigrid_as_in_the_standard() else {
        return;
    };
    let run = |scaling| {
        let sc = cgmes_to_sc_network(
            &ds,
            &CgmesScOptions {
                scaling,
                ..Default::default()
            },
        )
        .expect("converts");
        let solver = IecShortCircuit::new(&sc.network).expect("factors");
        IEC_60909_4.map(|(tn, _, _)| {
            solver
                .fault(&bolted(sc.node_bus[tn], FaultType::ThreePhase), scaling)
                .ik
        })
    };
    let max = run(VoltageScaling::Maximum);
    let min = run(VoltageScaling::Minimum);
    for ((tn, _, _), (lo, hi)) in IEC_60909_4.iter().zip(min.iter().zip(max)) {
        assert!(
            *lo > 0.0 && *lo < hi,
            "{tn}: minimum {lo} A, maximum {hi} A"
        );
    }
}

/// What feeds a fault adds up to it: Kirchhoff at the faulted node, in every
/// sequence.
#[test]
fn minigrid_contributions_add_up_at_the_fault() {
    let Some(ds) = minigrid_as_in_the_standard() else {
        return;
    };
    let sc = cgmes_to_sc_network(&ds, &CgmesScOptions::default()).expect("converts");
    let solver = IecShortCircuit::new(&sc.network).expect("factors");
    let node = sc.node_bus[IEC_60909_4[1].0];
    for fault_type in [
        FaultType::ThreePhase,
        FaultType::SinglePhaseToGround,
        FaultType::TwoPhase,
        FaultType::TwoPhaseToGround,
    ] {
        let r = solver.fault(&bolted(node, fault_type), VoltageScaling::Maximum);
        // Into the node from its shunts, minus what leaves through its
        // branches, is what goes into the fault.
        let mut net = [Complex::new(0.0, 0.0); 3];
        let seq = |v: &gridoxide::shortcircuit::SequenceValue| [v.zero, v.positive, v.negative];
        for (sh, i) in sc.network.shunts.iter().zip(&r.shunt_currents) {
            if sh.node == node {
                for (n, i) in net.iter_mut().zip(seq(i)) {
                    *n += i;
                }
            }
        }
        for (b, [from, to]) in sc.network.branches.iter().zip(&r.branch_currents) {
            for (end, i) in [(b.from, from), (b.to, to)] {
                if end == node {
                    for (n, i) in net.iter_mut().zip(seq(i)) {
                        *n -= i;
                    }
                }
            }
        }
        for (n, i) in net.iter().zip(seq(&r.current)) {
            assert!(
                (n - i).norm() < 1e-6 * r.ik,
                "{fault_type:?}: {n} A against {i} A"
            );
        }
    }
}

/// From the switches instead of the TP, the same buses and the same currents.
/// In node-breaker mode each connectivity node finds its bus too, the one of
/// its topological node.
#[test]
fn minigrid_node_breaker_finds_buses_by_connectivity_node() {
    let Some(ds) = minigrid_as_in_the_standard() else {
        return;
    };
    let sc = cgmes_to_sc_network(
        &ds,
        &CgmesScOptions {
            topology: CgmesTopologyMode::NodeBreakerFromEq,
            ..Default::default()
        },
    )
    .expect("converts");
    let mut checked = 0;
    for cn in &ds.by_type["ConnectivityNode"] {
        let Some(tn) = ds.entries[cn].get_ref("ConnectivityNode.TopologicalNode") else {
            continue;
        };
        let tn = tn.trim_start_matches('#').trim_start_matches('_');
        let Some(bus) = sc
            .node_bus
            .iter()
            .find(|(k, _)| k.trim_start_matches('_') == tn)
            .map(|(_, b)| *b)
        else {
            continue;
        };
        let cn_bus = sc
            .node_bus
            .iter()
            .find(|(k, _)| k.trim_start_matches('_') == cn.trim_start_matches('_'));
        assert_eq!(cn_bus.map(|(_, b)| *b), Some(bus), "{cn}");
        checked += 1;
    }
    assert!(checked > 100, "{checked}");
}

#[test]
fn minigrid_node_breaker_gives_the_same_currents() {
    let Some(ds) = minigrid_as_in_the_standard() else {
        return;
    };
    let currents = |topology| {
        let sc = cgmes_to_sc_network(
            &ds,
            &CgmesScOptions {
                topology,
                ..Default::default()
            },
        )
        .expect("converts");
        let solver = IecShortCircuit::new(&sc.network).expect("factors");
        IEC_60909_4.map(|(tn, _, _)| {
            let node = sc.node_bus[tn];
            [FaultType::ThreePhase, FaultType::SinglePhaseToGround]
                .map(|t| solver.fault(&bolted(node, t), VoltageScaling::Maximum).ik)
        })
    };
    let tp = currents(CgmesTopologyMode::BusBranchFromTp);
    let switches = currents(CgmesTopologyMode::NodeBreakerFromEq);
    for (a, b) in tp.iter().flatten().zip(switches.iter().flatten()) {
        assert!(
            (a - b).abs() < 1e-9 * a.max(1.0),
            "{a} A from the TP, {b} A from the switches"
        );
    }
}

/// SmallGrid writes zeros for every machine's short-circuit data. A zero
/// subtransient reactance is no data, not an infinite source: the machines are
/// left out and say so, and nothing feeds a fault.
#[test]
fn a_model_without_machine_data_says_so() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/CGMES-Test-Configurations/v3.0/SmallGrid/SmallGrid-Merged");
    if !dir.exists() {
        eprintln!("skipping: {} not found", dir.display());
        return;
    }
    let files = ["EQBD", "EQ", "SSH", "TP"].map(|p| dir.join(format!("SmallGrid_{p}.xml")));
    let paths: Vec<&Path> = files.iter().map(|p| p.as_path()).collect();
    let ds = load_profiles(&paths).expect("SmallGrid decodes");
    let sc = cgmes_to_sc_network(&ds, &CgmesScOptions::default()).expect("converts");
    let machines = ds.by_type["SynchronousMachine"].len();
    let left_out = sc
        .report
        .left_out
        .iter()
        .filter(|n| n.class == "SynchronousMachine")
        .count();
    assert!(left_out > 0 && left_out <= machines);
    assert!(sc.network.shunts.is_empty());
    let solver = IecShortCircuit::new(&sc.network).expect("factors");
    for node in 0..sc.network.n_nodes() {
        let r = solver.fault(
            &bolted(node, FaultType::ThreePhase),
            VoltageScaling::Maximum,
        );
        assert_eq!(r.ik, 0.0);
    }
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
    let Some(ds) = minigrid_as_in_the_standard() else {
        return;
    };
    let sc = cgmes_to_sc_network(&ds, &CgmesScOptions::default()).expect("converts");
    let fc = cgmes_to_sc_network(
        &ds,
        &CgmesScOptions {
            equivalent_frequency: true,
            ..Default::default()
        },
    )
    .expect("converts");
    let solver = IecShortCircuit::new(&sc.network).expect("factors");
    let at_fc = IecShortCircuit::new(&fc.network).expect("factors");
    for (k, (tn, _, _)) in IEC_60909_4.iter().enumerate() {
        let node = sc.node_bus[*tn];
        assert_eq!(fc.node_bus[*tn], node);
        let r = solver.fault(
            &bolted(node, FaultType::ThreePhase),
            VoltageScaling::Maximum,
        );
        let z1 = at_fc.thevenin_pu(node)[1];
        let ip = peak_current(r.ik, FaultType::ThreePhase, z1).unwrap() / 1e3;
        assert!(
            (ip - PEAK[k]).abs() < 1e-4 + 1e-6 * ip,
            "i_p at {tn}: {ip:.4} kA, IEC 60909-4 {}",
            PEAK[k]
        );
        let ib = breaking_current(&sc.network, &r, &sc.decaying, 0.1) / 1e3;
        let tolerance = if sc.network.u_nom[node] < 20e3 {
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
        let r2 = solver.fault(&bolted(node, FaultType::TwoPhase), VoltageScaling::Maximum);
        let ip2 = peak_current(r2.ik, FaultType::TwoPhase, z1).unwrap();
        assert!((ip2 / r2.ik - ip * 1e3 / r.ik).abs() < 1e-12);
        assert_eq!(breaking_current(&sc.network, &r2, &sc.decaying, 0.1), r2.ik);
        assert_eq!(peak_current(r.ik, FaultType::SinglePhaseToGround, z1), None);
    }
}

/// A sweep gives what a fault at each node gives, for every fault type.
#[test]
fn minigrid_sweep_agrees_with_single_faults() {
    let Some(ds) = minigrid_as_in_the_standard() else {
        return;
    };
    let sc = cgmes_to_sc_network(&ds, &CgmesScOptions::default()).expect("converts");
    let solver = IecShortCircuit::new(&sc.network).expect("factors");
    for fault_type in [
        FaultType::ThreePhase,
        FaultType::SinglePhaseToGround,
        FaultType::TwoPhase,
        FaultType::TwoPhaseToGround,
    ] {
        let swept = solver.sweep(fault_type, VoltageScaling::Maximum);
        assert_eq!(swept.len(), sc.network.n_nodes());
        for (node, ik) in swept.iter().enumerate() {
            let one = solver
                .fault(&bolted(node, fault_type), VoltageScaling::Maximum)
                .ik;
            assert!(
                (ik - one).abs() < 1e-9 * one.max(1.0),
                "{fault_type:?} at {node}: {ik} A swept, {one} A alone"
            );
        }
    }
}
