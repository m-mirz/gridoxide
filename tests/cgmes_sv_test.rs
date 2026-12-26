//! The power flow of CGMES grids against the solution published with them, the SV profile: every
//! node's voltage, and what the generators feed in.

use std::collections::HashMap;

use gridoxide::cgmes::CgmesTopologyMode::{BusBranchFromTp, NodeBreakerFromEq};
use gridoxide::cgmes::model::to_model;
use gridoxide::powerflow::PowerFlowOptions;

mod cgmes_common;
use cgmes_common::{against_sv, conformity, published_output};

const MICRO: &str = "MicroGrid/MicroGid-BaseCase";
const TYPE1: &str = "MicroGrid/MicroGrid-Type1";
const TYPE2: &str = "MicroGrid/MicroGrid-Type2";

/// With the reactive limits, as the published solutions have them, and the same from the TP's nodes
/// as from the switches.
fn compare(name: &str, paths: &[&str], share: f64, [v, angle]: [f64; 2], mvar: f64) {
    let Some(ds) = conformity(paths) else { return };
    for mode in [BusBranchFromTp, NodeBreakerFromEq] {
        let model = to_model(&ds, mode).unwrap_or_else(|e| panic!("{name}: {e}"));
        let options = PowerFlowOptions {
            enforce_q_limits: true,
            max_outer_iter: 60,
            ..Default::default()
        };
        let flow = model
            .power_flow(options)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(flow.converged, "{name} {mode:?}");
        let found = against_sv(&ds, &flow);
        assert!(!found.nodes.is_empty(), "{name}");
        let apart = found.within(share);
        assert!(
            apart.v < v && apart.angle < angle,
            "{name} {mode:?}: {apart:?}"
        );

        let published = published_output(&ds);
        let off = (flow.generators.iter()).filter_map(|(id, f)| {
            let [_, q] = published.get(id)?;
            Some((f.q - q).abs())
        });
        let mut off: Vec<f64> = off.collect();
        off.sort_by(f64::total_cmp);
        if let Some(last) = off.len().checked_sub(1) {
            let off = off[(last as f64 * share).round() as usize];
            assert!(off < mvar, "{name} {mode:?}: {off} MVAr");
        }
    }
}

/// What is solved for the same schedule as published agrees to the digits of the documents.
#[test]
fn small_grids_have_their_published_solution() {
    for name in [
        "MiniGrid/MiniGrid-Merged",
        "PowerFlow/PowerFlow",
        "PST/PST_PhaseTapChangerTable_Type3",
        "PST/PST_PhaseTapChangerLinear_Type1",
        "PST/PST_PhaseTapChangerLinear_Type2",
    ] {
        compare(name, &[name], 1.0, [1e-5, 1e-5], 0.05);
    }
}

/// The merged grids have tie lines between 380 and 400 kV. BE-G1 holds the far side of its step-up
/// transformer, which in Belgium alone is the angle reference.
///
/// Type2 is off by more, at nodes of both countries. What its published state has otherwise is not
/// known.
#[test]
fn microgrid_is_near_its_published_solution() {
    let part = |of: &str, part: &str| format!("{of}/{part}");
    let boundary = part(MICRO, "MicroGrid-BD-MAS");
    let be = part(MICRO, "MicroGrid-BE-MAS");
    let nl = part(MICRO, "MicroGrid-NL-MAS");
    compare("BE", &[&be, &boundary], 1.0, [1e-3, 0.01], 1.0);
    compare("NL", &[&nl, &boundary], 1.0, [1e-3, 0.1], 3.0);
    let merged = part(MICRO, "MicroGrid-BaseCase-Merged");
    compare("merged", &[&merged], 1.0, [1e-3, 0.1], 2.0);
    let merged = part(TYPE1, "MicroGrid-Type1-Merged");
    compare("Type1", &[&merged], 1.0, [1e-3, 0.2], 5.0);

    let boundary = part(TYPE2, "MicroGrid-Type2-BD-MAS");
    let nl = part(TYPE2, "MicroGrid-Type2-NL-MAS");
    compare("Type2 NL", &[&nl, &boundary], 1.0, [1e-3, 0.2], 4.0);
    let be = part(TYPE2, "MicroGrid-Type2-BE-MAS");
    compare("Type2 BE", &[&be, &boundary], 1.0, [0.06, 0.21], 25.0);
    let merged = part(TYPE2, "MicroGrid-Type2-Merged");
    compare("Type2", &[&merged], 1.0, [0.06, 1.5], 30.0);
}

/// SmallGrid, Svedala and RealGrid, of which 99% of the nodes are compared: a few transformers of
/// RealGrid have other data than the published state was made with. Svedala's tables state the changed
/// reactance in ohm where its deviation in percent belongs, 18.56 for 16 and 16%.
#[test]
fn large_grids_are_near_their_published_solutions() {
    let grid = |name: &str| format!("{name}/{name}-Merged");
    compare("SmallGrid", &[&grid("SmallGrid")], 1.0, [5e-3, 0.7], 22.0);
    compare("Svedala", &[&grid("Svedala")], 0.99, [0.02, 2.4], 210.0);
    compare("RealGrid", &[&grid("RealGrid")], 0.99, [6e-3, 0.08], 10.0);
}

/// RealGrid's phase shifters whose table is at end 2, while the impedance it changes, by 3% to 72% at
/// their steps, is at end 1.
#[test]
fn a_table_changes_the_impedance_of_the_other_end() {
    let Some(ds) = conformity(&["RealGrid/RealGrid-Merged"]) else {
        return;
    };
    let model = to_model(&ds, BusBranchFromTp).unwrap();
    // With the reactive limits, as the published state has them.
    let options = PowerFlowOptions {
        enforce_q_limits: true,
        max_outer_iter: 60,
        ..Default::default()
    };
    let flow = model.power_flow(options).unwrap();
    let published: HashMap<&str, f64> = (ds.by_type["SvVoltage"].iter())
        .map(|id| {
            let sv = &ds.entries[id];
            let node = sv.get_ref("SvVoltage.TopologicalNode").unwrap();
            (node, sv.get_f64("SvVoltage.angle").unwrap())
        })
        .collect();
    let mut compared = 0;
    for (id, t) in model.transformers.iter() {
        let at_end_2 = (t.tap.as_ref()).is_some_and(|tap| tap.winding == 0 && tap.table.is_some());
        if !at_end_2 || t.in_service.0 != [true; 2] {
            continue;
        }
        let angle = |node: &str| flow.voltages.get(node).unwrap().angle;
        let here = angle(&t.from) - angle(&t.to);
        let there = published[t.from.as_str()] - published[t.to.as_str()];
        assert!((here - there).abs() < 0.005, "{id}: {here}, not {there}");
        compared += 1;
    }
    assert_eq!(compared, 4);
}

/// SmallGrid has five lines out of service with nothing behind them. The SV has a voltage there, and
/// the model has no supply.
#[test]
fn a_node_behind_a_line_out_of_service_is_dead() {
    let Some(ds) = conformity(&["SmallGrid/SmallGrid-Merged"]) else {
        return;
    };
    let model = to_model(&ds, BusBranchFromTp).unwrap();
    let found = against_sv(&ds, &model.power_flow(Default::default()).unwrap());
    assert_eq!(found.dead.len(), 5);
    for node in &found.dead {
        let mut lines = model
            .lines
            .iter()
            .filter(|(_, l)| l.from == *node || l.to == *node);
        assert!(lines.all(|(_, l)| l.in_service.0 == [false; 2]), "{node}");
    }
}
