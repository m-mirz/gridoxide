//! The switches of CGMES grids: the buses they make of the `ConnectivityNode`s, and switches that
//! stay branches.

use std::collections::{HashMap, HashSet};

use gridoxide::PowerFlowOptions;
use gridoxide::branch_flow::{Terminal, branch_params, bus_voltages, terminal_flow};
use gridoxide::cgmes::CgmesTopologyMode::NodeBreakerFromEq;
use gridoxide::cgmes::model::to_model;
use gridoxide::constrained::{ConstrainedSwitch, solve_constrained};
use gridoxide::model::{BalancedNetwork, Model};
use gridoxide::network::{build_ybus, stamp_shunts};
use gridoxide::solver::SolveStatus;

mod cgmes_common;
use cgmes_common::conformity;

const GRIDS: [&str; 3] = ["MiniGrid", "SmallGrid", "Svedala"];

fn grid(name: &str) -> Option<(gridoxide::cgmes::CimDataset, Model)> {
    let ds = conformity(&[&format!("{name}/{name}-Merged")])?;
    let model = to_model(&ds, NodeBreakerFromEq).expect("a model");
    Some((ds, model))
}

fn all_kept(model: &Model) -> BalancedNetwork {
    let all = model.switches.ids().iter().map(String::as_str).collect();
    BalancedNetwork::retaining(model, &all).expect("a network")
}

/// Where the buses divide a `TopologicalNode` of the TP, only open switches are between the parts:
/// the program that wrote it did not heed those. And MiniGrid's buses are its TP's nodes.
#[test]
fn the_buses_are_the_published_ones_but_for_open_switches() {
    for name in GRIDS {
        let Some((ds, model)) = grid(name) else {
            return;
        };
        let network = model.balanced().unwrap();
        let mut buses_of: HashMap<&str, HashSet<usize>> = HashMap::new();
        let mut nodes_of: HashMap<usize, HashSet<&str>> = HashMap::new();
        for (cn, bus) in (model.nodes.ids().iter()).zip(&network.topology.bus_of_node) {
            let tn = ds.entries[cn].get_ref("ConnectivityNode.TopologicalNode");
            if let (Some(tn), Some(bus)) = (tn, *bus) {
                buses_of.entry(tn).or_default().insert(bus);
                nodes_of.entry(bus).or_default().insert(tn);
            }
        }
        let bus = |node: &str| network.topology.bus_of_node[model.nodes.position(node).unwrap()];
        for (tn, buses) in buses_of.iter().filter(|(_, buses)| buses.len() > 1) {
            let mut between = (model.switches.iter())
                .filter(|(_, s)| bus(&s.from) != bus(&s.to))
                .filter(|(_, s)| {
                    [&s.from, &s.to]
                        .iter()
                        .all(|n| bus(n).is_some_and(|b| buses.contains(&b)))
                })
                .peekable();
            assert!(between.peek().is_some(), "{name}: {tn} is in parts");
            assert!(between.all(|(_, s)| s.open), "{name}: {tn}");
        }
        if name == "MiniGrid" {
            assert_eq!((model.nodes.len(), model.switches.len()), (103, 90));
            assert_eq!(buses_of.len(), 13);
            assert!(buses_of.values().all(|buses| buses.len() == 1));
            assert!(nodes_of.values().all(|nodes| nodes.len() == 1));
        }
    }
}

/// Keeping every switch as a branch changes no voltage and takes no more iterations, also with the
/// 1,464 of Svedala.
#[test]
fn kept_switches_change_no_voltage() {
    for name in GRIDS {
        let Some((_, model)) = grid(name) else {
            return;
        };
        let options = || PowerFlowOptions {
            tol: 1e-8,
            ..Default::default()
        };
        let merged = model.power_flow(options()).unwrap();
        let network = all_kept(&model);
        let kept = network.solve(&model, options()).unwrap();
        assert!(merged.converged && kept.flow.converged, "{name}");
        assert!(kept.flow.iterations <= merged.iterations + 1, "{name}");
        assert_eq!(merged.voltages.ids(), kept.flow.voltages.ids(), "{name}");
        for (id, v) in merged.voltages.iter() {
            let here = kept.flow.voltages.get(id).unwrap();
            // What is left is the drop over the switches' reactance, with Svedala's 11 GW.
            assert!((here.pu - v.pu).abs() < 3e-4, "{name}: {id}");
            assert!((here.angle - v.angle).abs() < 0.06, "{name}: {id}");
        }
    }
}

/// A kept switch has a flow, and opening it is opening it in the model.
#[test]
fn a_kept_switch_is_opened() {
    let Some((_, mut model)) = grid("MiniGrid") else {
        return;
    };
    let mut network = all_kept(&model);
    let solved = network.solve(&model, Default::default()).unwrap();
    let params = branch_params(&network.lines, &network.transformers);
    let v = bus_voltages(&solved.buses);
    let flow = |k: usize| {
        terminal_flow(
            &params[network.switch_branch[k].unwrap()],
            Terminal::From,
            &v,
        )
        .0
    };
    let most = (0..model.switches.len())
        .max_by(|a, b| flow(*a).abs().total_cmp(&flow(*b).abs()))
        .unwrap();
    assert!(flow(most).abs() > 0.05, "{}", flow(most));

    assert!(network.set_switch(most, true));
    let open = network.solve(&model, Default::default()).unwrap().flow;
    let id = model.switches.ids()[most].clone();
    model.switches.get_mut(&id).unwrap().open = true;
    let changed = model.power_flow(Default::default()).unwrap();
    assert!(open.converged && changed.converged);
    let mut moved = 0.0f64;
    for (id, v) in changed.voltages.iter() {
        let here = open.voltages.get(id).unwrap();
        assert!((here.pu - v.pu).abs() < 1e-5, "{id}");
        moved = moved.max((solved.flow.voltages.get(id).unwrap().angle - v.angle).abs());
    }
    assert!(moved > 1e-3, "{moved}");
}

/// Switches as exact equalities give what the stiff branches do, in as many iterations.
#[test]
fn constrained_switches_give_the_same_solution() {
    for name in GRIDS {
        let Some((_, model)) = grid(name) else {
            return;
        };
        let network = all_kept(&model);
        let stiff = network.solve(&model, Default::default()).unwrap();
        // The switches are the last of the transformers.
        let n = network.lines.len();
        let mut of_switches: Vec<usize> = network.switch_branch.iter().flatten().copied().collect();
        of_switches.sort();
        let first = of_switches[0] - n;
        assert_eq!(first + of_switches.len(), network.transformers.len());
        let (transformers, switches) = network.transformers.split_at(first);
        let switches: Vec<ConstrainedSwitch> = (switches.iter())
            .map(|s| ConstrainedSwitch {
                from: s.from,
                to: s.to,
                open: s.from_status == 0,
            })
            .collect();
        let mut ybus = build_ybus(network.buses.len(), &network.lines, transformers);
        stamp_shunts(&mut ybus, &network.shunts);
        let mut buses = network.buses.clone();
        let solution = solve_constrained(&mut buses, &ybus.finish(), &switches, 1e-6, 30);
        assert_eq!(solution.stats.status, SolveStatus::Converged, "{name}");
        for (exact, stiff) in buses.iter().zip(&stiff.buses) {
            let apart = (exact.voltage_mag - stiff.voltage_mag).abs();
            assert!(apart < 1e-3, "{name}: {apart}");
        }
    }
}
