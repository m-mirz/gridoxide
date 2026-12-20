//! CGMES read into a [`Model`](gridoxide::model::Model), against [`cgmes_to_network_with`] on the
//! same profiles: every branch's admittances, and every node's voltage.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

use gridoxide::branch_flow::{Terminal, branch_params};
use gridoxide::cgmes::CgmesTopologyMode::{self, BusBranchFromTp, NodeBreakerFromEq};
use gridoxide::cgmes::model::to_model;
use gridoxide::cgmes::{CgmesNetwork, CimDataset};
use gridoxide::cgmes::{
    cgmes_resolve_dc_converters_with, cgmes_to_network_with, load_profiles, out_of_service,
};
use gridoxide::model::{ConverterControl, Model, Table};
use gridoxide::solver::{IslandStatus, SolveStatus};
use gridoxide::{PowerFlowOptions, RemoteControlData, TapData, run_power_flow_with_remote};
use num_complex::Complex;

const S_BASE: f64 = 100e6;

fn data(dir: &str) -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(dir);
    if !dir.exists() {
        eprintln!("skipping: {} not found", dir.display());
        return None;
    }
    Some(dir)
}

fn decode(dirs: &[PathBuf]) -> CimDataset {
    let mut paths: Vec<PathBuf> = dirs
        .iter()
        .flat_map(|dir| std::fs::read_dir(dir).expect("a directory of profiles"))
        .map(|f| f.expect("a directory entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "xml"))
        .collect();
    paths.sort();
    let refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    load_profiles(&refs).expect("decoding the profiles")
}

fn merge_ssh(ds: &mut CimDataset, objects: &str) {
    let ssh = format!(
        r##"<rdf:RDF xmlns:cim="http://iec.ch/TC57/CIM100#" xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">{objects}</rdf:RDF>"##
    );
    ds.merge(CimDataset::decode_str(&ssh).expect("an SSH"));
}

/// What a comparison found, so that a test can say how much it covered.
#[derive(Debug, Default)]
struct Compared {
    branches: usize,
    half_open: usize,
    voltages: usize,
    converged: bool,
}

/// What a `Y` block has in siemens at the ends' own voltages, whatever the per-unit bases.
fn siemens(y: [Complex<f64>; 4], u: [f64; 2]) -> [Complex<f64>; 4] {
    let s = S_BASE;
    [
        y[0] * s / (u[0] * u[0]),
        y[1] * s / (u[0] * u[1]),
        y[2] * s / (u[1] * u[0]),
        y[3] * s / (u[1] * u[1]),
    ]
}

fn compare(name: &str, ds: &CimDataset, mode: CgmesTopologyMode) -> Compared {
    let mut net = cgmes_to_network_with(ds, S_BASE, mode).unwrap_or_else(|e| panic!("{name}: {e}"));
    let mut model = to_model(ds, mode).unwrap_or_else(|e| panic!("{name}: {e}"));
    // The network has none: they are compared on their own.
    model.converters = Table::default();
    let mut compared = Compared::default();
    compare_branches(name, &mut net, &model, &mut compared);
    compare_voltages(name, ds, &net, &model, &mut compared);
    compared
}

fn compare_branches(name: &str, net: &mut CgmesNetwork, model: &Model, compared: &mut Compared) {
    let balanced = model.balanced().unwrap_or_else(|e| panic!("{name}: {e}"));
    let theirs = branch_params(&net.lines, &net.transformers);
    let ours = branch_params(&balanced.lines, &balanced.transformers);
    // A leg of a three-winding transformer has its end's id there, and is compared by the solution.
    let mut ends: HashMap<&str, [Option<(usize, Terminal)>; 2]> = HashMap::new();
    ends.extend(
        model
            .lines
            .ids()
            .iter()
            .map(String::as_str)
            .zip(balanced.line_ends.iter().copied()),
    );
    ends.extend(
        (model.transformers.ids().iter().map(String::as_str))
            .zip(balanced.transformer_ends.iter().copied()),
    );
    let mut legs = 0;
    for (flat, id) in net.branch_ids.iter().enumerate() {
        let Some(of) = ends.remove(id.as_str()) else {
            legs += 1;
            continue;
        };
        compared.branches += 1;
        let Some((at, _)) = of[0].or(of[1]) else {
            // Open at both ends, which only a transformer is in the other network.
            let t = &net.transformers[flat - net.lines.len()];
            assert_eq!((t.from_status, t.to_status), (0, 0), "{name}: {id}");
            continue;
        };
        if of.contains(&None) {
            // A line open at one end is all its shunt there in the other network, and here half of
            // it with the other half behind the line's impedance. For the voltages, the other takes
            // ours.
            if let Some(line) = net.lines.get_mut(flat) {
                let (theirs, ours) = (line.clone(), &balanced.lines[at]);
                assert_eq!(
                    (theirs.from, ours.from),
                    (theirs.to, ours.to),
                    "{name}: {id}"
                );
                let (a, b) = (theirs.b_shunt, ours.b_shunt);
                assert!(
                    (a - b).abs() <= 0.02 * a.abs(),
                    "{name}: {id}: {a} there, {b} here"
                );
                (line.b_shunt, line.g_shunt) = (ours.b_shunt, ours.g_shunt);
                compared.half_open += 1;
            }
            continue;
        }
        let y = |p: &gridoxide::branch_flow::BranchParams, buses: &[gridoxide::types::Bus]| {
            siemens(p.y, [buses[p.from].u_rated, buses[p.to].u_rated])
        };
        let a = y(&theirs[flat], &net.buses);
        let b = y(&ours[at], &balanced.buses);
        let scale = a.iter().map(|y| y.norm()).fold(0.0, f64::max);
        for (a, b) in a.iter().zip(&b) {
            assert!(
                (a - b).norm() <= 1e-9 * scale,
                "{name}: branch {id}: {a} S there, {b} S here"
            );
        }
    }
    let three: usize = model
        .transformers3
        .iter()
        .map(|(_, t)| t.nodes.iter().filter(|n| !n.ends_with("(no node)")).count())
        .sum();
    assert_eq!(legs, three, "{name}: legs of three-winding transformers");
    let rest: Vec<_> = ends.iter().filter(|(_, e)| **e != [None; 2]).collect();
    assert!(rest.is_empty(), "{name}: only in the model: {rest:?}");
}

fn compare_voltages(
    name: &str,
    ds: &CimDataset,
    net: &CgmesNetwork,
    model: &Model,
    compared: &mut Compared,
) {
    let options = PowerFlowOptions {
        control_remote_voltage: true,
        ..Default::default()
    };
    let report = run_power_flow_with_remote(
        net.buses.clone(),
        &net.lines,
        &net.transformers,
        &net.shunts,
        TapData::none(),
        RemoteControlData {
            machines: &net.voltage_control.machines,
        },
        options.clone(),
    );
    let result = model
        .power_flow(options)
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    let theirs = report.stats.status == SolveStatus::Converged;
    assert_eq!(
        theirs, result.converged,
        "{name}: converged there, and here"
    );
    compared.converged = result.converged;
    if !theirs {
        return;
    }
    let mut dead: HashSet<usize> = report
        .islands
        .iter()
        .filter(|i| i.status == IslandStatus::NoReferenceBus)
        .flat_map(|i| i.bus_indices.iter().copied())
        .collect();
    dead.extend(
        (report.buses.iter())
            .filter(|b| b.voltage_mag == 0.0)
            .map(|b| b.idx),
    );
    // The SV's islands say what is dead there, and a machine alone on such a node comes back as a
    // reference of its own. Here it has none.
    let islands = ds.by_type.get("TopologicalIsland");
    let alive: HashSet<&str> = (islands.into_iter().flatten())
        .flat_map(|id| ds.entries[id].get_refs("TopologicalIsland.TopologicalNodes"))
        .map(|tn| tn.as_ref())
        .collect();
    if !alive.is_empty() {
        dead.extend(
            net.node_bus
                .iter()
                .filter(|(tn, _)| !alive.contains(tn.as_str()))
                .map(|(_, bus)| *bus),
        );
    }
    // Several nodes may be one bus there, so each terminal is looked up.
    let mut apart: BTreeMap<&str, f64> = BTreeMap::new();
    for (terminal, bus) in &net.terminal_bus {
        if dead.contains(bus) || report.buses[*bus].u_rated == 0.0 {
            continue;
        }
        let t = &ds.entries[terminal];
        let cn = t.get_ref("Terminal.ConnectivityNode");
        let tn = t.get_ref("Terminal.TopologicalNode").or_else(|| {
            ds.entries
                .get(cn?)?
                .get_ref("ConnectivityNode.TopologicalNode")
        });
        let node = [cn, tn]
            .into_iter()
            .flatten()
            .find_map(|node| Some((node, result.voltages.get(node)?)));
        let Some((node, here)) = node else {
            let equipment = t.get_ref("Terminal.ConductingEquipment");
            panic!("{name}: no voltage at terminal {terminal} of {equipment:?}");
        };
        let there = &report.buses[*bus];
        let a = Complex::from_polar(there.voltage_mag * there.u_rated / 1e3, there.voltage_ang);
        let b = Complex::from_polar(here.kv, here.angle.to_radians());
        apart.insert(node, (a - b).norm() / (there.u_rated / 1e3));
    }
    compared.voltages = apart.len();
    let (node, worst) = apart
        .iter()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap_or_else(|| panic!("{name}: no voltage to compare"));
    assert!(*worst < 1e-8, "{name}: node {node} is {worst} pu apart");
}

fn conformity(dir: &str) -> Option<PathBuf> {
    data(&format!("CGMES-Test-Configurations/v3.0/{dir}"))
}

#[test]
fn the_conformity_grids_are_what_the_network_reader_makes_of_them() {
    for (dir, branches) in [
        ("MicroGrid/MicroGid-BaseCase/MicroGrid-BaseCase-Merged", 19),
        ("MicroGrid/MicroGrid-Type1/MicroGrid-Type1-Merged", 19),
        ("MicroGrid/MicroGrid-Type2/MicroGrid-Type2-Merged", 27),
        ("MiniGrid/MiniGrid-Merged", 11),
        ("SmallGrid/SmallGrid-Merged", 194),
        ("Svedala/Svedala-Merged", 141),
        ("PowerFlow/PowerFlow", 2),
        ("PST/PST_PhaseTapChangerTable_Type3", 2),
        ("PST/PST_PhaseTapChangerLinear_Type1", 2),
        ("PST/PST_PhaseTapChangerLinear_Type2", 2),
    ] {
        let Some(path) = conformity(dir) else { return };
        let ds = decode(&[path]);
        for mode in [BusBranchFromTp, NodeBreakerFromEq] {
            let compared = compare(dir, &ds, mode);
            assert!(compared.converged, "{dir} {mode:?}");
            assert_eq!(compared.branches, branches, "{dir} {mode:?}");
        }
    }
}

/// Its 201 nodes without supply would leave Newton's method a start it does not get away from.
#[test]
fn realgrid_is_what_the_network_reader_makes_of_it() {
    let Some(path) = conformity("RealGrid/RealGrid-Merged") else {
        return;
    };
    let compared = compare("RealGrid", &decode(&[path]), BusBranchFromTp);
    assert!(compared.converged);
    assert!(compared.half_open > 500, "{compared:?}");
    assert!(compared.voltages > 6000, "{compared:?}");
}

#[test]
fn the_cases_with_dynamics_are_what_the_network_reader_makes_of_them() {
    for case in ["ieee14", "kundur13"] {
        let Some(path) = data(&format!("benchmark-grids/cgmes-dynamics/{case}")) else {
            return;
        };
        assert!(compare(case, &decode(&[path]), CgmesTopologyMode::Auto).converged);
    }
}

fn relicapgrid(areas: &[&str]) -> Option<CimDataset> {
    let root = data("relicapgrid/Instance")?;
    let areas = areas.iter().chain(&["commonData"]);
    let dirs: Vec<PathBuf> = areas.map(|a| root.join(a).join("Grid/cimxml")).collect();
    Some(decode(&dirs))
}

/// Each IGM of ReliCapGrid, and all of them merged, where one angle reference is kept of those that
/// meet and the injections at the boundaries between them go.
///
/// Espheim is compared from the TP only, alone and merged: its switches connect a machine the SV has
/// on a dead node, which the network reader then has as a second angle reference
/// (`where_the_tp_and_the_switches_disagree_two_references_meet`), and the model does not.
/// Jotunheim is converters, which are left out here.
#[test]
fn relicapgrid_is_what_the_network_reader_makes_of_it() {
    let igms = [
        "Belgovia",
        "Britheim",
        "Espheim",
        "Galia",
        "Nordheim",
        "Portheim",
        "Svedala",
        "Jotunheim",
        "DC-Espheim-Svedala",
        "DC-Nordheim-Galia",
    ];
    for igm in igms {
        let Some(ds) = relicapgrid(&[igm]) else {
            return;
        };
        assert!(compare(igm, &ds, BusBranchFromTp).converged, "{igm}");
        if !["Espheim", "Jotunheim"].contains(&igm) {
            assert!(compare(igm, &ds, NodeBreakerFromEq).converged, "{igm}");
        }
    }
    let merged = relicapgrid(&igms).expect("the submodule is there");
    assert!(compare("merged", &merged, BusBranchFromTp).converged);
    let model = to_model(&merged, BusBranchFromTp).unwrap();
    let unused = |(_, l): &(&str, &gridoxide::model::Load)| !l.in_service;
    assert!(model.loads.iter().filter(unused).count() >= 29);

    let without_espheim: Vec<&str> = (igms.into_iter()).filter(|i| *i != "Espheim").collect();
    let merged = relicapgrid(&without_espheim).expect("the submodule is there");
    assert!(compare("merged", &merged, NodeBreakerFromEq).converged);

    // From Espheim's switches the model has one reference per connected part, and solves.
    let espheim = to_model(&relicapgrid(&["Espheim"]).unwrap(), NodeBreakerFromEq).unwrap();
    let result = espheim.power_flow(PowerFlowOptions::default()).unwrap();
    assert!(result.converged);
}

/// The largest difference of two solutions at a node, per unit, and how many nodes only one has.
fn apart(a: &Model, b: &Model) -> (f64, usize) {
    let solve = |m: &Model| {
        m.power_flow(PowerFlowOptions::default())
            .expect("a power flow")
    };
    let (a, b) = (solve(a), solve(b));
    assert!(a.converged && b.converged);
    let at = |v: &gridoxide::model::Voltage<f64>| Complex::from_polar(v.pu, v.angle.to_radians());
    let both = a
        .voltages
        .iter()
        .filter_map(|(id, v)| Some((at(v), at(b.voltages.get(id)?))));
    let both: Vec<f64> = both.map(|(a, b)| (a - b).norm()).collect();
    let alone = a.voltages.len() + b.voltages.len() - 2 * both.len();
    (both.into_iter().fold(0.0, f64::max), alone)
}

/// Operating a breaker and changing a load in the model gives what the same change in the
/// documents gives.
#[test]
fn a_changed_model_is_the_model_of_the_changed_documents() {
    let Some(mut ds) = relicapgrid(&["Svedala"]) else {
        return;
    };
    let before = to_model(&ds, CgmesTopologyMode::Auto).unwrap();
    let mut breakers: Vec<String> = (ds.by_type["Breaker"].iter())
        .filter(|id| before.switches.get(id).is_some_and(|s| !s.open))
        .cloned()
        .collect();
    breakers.sort();
    let mut moved = 0;
    for breaker in breakers.iter().take(8) {
        let state = |open: bool| {
            format!(
                r##"<cim:Breaker rdf:about="#{breaker}"><cim:Switch.open>{open}</cim:Switch.open></cim:Breaker>"##
            )
        };
        merge_ssh(&mut ds, &state(true));
        let read = to_model(&ds, CgmesTopologyMode::Auto).unwrap();
        merge_ssh(&mut ds, &state(false));
        let mut changed = before.clone();
        changed.switches.get_mut(breaker).unwrap().open = true;
        let (difference, alone) = apart(&read, &changed);
        assert!(
            difference < 1e-9 && alone == 0,
            "{breaker}: {difference}, {alone}"
        );
        moved += usize::from(apart(&before, &changed) != (0.0, 0));
    }
    assert!(moved >= 5, "{moved} of 8 breakers change anything");

    let (load, p) = before
        .loads
        .iter()
        .find(|(id, l)| ds.by_type["ConformLoad"].iter().any(|m| m == id) && l.p.total() > 1.0)
        .map(|(id, l)| (id.to_string(), l.p.total() + 20.0))
        .expect("a load");
    merge_ssh(
        &mut ds,
        &format!(
            r##"<cim:ConformLoad rdf:about="#{load}"><cim:EnergyConsumer.p>{p}</cim:EnergyConsumer.p></cim:ConformLoad>"##
        ),
    );
    let read = to_model(&ds, CgmesTopologyMode::Auto).unwrap();
    let mut changed = before.clone();
    changed.loads.get_mut(&load).unwrap().p = p.into();
    assert_eq!(apart(&read, &changed), (0.0, 0));
    assert!(apart(&before, &changed).0 > 1e-6);
}

/// BE-G1, on a 10.5 kV node, holds the 115.5 kV side of its own step-up transformer, with the
/// reactive power that takes.
#[test]
fn a_generator_holds_the_voltage_of_another_node() {
    let Some(path) = conformity("MicroGrid/MicroGrid-Type1/MicroGrid-Type1-Merged") else {
        return;
    };
    let model = to_model(&decode(&[path]), BusBranchFromTp).unwrap();
    let remote = |(_, g): &(&str, &gridoxide::model::Generator)| g.voltage_node.is_some();
    let (id, g) = model.generators.iter().find(remote).expect("BE-G1");
    let result = model.power_flow(PowerFlowOptions::default()).unwrap();
    let held = result
        .voltages
        .get(g.voltage_node.as_ref().unwrap())
        .unwrap();
    assert!((held.kv - g.voltage.unwrap()).abs() < 0.01, "{held:?}");
    assert!((held.kv - 115.5).abs() < 0.01, "{held:?}");
    let output = result.generators.get(id).unwrap();
    assert!((output.q - g.q.total()).abs() > 10.0, "{output:?}");
}

/// A shifter's table turns the voltage, and moving the position in the model moves the flow.
#[test]
fn a_tap_position_is_changed_in_the_model() {
    let Some(path) = conformity("PST/PST_PhaseTapChangerTable_Type3") else {
        return;
    };
    let mut model = to_model(&decode(&[path]), BusBranchFromTp).unwrap();
    let (id, position, low) = model
        .transformers
        .iter()
        .find_map(|(id, t)| {
            let tap = t.tap.as_ref()?;
            let turns = tap.table.as_ref()?.iter().any(|s| s.angle.abs() > 1.0);
            turns.then(|| (id.to_string(), tap.position, tap.low))
        })
        .expect("a phase shifter");
    let flow = |m: &Model| {
        let result = m.power_flow(PowerFlowOptions::default()).unwrap();
        assert!(result.converged);
        result.transformers.get(&id).unwrap()[0].p
    };
    let before = flow(&model);
    assert_ne!(position, low);
    model
        .transformers
        .get_mut(&id)
        .unwrap()
        .tap
        .as_mut()
        .unwrap()
        .position = low;
    assert!((flow(&model) - before).abs() > 1.0);
}

/// Moved to hold what their controls say, the tap changers end where the network reader's do.
#[test]
fn tap_changers_hold_what_they_do_with_the_network_reader() {
    for (dir, controls) in [
        ("Svedala/Svedala-Merged", 11),
        ("PST/PST_PhaseTapChangerTable_Type3", 1),
        ("PST/PST_PhaseTapChangerLinear_Type1", 1),
        ("PST/PST_PhaseTapChangerLinear_Type2", 1),
        ("SmallGrid/SmallGrid-Merged", 0),
        // Its only control is switched off.
        ("PowerFlow/PowerFlow", 0),
    ] {
        let Some(path) = conformity(dir) else { return };
        let ds = decode(&[path]);
        let options = || PowerFlowOptions {
            control_taps: true,
            max_outer_iter: 60,
            ..Default::default()
        };
        let net = cgmes_to_network_with(&ds, S_BASE, BusBranchFromTp).unwrap();
        let there = gridoxide::run_power_flow(
            net.buses.clone(),
            &net.lines,
            &net.transformers,
            &net.shunts,
            gridoxide::TapData {
                changers: &net.tap_changers,
                regulation: &net.regulation,
            },
            options(),
        );
        let mut there: Vec<(i32, i32, String)> = (there.outer.iter().flat_map(|o| &o.taps))
            .map(|c| {
                (
                    c.initial_position,
                    c.final_position,
                    format!("{:?}", c.outcome),
                )
            })
            .collect();
        let model = to_model(&ds, BusBranchFromTp).unwrap();
        let here = model.power_flow(options()).unwrap();
        assert!(here.converged && here.iterations > 0, "{dir}");
        let mut here: Vec<(i32, i32, String)> = (here.taps.iter())
            .map(|t| (t.before, t.position, format!("{:?}", t.outcome)))
            .collect();
        there.sort();
        here.sort();
        assert_eq!(here.len(), controls, "{dir}");
        assert_eq!(here, there, "{dir}");
    }
}

/// MicroGrid's `GeneratingUnit`s, `VoltageLevel`s and `CurrentLimit`s as the limits of what they are
/// for.
#[test]
fn limits_are_read_with_the_equipment() {
    let Some(path) = conformity("MicroGrid/MicroGrid-Type1/MicroGrid-Type1-Merged") else {
        return;
    };
    let model = to_model(&decode(&[path]), BusBranchFromTp).unwrap();
    for (id, g) in model.generators.iter() {
        assert!(g.p_min.unwrap() <= g.p_max.unwrap(), "{id}");
    }
    let highest = model
        .nodes
        .iter()
        .filter_map(|(_, n)| Some(n.v_max? / n.kv));
    let highest: Vec<f64> = highest.collect();
    assert_eq!(highest.len(), 12);
    assert!(
        highest.iter().all(|v| (v - 1.1).abs() < 1e-9),
        "{highest:?}"
    );
    let ends = (model.lines.iter().flat_map(|(_, l)| l.rating_a))
        .chain(model.transformers.iter().flat_map(|(_, t)| t.rating_a))
        .chain(model.transformers3.iter().flat_map(|(_, t)| t.rating_a));
    assert!(ends.into_iter().all(|amps| amps.is_some_and(|a| a > 0.0)));
}

/// The published state of two of ReliCapGrid's DC links: a bipole whose neutral carries the current
/// of both poles, and a symmetrical monopole without earth. That of the third, between Espheim and
/// Svedala, has 29 MW on the DC side of a converter and 10 MW on its AC side.
///
/// What the converters hold is taken from the published state, since the SSH's set-points are not
/// those it was solved for.
#[test]
fn dc_links_are_in_their_published_state() {
    for (area, converters) in [("DC-Nordheim-Galia", 4), ("Britheim", 2)] {
        let Some(ds) = relicapgrid(&[area]) else {
            return;
        };
        let mut model = to_model(&ds, BusBranchFromTp).unwrap();
        let ids = model.converters.ids().to_vec();
        assert_eq!(ids.len(), converters, "{area}");
        let published = |id: &str, key: &str| {
            let value = ds.entries[id].get_f64(&format!("ACDCConverter.{key}"));
            value.unwrap_or_else(|| panic!("{area}: {id} has no {key}"))
        };
        for id in &ids {
            let target = match model.converters.get(id).unwrap().control {
                ConverterControl::DcVoltage { .. } => ConverterControl::DcVoltage {
                    target: published(id, "udc"),
                },
                _ => ConverterControl::Power {
                    target: published(id, "p"),
                },
            };
            model.converters.get_mut(id).unwrap().control = target;
        }
        let result = model.power_flow(PowerFlowOptions::default()).unwrap();
        for id in &ids {
            let c = result.converters.get(id).unwrap();
            for (what, here, there, within) in [
                ("udc", c.dc_kv, published(id, "udc"), 2e-3),
                ("idc", c.dc_current, published(id, "idc"), 0.02),
                ("p", c.p, published(id, "p"), 0.03),
                ("poleLossP", c.loss, published(id, "poleLossP"), 0.03),
            ] {
                assert!(
                    (here - there).abs() < within,
                    "{area}: {id}: {what} is {here}, published {there}"
                );
            }
        }
    }
}

/// Where the return is earthed at both ends, which is all the network reader has, the converters
/// inject there what they do here, also with a link's line out.
#[test]
fn earthed_dc_links_are_those_of_the_network_reader() {
    let read = || relicapgrid(&["DC-Espheim-Svedala"]);
    let (Some(link), Some(mut open)) = (read(), read()) else {
        return;
    };
    let line = open.by_type["DCLineSegment"][0].clone();
    let out = out_of_service(&open.entries[&line]);
    open.entries.insert(line, out);
    let mut cases = vec![("link", link), ("link without its line", open)];
    if let Some(dir) = conformity("MicroGrid/MicroGrid-Type2/MicroGrid-Type2-HVDC-MAS") {
        let boundary = dir.join("../MicroGrid-Type2-BD-MAS");
        cases.push(("MicroGrid", decode(&[dir, boundary])));
    }
    for (name, ds) in cases {
        let net = cgmes_to_network_with(&ds, S_BASE, BusBranchFromTp).unwrap();
        let mut with = net.buses.clone();
        cgmes_resolve_dc_converters_with(&ds, &mut with, S_BASE, BusBranchFromTp).unwrap();
        let model = to_model(&ds, BusBranchFromTp).unwrap();
        let result = model.power_flow(PowerFlowOptions::default()).unwrap();
        let mut here = vec![Complex::new(0.0, 0.0); with.len()];
        for (id, c) in result.converters.iter() {
            let at = net.node_bus[&model.converters.get(id).unwrap().node];
            here[at] -= Complex::new(c.p, c.q) / 100.0;
        }
        for (k, here) in here.iter().enumerate() {
            let there = Complex::new(
                with[k].p_spec - net.buses[k].p_spec,
                with[k].q_spec - net.buses[k].q_spec,
            );
            assert!((here - there).norm() < 1e-7, "{name}: {here}, {there}");
        }
        let carries = here.iter().filter(|s| s.re.abs() > 0.05).count();
        assert_eq!(
            carries,
            if name.contains("without") { 0 } else { 2 },
            "{name}"
        );
    }
}

/// The areas with how many nodes are in each and what it is to export, and how many are in none.
///
/// A tie flow is at the boundary, where two areas' lines meet at one node: the area is what is at
/// the other end of the line. MicroGrid's five border nodes are in neither.
#[test]
fn control_areas_are_what_their_tie_flows_enclose() {
    type Areas = &'static [(&'static str, usize, f64)];
    let small: Areas = &[("_CA_GB", 164, 210.0)];
    let type1: Areas = &[("BE", 7, -236.9771), ("NL", 5, 236.9771)];
    let type2: Areas = &[
        ("BE", 11, -237.9488),
        ("HVDC", 4, -8.148909),
        ("NL", 5, 247.346),
    ];
    let mut cases = Vec::new();
    for (dir, areas, outside) in [
        ("MicroGrid/MicroGrid-Type1/MicroGrid-Type1-Merged", type1, 5),
        ("MicroGrid/MicroGrid-Type2/MicroGrid-Type2-Merged", type2, 6),
        ("MiniGrid/MiniGrid-Merged", &[("_CA_A1", 11, 0.0)], 2),
        ("SmallGrid/SmallGrid-Merged", small, 3),
        // Its area has no tie flow, so nothing says where it ends.
        ("Svedala/Svedala-Merged", &[], 191),
    ] {
        cases.extend(conformity(dir).map(|path| (dir, decode(&[path]), areas, outside)));
    }
    let igms = ["Belgovia", "Britheim", "Galia", "Nordheim", "Svedala"];
    // Nordheim's only tie flow is at a machine, which says nothing about where the area ends.
    let merged: Areas = &[
        ("Belgovia", 7, -222.25),
        ("Britheim", 2, 99.9),
        ("Galia", 5, -92.7),
        ("Svedala", 230, 622.5),
    ];
    cases.extend(relicapgrid(&igms).map(|ds| ("ReliCapGrid", ds, merged, 18)));
    for (name, ds, areas, outside) in cases {
        let model = to_model(&ds, BusBranchFromTp).unwrap();
        let within = |area: Option<&str>| {
            let nodes = model.nodes.iter();
            nodes.filter(|(_, n)| n.area.as_deref() == area).count()
        };
        let mut found: Vec<_> = (model.areas.iter())
            .map(|(id, a)| {
                (
                    a.name.as_deref().unwrap(),
                    within(Some(id)),
                    a.export.unwrap(),
                )
            })
            .collect();
        found.sort_by_key(|area| area.0);
        assert_eq!(found, areas, "{name}");
        assert_eq!(within(None), outside, "{name}");
        let left_out =
            |note: &String| note.starts_with("control area") && note.contains("left out");
        assert_eq!(
            model.notes.iter().any(left_out),
            name.starts_with("Svedala") || name == "ReliCapGrid",
            "{name}: {:?}",
            model.notes
        );
    }
}

/// SmallGrid's published state is on its schedule, and MicroGrid's is not until it is held.
#[test]
fn control_areas_export_what_their_documents_schedule() {
    let Some(dir) = conformity("SmallGrid/SmallGrid-Merged") else {
        return;
    };
    let small = to_model(&decode(&[dir]), BusBranchFromTp).unwrap();
    let result = small.power_flow(PowerFlowOptions::default()).unwrap();
    let (_, export) = result.areas.iter().next().unwrap();
    assert!((export - 210.0).abs() < 0.5, "{export}");

    let dir = conformity("MicroGrid/MicroGrid-Type1/MicroGrid-Type1-Merged").unwrap();
    for mode in [BusBranchFromTp, NodeBreakerFromEq] {
        let micro = to_model(&decode(std::slice::from_ref(&dir)), mode).unwrap();
        let off = |options: PowerFlowOptions| {
            let result = micro.power_flow(options).unwrap();
            assert!(result.converged);
            let off = (micro.areas.iter())
                .map(|(id, a)| (result.areas.get(id).unwrap() - a.export.unwrap()).abs());
            off.fold(f64::INFINITY, f64::min)
        };
        assert!(off(PowerFlowOptions::default()) > 10.0);
        let held = PowerFlowOptions {
            area_interchange: Some(micro.area_interchange().unwrap()),
            max_outer_iter: 60,
            ..Default::default()
        };
        assert!(off(held) < 2e-3);
    }
}
