//! ENTSO-E's ReliCapGrid, the dataset of the 2026 SV-IOP (`tests/data/relicapgrid`):
//! nine IGMs, their boundary and common data, and an assembled CGM. Skips without
//! the submodule. What each case's data contains, and which of them agree with their
//! SV, is pinned case by case in cimoxide's `scripts/relicapgrid/test_power_flow.py`.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

use gridoxide::cgmes::CgmesTopologyMode::{self, BusBranchFromTp, NodeBreakerFromEq};
use gridoxide::cgmes::model::to_model;
use gridoxide::cgmes::security::{SarHeader, read_contingencies, to_sar};
use gridoxide::cgmes::{CimDataset, load_profiles};
use gridoxide::model::{
    BranchEnd, ConverterControl, Curative, EndFlow, ImbalanceSharing, Model, SecurityAnalysis,
    SecurityOptions, Table, Violation,
};
use gridoxide::model::{Kind, Note};
use gridoxide::network::BusType;
use gridoxide::network::{build_ybus, connected_components};
use gridoxide::powerflow::PowerFlowOptions;

mod cgmes_common;

fn instance() -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/relicapgrid/Instance");
    if !dir.exists() {
        eprintln!(
            "skipping: {} not found — run `git submodule update --init tests/data/relicapgrid`",
            dir.display()
        );
        return None;
    }
    Some(dir)
}

fn files(root: &Path, areas: &[&str]) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = areas
        .iter()
        .chain(&["commonData"])
        .flat_map(|area| {
            std::fs::read_dir(root.join(area).join("Grid/cimxml"))
                .expect("area directory")
                .map(|f| f.expect("directory entry").path())
                .collect::<Vec<_>>()
        })
        .collect();
    paths.sort();
    paths
}

fn decode(paths: &[PathBuf]) -> CimDataset {
    let refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    load_profiles(&refs).expect("decoding the profiles")
}

/// Espheim's 10.5 kV busbar has 34 connected terminals on nodes its TP places on no
/// `TopologicalNode`, transformer `T2` among them, whose tap changer no CGM SSH carries.
#[test]
fn equipment_the_topology_leaves_out_stays_off_the_network() {
    let Some(root) = instance() else { return };
    let espheim = model(&decode(&files(&root, &["Espheim"])), BusBranchFromTp);
    let left_out = |n: &Note| n.kind == Kind::NoNode;
    assert!(espheim.notes.iter().any(left_out), "{:?}", espheim.notes);
    flows(&espheim);
}

/// Espheim has five lines out of service, whose terminals say they are connected.
#[test]
fn equipment_out_of_service_conducts_nothing() {
    let Some(root) = instance() else { return };
    let ds = decode(&files(&root, &["Espheim"]));
    let out: HashSet<&str> = (ds.by_type["ACLineSegment"].iter())
        .filter(|m| ds.entries[*m].get_bool("Equipment.inService") == Some(false))
        .map(String::as_str)
        .collect();
    assert_eq!(out.len(), 5);
    let espheim = model(&ds, BusBranchFromTp);
    let result = espheim.power_flow(PowerFlowOptions::default()).unwrap();
    for (id, ends) in result.lines.iter() {
        let carries = ends.iter().any(|f| f.p != 0.0 || f.q != 0.0);
        assert!(!(carries && out.contains(id)), "{id}");
    }
}

#[test]
fn the_boundary_changes_nothing() {
    let Some(root) = instance() else { return };
    let [alone, merged] = [&["Belgovia"][..], &["Belgovia", "boundaryData"]]
        .map(|areas| flows(&model(&decode(&files(&root, areas)), BusBranchFromTp)));
    assert_eq!(largest_difference(&alone, &merged), 0.0);
}

/// The loads that stand in for what is beyond a boundary point, by whether they are in service.
fn at_boundary(ds: &CimDataset, model: &Model, point: &str) -> Vec<bool> {
    let node = (ds.by_type["TopologicalNode"].iter())
        .find(|m| ds.entries[*m].get_str("IdentifiedObject.name") == Some(point))
        .expect("the boundary point");
    let here = model.loads.iter().filter(|(_, l)| l.node == *node);
    here.map(|(_, l)| l.in_service).collect()
}

/// The IGMs meet at shared boundary nodes, each with its references and injections.
#[test]
fn merged_igms_hold_one_reference_per_component() {
    let Some(root) = instance() else { return };
    let ds = decode(&files(&root, &["Belgovia", "Svedala", "Galia"]));
    let merged = model(&ds, BusBranchFromTp);
    let net = merged.balanced().unwrap();
    let ybus = build_ybus(net.buses.len(), &net.lines, &net.transformers).finish();
    for component in connected_components(&ybus) {
        let references = component
            .iter()
            .filter(|&&b| net.buses[b].bus_type == BusType::Slack)
            .count();
        assert!(references <= 1, "{references} references in one component");
    }
    // The tie replaces the two injections: nothing else is on the node.
    assert_eq!(at_boundary(&ds, &merged, "BP_SD-BO1"), [false, false]);
    flows(&merged);
}

fn model(ds: &CimDataset, mode: CgmesTopologyMode) -> Model {
    to_model(ds, mode).expect("a model")
}

/// What its branches carry, the reference taking the imbalance.
fn flows(model: &Model) -> BTreeMap<BranchEnd, EndFlow> {
    let result = model.power_flow(PowerFlowOptions::default()).expect("data");
    assert!(result.converged);
    result.end_flows(model)
}

/// The largest difference in MVA.
fn largest_difference(a: &BTreeMap<BranchEnd, EndFlow>, b: &BTreeMap<BranchEnd, EndFlow>) -> f64 {
    assert!(!a.is_empty() && a.keys().eq(b.keys()));
    (a.iter().map(|(at, f)| (f.p - b[at].p).hypot(f.q - b[at].q))).fold(0.0, f64::max)
}

/// The buses from the switches as the SSH sets them are those of the TP wherever the two
/// agree, and so is the answer.
#[test]
fn the_switches_give_what_the_tp_gives_where_they_agree() {
    let Some(root) = instance() else { return };
    for area in ["Belgovia", "Britheim", "Galia", "Svedala"] {
        let ds = decode(&files(&root, &[area]));
        let [tp, switches] =
            [BusBranchFromTp, NodeBreakerFromEq].map(|mode| flows(&model(&ds, mode)));
        let most = largest_difference(&tp, &switches);
        assert!(most < 1e-3, "{area}: {most} MVA");
    }
}

/// Opening a breaker splits a bus, and the answer follows.
#[test]
fn an_opened_breaker_changes_the_network_from_the_switches() {
    let Some(root) = instance() else { return };
    let mut model = model(&decode(&files(&root, &["Svedala"])), NodeBreakerFromEq);
    let before = flows(&model);
    let buses = model.balanced().unwrap().buses.len();
    let closed = model.switches.iter().filter(|(_, s)| !s.open);
    let mut closed: Vec<String> = closed.map(|(id, _)| id.to_string()).collect();
    closed.sort();
    let (mut split, mut moved) = (0, 0);
    for id in closed.iter().take(20) {
        model.switches.get_mut(id).unwrap().open = true;
        split += usize::from(model.balanced().unwrap().buses.len() > buses);
        moved += usize::from(largest_difference(&before, &flows(&model)) > 1.0);
        model.switches.get_mut(id).unwrap().open = false;
    }
    assert!(
        split >= 10 && moved >= 5,
        "{split} split a bus, {moved} moved a flow"
    );
    assert_eq!(largest_difference(&before, &flows(&model)), 0.0);
}

/// Espheim's TP leaves 34 connected terminals of its 10.5 kV busbar on no `TopologicalNode`
/// (see `equipment_the_topology_leaves_out_stays_off_the_network`). Its switches connect them, and
/// with them two of the TP's components, each with its angle reference: one is kept.
#[test]
fn where_the_switches_join_two_references_one_is_kept() {
    let Some(root) = instance() else { return };
    let ds = decode(&files(&root, &["Espheim"]));
    let carrying = |mode| {
        let flows = flows(&model(&ds, mode));
        flows.values().filter(|f| f.amps > 0.0).count()
    };
    let tp = carrying(BusBranchFromTp);
    assert!(tp > 350 && carrying(NodeBreakerFromEq) >= tp, "{tp}");
}

/// Curative actions after a contingency: one that changes nothing gives the contingency's own
/// violations again, each with a RemedialActionApplied in the SAR, and stopping the largest machine
/// others.
#[test]
fn curative_actions_are_solved_after_their_contingency_and_named_in_the_sar() {
    let Some(root) = instance() else { return };
    let grid = decode(&files(&root, &["Svedala"]));
    let co = decode(&[root.join("Svedala/NetworkCode/cimxml/Svedala_CO.xml")]);
    let contingencies = read_contingencies(&co).expect("all outOfService");
    let model = model(&grid, NodeBreakerFromEq);
    let options = SecurityOptions {
        sharing: ImbalanceSharing::Reference,
        ..Default::default()
    };
    let run = |curative: &Table<Curative>| {
        model
            .security_analysis(&contingencies, curative, options)
            .expect("an analysis")
    };
    let plain = run(&Table::default());
    let violated = (plain.violations.iter())
        .find_map(|v| v.contingency.clone())
        .expect("a contingency violating a limit");
    let after = |model: Model| {
        let mut curative = Table::default();
        let actions = vec!["_a-curative-action".to_string()];
        curative.insert(violated.as_str(), Curative { actions, model });
        run(&curative)
    };
    let of = |a: &SecurityAnalysis, applied: bool| -> Vec<(BranchEnd, f64)> {
        (a.violations.iter())
            .filter(|v| v.contingency.as_ref() == Some(&violated))
            .filter(|v| v.applied.is_empty() != applied)
            .map(|v| (v.at.clone(), v.flow.amps))
            .collect()
    };
    let same = after(model.clone());
    assert_eq!((same.solved, same.curative_solved), (plain.solved, 1));
    assert_eq!(of(&same, true), of(&plain, false));
    assert_eq!(of(&same, false), of(&plain, false));

    let mut stopped = model.clone();
    let largest = (model.generators.iter())
        .max_by(|a, b| a.1.p.total().total_cmp(&b.1.p.total()))
        .map(|(id, _)| id)
        .expect("a machine");
    stopped.generators.get_mut(largest).unwrap().p = 0.0.into();
    let stopped = after(stopped);
    assert_eq!(stopped.curative_solved + stopped.curative_stalled.len(), 1);
    if stopped.curative_solved == 1 {
        assert_ne!(of(&stopped, true), of(&plain, false));
    }

    let header = SarHeader {
        title: "t".into(),
        description: "d".into(),
        publisher: "https://example.org/p".into(),
        is_version_of: "https://example.org/m".into(),
        rights_holder: "r".into(),
        generated_at: "2026-11-13T00:00:00Z".into(),
    };
    let sar = to_sar(&same, &grid, &co, &header).expect("a SAR");
    let sar = CimDataset::decode_str(&sar).expect("it decodes");
    let found = (sar.by_type.get("nc:RemedialActionApplied")).map_or(0, Vec::len);
    assert_eq!(found, of(&same, true).len());
}

/// One injection facing an IGM not loaded still stands in for it.
#[test]
fn an_injection_facing_an_absent_igm_stays() {
    let Some(root) = instance() else { return };
    let ds = decode(&files(&root, &["Belgovia", "Svedala"]));
    let merged = model(&ds, BusBranchFromTp);
    assert_eq!(at_boundary(&ds, &merged, "BP_GA-BO2"), [true]);
}

/// Britheim's `PccTerminal` is on a line ending at the angle reference: injected there,
/// a converter's power vanishes. Its other converter holds 300 kV at its PCC.
///
/// The SSH has 150 kV on the DC side, and the published state 640 kV, which is taken here.
#[test]
fn a_converter_injects_at_its_own_terminal_and_holds_at_its_pcc() {
    let Some(root) = instance() else { return };
    let ds = decode(&files(&root, &["Britheim"]));
    let mut model = model(&ds, BusBranchFromTp);
    for id in model.converters.ids().to_vec() {
        let c = model.converters.get_mut(&id).unwrap();
        if let ConverterControl::DcVoltage { target } = &mut c.control {
            *target = ds.entries[&id].get_f64("ACDCConverter.udc").unwrap();
        }
    }
    let result = model.power_flow(PowerFlowOptions::default()).unwrap();
    let apart = cgmes_common::against_sv(&ds, &result).within(1.0);
    assert!(apart.v < 1e-4 && apart.angle < 1e-2, "{apart:?}");
}

/// The CGM as ReliCapGrid's CI assembles it: every IGM's EQ and updated SSH, Jotunheim's
/// topology and state, the boundary and the common data.
fn cgm(root: &Path) -> Vec<PathBuf> {
    let listed = |dir: PathBuf, keep: &dyn Fn(&str) -> bool| -> Vec<PathBuf> {
        let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
            .expect("directory")
            .map(|f| f.expect("directory entry").path())
            .filter(|p| keep(p.file_name().and_then(|n| n.to_str()).unwrap_or("")))
            .collect();
        found.sort();
        found
    };
    let mut paths = listed(root.join("Jotunheim/ChangeSet/cimxml"), &|_| true);
    paths.extend(listed(root.join("Jotunheim/Grid/cimxml"), &|n| {
        n.contains("_SV_") || n.contains("_TP_")
    }));
    for area in [
        "Belgovia",
        "Britheim",
        "DC-Espheim-Svedala",
        "DC-Nordheim-Galia",
        "Espheim",
        "Galia",
        "Nordheim",
        "Portheim",
        "Svedala",
    ] {
        paths.extend(listed(root.join(area).join("Grid/cimxml"), &|n| {
            n.contains("_EQ_")
        }));
    }
    paths.extend(listed(root.join("boundaryData/Grid/cimxml"), &|_| true));
    paths.extend(listed(root.join("commonData/Grid/cimxml"), &|_| true));
    paths
}

/// The CGM's SSH for Espheim gives its transformer T2 no tap step, as its TP has T2 on no node.
/// From the switches T2 is connected, and is read at its tap changer's normal step.
#[test]
fn a_tap_changer_the_ssh_leaves_out_is_at_its_normal_step() {
    let Some(root) = instance() else { return };
    let ds = decode(&cgm(&root));
    let changer = ds
        .entries
        .get("_8452b030-2224-208f-0c9d-77fe0df02ec7")
        .expect("T2's");
    assert_eq!(changer.get_f64("TapChanger.step"), None);
    let normal = changer
        .get_f64("TapChanger.normalStep")
        .expect("a normal step");

    let tp = model(&ds, BusBranchFromTp);
    assert!(
        !tp.transformers
            .ids()
            .iter()
            .any(|id| id.contains("9c97f017"))
    );
    let switches = model(&ds, NodeBreakerFromEq);
    let (_, t2) = (switches.transformers.iter())
        .find(|(id, _)| id.contains("9c97f017"))
        .expect("T2 from the switches");
    assert_eq!(
        t2.tap.as_ref().expect("its tap changer").position,
        normal as i32
    );
    assert!(
        switches
            .notes
            .iter()
            .any(|n| n.kind == Kind::NormalStep && n.text.starts_with("1 tap changer(s)"))
    );
}

fn co_files(root: &Path) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for area in std::fs::read_dir(root).expect("instances") {
        let dir = area
            .expect("directory entry")
            .path()
            .join("NetworkCode/cimxml");
        if let Ok(files) = std::fs::read_dir(dir) {
            paths.extend(
                files
                    .map(|f| f.expect("directory entry").path())
                    .filter(|p| p.to_string_lossy().contains("_CO")),
            );
        }
    }
    paths.sort();
    paths
}

/// ReliCapGrid's whole security analysis, by who takes the imbalance. BO-TR2_3, behind the CGM's
/// one reference, is what that choice moves most. Two contingencies are of what the model does not have: two busbar
/// sections, and a transformer the TP has on no node.
#[test]
fn security_analysis_of_the_cgm() {
    let Some(root) = instance() else { return };
    let model = model(&decode(&cgm(&root)), BusBranchFromTp);
    let contingencies = read_contingencies(&decode(&co_files(&root))).expect("all outOfService");
    assert_eq!(contingencies.len(), 325);
    for (sharing, solved, stalled, base, after) in [
        (ImbalanceSharing::Capability, 301, 22, 11, 3364),
        (ImbalanceSharing::Reference, 310, 13, 17, 5168),
        (ImbalanceSharing::Equal, 285, 38, 19, 5387),
    ] {
        let options = SecurityOptions {
            sharing,
            ..Default::default()
        };
        let analysis = model
            .security_analysis(&contingencies, &Table::default(), options)
            .expect("the base case solves");
        let (in_base, after_one): (Vec<&Violation>, Vec<_>) =
            (analysis.violations.iter()).partition(|v| v.contingency.is_none());
        assert_eq!(analysis.solved, solved, "{sharing:?}");
        assert_eq!(analysis.stalled.len(), stalled, "{sharing:?}");
        assert_eq!(analysis.absent.len(), 2, "{sharing:?}");
        assert_eq!(
            (in_base.len(), after_one.len()),
            (base, after),
            "{sharing:?}"
        );
        // The worst flows hold every violation after a contingency, and lines within their
        // limits after every one besides.
        for v in &after_one {
            assert!(
                analysis.worst[&v.at].flow.amps >= v.flow.amps,
                "{sharing:?} {:?}",
                v.at
            );
        }
        let violating: HashSet<&BranchEnd> = after_one.iter().map(|v| &v.at).collect();
        assert!(analysis.worst.len() > violating.len(), "{sharing:?}");
        if sharing == ImbalanceSharing::Capability {
            assert!(analysis.past_limits.is_empty());
        }
    }
}
