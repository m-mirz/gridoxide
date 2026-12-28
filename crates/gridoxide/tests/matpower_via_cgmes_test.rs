//! Every MATPOWER case in benchmark-grids, solved twice: as a [`Model`] read from the case, and
//! from the CGMES that cimoxide-import converts it to.
//!
//! Both are the same network, and both go through the same Newton solver, so the answers must
//! agree to rounding. That makes this a test of gridoxide's two readers, which tolerances
//! against a published solution are too loose to be: any difference is one of them reading
//! something differently.
//!
//! Both topologies are read: the `TopologicalNode`s of the TP, and the breakers of the EQ, which
//! the converter puts at every branch end. Each solve starts from the case's own voltages: three
//! RTE cases don't converge from a flat start, by either path.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use gridoxide::cgmes::{CgmesTopologyMode, CimDataset, load_profiles, model::to_model};
use gridoxide::model::{Model, PowerFlow};
use gridoxide::network::BusType;
use gridoxide::{
    matpower,
    powerflow::{PowerFlowInit, PowerFlowOptions},
};

/// Per bus, on |V| in per-unit and on the angle from the reference in radians. The two paths
/// agree to 3e-12 on every case; this leaves room for the larger cases' rounding.
const AGREE: f64 = 1e-9;

/// OPF benchmarks whose dispatch has no power-flow solution: both paths diverge.
const UNSOLVABLE: &[&str] = &["pglib_opf_case300_ieee", "pglib_opf_case3_lmbd"];

/// Above this, a case runs in [`the_large_cases_solve_the_same_through_cgmes`] only.
const LARGE: usize = 2_000;

fn grids() -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/benchmark-grids");
    if dir.join("matpower").exists() {
        Some(dir)
    } else {
        eprintln!(
            "skipping: {} not found — run `git submodule update --init testdata/benchmark-grids`",
            dir.display()
        );
        None
    }
}

/// Every case the converter takes, with its number of buses. It refuses the originals that edit
/// their matrices in MATLAB code; `matpower-plain/` has those as plain data.
fn cases(grids: &Path) -> Vec<(PathBuf, usize)> {
    let mut cases: Vec<(PathBuf, usize)> = ["matpower", "matpower-plain", "pglib"]
        .iter()
        .flat_map(|dir| std::fs::read_dir(grids.join(dir)).expect("read dir"))
        .map(|entry| entry.expect("dir entry").path())
        .filter(|path| path.extension().is_some_and(|x| x == "m"))
        .filter_map(|path| {
            let text = std::fs::read_to_string(&path).expect("read case");
            match cimimport::matpower::parse::parse(&text) {
                Ok(case) => Some((path, case.bus.len())),
                Err(cimimport::MatpowerError::Unsupported(_)) => None,
                Err(e) => panic!("{}: {e}", path.display()),
            }
        })
        .collect();
    cases.sort();
    cases
}

fn name(path: &Path) -> String {
    path.file_name().unwrap().to_string_lossy().into_owned()
}

fn options() -> PowerFlowOptions {
    PowerFlowOptions {
        // As set by the starting voltages below.
        init: PowerFlowInit::Flat,
        // 1e-10 is below what `case141`'s numbers allow.
        tol: 1e-8,
        max_iter: 40,
        ..Default::default()
    }
}

/// Solves from each node's `(pu, degrees)`: the angle everywhere, the magnitude where it isn't held.
fn solve<'a>(model: &Model, from: impl Iterator<Item = (&'a str, (f64, f64))>) -> PowerFlow<f64> {
    let mut network = (*model.balanced().expect("a network")).clone();
    for (node, (pu, degrees)) in from {
        let at = model.nodes.position(node).expect("a node");
        if let Some(bus) = network.topology.bus_of_node[at] {
            let bus = &mut network.buses[bus];
            if bus.bus_type == BusType::PQ {
                bus.voltage_mag = pu;
            }
            bus.voltage_ang = degrees.to_radians();
        }
    }
    network.solve(model, options()).expect("a solve").flow
}

/// Each MATPOWER bus number's `TopologicalNode`, which the converter describes as
/// `MATPOWER bus {n}`.
fn nodes(ds: &CimDataset) -> HashMap<i64, String> {
    ds.by_type["TopologicalNode"]
        .iter()
        .filter_map(|id| {
            let number = ds.entries[id]
                .get_str("IdentifiedObject.description")?
                .strip_prefix("MATPOWER bus ")?
                .parse()
                .ok()?;
            Some((number, id.clone()))
        })
        .collect()
}

/// Solves one case both ways and returns what failed, if anything.
fn check(path: &Path) -> Option<String> {
    let case = name(path);
    let stem = path.file_stem().unwrap().to_string_lossy();
    let text = std::fs::read_to_string(path).expect("read case");
    let direct = matpower::to_model(&matpower::parse(&text).expect("parse")).expect("a model");

    // The case's Vm and Va, by bus number: where both start.
    let parsed = cimimport::matpower::parse::parse(&text).expect("parse");
    let given: HashMap<i64, (f64, f64)> = parsed
        .bus
        .iter()
        .map(|row| (row[0] as i64, (row[7], row[8])))
        .collect();
    let number = |id: &str| matpower::bus_of_id(id).expect("a bus") as i64;
    let ids = || direct.nodes.ids().iter().map(String::as_str);
    let solved = solve(&direct, ids().map(|id| (id, given[&number(id)])));

    let converted = cimimport::matpower(&case, &text, &Default::default()).expect("convert");
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("matpower-via-cgmes")
        .join(stem.as_ref());
    std::fs::create_dir_all(&dir).expect("create dir");
    let paths: Vec<PathBuf> = (converted.files.iter())
        .map(|(file, xml)| {
            let path = dir.join(file);
            std::fs::write(&path, xml).expect("write profile");
            path
        })
        .collect();
    let refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    let ds = load_profiles(&refs).expect("decode the converted profiles");
    let node = nodes(&ds);
    let number_of: HashMap<&str, i64> = node.iter().map(|(n, tn)| (tn.as_str(), *n)).collect();

    let mut failed = Vec::new();
    let expect_solved = !UNSOLVABLE.contains(&stem.as_ref());
    if solved.converged != expect_solved {
        failed.push(format!("direct: converged {}", solved.converged));
    }
    for mode in [
        CgmesTopologyMode::BusBranchFromTp,
        CgmesTopologyMode::NodeBreakerFromEq,
    ] {
        let mut model = to_model(&ds, mode).expect("read CGMES");
        // Both stop at the same mismatch in MVA.
        model.base_mva = direct.base_mva;
        // The node itself, or the one its `ConnectivityNode` is on.
        let bus_of: HashMap<&str, i64> = (model.nodes.ids().iter())
            .filter_map(|id| {
                let tn = ds.entries[id].get_ref("ConnectivityNode.TopologicalNode");
                Some((id.as_str(), *number_of.get(tn.unwrap_or(id))?))
            })
            .collect();
        let through = solve(&model, bus_of.iter().map(|(id, n)| (*id, given[n])));
        if through.converged != solved.converged {
            failed.push(format!("{mode:?}: converged {}", through.converged));
            continue;
        }
        if !expect_solved {
            continue;
        }
        // The angles are from each one's reference.
        let mut apart: Vec<(f64, f64)> = Vec::new();
        for (id, there) in through.voltages.iter() {
            let here = solved.voltages.get(&format!("bus {}", bus_of[id]));
            let here = here.expect("a voltage");
            apart.push((
                (there.pu - here.pu).abs(),
                (there.angle - here.angle).to_radians(),
            ));
        }
        assert!(apart.len() >= solved.voltages.len(), "{case} {mode:?}");
        let turned = apart[0].1;
        let d = (apart.iter())
            .map(|(v, angle)| v.max((angle - turned).abs()))
            .fold(0.0, f64::max);
        if d >= AGREE {
            failed.push(format!("{mode:?}: differs by {d:.2e}"));
        }
    }
    (!failed.is_empty()).then(|| format!("{case}: {}", failed.join("; ")))
}

fn run(large: bool) {
    let Some(grids) = grids() else { return };
    let cases: Vec<PathBuf> = cases(&grids)
        .into_iter()
        .filter(|(_, buses)| (*buses > LARGE) == large)
        .map(|(path, _)| path)
        .collect();
    assert!(!cases.is_empty());
    // One thread per case: they share nothing.
    let failed: Vec<String> = std::thread::scope(|scope| {
        let running: Vec<_> = cases
            .iter()
            .map(|path| scope.spawn(|| check(path)))
            .collect();
        running
            .into_iter()
            .filter_map(|case| case.join().expect("a case panicked"))
            .collect()
    });
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// Every case up to [`LARGE`] buses, the radial feeders and the pglib OPF cases among them.
#[test]
fn every_case_solves_the_same_through_cgmes() {
    run(false);
}

/// The PEGASE, RTE and Polish cases above [`LARGE`] buses. Ignored for its time, 41 s
/// unoptimised: run with `--release -- --ignored`.
#[test]
#[ignore]
fn the_large_cases_solve_the_same_through_cgmes() {
    run(true);
}
