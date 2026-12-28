//! gridoxide's UCTE and CGMES readers against each other, through cimoxide's UCTE → CGMES converter
//! (`cimimport`).
//!
//! Every UCTE file in `testdata/benchmark-grids/powsybl-open-rao` (OpenRAO's) is solved twice: as
//! read here, and converted to CGMES (EQ, SSH and TP, no SV: UCTE holds no state) and read with the
//! buses of its TP and with those its switches give. All start flat. They agree to [`AGREE`] at
//! every node, or by what [`KNOWN`] says and why.
//!
//! The converter is compared with pypowsybl's own conversions in cimoxide. A deviation found here is
//! fixed where it is: in the converter if it departs from CGMES, here if a reader does.

use std::path::{Path, PathBuf};

use gridoxide::cgmes::model::to_model;
use gridoxide::cgmes::{CgmesTopologyMode, load_profiles};
use gridoxide::model::PowerFlow;
use gridoxide::{
    powerflow::{PowerFlowInit, PowerFlowOptions},
    ucte,
};

/// Per-unit magnitude and radians.
const AGREE: f64 = 1e-9;

/// Files the two readers part on, with why.
const KNOWN: &[(&str, &str)] = &[
    (
        "TestCase12Nodes_wrong.uct",
        "OpenRAO's deliberately malformed file: the converter refuses it",
    ),
    (
        "3nodes_pst.uct",
        "a phase shifter without reactance: the UCTE reader clamps it to a small \
         one, the CGMES reader refuses a transformer without impedance",
    ),
];

fn grids() -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/benchmark-grids/powsybl-open-rao");
    if dir.exists() {
        Some(dir)
    } else {
        eprintln!(
            "skipping: {} not found — run `git submodule update --init testdata/benchmark-grids`",
            dir.display()
        );
        None
    }
}

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("read dir") {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            files(&path, out);
        } else if path.extension().is_some_and(|x| x == "uct") {
            out.push(path);
        }
    }
}

fn options() -> PowerFlowOptions {
    PowerFlowOptions {
        init: PowerFlowInit::Flat,
        tol: 1e-10,
        max_iter: 40,
        ..Default::default()
    }
}

/// The largest difference in magnitude or in angle, over the nodes both have a voltage for. `name_of`
/// gives a node of `b` the id it has in `a`.
fn difference(
    a: &PowerFlow<f64>,
    b: &PowerFlow<f64>,
    name_of: impl Fn(&str) -> String,
) -> Result<f64, String> {
    let mut shift = None;
    let mut worst = 0.0f64;
    let mut compared = 0;
    for (id, through) in b.voltages.iter() {
        let Some(direct) = a.voltages.get(&name_of(id)) else {
            continue;
        };
        let turned = through.angle - direct.angle;
        let shift = *shift.get_or_insert(turned);
        worst =
            (worst.max((through.pu - direct.pu).abs())).max((turned - shift).to_radians().abs());
        compared += 1;
    }
    match compared {
        0 => Err("no node is in both".to_string()),
        _ => Ok(worst),
    }
}

/// `Err` with what failed, `Ok(None)` for a known file, `Ok(Some(d))` with the
/// largest difference otherwise.
fn check(root: &Path, path: &Path) -> Result<Option<f64>, String> {
    let name = path.strip_prefix(root).unwrap().display().to_string();
    let file = path.file_name().unwrap().to_string_lossy().into_owned();
    let known = KNOWN.iter().any(|(k, _)| *k == file);
    let bytes = std::fs::read(path).expect("read file");

    let converted = match cimimport::ucte(&name, &bytes, &Default::default()) {
        Ok(c) => c,
        Err(_) if known => return Ok(None),
        Err(e) => return Err(format!("{name}: conversion: {e}")),
    };
    let direct = ucte::read(path).map_err(|e| format!("{name}: ucte::read: {e}"))?;
    let solved = (direct.power_flow(options())).map_err(|e| format!("{name}: {e}"))?;

    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("ucte-via-cgmes")
        .join(name.replace('/', "__"));
    std::fs::create_dir_all(&dir).expect("create dir");
    let paths: Vec<PathBuf> = converted
        .files
        .iter()
        .map(|(f, xml)| {
            let p = dir.join(f);
            std::fs::write(&p, xml).expect("write profile");
            p
        })
        .collect();
    let refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    let ds = load_profiles(&refs).map_err(|e| format!("{name}: decode: {e}"))?;
    let mut worst = 0.0f64;
    let mut failed = Vec::new();
    for mode in [
        CgmesTopologyMode::BusBranchFromTp,
        CgmesTopologyMode::NodeBreakerFromEq,
    ] {
        let model = match to_model(&ds, mode) {
            Ok(model) => model,
            Err(e) => {
                failed.push(format!("{mode:?}: {e}"));
                continue;
            }
        };
        let through = match model.power_flow(options()) {
            Ok(result) => result,
            Err(e) => {
                failed.push(format!("{mode:?}: {e}"));
                continue;
            }
        };
        if through.converged != solved.converged {
            failed.push(format!(
                "{mode:?}: converged {} where the direct solve is {}",
                through.converged, solved.converged
            ));
            continue;
        }
        if !solved.converged {
            continue;
        }
        // The converter names a node by its code.
        let d = match difference(&solved, &through, |id| {
            let node = model.nodes.get(id).expect("a node");
            node.name.clone().unwrap_or_default()
        }) {
            Ok(d) => d,
            Err(e) => {
                failed.push(format!("{mode:?}: {e}"));
                continue;
            }
        };
        worst = worst.max(d);
        if d >= AGREE {
            failed.push(format!("{mode:?}: differs by {d:.2e}"));
        }
    }
    match (failed.is_empty(), known) {
        (true, false) => Ok(Some(worst)),
        (false, true) => Ok(None),
        (true, true) => Err(format!("{name}: listed in KNOWN, but agrees")),
        (false, false) => Err(format!("{name}: {}", failed.join("; "))),
    }
}

#[test]
fn every_ucte_file_solves_the_same_through_cgmes() {
    let Some(root) = grids() else { return };
    let mut paths = Vec::new();
    files(&root, &mut paths);
    paths.sort();
    assert!(paths.len() > 100, "{} UCTE files", paths.len());
    let results: Vec<Result<Option<f64>, String>> = std::thread::scope(|scope| {
        let running: Vec<_> = paths
            .iter()
            .map(|path| scope.spawn(|| check(&root, path)))
            .collect();
        running
            .into_iter()
            .map(|r| r.join().expect("a file panicked"))
            .collect()
    });
    let failed: Vec<&String> = results.iter().filter_map(|r| r.as_ref().err()).collect();
    assert!(
        failed.is_empty(),
        "{}",
        failed
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    );
    let agreed = results
        .iter()
        .filter(|r| matches!(r, Ok(Some(d)) if *d < AGREE))
        .count();
    eprintln!("{agreed} of {} files agree to {AGREE:e}", paths.len());
}
