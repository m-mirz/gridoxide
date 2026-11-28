//! gridoxide's UCTE and CGMES readers against each other, through cimoxide's
//! UCTE → CGMES converter (`cimimport`).
//!
//! Every UCTE file in `tests/data/benchmark-grids/powsybl-open-rao` (OpenRAO's)
//! is solved twice: as `ucte::read` gives it, and converted to CGMES (EQ, SSH
//! and TP, no SV: UCTE holds no state) and read by `cgmes_to_network_with` in
//! both topology modes. Both start flat. They agree to [`AGREE`] at every node
//! the slack reaches, or by what [`KNOWN`] says and why.
//!
//! The converter is checked against pypowsybl's own conversions in cimoxide;
//! this is the reading side: a deviation found here is fixed where it is, in
//! the converter if it departs from CGMES, here if a reader does.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use gridoxide::cgmes::{CgmesTopologyMode, load_profiles};
use gridoxide::solver::SolveStatus;
use gridoxide::types::{Bus, Line, Transformer};
use gridoxide::{PowerFlowInit, PowerFlowOptions, TapData, ucte};

/// Per-unit magnitude and radians.
const AGREE: f64 = 1e-9;

/// A closed busbar coupler is a switch in CGMES, which the TP path merges; the
/// UCTE reader keeps it as a branch, so that a remedial action can open it,
/// of the impedance the file gives (0.005 Ω in the 16-node files) or a
/// near-zero one. Files with one agree to this instead.
const COUPLED: f64 = 1e-4;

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
    (
        "TestCase12NodesDisconnectedHvdc.uct",
        "both HVDC lines out leave two X-nodes of ±719 MW alone: the UCTE reader \
         solves them as buses and diverges, the CGMES reader leaves them dead",
    ),
];

fn grids() -> Option<PathBuf> {
    let dir =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/benchmark-grids/powsybl-open-rao");
    if dir.exists() {
        Some(dir)
    } else {
        eprintln!(
            "skipping: {} not found — run `git submodule update --init tests/data/benchmark-grids`",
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

/// The buses a conducting branch path joins to `from`.
fn reached(n: usize, lines: &[Line], transformers: &[Transformer], from: usize) -> Vec<bool> {
    let open = gridoxide::topology::reduction::OPEN_BRANCH_Z;
    let mut next = vec![Vec::new(); n];
    for l in lines.iter().filter(|l| !(l.r == open && l.x == open)) {
        next[l.from].push(l.to);
        next[l.to].push(l.from);
    }
    for t in transformers
        .iter()
        .filter(|t| t.from_status == 1 && t.to_status == 1)
    {
        next[t.from].push(t.to);
        next[t.to].push(t.from);
    }
    let mut seen = vec![false; n];
    let mut stack = vec![from];
    seen[from] = true;
    while let Some(u) = stack.pop() {
        for &v in &next[u] {
            if !seen[v] {
                seen[v] = true;
                stack.push(v);
            }
        }
    }
    seen
}

/// The largest difference in magnitude or in angle from each side's slack,
/// over the nodes the slack reaches.
fn difference(a: &[Bus], b: &[Bus], pairs: &[(usize, usize)], slack: (usize, usize)) -> f64 {
    let angle =
        |buses: &[Bus], bus: usize, at: usize| buses[bus].voltage_ang - buses[at].voltage_ang;
    pairs
        .iter()
        .map(|&(i, j)| {
            let dv = (a[i].voltage_mag - b[j].voltage_mag).abs();
            let da = (angle(a, i, slack.0) - angle(b, j, slack.1)).abs();
            dv.max(da)
        })
        .fold(0.0, f64::max)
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
    let (lines, transformers) = direct.as_switched();
    let solved = gridoxide::run_power_flow(
        direct.buses.clone(),
        &lines,
        &transformers,
        &direct.shunts,
        TapData::none(),
        options(),
    );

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
    // A node's topological node is named by its code.
    let node: HashMap<String, String> = ds.by_type["TopologicalNode"]
        .iter()
        .filter_map(|id| {
            let code = ds.entries[id].get_str("IdentifiedObject.name")?;
            Some((code.to_string(), id.clone()))
        })
        .collect();
    let reach = reached(direct.buses.len(), &lines, &transformers, direct.slack);
    let coupled = direct.notes.iter().any(|n| n.contains("busbar coupler"));
    let bound = if coupled { COUPLED } else { AGREE };

    let mut worst = 0.0f64;
    let mut failed = Vec::new();
    for mode in [
        CgmesTopologyMode::BusBranchFromTp,
        CgmesTopologyMode::NodeBreakerFromEq,
    ] {
        let net = match gridoxide::cgmes::cgmes_to_network_with(&ds, direct.s_base_va(), mode) {
            Ok(net) => net,
            Err(e) => {
                failed.push(format!("{mode:?}: {e}"));
                continue;
            }
        };
        let through = gridoxide::run_power_flow(
            net.buses.clone(),
            &net.lines,
            &net.transformers,
            &net.shunts,
            TapData::none(),
            options(),
        );
        if through.stats.status != solved.stats.status {
            failed.push(format!(
                "{mode:?}: {:?} where the direct solve is {:?}",
                through.stats.status, solved.stats.status
            ));
            continue;
        }
        if solved.stats.status != SolveStatus::Converged {
            continue;
        }
        let bus_of = |code: &str| net.node_bus.get(&node[code.trim_end()]).copied();
        let pairs: Vec<(usize, usize)> = direct
            .node_codes
            .iter()
            .enumerate()
            .filter(|&(k, _)| reach[k])
            .filter_map(|(k, code)| Some((k, bus_of(code)?)))
            .collect();
        let slack = bus_of(&direct.node_codes[direct.slack]).expect("the slack's node");
        let d = difference(&solved.buses, &through.buses, &pairs, (direct.slack, slack));
        worst = worst.max(d);
        if d >= bound {
            failed.push(format!("{mode:?}: differs by {d:.2e} (bound {bound:.0e})"));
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
