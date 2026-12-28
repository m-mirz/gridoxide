//! Reading CGMES grids and their published solutions, for the tests.
//!
//! Each file that declares this module uses a part of it.
#![allow(dead_code)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use gridoxide::cgmes::{CimDataset, load_profiles};
use gridoxide::model::{PowerFlow, Voltage};

/// A directory of `testdata`, or `None` where its submodule is not there.
pub fn data(dir: &str) -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata")
        .join(dir);
    if !dir.exists() {
        eprintln!("skipping: {} not found", dir.display());
        return None;
    }
    Some(dir)
}

/// The profiles in these directories, or files.
pub fn decode(paths: &[PathBuf]) -> CimDataset {
    let mut files: Vec<PathBuf> = Vec::new();
    for path in paths {
        if path.is_file() {
            files.push(path.clone());
            continue;
        }
        let entries = std::fs::read_dir(path).expect("a directory of profiles");
        let entries = entries.map(|f| f.expect("a directory entry").path());
        files.extend(entries.filter(|p| p.extension().is_some_and(|x| x == "xml")));
    }
    files.sort();
    let refs: Vec<&Path> = files.iter().map(PathBuf::as_path).collect();
    load_profiles(&refs).expect("decoding the profiles")
}

/// The profiles of ENTSO-E's conformity grids in these directories, or files.
pub fn conformity(paths: &[&str]) -> Option<CimDataset> {
    let root = "CGMES-Test-Configurations/v3.0";
    let paths: Option<Vec<PathBuf>> = (paths.iter())
        .map(|path| data(&format!("{root}/{path}")))
        .collect();
    Some(decode(&paths?))
}

/// How far a solution is from a published voltage.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Apart {
    /// Per unit of the node's own nominal voltage.
    pub v: f64,
    /// Degrees.
    pub angle: f64,
}

/// What [`against_sv`] found.
#[derive(Debug, Default)]
pub struct AgainstSv {
    pub nodes: Vec<(String, Apart)>,
    /// Nodes the SV has a voltage for and the solution has none.
    pub dead: Vec<String>,
}

impl AgainstSv {
    /// The difference in voltage and in angle that this share of the nodes is within.
    pub fn within(&self, share: f64) -> Apart {
        let of = |pick: fn(&Apart) -> f64| {
            let mut values: Vec<f64> = self.nodes.iter().map(|(_, a)| pick(a)).collect();
            values.sort_by(f64::total_cmp);
            values[((values.len() - 1) as f64 * share).round() as usize]
        };
        Apart {
            v: of(|a| a.v),
            angle: of(|a| a.angle),
        }
    }
}

/// A solution against the `SvVoltage`s, also where its nodes are the `ConnectivityNode`s.
pub fn against_sv(ds: &CimDataset, flow: &PowerFlow<f64>) -> AgainstSv {
    let mut of_tn: HashMap<&str, &Voltage<f64>> = HashMap::new();
    for cn in ds.by_type.get("ConnectivityNode").into_iter().flatten() {
        let tn = ds.entries[cn].get_ref("ConnectivityNode.TopologicalNode");
        if let (Some(tn), Some(v)) = (tn, flow.voltages.get(cn)) {
            of_tn.insert(tn, v);
        }
    }
    let mut found = AgainstSv::default();
    for sv in ds.by_type.get("SvVoltage").into_iter().flatten() {
        let sv = &ds.entries[sv];
        let tn = sv.get_ref("SvVoltage.TopologicalNode").expect("its node");
        let kv = sv.get_f64("SvVoltage.v").expect("a voltage");
        let angle = sv.get_f64("SvVoltage.angle").unwrap_or(0.0);
        match flow.voltages.get(tn).or_else(|| of_tn.get(tn).copied()) {
            Some(here) => found.nodes.push((
                tn.to_string(),
                Apart {
                    v: (here.kv - kv).abs() / (here.kv / here.pu),
                    angle: ((here.angle - angle + 180.0).rem_euclid(360.0) - 180.0).abs(),
                },
            )),
            None => found.dead.push(tn.to_string()),
        }
    }
    found
}

/// What each piece of equipment feeds in by the `SvPowerFlow`s, MW and MVAr.
pub fn published_output(ds: &CimDataset) -> HashMap<String, [f64; 2]> {
    let flows = ds.by_type.get("SvPowerFlow").into_iter().flatten();
    flows
        .filter_map(|id| {
            let sv = &ds.entries[id];
            let terminal = ds.entries.get(sv.get_ref("SvPowerFlow.Terminal")?)?;
            let equipment = terminal.get_ref("Terminal.ConductingEquipment")?;
            // It counts what flows into the equipment.
            let value = |key: &str| Some(-sv.get_f64(key)?);
            let output = [value("SvPowerFlow.p")?, value("SvPowerFlow.q")?];
            Some((equipment.to_string(), output))
        })
        .collect()
}
