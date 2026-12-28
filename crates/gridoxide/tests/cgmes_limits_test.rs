//! The `CurrentLimit`s of CGMES models. One that is lost reads as unlimited, so a security analysis
//! would find everything secure: what is declared is counted against what the model has.

use std::path::{Path, PathBuf};

use gridoxide::cgmes::{CgmesTopologyMode, model::to_model};
use gridoxide::model::{Limit, Model, TemporaryLimit};

fn load(dir: &str) -> Option<(Model, usize)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/CGMES-Test-Configurations/v3.0")
        .join(dir);
    if !dir.exists() {
        eprintln!("skipping: {} not found", dir.display());
        return None;
    }
    let files = std::fs::read_dir(&dir).expect("a directory");
    let files: Vec<PathBuf> = files.map(|f| f.expect("an entry").path()).collect();
    let xml: Vec<&Path> = (files.iter().map(PathBuf::as_path))
        .filter(|p| p.extension().is_some_and(|e| e == "xml"))
        .collect();
    let ds = gridoxide::cgmes::load_profiles(&xml).expect("the profiles");
    let model = to_model(&ds, CgmesTopologyMode::BusBranchFromTp).expect("a model");
    // Those of a busbar or a machine have no place in the model.
    let of_a_branch = |limit: &&String| {
        let next = |id: &str, key: &str| ds.entries[id].get_ref(key).expect("a reference");
        let set = next(limit, "OperationalLimit.OperationalLimitSet");
        let terminal = next(set, "OperationalLimitSet.Terminal");
        let id = next(terminal, "Terminal.ConductingEquipment");
        model.lines.contains(id)
            || model.transformers.contains(id)
            || model.transformers3.contains(id)
    };
    let declared = ds.by_type["CurrentLimit"]
        .iter()
        .filter(of_a_branch)
        .count();
    Some((model, declared))
}

/// Permanent and temporary limits, at every end.
fn limits(model: &Model) -> (Vec<f64>, Vec<TemporaryLimit>) {
    let mut found = (Vec::new(), Vec::new());
    let mut add = |permanent: &[Option<f64>], temporary: &[Vec<TemporaryLimit>]| {
        found.0.extend(permanent.iter().flatten());
        found.1.extend(temporary.iter().flatten());
    };
    for (_, l) in model.lines.iter() {
        add(&l.rating_a, &l.temporary_a);
    }
    for (_, t) in model.transformers.iter() {
        add(&t.rating_a, &t.temporary_a);
    }
    for (_, t) in model.transformers3.iter() {
        add(&t.rating_a, &t.temporary_a);
    }
    found
}

#[test]
fn no_declared_limit_is_lost() {
    for dir in [
        "PST/PST_PhaseTapChangerLinear_Type1",
        "SmallGrid/SmallGrid-Merged",
        "MicroGrid/MicroGid-BaseCase/MicroGrid-BE-MAS",
    ] {
        let Some((model, declared)) = load(dir) else {
            continue;
        };
        let (permanent, temporary) = limits(&model);
        assert!(declared >= 6 && !permanent.is_empty(), "{dir}");
        assert_eq!(permanent.len() + temporary.len(), declared, "{dir}");
        assert!(permanent.iter().all(|amps| *amps > 0.0), "{dir}");
    }
}

/// The fixture has a permanent type and a TATL of 1200 s, and says what they are in `normalValue`.
#[test]
fn a_temporary_limit_keeps_its_duration() {
    let Some((model, _)) = load("PST/PST_PhaseTapChangerLinear_Type1") else {
        return;
    };
    let (permanent, temporary) = limits(&model);
    assert!(permanent.iter().any(|amps| *amps > 100.0), "{permanent:?}");
    assert!(temporary.iter().any(|t| t.duration == Some(1200.0)));
    // They allow no more than the permanent ones here, so they do not limit.
    let mut held = model.branch_limits().into_values().flatten();
    assert!(held.all(|l| matches!(l, Limit::Current(_))));
}
