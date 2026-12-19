//! `gridox import`: what it writes, and that the other commands read it.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_gridox"))
        .args(args)
        .output()
        .expect("failed to run the gridox binary")
}

fn stdout_of(out: &Output) -> String {
    let error = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{error}");
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// An empty place to write to, not made yet.
fn fresh(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|f| f.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

/// A case from PGLib becomes a model whose optimum costs what PGLib publishes, 2178.1 $/h, with
/// nothing named but its directory.
#[test]
fn an_imported_case_is_optimized_with_its_own_costs() {
    let case = Path::new(crate::REPO)
        .join("tests/data/benchmark-grids/pglib")
        .join("pglib_opf_case14_ieee.m");
    let dir = fresh("import-case14");
    let (case, model) = (case.to_str().unwrap(), dir.to_str().unwrap());
    let out = run(&["import", case, "--out", model]);
    let written = stdout_of(&out);
    let notes = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        notes.contains("5 cost(s) and 20 angle limit(s) kept in pglib_opf_case14_ieee.gridox.json"),
        "{notes}"
    );
    assert_eq!(
        names(&dir),
        [
            "pglib_opf_case14_ieee.gridox.json",
            "pglib_opf_case14_ieee_EQ.xml",
            "pglib_opf_case14_ieee_SSH.xml",
            "pglib_opf_case14_ieee_SV.xml",
            "pglib_opf_case14_ieee_TP.xml",
        ]
    );
    assert_eq!(written.lines().count(), 5, "{written}");

    let out = run(&["opf", model, "--mva-ratings"]);
    let notes = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(!notes.contains("another model"), "{notes}");
    let text = stdout_of(&out);
    assert!(text.contains("total cost: 2178.08 USD/h"), "{text}");

    // A second model is not written into the first.
    let again = run(&["import", case, "--out", model]);
    assert!(!again.status.success());
    let error = String::from_utf8_lossy(&again.stderr).into_owned();
    assert!(error.contains("has files in it"), "{error}");
}

/// Costs that cannot be used are said to be missing, and the model is written without them.
#[test]
fn a_case_without_usable_costs_is_still_a_model() {
    const TWO: &str = "function mpc = two
mpc.version = '2';
mpc.baseMVA = 100;
mpc.bus = [1 3 0 0 0 0 1 1 0 110 1 1.1 0.9; 2 1 50 10 0 0 1 0.98 -2 110 1 1.1 0.9];
mpc.gen = [1 50 10 99 -99 1 100 1 100 0];
mpc.branch = [1 2 0.01 0.1 0.02 100 0 0 0 0 1 -360 360];
";
    for (costs, said) in [
        ("", false),
        ("mpc.gencost = [2 0 0 4 1 0.01 20 5];\n", true),
    ] {
        let dir = fresh("import-two");
        std::fs::create_dir_all(&dir).unwrap();
        let case = dir.join("two.m");
        std::fs::write(&case, format!("{TWO}{costs}")).unwrap();
        let model = dir.join("model");
        let out = run(&[
            "import",
            case.to_str().unwrap(),
            "--out",
            model.to_str().unwrap(),
        ]);
        stdout_of(&out);
        assert_eq!(names(&model).len(), 4);
        let notes = String::from_utf8_lossy(&out.stderr).into_owned();
        assert_eq!(notes.contains("No costs"), said, "{notes}");
    }
}

#[test]
fn what_is_not_a_case_is_refused_and_nothing_written() {
    let dir = fresh("import-nothing");
    let out = run(&[
        "import",
        &format!("{}/Cargo.toml", crate::REPO),
        "--out",
        dir.to_str().unwrap(),
    ]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("MATPOWER case"));
    assert!(!dir.exists());
}
