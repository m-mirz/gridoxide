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
        notes.contains("5 cost(s), 20 angle limit(s) kept in pglib_opf_case14_ieee.gridox.json"),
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

/// Costs that cannot be used are said to be, and stay as the case has them.
#[test]
fn a_case_without_usable_costs_is_still_a_model() {
    const TWO: &str = "function mpc = two
mpc.version = '2';
mpc.baseMVA = 100;
mpc.bus = [1 3 0 0 0 0 1 1 0 110 1 1.1 0.9; 2 1 50 10 0 0 1 0.98 -2 110 1 1.1 0.9];
mpc.gen = [1 50 10 99 -99 1 100 1 100 0];
mpc.branch = [1 2 0.01 0.1 0.02 100 0 0 0 0 1 -360 360];
";
    for (costs, said, files) in [
        ("", false, 4),
        ("mpc.gencost = [2 0 0 4 1 0.01 20 5];\n", true, 5),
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
        assert_eq!(names(&model).len(), files);
        let notes = String::from_utf8_lossy(&out.stderr).into_owned();
        assert_eq!(notes.contains("No costs"), said, "{notes}");
    }
}

/// Two buses, a line, and a FACTS device in series, which CGMES has no class for. The empty sections
/// before it are transformers to owners.
fn two_buses() -> String {
    format!(
        "0, 100.0, 33, 0, 0, 50.0\nTWO\n\n\
         1,'ONE',110,3,1,1,1,1.02,0\n2,'TWO',110,1,1,1,1,0.98,-3\n0 / BUS\n\
         2,'1',1,1,1,30,10\n0 / LOAD\n0 / SHUNT\n\
         1,'1',50,10,99,-99,1.02,0,100,0,1,0,0,1,1,100,80,10\n0 / GENERATOR\n\
         1,2,'1',0.01,0.1,0.02\n0 / BRANCH\n{}\
         'SSSC',2,1,1,10,5,1,0\n0 / FACTS\n0\n0\n0\nQ\n",
        "0\n".repeat(10)
    )
}

/// What CGMES cannot hold of a file is kept whatever its format, and the model with it is solved.
#[test]
fn a_psse_file_keeps_what_the_model_has_no_place_for() {
    let dir = fresh("import-psse");
    std::fs::create_dir_all(&dir).unwrap();
    let raw = dir.join("two.raw");
    std::fs::write(&raw, two_buses()).unwrap();
    let dir = dir.join("model");
    let model = dir.to_str().unwrap();
    let out = run(&["import", raw.to_str().unwrap(), "--out", model]);
    stdout_of(&out);
    let kept = std::fs::read_to_string(dir.join("two.gridox.json")).unwrap();
    assert!(kept.contains(r#""format": "psse""#), "{kept}");
    assert!(kept.contains(r#""file": "two.raw""#), "{kept}");
    assert!(kept.contains(r#""table":"facts""#), "{kept}");
    stdout_of(&run(&["solve", model]));
}

/// A command reads the file as it does the model `gridox import` makes of it, and writes nothing.
#[test]
fn a_psse_file_is_read_without_an_import() {
    let dir = fresh("read-psse");
    std::fs::create_dir_all(&dir).unwrap();
    let raw = dir.join("two.raw");
    std::fs::write(&raw, two_buses()).unwrap();
    let raw = raw.to_str().unwrap();
    let direct = stdout_of(&run(&["solve", raw]));
    assert!(direct.contains("FACTS"), "{direct}");
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);

    let model = dir.join("model");
    let model = model.to_str().unwrap();
    stdout_of(&run(&["import", raw, "--out", model]));
    // Without what names the source: the notes, the format and the time it took.
    let table = |out: &str| -> Vec<String> {
        let rows = out
            .lines()
            .filter(|l| l.contains("ONE") || l.contains("TWO"));
        rows.map(str::to_string).collect()
    };
    let through_files = stdout_of(&run(&["solve", model]));
    assert!(!table(&direct).is_empty(), "{direct}");
    assert_eq!(table(&direct), table(&through_files));

    for (command, flag) in [("opf", "--gridox"), ("estimate", "--measurements")] {
        let out = run(&[command, raw]);
        assert!(!out.status.success());
        let said = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(said.contains(flag), "{said}");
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
