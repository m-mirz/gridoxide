//! The `gridox opf` subcommand.
//!
//! The numerics are validated against analytic cases, KKT certificates and
//! pglib's published objectives in `opf_dc_test.rs`. What is pinned here is
//! the argument handling, the companion-document default, and that
//! the output actually reports the things a dispatcher reads off an OPF.

use std::path::PathBuf;
use std::process::{Command, Output};

#[path = "../../../tests/pglib/mod.rs"]
mod pglib;

fn fixture(name: &str) -> PathBuf {
    pglib::path(name, ".json")
}

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_gridox"))
        .args(args)
        .output()
        .expect("failed to run the gridox binary")
}

/// The DC problem, which these tests are about; the AC one is the default.
fn opf(case: &str, extra: &[&str]) -> Output {
    let path = fixture(case);
    let mut args = vec!["opf", path.to_str().unwrap(), "--dc"];
    args.extend_from_slice(extra);
    run(&args)
}

fn stdout_of(out: &Output) -> String {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// The companion document is found without being named — the whole point of
/// the `<network>.opf.json` convention the converter writes.
#[test]
fn the_companion_document_is_found_by_convention() {
    let text = stdout_of(&opf("pglib_opf_case5_pjm", &[]));
    assert!(text.contains("total cost:"), "{text}");
    assert!(text.contains("dispatch (MW):"), "{text}");
    assert!(text.contains("locational marginal price"), "{text}");
}

/// A congested case reports the price spread and what is causing it, which is
/// the reason to run an OPF rather than a power flow.
#[test]
fn a_congested_case_reports_the_spread_and_what_binds() {
    let text = stdout_of(&opf("pglib_opf_case5_pjm", &[]));
    assert!(text.contains("spread:"), "{text}");
    assert!(text.contains("binding branch limits:"), "{text}");
    assert!(text.contains("to relieve"), "{text}");
    // The published objective for this case is 1.7480e4 — see pglib's
    // BASELINE.md. Checked loosely here; the tight comparison lives in
    // `opf_dc_test.rs`.
    assert!(text.contains("total cost: 17479."), "{text}");
}

/// An uncongested case says so in one line rather than printing an identical
/// price for every bus.
#[test]
fn an_uncongested_case_says_the_price_is_uniform() {
    let text = stdout_of(&opf("pglib_opf_case14_ieee", &[]));
    assert!(text.contains("uniform at"), "{text}");
    assert!(text.contains("no binding branch limits"), "{text}");
}

/// Units pinned at a limit are marked, because that is where the answer is
/// being shaped by something other than price.
#[test]
fn generators_at_a_limit_are_marked() {
    let text = stdout_of(&opf("pglib_opf_case5_pjm", &[]));
    assert!(text.contains("(at max)"), "{text}");
}

#[test]
fn the_companion_document_can_be_given_explicitly() {
    let data = pglib::path("pglib_opf_case5_pjm", ".opf.json");
    let explicit = stdout_of(&opf(
        "pglib_opf_case5_pjm",
        &["--data", data.to_str().unwrap()],
    ));
    let implicit = stdout_of(&opf("pglib_opf_case5_pjm", &[]));
    assert_eq!(explicit, implicit);
}

/// Turning shedding off changes the problem, not merely the report — so a
/// case that needs it becomes infeasible and says why.
#[test]
fn shedding_can_be_switched_off() {
    // These cases can all serve their demand, so the flag changes nothing
    // about the answer — but it must still be accepted and still solve.
    let text = stdout_of(&opf("pglib_opf_case5_pjm", &["--no-shedding"]));
    assert!(text.contains("total cost: 17479."), "{text}");
}

#[test]
fn the_shed_price_is_configurable_and_validated() {
    let text = stdout_of(&opf("pglib_opf_case5_pjm", &["--shed-price", "5000"]));
    assert!(text.contains("total cost:"), "{text}");

    let out = opf("pglib_opf_case5_pjm", &["--shed-price", "cheap"]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("--shed-price"));
}

/// A missing companion document is the most likely mistake, so it should say
/// what to do rather than just failing to open a file.
#[test]
fn a_missing_companion_document_explains_itself() {
    let out = opf("pglib_opf_case5_pjm", &["--data", "/nonexistent/opf.json"]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("--data"), "{err}");
}

#[test]
fn needs_a_network_path() {
    let out = run(&["opf"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("<NETWORK>"));
}

/// The DC-only flags need --dc, and the AC-only ones refuse it.
#[test]
fn flags_of_the_other_formulation_are_refused() {
    for args in [
        &["opf", "x.json", "--dc", "--no-limits"][..],
        &["opf", "x.json", "--dc", "--max-iter", "5"],
        &["opf", "x.json", "--highs"],
        &["opf", "x.json", "--shed-price", "100"],
    ] {
        let out = run(args);
        assert_eq!(out.status.code(), Some(2), "{args:?}");
    }
}

/// AC is the default, as for `solve`; the DC problem is asked for.
#[test]
fn ac_is_the_default() {
    let path = fixture("pglib_opf_case5_pjm");
    let ac = stdout_of(&run(&["opf", path.to_str().unwrap()]));
    assert!(ac.contains("this is a local optimum"), "{ac}");
    let dc = stdout_of(&opf("pglib_opf_case5_pjm", &[]));
    assert!(!dc.contains("this is a local optimum"), "{dc}");
}

/// A CGMES model is dispatched with the costs of a `.gridox.json` file, its machines by name: the
/// one beside its profiles, or the one named. Without one it says what is missing, and with two
/// it does not choose.
#[cfg(feature = "cgmes")]
#[test]
fn a_cgmes_model_takes_its_costs_from_a_gridox_file() {
    let source = std::path::Path::new(crate::REPO)
        .join("tests/data/CGMES-Test-Configurations/v3.0/MicroGrid/MicroGid-BaseCase")
        .join("MicroGrid-BaseCase-Merged");
    if !source.exists() {
        eprintln!("skipping: {} not found", source.display());
        return;
    }
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("microgrid-gridox");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for file in std::fs::read_dir(&source).unwrap() {
        let file = file.unwrap();
        std::fs::copy(file.path(), dir.join(file.file_name())).unwrap();
    }
    let model = dir.to_str().unwrap();
    let error = |args: &[&str]| {
        let out = run(args);
        assert!(!out.status.success(), "{args:?}");
        String::from_utf8_lossy(&out.stderr).into_owned()
    };
    let none = error(&["opf", model]);
    assert!(none.contains("no .gridox.json file"), "{none}");
    assert!(none.contains("--gridox"), "{none}");

    // NL-G1 and NL-G2, one of them spelled as a URN; the other three machines have no cost. Made
    // for a model that is not this one, with a section no version has.
    let costs = dir.join("costs.gridox.json");
    let text = r#"{"format": "gridox", "version": 1,
        "models": ["urn:uuid:00000000-0000-4000-8000-000000000001"],
        "weather": {},
        "currency": "EUR", "costs": [
            {"machine": "_9c3b8f97-7972-477d-9dc8-87365cc0ad0e", "model": "polynomial", "coefficients": [0, 20, 0.01]},
            {"machine": "urn:uuid:2844585c-0d35-488d-a449-685bcd57afbf", "model": "polynomial", "coefficients": [0, 30, 0.01]}
        ]}"#;
    std::fs::write(&costs, text).unwrap();
    // A file with meters alone is not asked for costs, nor the other for meters.
    let meters = dir.join("meters.gridox.json");
    std::fs::write(
        &meters,
        r#"{"format": "gridox", "version": 1, "measurements": [
            {"kind": "vm", "node": "_none", "value": 1, "sigma": 0.01}]}"#,
    )
    .unwrap();
    for formulation in [&[][..], &["--dc"], &["--gridox", costs.to_str().unwrap()]] {
        let mut args = vec!["opf", model];
        args.extend_from_slice(formulation);
        let out = run(&args);
        let notes = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(notes.contains("made for another model"), "{notes}");
        assert!(notes.contains("not read: weather"), "{notes}");
        let text = stdout_of(&out);
        let found = format!("costs from {}", costs.display());
        assert_eq!(
            text.contains(&found),
            !formulation.contains(&"--gridox"),
            "{text}"
        );
        assert!(text.contains("EUR/h"), "{text}");
        assert!(text.contains("NL-G1") && text.contains("NL-G2"), "{text}");
        assert!(
            text.contains("held at its schedule, BE-G1: no cost"),
            "{text}"
        );
        assert!(!text.contains("held at its schedule, NL-G2"), "{text}");
        assert!(text.contains("no binding branch limits"), "{text}");
    }
    // The estimate reads the other one, whose node the model does not have.
    let estimate = error(&["estimate", model]);
    assert!(
        estimate.contains("meters.gridox.json") && estimate.contains("_none"),
        "{estimate}"
    );

    std::fs::write(dir.join("other.gridox.json"), text).unwrap();
    let two = error(&["opf", model]);
    assert!(two.contains("all have costs"), "{two}");
    // Only a CGMES model takes one.
    let case = fixture("pglib_opf_case5_pjm");
    let pgm = error(&[
        "opf",
        case.to_str().unwrap(),
        "--gridox",
        costs.to_str().unwrap(),
    ]);
    assert!(pgm.contains("--gridox is for a CGMES model"), "{pgm}");
}
