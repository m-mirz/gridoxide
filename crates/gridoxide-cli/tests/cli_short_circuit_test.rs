//! The `gridox short-circuit` subcommand.
//!
//! The solver underneath is validated thoroughly in `pgm_short_circuit_test.rs`;
//! what is pinned here is the command's arguments, by driving the built binary
//! through `CARGO_BIN_EXE_gridox`, the only way to exercise them.

use std::path::PathBuf;
use std::process::{Command, Output};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(crate::REPO)
        .join("tests/data/pgm/short_circuit")
        .join(name)
        .join("input.json")
}

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_gridox"))
        .args(args)
        .output()
        .expect("failed to run the gridox binary")
}

fn stdout_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn reports_fault_current_sources_and_voltages() {
    let path = fixture("three_phase_c_maximum");
    let out = run(&[
        "short-circuit",
        path.to_str().unwrap(),
        "--method",
        "sources",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );

    let text = stdout_of(&out);
    // The document's fault, and everything by the document's ids.
    for part in [
        "fault currents (A):\n  at 3: a =",
        "fed by each external grid (A):\n  4: a =",
        "into each line (A):\n  7 from: a =",
        "into each transformer (A):\n  6 from: a =",
        "into each shunt (A):\n  9: a =",
        "node voltages to earth and their symmetrical components (p.u.):\n  0: a =",
    ] {
        assert!(text.contains(part), "missing {part:?} in:\n{text}");
    }
}

/// The fault of the command line goes before the document's.
#[test]
fn a_fault_at_a_node() {
    let path = fixture("three_phase_c_maximum");
    let fault = ["--node", "2", "--type", "two-phase", "--phase", "ab"];
    let out = run(&[&["short-circuit", path.to_str().unwrap()], &fault[..]].concat());
    let text = stdout_of(&out);
    assert!(text.contains("at 2: a ="), "{text}");
    assert!(text.contains("c =         0.00"), "{text}");
    assert!(text.contains("peak i_p"), "{text}");

    let out = run(&["short-circuit", path.to_str().unwrap(), "--node", "77"]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("77"), "{err}");
}

/// The default is `c_max`, and it has to be, because the maximum current is
/// what equipment ratings are sized against — a default of `c_min` would
/// silently under-report the number most users are after.
#[test]
fn defaults_to_maximum_voltage_scaling() {
    let path = fixture("three_phase_c_maximum");
    let default = stdout_of(&run(&["short-circuit", path.to_str().unwrap()]));
    let explicit = stdout_of(&run(&[
        "short-circuit",
        path.to_str().unwrap(),
        "--scaling",
        "max",
    ]));
    assert_eq!(default, explicit);
    assert!(default.contains("c_max"), "{default}");
}

/// `c_min` exists to find the *smallest* fault current, so it must actually
/// produce one smaller than `c_max` — a check that the flag is wired to the
/// solver and not merely to the banner.
#[test]
fn minimum_scaling_gives_a_smaller_fault_current() {
    let path = fixture("three_phase_c_maximum");
    let big = stdout_of(&run(&[
        "short-circuit",
        path.to_str().unwrap(),
        "--scaling",
        "max",
    ]));
    let small = stdout_of(&run(&[
        "short-circuit",
        path.to_str().unwrap(),
        "--scaling",
        "min",
    ]));
    assert!(small.contains("c_min"), "{small}");

    let current = |text: &str| -> f64 {
        let line = text
            .lines()
            .find(|l| l.trim_start().starts_with("at ") && l.contains(": a = "))
            .expect("a fault current line");
        line.split("a = ")
            .nth(1)
            .unwrap()
            .split(',')
            .next()
            .unwrap()
            .trim()
            .parse()
            .unwrap()
    };
    let (big, small) = (current(&big), current(&small));
    assert!(
        small < big,
        "c_min current {small} should be below c_max {big}"
    );
}

/// A grid without a fault gets the current of one at every node.
#[test]
fn without_a_fault_it_is_every_node() {
    let dir = std::env::temp_dir().join("gridoxide_sc_cli_no_fault");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("input.json");
    std::fs::write(
        &path,
        r#"{"version":"1.0","type":"input","is_batch":false,"attributes":{},"data":{
             "node":[{"id":1,"u_rated":10000.0}],
             "source":[{"id":2,"node":1,"status":1,"u_ref":1.0,"sk":1e10,"rx_ratio":0.1}]}}"#,
    )
    .unwrap();

    let out = run(&["short-circuit", path.to_str().unwrap()]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = stdout_of(&out);
    // 10 GVA at 10 kV.
    assert!(text.contains("at each node"), "{text}");
    assert!(text.contains("  1: 577350.27"), "{text}");
}

#[test]
fn rejects_an_unknown_scaling() {
    let path = fixture("three_phase_c_maximum");
    let out = run(&[
        "short-circuit",
        path.to_str().unwrap(),
        "--scaling",
        "sideways",
    ]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("--scaling"), "{err}");
}

#[test]
fn needs_a_path() {
    let out = run(&["short-circuit"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("<PATH>"));
}
