//! The `gridox switches` subcommand.
//!
//! The solver underneath is tested thoroughly elsewhere; what is pinned here is
//! the command's arguments, by driving the built binary through
//! `CARGO_BIN_EXE_gridox` rather than calling into the library.

use std::path::Path;
use std::process::{Command, Output};

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_gridox"))
        .args(args)
        .output()
        .expect("failed to run the gridox binary")
}

fn run_switches(extra: &[&str]) -> Option<Output> {
    let dir = Path::new(crate::REPO)
        .join("tests/data/CGMES-Test-Configurations/v3.0/MiniGrid/MiniGrid-Merged");
    if !dir.exists() {
        eprintln!(
            "skipping: {} not found — run `git submodule update --init \
             tests/data/CGMES-Test-Configurations`",
            dir.display()
        );
        return None;
    }
    let mut args = vec!["switches", dir.to_str().unwrap()];
    args.extend(extra);
    Some(run(&args))
}

fn stdout(out: &Output) -> String {
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// A disconnector MiniGrid carries real power through.
const LOADED: &str = "_b7e79b65-8d3e-4ee9-bf05-12bf2250b12d";

fn line<'a>(text: &'a str, id: &str) -> &'a str {
    let mut lines = text.lines();
    lines
        .find(|l| l.starts_with(id))
        .unwrap_or_else(|| panic!("{id} is not listed:\n{text}"))
}

/// Each with its mRID, which is what the source file has too.
#[test]
fn switches_are_listed_with_their_ids_and_state() {
    let Some(out) = run_switches(&[]) else { return };
    let text = stdout(&out);
    let summary = "90 switches, 0 of them open, join 103 nodes to 13 buses";
    assert!(text.contains(summary), "{text}");
    assert_eq!(text.lines().filter(|l| l.starts_with('_')).count(), 90);
    assert!(line(&text, LOADED).ends_with("closed"), "{text}");
    // Without --solve there are no flows to report.
    assert!(!text.contains("P (MW)"), "{text}");
}

/// The power through a switch, MW, of a listing with `--solve`.
fn mw(line: &str) -> f64 {
    let p = line.split_whitespace().rev().nth(1);
    p.and_then(|p| p.parse().ok())
        .unwrap_or_else(|| panic!("{line}"))
}

/// Opening a switch that carries power is in the listing, the buses and the flow.
#[test]
fn an_opened_switch_carries_nothing() {
    let Some(out) = run_switches(&["--solve"]) else {
        return;
    };
    let text = stdout(&out);
    assert!(text.contains("power flow: converged"), "{text}");
    assert!(mw(line(&text, LOADED)).abs() > 1.0, "{text}");

    let text = stdout(&run_switches(&["--open", LOADED, "--solve"]).unwrap());
    assert!(text.contains("90 switches, 1 of them open"), "{text}");
    assert!(text.contains("to 14 buses"), "{text}");
    assert!(text.contains("power flow: converged"), "{text}");
    let opened = line(&text, LOADED);
    assert!(opened.contains(" open "), "{opened}");
    assert_eq!(mw(opened), 0.0, "{opened}");
}

/// Bad input is rejected with a message that says what to do, and a non-zero
/// exit — a script driving this needs both.
#[test]
fn malformed_invocations_are_rejected() {
    let out = run(&["switches"]);
    assert_eq!(out.status.code(), Some(2));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("<NETWORK>"), "{err}");

    let Some(out) = run_switches(&["--open", "not-an-mrid"]) else {
        return;
    };
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("there is no switch \"not-an-mrid\""), "{err}");
}

/// `--help` lists the subcommand, and its own help its flags.
#[test]
fn the_subcommand_is_documented_in_usage() {
    assert!(stdout(&run(&["--help"])).contains("switches"));
    assert!(stdout(&run(&["switches", "--help"])).contains("--open"));
}
