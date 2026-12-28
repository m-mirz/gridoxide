//! The power into each end of a line, against power-grid-model's own.

mod common;

use std::path::PathBuf;

use gridoxide::pgm::PgmLineOutput;
use gridoxide::powerflow::PowerFlowOptions;

#[test]
fn branch_flows_match_pgm() {
    for (fixture, tolerance_mw) in [
        ("line", 1e-6),
        ("node", 1e-6),
        ("shunt", 1e-6),
        ("source", 1e-6),
        ("sym_load", 1e-6),
        ("sym_gen", 1e-6),
        // A 1 W step in a flow of 100 MW is at the fixture's own rounding.
        ("transmission-case", 1e-4),
    ] {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/pgm/powerflow/symmetric")
            .join(fixture);
        let model = gridoxide::load::model(&[dir.join("input.json")], &Default::default()).unwrap();
        let options = PowerFlowOptions {
            tol: 1e-10,
            ..Default::default()
        };
        let result = model.power_flow(options).unwrap();
        assert!(result.converged, "{fixture}");
        let expected = common::load_json(&dir.join("sym_output.json"));
        let lines: Vec<PgmLineOutput> =
            serde_json::from_value(expected["data"]["line"].clone()).expect("line output");
        assert!(!lines.is_empty(), "{fixture}");
        for line in &lines {
            let [from, to] = result.lines.get(&line.id.to_string()).unwrap();
            for (what, got, watts) in [
                ("p_from", from.p, line.p_from),
                ("q_from", from.q, line.q_from),
                ("p_to", to.p, line.p_to),
                ("q_to", to.q, line.q_to),
            ] {
                assert!(
                    (got - watts / 1e6).abs() < tolerance_mw,
                    "{fixture} line {}: {what} is {got} MW, not {watts} W",
                    line.id
                );
            }
        }
    }
}
