use super::{Result, case};

// ANCHOR: matpower
use gridoxide::powerflow::{NetworkView, PowerFlowOptions, PowerFlowReport, run_power_flow};

fn solve(path: &str) -> Result<PowerFlowReport> {
    let net = gridoxide::matpower::read(path)?;
    let network = NetworkView {
        lines: &net.lines,
        transformers: &net.transformers,
        shunts: &net.shunts,
        ..Default::default()
    };
    let options = PowerFlowOptions {
        tol: 1e-8,
        ..Default::default()
    };
    Ok(run_power_flow(net.buses, network, options))
}
// ANCHOR_END: matpower

#[test]
fn a_matpower_case_is_solved() {
    assert!(solve(&case("case118.m")).unwrap().converged());
}
