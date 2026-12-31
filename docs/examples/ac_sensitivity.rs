use super::case;

// ANCHOR: both
use gridoxide::analysis::ac_sensitivity::{AcSensitivity, Function, Variable};
use gridoxide::network::branch_flow::Terminal;

fn answer(sens: &AcSensitivity) -> Option<usize> {
    // Forward: bus 2 ramps — what does every branch do?
    let flows = sens.branch_response(Variable::ActiveInjection(2), Terminal::From)?;
    println!("{flows:?}");

    // Adjoint: branch 8 is loaded — what moves it?
    let row = sens.function_row(Function::BranchActivePower {
        branch: 8,
        terminal: Terminal::From,
    })?;
    let by_effect = row.d_active.iter().enumerate();
    let best = by_effect.max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))?;
    Some(best.0)
}
// ANCHOR_END: both

#[test]
fn a_solved_case_has_sensitivities() {
    use gridoxide::network::admittance_matrix;
    use gridoxide::powerflow::{NetworkView, run_power_flow};
    let net = gridoxide::matpower::read(case("case14.m")).unwrap();
    let ybus = admittance_matrix(net.buses.len(), &net.lines, &net.transformers, &net.shunts);
    let network = NetworkView {
        lines: &net.lines,
        transformers: &net.transformers,
        shunts: &net.shunts,
        ..Default::default()
    };
    let solved = run_power_flow(net.buses.clone(), network, Default::default()).buses;
    // ANCHOR: new
    let sens = AcSensitivity::new(&solved, &ybus, &net.lines, &net.transformers)
        .expect("nonsingular at a converged point");
    // ANCHOR_END: new
    assert!(answer(&sens).is_some());
}
