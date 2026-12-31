use super::case;

// ANCHOR: scenarios
use gridoxide::network::{Bus, YBusSparse};
use gridoxide::powerflow::solver::{JacobianBackend, PersistentSolver};

fn solve_scaled(buses: &[Bus], ybus: &YBusSparse, scales: &[f64]) {
    let mut solver = PersistentSolver::new(JacobianBackend::default());
    for scale in scales {
        let mut scenario = buses.to_vec();
        for bus in &mut scenario {
            bus.p_spec *= scale; // the powers change, the grid does not
        }
        let islands = solver.solve(&mut scenario, ybus, 1e-6, 20);
        println!("{scale}: {:?}", islands[0].status);
    }
}
// ANCHOR_END: scenarios

#[test]
fn scenarios_share_a_solver() {
    use gridoxide::network::admittance_matrix;
    let net = gridoxide::matpower::read(case("case14.m")).unwrap();
    let ybus = admittance_matrix(net.buses.len(), &net.lines, &net.transformers, &net.shunts);
    solve_scaled(&net.buses, &ybus, &[0.8, 1.0]);
}
