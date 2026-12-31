use super::Result;

// ANCHOR: solve
use gridoxide::opf::bnb::BranchAndBound;
use gridoxide::opf::{LinearProgram, Solver};

fn choose() -> Result<Vec<f64>> {
    // Most of 5 x + 4 y, with 6 x + 4 y at most 24 and y taken or not.
    let mut program = LinearProgram::new(2);
    program.col_cost = vec![-5.0, -4.0];
    program.col_lower = vec![0.0, 0.0];
    program.col_upper = vec![f64::INFINITY, 1.0];
    program.add_row(&[(0, 6.0), (1, 4.0)], f64::NEG_INFINITY, 24.0);
    program.set_binary(1); // integral, and bounded to [0, 1]

    let mut solver = BranchAndBound::new(); // over the in-house interior-point method
    let solution = solver.solve(&program)?;
    println!("{} nodes, gap {}", solver.nodes(), solver.gap()); // a gap of 0 is proven optimal
    Ok(solution.primal)
}
// ANCHOR_END: solve

#[test]
fn a_binary_is_whole() {
    assert_eq!(choose().unwrap()[1], 1.0);
}
