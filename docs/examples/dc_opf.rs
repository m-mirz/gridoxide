use super::{Result, model};

// ANCHOR: dispatch
use gridoxide::model::Model;
use gridoxide::opf::Solver;
use gridoxide::opf::dc::{DcOpf, DcOpfOptions};
use gridoxide::opf::from_model::dc_problem;
use gridoxide::opf::ipm::IpmSolver;
use gridoxide::powerflow::linear::DcApproximation;

fn dispatch(model: &Model) -> Result<f64> {
    let problem = dc_problem(model, DcApproximation::IgnoreG)?;
    let opf = DcOpf::build(problem.network, DcOpfOptions::default())?;

    let mut solver = IpmSolver::new();
    let solution = opf.interpret(&solver.solve(opf.problem())?);
    let result = problem.back.read_dc(model, &solution);

    println!("{:.2} $/h", result.cost);
    for b in &result.binding {
        println!(
            "{} at {:.1} MW, worth {:.2} $/h per MW",
            b.id, b.flow, b.price
        );
    }
    Ok(result.cost)
}
// ANCHOR_END: dispatch

#[test]
fn case14_is_dispatched() {
    assert!(dispatch(&model("case14.m")).unwrap() > 0.0);
}
