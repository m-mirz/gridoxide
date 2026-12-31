use super::case;

// ANCHOR: slack
use gridoxide::network::{Bus, YBusSparse};
use gridoxide::powerflow::outerloop::{
    DistributedSlack, OuterLoop, SlackDistribution, SolveContext, solve_with_loops,
};
use gridoxide::powerflow::solver::JacobianBackend;

fn share_the_imbalance(buses: &mut [Bus], ybus: &mut YBusSparse) {
    // Every generator bus — Slack and PV — takes an equal share.
    let mut slack = DistributedSlack::new(SlackDistribution::uniform(buses));

    let mut ctx = SolveContext::new(buses, ybus);
    let mut list: Vec<&mut dyn OuterLoop> = vec![&mut slack];
    solve_with_loops(
        &mut ctx,
        1e-10,
        30,
        JacobianBackend::default(),
        &mut list,
        20,
    );

    let moved: f64 = slack.report().shift.iter().sum();
    println!("moved {moved:.3} pu off the slack");
}
// ANCHOR_END: slack

// ANCHOR: list
use gridoxide::network::TapChanger;
use gridoxide::powerflow::outerloop::{
    PhaseControl, ReactiveLimits, TapRegulation, TransformerVoltageControl,
};

fn control_all(
    net: &mut gridoxide::matpower::MatpowerNetwork,
    ybus: &mut YBusSparse,
    tap_changers: &mut [Option<TapChanger>],
    regulation: &[TapRegulation],
) -> bool {
    let mut slack = DistributedSlack::new(SlackDistribution::uniform(&net.buses));
    let mut qlim = ReactiveLimits::new();
    let mut phase = PhaseControl::new();
    let mut voltage = TransformerVoltageControl::new().max_tap_shift(3);

    let mut ctx = SolveContext::new(&mut net.buses, ybus)
        .with_branches(&net.lines, &mut net.transformers, &net.shunts)
        .with_taps(tap_changers, regulation);

    // Innermost first.
    let mut list: Vec<&mut dyn OuterLoop> = vec![&mut slack, &mut qlim, &mut phase, &mut voltage];
    let backend = JacobianBackend::default();
    let (_islands, report) = solve_with_loops(&mut ctx, 1e-8, 30, backend, &mut list, 40);
    !report.budget_exhausted
}
// ANCHOR_END: list

#[test]
fn the_loops_settle() {
    use gridoxide::network::admittance_matrix;
    let mut net = gridoxide::matpower::read(case("case14.m")).unwrap();
    let mut ybus = admittance_matrix(net.buses.len(), &net.lines, &net.transformers, &net.shunts);
    share_the_imbalance(&mut net.buses.clone(), &mut ybus);
    let mut changers = vec![None; net.transformers.len()];
    assert!(control_all(&mut net, &mut ybus, &mut changers, &[]));
}
