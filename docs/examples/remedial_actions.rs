use super::Result;

// ANCHOR: problem
use gridoxide::model::Model;
use gridoxide::opf::ipm::IpmSolver;
use gridoxide::rao::{
    Action, Alteration, Monitored, MonitoredLimit, RemedialOptions, RemedialPlan, RemedialProblem,
    When, remedial_actions,
};

fn plan(model: &Model, until_secure: bool) -> Result<RemedialPlan> {
    let mut problem = RemedialProblem {
        monitored: vec![Monitored {
            branch: "BBE2AA1  DDE1AA1  1".into(),
            when: When::NOW,
            limit: MonitoredLimit::ActivePower(700.0),
            margin: 0.0,
            secured: true,
        }],
        ..Default::default()
    };
    let shift = Alteration::TapWithin {
        transformer: "BBE1AA1  BBE2AA1  1".into(),
        winding: 0,
        low: None,
        high: None,
    };
    let action = Action {
        name: Some("PST-BE".into()),
        operator: None,
        when: When::NOW,
        alterations: vec![shift],
        cost: 0.0,
        cost_per_step: 0.0,
    };
    problem.actions.insert("PST-BE", action);

    let options = RemedialOptions {
        until_secure,
        ..Default::default()
    };
    Ok(remedial_actions(
        model,
        &problem,
        &options,
        &mut IpmSolver::new(),
    )?)
}
// ANCHOR_END: problem

// ANCHOR: read
fn print(plan: &RemedialPlan) {
    for taken in &plan.now {
        println!("now: {} {:?}", taken.action, taken.changes);
    }
    for (contingency, actions) in plan.after.iter() {
        for taken in actions {
            println!("after {contingency}: {} {:?}", taken.action, taken.changes);
        }
    }
    for (before, after) in plan.without.iter().zip(&plan.with) {
        println!(
            "{}: {:.1} MW, {:.1} MW to its limit (was {:.1})",
            after.branch, after.p, after.margin_mw, before.margin_mw
        );
    }
    println!("{:?}", plan.security);
}
// ANCHOR_END: read

#[test]
fn the_phase_shifter_of_the_worked_example_is_moved() {
    use gridoxide::rao::{Change, Security};

    let path = "testdata/benchmark-grids/powsybl-open-rao/files/cases/flowbased_computation/3nodes_pst.uct";
    let model = gridoxide::ucte::read(format!("{}/{path}", crate::REPO)).unwrap();
    let moved = |plan: &RemedialPlan| match plan.now[0].changes[0] {
        Change::Tap { from, to, .. } => (from, to),
        _ => panic!("{plan:?}"),
    };

    let best = plan(&model, false).unwrap();
    print(&best);
    println!("{:?}", moved(&best));
    assert!((best.without[0].p - 814.0).abs() < 0.05);
    assert!((best.without[0].margin_mw + 114.0).abs() < 0.05);
    assert!((best.with[0].margin_mw - 689.7).abs() < 0.05);
    assert_eq!(moved(&best), (-8, 13));
    assert_eq!(best.security, Security::Secure);

    let enough = plan(&model, true).unwrap();
    print(&enough);
    assert_eq!(enough.security, Security::Secure);
}
