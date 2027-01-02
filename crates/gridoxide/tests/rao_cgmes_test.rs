//! Optimizing remedial actions on a CGMES grid.

use gridoxide::cgmes::{CgmesTopologyMode::BusBranchFromTp, model::to_model};
use gridoxide::opf::ipm::IpmSolver;
use gridoxide::rao::{
    Case, FlowCnec, Instant, InstantKind, Problem, Range, RangeAction, RangeActionKind, RangeKind,
    SearchOptions, Side, State, Threshold, Unit, UsageRule, run,
};

mod cgmes_common;

/// A CRAC names the elements by their mRID, and the optimizer moves the grid's phase shifter, one of
/// 21 positions over ±10°, to relieve a branch that is overloaded where it stands.
#[test]
fn a_phase_shifter_range_action_works_on_a_cgmes_network() {
    let Some(ds) = cgmes_common::conformity(&["PST/PST_PhaseTapChangerLinear_Type1"]) else {
        return;
    };
    let net = Case::new(&to_model(&ds, BusBranchFromTp).unwrap()).unwrap();
    // The one phase shifter: the branch whose tap table changes the angle.
    let (offset, changer) = net
        .tap_changers
        .iter()
        .enumerate()
        .find_map(|(i, c)| {
            let c = c.as_ref()?;
            let span = c.angle_deg(c.high())? - c.angle_deg(c.low)?;
            (span.abs() > 1.0).then_some((i, c))
        })
        .expect("the PST fixture has a phase shifter");
    let element = net.branch_ids[net.lines.len() + offset].clone();
    let table: Vec<(i32, f64)> = (changer.low..=changer.high())
        .filter_map(|t| changer.angle_deg(t).map(|a| (t, a)))
        .collect();

    // A CNEC on the shifter's own branch, with a threshold under the flow it
    // currently carries, so doing nothing is not an answer.
    let view = net.network();
    let crac = Problem {
        id: "pst".into(),
        name: None,
        instants: vec![Instant {
            id: "preventive".into(),
            kind: InstantKind::Preventive,
        }],
        contingencies: Vec::new(),
        flow_cnecs: vec![FlowCnec {
            id: "on the shifter".into(),
            network_element: element.clone(),
            state: State::preventive(0),
            thresholds: vec![Threshold {
                unit: Unit::Megawatt,
                min: Some(-20.0),
                max: Some(20.0),
                side: Side::Both,
            }],
            reliability_margin: 0.0,
            optimized: true,
            monitored: false,
            operator: None,
            i_max: None,
            nominal_v: None,
        }],
        network_actions: Vec::new(),
        range_actions: vec![RangeAction {
            id: "pst".into(),
            name: None,
            operator: None,
            usage_rules: vec![UsageRule::OnInstant { instant: 0 }],
            kind: RangeActionKind::Pst {
                element: element.clone(),
                initial_tap: changer.position,
                tap_to_angle: table,
            },
            ranges: vec![Range {
                kind: RangeKind::Absolute,
                min: Some(changer.low as f64),
                max: Some(changer.high() as f64),
            }],
            speed: None,
            activation_cost: None,
            variation_cost: None,
            group: None,
        }],
        usage_limits: Vec::new(),
        angle_cnecs: 0,
        voltage_cnecs: 0,
    };

    let resolution = net.resolve(&crac);
    assert!(
        resolution.is_complete(),
        "the range action's element must resolve: {:?}",
        resolution.unresolved
    );

    let mut solver = IpmSolver::new();
    let plan = run(
        &crac,
        &view,
        &resolution,
        &mut solver,
        &SearchOptions::default(),
    );

    let setpoint = plan
        .preventive
        .setpoints
        .iter()
        .find(|s| s.action == 0)
        .expect("the shifter should be offered a set-point");
    let tap = setpoint.tap.expect("a phase shifter's set-point is a tap");
    assert!(
        (changer.low..=changer.high()).contains(&tap),
        "tap {tap} is outside the changer's own range {}..={}",
        changer.low,
        changer.high()
    );
    assert!(
        setpoint.moved(),
        "the CNEC is overloaded at the starting tap, so the optimizer should move the shifter"
    );
    assert!(
        plan.improvement() > 0.0,
        "moving it should improve the margin, not merely change it ({} MW)",
        plan.improvement()
    );
}
