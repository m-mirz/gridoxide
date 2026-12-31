use super::{Result, model};

// ANCHOR: answers
use gridoxide::model::{AcChange, AcQuantity, BranchEnd, Model};
use gridoxide::powerflow::PowerFlowOptions;

fn answers(model: &Model) -> Result<(f64, f64)> {
    let ac = model.ac_sensitivity(PowerFlowOptions::default())?;

    // What does a change do?
    let change = ac.response(&[AcChange::Injection {
        node: "bus 14".into(),
        p: 5.0,
        q: 0.0,
    }])?;
    println!("{:.3} MW of losses", change.losses);

    // What moves the flow into a branch?
    let end = BranchEnd {
        branch: "branch 1".into(),
        end: 0,
    };
    let effects = ac.effects(&AcQuantity::ActivePower(end.clone()))?;
    for (node, (per_mw, per_mvar)) in ac.nodes().iter().zip(&effects.nodes) {
        println!("{node}: {per_mw:.3} MW per MW, {per_mvar:.3} per MVAr");
    }
    let at = ac.nodes().iter().position(|n| n == "bus 14");
    let per_mw = effects.nodes[at.ok_or("no bus 14")?].0;
    Ok((change.flows[&end].0, per_mw))
}
// ANCHOR_END: answers

#[test]
fn both_directions_agree() {
    let (flow, per_mw) = answers(&model("case14.m")).unwrap();
    assert!((flow - 5.0 * per_mw).abs() < 1e-9);
}
