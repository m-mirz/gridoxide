use super::{case, model};

// ANCHOR: margin
use gridoxide::model::{Continuation, ContinuationOptions, Model, ModelError};

fn margin(model: &Model) -> Result<Continuation, ModelError> {
    let found = model.continuation(ContinuationOptions {
        enforce_q_limits: true,
        ..Default::default()
    })?;
    println!("{:.0} MW, {:?}", found.margin, found.end);
    Ok(found)
}
// ANCHOR_END: margin

// ANCHOR: buses
use gridoxide::analysis::continuation::{self, LoadingDirection, run_continuation};
use gridoxide::matpower::MatpowerNetwork;

fn curve(net: MatpowerNetwork) -> continuation::ContinuationCurve {
    let options = continuation::ContinuationOptions {
        direction: LoadingDirection::scale_loads(&net.buses),
        ..Default::default()
    };
    run_continuation(
        net.buses,
        &net.lines,
        &net.transformers,
        &net.shunts,
        options,
    )
}
// ANCHOR_END: buses

#[test]
fn case14_has_a_margin() {
    assert!(margin(&model("case14.m")).unwrap().margin > 0.0);
    let net = gridoxide::matpower::read(case("case14.m")).unwrap();
    assert!(curve(net).lambda_max().unwrap() > 0.0);
}
