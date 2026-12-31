use super::{Result, model};

// ANCHOR: curve
use gridoxide::model::{Model, QvOptions};

fn margin(model: &Model) -> Result<f64> {
    let options = QvOptions {
        v_min: 0.2,
        ..Default::default()
    };
    let nose = model.qv_curve("bus 14", options)?.nose.ok_or("no nose")?;
    println!("{:.1} MVAr at |V| = {:.4}", nose.margin, nose.voltage);
    Ok(nose.margin)
}
// ANCHOR_END: curve

#[test]
fn bus_14_has_a_margin() {
    assert!(margin(&model("case14.m")).unwrap() > 0.0);
}
