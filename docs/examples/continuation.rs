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

#[test]
fn the_margin_of_case14() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/benchmark-grids/matpower/case14.m"
    );
    let (model, _) = gridoxide::load::open(path).unwrap();
    assert!(margin(&model).unwrap().margin > 0.0);
}
