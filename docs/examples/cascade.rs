use super::{Result, model};

// ANCHOR: rounds
use gridoxide::model::{CascadeOptions, Model};

fn follow(model: &Model) -> Result {
    let mut cascade = model.cascade(&["branch 4".into()], CascadeOptions::default())?;
    for round in cascade.by_ref() {
        let round = round?;
        println!(
            "{} tripped, {:.0} MW served",
            round.tripped.len(),
            round.served
        );
    }
    println!("{:?}", cascade.end());
    Ok(())
}
// ANCHOR_END: rounds

#[test]
fn a_cascade_is_followed() {
    follow(&model("case14.m")).unwrap();
}
