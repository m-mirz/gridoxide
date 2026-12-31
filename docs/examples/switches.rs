use super::{Result, conformity};

// ANCHOR: open
use gridoxide::model::{BalancedNetwork, Model, PowerFlow};

fn open_switch(model: &mut Model, id: &str) -> Result<[PowerFlow<f64>; 2]> {
    let before = model.power_flow(Default::default())?;

    model.switches.get_mut(id).unwrap().open = true;
    let after = model.power_flow(Default::default())?;
    Ok([before, after])
}
// ANCHOR_END: open

// ANCHOR: retain
fn keep_switches(model: &Model, k: usize) -> Result {
    let keep = model.switches.ids().iter().map(String::as_str).collect(); // or a few
    let mut network = BalancedNetwork::retaining(model, &keep)?;
    let solved = network.solve(model, Default::default())?;

    // The k-th switch's branch, in the flat numbering of lines and transformers.
    let branch = network.switch_branch[k];
    network.set_switch(k, true); // open, in this network only
    println!("{branch:?}, {} buses", solved.buses.len());
    Ok(())
}
// ANCHOR_END: retain

#[test]
fn a_switch_is_opened_and_kept() {
    let Some(dir) = conformity("MiniGrid/MiniGrid-Merged") else {
        return;
    };
    let mut model = gridoxide::load::model(&[dir.into()], &Default::default()).unwrap();
    let k = (model.switches.iter())
        .position(|(_, s)| !s.open)
        .expect("a closed switch");
    keep_switches(&model, k).unwrap();
    let id = model.switches.ids()[k].clone();
    open_switch(&mut model, &id).unwrap();
}
