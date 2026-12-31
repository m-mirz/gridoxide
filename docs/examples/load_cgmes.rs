use super::{Result, conformity};

// ANCHOR: load
use std::path::Path;

use gridoxide::cgmes::{CgmesTopologyMode, load_profiles, model::to_model};

fn solve(eq: &Path, ssh: &Path, tp: &Path, sv: &Path) -> Result {
    let ds = load_profiles(&[eq, ssh, tp, sv])?;
    let model = to_model(&ds, CgmesTopologyMode::NodeBreakerFromEq)?;
    let flow = model.power_flow(Default::default())?;
    println!("converged in {} iterations", flow.iterations);
    Ok(())
}
// ANCHOR_END: load

#[test]
fn profiles_are_solved() {
    let Some(dir) = conformity("SmallGrid/SmallGrid-Merged") else {
        return;
    };
    let [eq, ssh, tp, sv] =
        ["EQ", "SSH", "TP", "SV"].map(|p| Path::new(&dir).join(format!("SmallGrid_{p}.xml")));
    solve(&eq, &ssh, &tp, &sv).unwrap();
}
