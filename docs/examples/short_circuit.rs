use super::Result;

// ANCHOR: iec60909
use gridoxide::model::{Fault, IecNetwork, Model};
use gridoxide::shortcircuit::{FaultType, VoltageScaling};

// For several faults on one model. `Model::short_circuit` is for a single one.
fn currents(model: &Model) -> Result {
    let network = IecNetwork::new(model, VoltageScaling::Maximum)?;
    let faults = [
        Fault::bolted("1", FaultType::ThreePhase),
        Fault::bolted("4", FaultType::TwoPhase),
    ];
    for result in network.solve(model, &faults, 0.1)? {
        let f = &result.faults[0];
        println!(
            "{}: I_k'' = {:.2} kA, S_k'' = {:.0} MVA",
            f.fault.node,
            f.ik / 1e3,
            f.power_mva
        );
        println!("  i_p = {:?} A, I_b = {:?} A", f.peak, f.breaking);
    }
    Ok(())
}
// ANCHOR_END: iec60909

// ANCHOR: sources
use gridoxide::model::{ShortCircuitMethod, ShortCircuitOptions};

fn by_sources(model: &Model) -> Result<f64> {
    let options = ShortCircuitOptions {
        method: ShortCircuitMethod::Sources,
        ..Default::default()
    };
    let result = model.short_circuit(&[Fault::bolted("4", FaultType::TwoPhase)], options)?;
    println!("{:.1} A", result.faults[0].ik);
    for (id, [_from, to]) in result.lines.iter() {
        println!(
            "line {id}: {:.1} A into it at its `to` end, phase b",
            to[1].norm()
        );
    }
    Ok(result.faults[0].ik)
}
// ANCHOR_END: sources

#[test]
fn faults_have_a_current() {
    use gridoxide::model::{ExternalGrid, Line, Node, ZeroSequence};
    let mut model = Model::default();
    for id in ["1", "4"] {
        model.nodes.insert(id, Node::new(10.0));
    }
    let mut grid = ExternalGrid::ideal("1", 10.0);
    grid.short_circuit_mva = Some(500.0);
    grid.r_over_x = 0.1;
    model.external_grids.insert("grid", grid);
    let mut line = Line::new("1", "4", 0.5, 0.4);
    line.zero = Some(ZeroSequence {
        r: 2.0,
        x: 1.2,
        g: 0.0,
        b: 0.0,
    });
    model.lines.insert("line", line);
    currents(&model).unwrap();
    assert!(by_sources(&model).unwrap() > 0.0);
}
