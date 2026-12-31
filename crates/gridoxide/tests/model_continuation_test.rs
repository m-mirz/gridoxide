//! How far the loads of a real grid can grow, held against power flows solved with them grown.

use gridoxide::model::{
    Continuation, ContinuationEnd, ContinuationOptions, Generator, ImbalanceSharing, Load, Model,
    Power,
};
use gridoxide::powerflow::PowerFlowOptions;

fn open(name: &str) -> Model {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/benchmark-grids/matpower/"
    );
    gridoxide::load::open(&format!("{path}{name}.m")).unwrap().0
}

/// The model with its loads grown by `growth`, what they draw more fed by the generators as
/// `found` has them at its end.
fn grown(model: &Model, found: &Continuation, growth: f64) -> Model {
    let mut model = model.clone();
    let reference = |model: &Model, node: &str| model.nodes.get(node).unwrap().reference.is_some();
    let share = growth / found.growth;
    for id in model.loads.ids().to_vec() {
        let node = model.loads.get(&id).unwrap().node.clone();
        let fixed = reference(&model, &node);
        let load: &mut Load = model.loads.get_mut(&id).unwrap();
        if load.p.total() > 0.0 && !fixed {
            load.p = Power::Balanced(load.p.total() * (1.0 + growth));
            load.q = Power::Balanced(load.q.total() * (1.0 + growth));
        }
    }
    for id in model.generators.ids().to_vec() {
        let g: &mut Generator = model.generators.get_mut(&id).unwrap();
        if let Some(end) = found.flow.generators.get(&id) {
            g.p = Power::Balanced(g.p.total() + share * (end.p - g.p.total()));
        }
    }
    model
}

fn flow(model: &Model, enforce_q_limits: bool) -> gridoxide::model::PowerFlow<f64> {
    let options = PowerFlowOptions {
        enforce_q_limits,
        max_iter: 60,
        ..Default::default()
    };
    model.power_flow(options).unwrap()
}

#[test]
fn a_power_flow_has_a_solution_up_to_the_end_and_none_past_it() {
    let model = open("case118");
    let mut margins = Vec::new();
    for enforce_q_limits in [false, true] {
        let options = ContinuationOptions {
            enforce_q_limits,
            ..Default::default()
        };
        let found = model.continuation(options).unwrap();
        assert_ne!(found.end, ContinuationEnd::Stopped);
        assert_eq!(found.at_q_limit.is_empty(), !enforce_q_limits);

        let short = flow(
            &grown(&model, &found, 0.97 * found.growth),
            enforce_q_limits,
        );
        assert!(short.converged, "held {enforce_q_limits}");
        let past = flow(
            &grown(&model, &found, 1.03 * found.growth),
            enforce_q_limits,
        );
        assert!(!past.converged, "held {enforce_q_limits}");

        // Along the curve, the voltages are those of a power flow.
        let point = &found.points[found.points.len() / 2];
        let half = flow(&grown(&model, &found, point.growth), enforce_q_limits);
        for (node, v) in found.nodes.iter().zip(&point.voltages) {
            let solved = half.voltages.get(node).unwrap().pu;
            assert!((v - solved).abs() < 2e-3, "{node}: {v} {solved}");
        }
        margins.push(found.margin);
    }
    assert!(margins[1] < 0.9 * margins[0], "{margins:?}");
}

#[test]
fn a_grid_whose_generators_run_out_one_by_one_is_followed_to_the_end() {
    let model = open("case1354pegase");
    let options = ContinuationOptions {
        sharing: ImbalanceSharing::Reference,
        enforce_q_limits: true,
        ..Default::default()
    };
    let found = model.continuation(options).unwrap();
    assert_ne!(found.end, ContinuationEnd::Stopped);
    assert!(found.at_q_limit.len() > 50, "{}", found.at_q_limit.len());
    assert!(found.at_q_limit.is_sorted_by(|a, b| a.growth <= b.growth));
}

#[test]
fn a_walk_given_up_has_the_margin_up_to_there() {
    let model = open("case118");
    let options = ContinuationOptions {
        enforce_q_limits: true,
        ..Default::default()
    };
    let whole = model.continuation(options.clone()).unwrap();
    let mut walk = model.load_growth(options).unwrap();
    assert_eq!(walk.growth(), 0.0);
    for _ in 0..40 {
        walk.advance();
    }
    assert!(!walk.ended());
    let reached = walk.growth();
    let part = walk.finish().unwrap();
    assert_eq!(part.end, ContinuationEnd::Stopped);
    assert!(part.weakest.is_empty());
    assert_eq!(part.growth, reached);
    assert!(0.0 < reached && reached < whole.growth);
    assert_eq!(part.points[..], whole.points[..part.points.len()]);
}
