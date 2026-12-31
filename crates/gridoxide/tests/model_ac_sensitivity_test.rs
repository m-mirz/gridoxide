//! `Model::ac_sensitivity` against power flows of the changed model, and its two directions against
//! each other.

use std::path::Path;

use gridoxide::cgmes::CgmesTopologyMode::BusBranchFromTp;
use gridoxide::matpower;
use gridoxide::model::{
    AcChange, AcQuantity, BranchEnd, Load, Model, PowerFlow, TapChanger, TapStep,
};
use gridoxide::network::ZipKind;
use gridoxide::powerflow::PowerFlowOptions;

mod cgmes_common;
use cgmes_common::{data, decode};

/// Case 118, a load in three of it an impedance and one a current, and tap changers on two of its
/// transformers: one that changes the ratio and one that turns the voltage.
fn grid() -> Model {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/benchmark-grids/matpower/case118.m");
    let case = matpower::parse(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut model = matpower::to_model(&case).unwrap();
    for (k, id) in model.loads.ids().to_vec().iter().enumerate() {
        model.loads.get_mut(id).unwrap().kind = match k % 3 {
            0 => ZipKind::ConstPower,
            1 => ZipKind::ConstCurrent,
            _ => ZipKind::ConstImpedance,
        };
    }
    let [ratio, phase] = [0, 3].map(|k| model.transformers.ids()[k].clone());
    model.transformers.get_mut(&ratio).unwrap().tap = Some(TapChanger {
        winding: 0,
        position: 2,
        low: -5,
        high: 5,
        neutral: 0,
        step_kv: 0.02,
        table: None,
        control: None,
        on_load: true,
    });
    let turned = (-5..=5).map(|k| TapStep {
        ratio: 1.0,
        angle: 0.01 * f64::from(k),
        r: None,
        x: None,
    });
    model.transformers.get_mut(&phase).unwrap().tap = Some(TapChanger {
        winding: 0,
        position: -1,
        low: -5,
        high: 5,
        neutral: 0,
        step_kv: 0.0,
        table: Some(turned.collect()),
        control: None,
        on_load: true,
    });
    model
}

fn options(enforce_q_limits: bool) -> PowerFlowOptions {
    PowerFlowOptions {
        tol: 1e-10,
        enforce_q_limits,
        ..Default::default()
    }
}

/// `model` with the change, times `by`.
fn changed(model: &Model, change: &AcChange, by: i32) -> Model {
    let mut model = model.clone();
    match change {
        AcChange::Injection { node, p, q } => {
            let fed = Load {
                name: None,
                node: node.clone(),
                in_service: true,
                p: (-p * f64::from(by)).into(),
                q: (-q * f64::from(by)).into(),
                kind: ZipKind::ConstPower,
                infeed: None,
                exponents: None,
            };
            model.loads.insert("fed in", fed);
        }
        AcChange::Tap {
            transformer, by: n, ..
        } => {
            let t = model.transformers.get_mut(transformer).unwrap();
            t.tap.as_mut().unwrap().position += n * by;
        }
    }
    model
}

fn losses(model: &Model, flow: &PowerFlow<f64>) -> f64 {
    flow.end_flows(model).values().map(|f| f.p).sum()
}

/// Half the difference of two power flows, the change made and made the other way round, is what
/// the sensitivities say.
#[test]
fn small_changes_do_what_power_flows_of_them_find() {
    let model = grid();
    let transformer = |k: usize| model.transformers.ids()[k].clone();
    let tap = |k| AcChange::Tap {
        transformer: transformer(k),
        winding: 0,
        by: 1,
    };
    // A node without a machine, whose reactive power is free, and what is moved there.
    let node = (model.nodes.ids().iter())
        .find(|n| model.generators.iter().all(|(_, g)| g.node != **n))
        .unwrap();
    let fed = |p: f64, q: f64| AcChange::Injection {
        node: node.clone(),
        p,
        q,
    };
    for q_limits in [false, true] {
        let found = model.ac_sensitivity(options(q_limits)).unwrap();
        assert_eq!(found.flow().q_limited.is_empty(), !q_limits);
        for change in [fed(0.05, 0.0), fed(0.0, 0.05), tap(0), tap(3)] {
            let solved = |by: i32| {
                let model = changed(&model, &change, by);
                let flow = model.power_flow(options(q_limits)).unwrap();
                assert!(flow.converged);
                (losses(&model, &flow), flow.end_flows(&model), flow)
            };
            let (up, down) = (solved(1), solved(-1));
            let answer = found.response(std::slice::from_ref(&change)).unwrap();
            let mut largest = [0.0f64; 3];
            for (node, (kv, degrees)) in found.nodes().iter().zip(&answer.voltages) {
                let at = |f: &PowerFlow<f64>| *f.voltages.get(node).unwrap();
                let (u, d) = (at(&up.2), at(&down.2));
                assert!((kv - (u.kv - d.kv) / 2.0).abs() < 2e-6, "{change:?} {node}");
                assert!((degrees - (u.angle - d.angle) / 2.0).abs() < 2e-6);
                largest[0] = largest[0].max(kv.abs());
            }
            for (end, (p, q)) in &answer.flows {
                let (u, d) = (&up.1[end], &down.1[end]);
                assert!((p - (u.p - d.p) / 2.0).abs() < 2e-5, "{change:?} {end:?}");
                assert!((q - (u.q - d.q) / 2.0).abs() < 2e-5, "{change:?} {end:?}");
                largest[1] = largest[1].max(p.abs());
                largest[2] = largest[2].max(q.abs());
            }
            assert!((answer.losses - (up.0 - down.0) / 2.0).abs() < 2e-5);
            assert!(
                largest[0] > 1e-4 && largest[1].max(largest[2]) > 1e-2,
                "{largest:?}"
            );
        }
    }
}

/// What a node or a tap changer does to a flow or a voltage is the same, asked from either side,
/// also at the windings of a three-winding transformer. Changes add up.
#[test]
fn what_moves_a_quantity_is_what_a_change_does_to_it() {
    let mut models = vec![grid()];
    let micro =
        data("CGMES-Test-Configurations/v3.0/MicroGrid/MicroGrid-Type1/MicroGrid-Type1-Merged");
    models.extend(micro.map(|dir| {
        let model = gridoxide::cgmes::model::to_model(&decode(&[dir]), BusBranchFromTp).unwrap();
        assert!(!model.transformers3.is_empty());
        model
    }));
    for model in models {
        let found = model.ac_sensitivity(options(false)).unwrap();
        let node = found.nodes().len() / 2;
        let fed = AcChange::Injection {
            node: found.nodes()[node].clone(),
            p: 3.0,
            q: -2.0,
        };
        let taps = found.taps();
        let last = taps.len() - 1;
        assert!(taps[last].position < taps[last].high);
        let tap = AcChange::Tap {
            transformer: taps[last].transformer.clone(),
            winding: taps[last].winding,
            by: 1,
        };
        let answer = found.response(&[fed, tap]).unwrap();
        let expected = |on: &AcQuantity| {
            let effects = found.effects(on).unwrap();
            let (p, q) = effects.nodes[node];
            3.0 * p - 2.0 * q + effects.taps[last]
        };
        let ends = answer.flows.keys().rev().step_by(7);
        for end in ends {
            let (p, q) = answer.flows[end];
            let active = expected(&AcQuantity::ActivePower(end.clone()));
            let reactive = expected(&AcQuantity::ReactivePower(end.clone()));
            assert!((p - active).abs() < 1e-7, "{end:?}: {p} {active}");
            assert!((q - reactive).abs() < 1e-7, "{end:?}: {q} {reactive}");
        }
        for (id, (kv, _)) in found.nodes().iter().zip(&answer.voltages).step_by(5) {
            let v = expected(&AcQuantity::Voltage(id.clone()));
            assert!((kv - v).abs() < 1e-7, "{id}: {kv} {v}");
        }
    }
}

#[test]
fn what_cannot_be_asked_says_so() {
    let mut model = grid();
    let found = model.ac_sensitivity(options(false)).unwrap();
    let says = |change: AcChange, what: &str| {
        let error = found.response(&[change]).unwrap_err().to_string();
        assert!(error.contains(what), "{error}");
    };
    let node = "nowhere".to_string();
    says(
        AcChange::Injection {
            node,
            p: 1.0,
            q: 0.0,
        },
        "no node \"nowhere\"",
    );
    let tap = |k: usize, by| AcChange::Tap {
        transformer: model.transformers.ids()[k].clone(),
        winding: 0,
        by,
    };
    says(tap(1, 1), "no tap changer");
    says(tap(0, 4), "cannot move by 4");
    let end = BranchEnd {
        branch: model.lines.ids()[0].clone(),
        end: 2,
    };
    assert!(found.effects(&AcQuantity::ActivePower(end)).is_err());

    for id in model.loads.ids().to_vec() {
        model.loads.get_mut(&id).unwrap().p = 5000.0.into();
    }
    let error = model.ac_sensitivity(options(false)).err().unwrap();
    assert!(error.to_string().contains("does not converge"), "{error}");
}
