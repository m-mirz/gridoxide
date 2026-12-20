//! What pypowsybl solves a network to, written by `scripts/bench/ucte_reference.py` and
//! `iidm_reference.py`, and the same of a [`Model`] to compare with it.
#![allow(dead_code)]

use std::collections::HashMap;
use std::path::Path;

use gridoxide::model::Model;
use gridoxide::powerflow::PowerFlowOptions;

#[derive(Debug, Default)]
pub struct Solved {
    /// Per unit and degrees, by node.
    pub voltages: HashMap<String, (f64, f64)>,
    /// `p1, q1, p2, q2` in MW and MVAr, by branch.
    pub flows: HashMap<String, [f64; 4]>,
}

/// `directory` is one of `tests/data`.
pub fn reference(directory: &str, name: &str) -> Solved {
    let path = Path::new(crate::REPO)
        .join("tests/data")
        .join(directory)
        .join(format!("{name}.pypowsybl.json"));
    let text = std::fs::read_to_string(path).expect("reference file");
    let document: serde_json::Value = serde_json::from_str(&text).expect("reference JSON");
    let entries = |kind: &str| document[kind].as_object().expect("an object").clone();
    // What is without voltage states null, which is left out.
    Solved {
        voltages: entries("buses")
            .iter()
            .filter_map(|(id, v)| {
                let of = (v["v_pu"].as_f64()?, v["angle_deg"].as_f64()?);
                Some((id.trim().to_string(), of))
            })
            .collect(),
        flows: entries("branches")
            .iter()
            .filter_map(|(id, v)| {
                let mut flow = [0.0; 4];
                for (at, name) in flow.iter_mut().zip(["p1", "q1", "p2", "q2"]) {
                    *at = v[name].as_f64()?;
                }
                Some((id.trim().to_string(), flow))
            })
            .collect(),
    }
}

pub fn solve(model: &Model) -> Solved {
    let result = model
        .power_flow(PowerFlowOptions::default())
        .expect("a valid model");
    assert!(result.converged);
    Solved {
        voltages: (result.voltages.iter())
            .map(|(id, v)| (id.to_string(), (v.pu, v.angle)))
            .collect(),
        flows: (result.lines.iter())
            .chain(result.transformers.iter())
            .map(|(id, [a, b])| (id.to_string(), [a.p, a.q, b.p, b.q]))
            .collect(),
    }
}

/// The largest difference of a flow over the branches both have, how many those are, and at how
/// many of them the ends are the other way round: which one a file names first is its own choice.
pub fn worst_flow(a: &Solved, b: &Solved) -> (f64, usize, usize) {
    let (mut worst, mut shared, mut reversed) = (0.0f64, 0, 0);
    for (id, x) in &a.flows {
        let Some(y) = b.flows.get(id) else { continue };
        let largest = |y: [f64; 4]| {
            (x.iter().zip(y))
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max)
        };
        let (direct, turned) = (largest(*y), largest([y[2], y[3], y[0], y[1]]));
        shared += 1;
        reversed += usize::from(turned < direct);
        worst = worst.max(direct.min(turned));
    }
    (worst, shared, reversed)
}
