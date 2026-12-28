//! A MATPOWER benchmark case with the meters of a SCADA system, for the state-estimation examples.

use std::path::PathBuf;

use gridoxide::model::{MeasuredAt, Measurement, Model, PowerFlow};
use gridoxide::powerflow::PowerFlowOptions;

/// Roughly what instruments have: voltage transducers are trusted far more than power meters.
const SIGMA_V: f64 = 1e-3;
#[allow(dead_code)]
pub const SIGMA_MVA: f64 = 1e-2;

/// A case that `scripts/bench/matpower_to_pgm.py` has converted.
pub fn path(case: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../scripts/bench/.case-cache")
        .join(format!("{case}.json"))
}

/// The case with a voltage at every node, the power of all that feeds in and the flow at both ends
/// of every branch, read without error off its power flow, which is the second value.
pub fn case(case: &str) -> Result<(Model, PowerFlow<f64>), String> {
    let mut model = gridoxide::load::model(&[path(case)], &Default::default())?;
    let options = PowerFlowOptions {
        tol: 1e-10,
        ..Default::default()
    };
    let truth = model.power_flow(options).map_err(|e| e.to_string())?;
    let mut add = |of: &str, at, f: gridoxide::model::Flow<f64>| {
        let m = Measurement::power(at, Some(f.p.into()), Some(f.q.into()), SIGMA_MVA);
        model.measurements.insert(format!("S {of}"), m);
    };
    let loads: Vec<_> = (model.loads.iter())
        .map(|(id, l)| (id.to_string(), l.p.total(), l.q.total()))
        .collect();
    for (id, p, q) in loads {
        let f = gridoxide::model::Flow { p, q };
        add(&id, MeasuredAt::Load(id.clone()), f);
    }
    for (id, f) in truth.generators.iter() {
        add(id, MeasuredAt::Generator(id.into()), *f);
    }
    for (id, f) in truth.external_grids.iter() {
        add(id, MeasuredAt::ExternalGrid(id.into()), *f);
    }
    for (id, ends) in truth.lines.iter().chain(truth.transformers.iter()) {
        for (end, f) in ends.iter().enumerate() {
            let at = MeasuredAt::Branch { id: id.into(), end };
            add(&format!("{id} {end}"), at, *f);
        }
    }
    for (id, v) in truth.voltages.iter() {
        let m = Measurement::voltage(id, v.kv, SIGMA_V * v.kv / v.pu);
        model.measurements.insert(format!("U {id}"), m);
    }
    Ok((model, truth))
}
