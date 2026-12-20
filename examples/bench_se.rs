//! Times the two state-estimation methods against each other at scale.
//!
//! Every state-estimation fixture committed to this repo is 12 buses or fewer,
//! so nothing so far says how either method behaves on a real grid — or whether
//! it works there at all. This runs both over the MATPOWER benchmark cases the
//! power-flow benchmarks already use.
//!
//! # How the measurements are made
//!
//! There is no telemetry for these grids, so a measurement set is synthesized
//! from a converged power flow: solve, then read the quantities a real SCADA
//! system would report off that solution, exactly (`measured/mod.rs`). That makes the estimator's
//! job easy in one specific way — the data is perfectly consistent, so the
//! objective collapses to zero and the residuals carry no information. It is
//! still the right shape for a *timing* comparison, because cost is set by the
//! measurement count and the sparsity pattern, not by how well the data agrees.
//!
//! Redundancy is the ratio of measurements to unknowns. Real estimators run
//! around 1.5-3x; this builds voltage magnitudes everywhere, the power of all that
//! feeds in and branch flows at both ends of every branch.
//!
//! Run with:
//!
//! ```text
//! cargo run --release --example bench_se
//! ```

mod measured;

use std::path::PathBuf;
use std::time::Instant;

use gridoxide::model::{EstimationNetwork, MeasuredAt, Model, Reading};
use gridoxide::network::Bus;
use gridoxide::se::nr::{SeMethod, SeOptions, SeStatus, estimate, flat_start};

/// `--emit <dir>`, if given.
fn emit_dir() -> Option<PathBuf> {
    let args: Vec<String> = std::env::args().collect();
    let i = args.iter().position(|a| a == "--emit")?;
    args.get(i + 1).map(PathBuf::from)
}

/// Writes the case plus its synthesized sensors as a power-grid-model input
/// document, in SI units.
///
/// Only voltage and branch-terminal sensors, so that what is timed is the size of
/// a problem that does not depend on how each tool sums what feeds in at a bus.
fn emit_pgm_document(dir: &std::path::Path, case: &str, model: &Model) {
    let text = std::fs::read_to_string(measured::path(case)).expect("read before");
    let mut doc: serde_json::Value = serde_json::from_str(&text).expect("case parses");
    let one = |r: Option<Reading>| match r {
        Some(Reading::One(v)) => v,
        other => panic!("{other:?} is not a balanced reading"),
    };
    let number = |id: &str| id.parse::<u64>().expect("ids of the document are numbers");
    let (mut voltage, mut power) = (Vec::new(), Vec::new());
    for (k, (_, m)) in model.measurements.iter().enumerate() {
        let id = 1_000_000 + k;
        match &m.at {
            MeasuredAt::Node(node) => voltage.push(serde_json::json!({
                "id": id,
                "measured_object": number(node),
                "u_measured": one(m.voltage) * 1e3,
                "u_sigma": (one(Some(m.sigma)) * 1e3).max(1.0),
            })),
            MeasuredAt::Branch { id: branch, end } => power.push(serde_json::json!({
                "id": id,
                "measured_object": number(branch),
                "measured_terminal_type": end,
                "p_measured": one(m.p) * 1e6,
                "q_measured": one(m.q) * 1e6,
                "power_sigma": measured::SIGMA_MVA * 1e6,
            })),
            _ => {}
        }
    }
    doc["data"]["sym_voltage_sensor"] = serde_json::Value::Array(voltage);
    doc["data"]["sym_power_sensor"] = serde_json::Value::Array(power);
    std::fs::create_dir_all(dir).ok();
    std::fs::write(dir.join(format!("{case}_se.json")), doc.to_string()).ok();
}

fn main() {
    let mut cases: Vec<String> = std::env::args()
        .skip(1)
        .take_while(|a| a != "--emit")
        .collect();
    if cases.is_empty() {
        cases = [
            "case14",
            "case118",
            "case300",
            "case1354pegase",
            "case2869pegase",
        ]
        .map(String::from)
        .to_vec();
    }

    println!(
        "{:<16} {:>6} {:>7} {:>6} {:>10} {:>7} {:>10} {:>7}  {}",
        "case", "buses", "meas", "redun", "NR (ms)", "iters", "IL (ms)", "iters", "verdict"
    );

    for case in &cases {
        let (model, truth) = match measured::case(case) {
            Ok(read) => read,
            Err(e) => {
                println!("{case:<16} {e} (see scripts/bench/matpower_to_pgm.py)");
                continue;
            }
        };
        // `--emit <dir>` writes the augmented PGM document so another tool can
        // estimate from byte-identical sensors; see scripts/bench/bench_se_pgm.py.
        if let Some(dir) = emit_dir() {
            emit_pgm_document(&dir, case, &model);
        }
        let net = EstimationNetwork::balanced(&model, true).unwrap();
        let rows = net.rows(&model).unwrap().rows;

        // 2N-1 unknowns; redundancy below ~1 cannot possibly be observable.
        let redundancy = rows.len() as f64 / (2 * net.buses.len() - 1) as f64;

        let run = |method| {
            let mut buses = net.buses.clone();
            flat_start(&mut buses, &rows);
            let options = SeOptions {
                method,
                max_iter: match method {
                    SeMethod::IterativeLinear => 100,
                    SeMethod::NewtonRaphson => 20,
                },
                ..SeOptions::default()
            };
            let start = Instant::now();
            let report = estimate(&rows, &mut buses, &net.network, &options);
            (start.elapsed().as_secs_f64() * 1e3, report, buses)
        };
        let (nr_ms, nr, nr_buses) = run(SeMethod::NewtonRaphson);
        let (il_ms, il, il_buses) = run(SeMethod::IterativeLinear);

        // Do the two agree, and did either recover the state the measurements
        // were read from? Timing a method that produced the wrong answer, or no
        // answer, would be meaningless.
        let worst = |buses: &[Bus]| {
            let nodes = model.nodes.ids().iter().zip(&net.topology.bus_of_node);
            nodes
                .filter_map(|(id, bus)| Some((buses[(*bus)?].voltage_mag, truth.voltages.get(id)?)))
                .map(|(pu, v)| (pu - v.pu).abs())
                .fold(0.0f64, f64::max)
        };
        let verdict = match (nr.status, il.status) {
            (SeStatus::Converged, SeStatus::Converged) => {
                format!("dV nr={:.1e} il={:.1e}", worst(&nr_buses), worst(&il_buses))
            }
            (a, b) => format!("nr={a:?} il={b:?}"),
        };
        println!(
            "{case:<16} {:>6} {:>7} {:>6.2} {:>10.1} {:>7} {:>10.1} {:>7}  {verdict}",
            net.buses.len(),
            rows.len(),
            redundancy,
            nr_ms,
            nr.iterations,
            il_ms,
            il.iterations,
        );
    }
}
