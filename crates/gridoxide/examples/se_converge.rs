//! How the iterative-linear estimate approaches its answer, iteration by iteration.
//!
//! The step test is what decides `max_iter`, but it is not what a user cares
//! about; the error against the state the measurements were read from is. This
//! prints both, so the two can be compared.

mod measured;

use gridoxide::model::EstimationNetwork;
use gridoxide::se::nr::{SeMethod, SeOptions, SeStatus, estimate, flat_start};

fn main() {
    let case = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "case1354pegase".into());
    let limit: usize = std::env::args()
        .nth(2)
        .and_then(|a| a.parse().ok())
        .unwrap_or(100);
    let (model, truth) = measured::case(&case).unwrap();
    let net = EstimationNetwork::balanced(&model, true).unwrap();
    let rows = net.rows(&model).unwrap().rows;
    let nodes = net.topology.bus_of_node.iter().zip(model.nodes.ids());
    let truth: Vec<(usize, f64)> = nodes
        .filter_map(|(bus, id)| Some(((*bus)?, truth.voltages.get(id)?.pu)))
        .collect();

    println!(
        "{case}: {} buses, {} measurements",
        net.buses.len(),
        rows.len()
    );
    println!(
        "{:>5} {:>12} {:>8} {:>12} {:>12}",
        "iter", "step", "ratio", "worst dV", "objective"
    );
    let mut previous = f64::NAN;
    for k in 1..=limit {
        let mut buses = net.buses.clone();
        flat_start(&mut buses, &rows);
        let options = SeOptions {
            method: SeMethod::IterativeLinear,
            max_iter: k,
            ..SeOptions::default()
        };
        let report = estimate(&rows, &mut buses, &net.network, &options);
        let worst = (truth.iter())
            .map(|(bus, pu)| (buses[*bus].voltage_mag - pu).abs())
            .fold(0.0f64, f64::max);
        println!(
            "{k:>5} {:>12.3e} {:>8.4} {worst:>12.3e} {:>12.6e}",
            report.last_step,
            report.last_step / previous,
            report.objective
        );
        previous = report.last_step;
        if report.status == SeStatus::Converged {
            println!("converged at iteration {}", report.iterations);
            break;
        }
    }
}
