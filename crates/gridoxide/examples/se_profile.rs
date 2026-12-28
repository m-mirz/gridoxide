//! Where a Newton-Raphson state-estimation iteration actually spends its time.

mod measured;

use std::time::Instant;

use gridoxide::model::EstimationNetwork;
use gridoxide::se::constraints::Constraints;
use gridoxide::se::jacobian::{StateLayout, gain_and_rhs, measurement_jacobian};
use gridoxide::se::measurement_functions;
use gridoxide::se::nr::flat_start;
use gridoxide::sparse::RealSparseSystem;

fn main() {
    let case = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "case1354pegase".into());
    let (model, _) = measured::case(&case).unwrap();
    let net = EstimationNetwork::balanced(&model, true).unwrap();
    let ms = net.rows(&model).unwrap().rows;
    let se_net = &net.network;

    let mut buses = net.buses.clone();
    flat_start(&mut buses, &ms);
    let layout = StateLayout::new(&buses, &ms, se_net);
    let constraints = Constraints::new(se_net);
    let n = layout.n_unknowns();

    let reps = 6; // one estimate's worth of iterations
    let t = |f: &mut dyn FnMut()| {
        let s = Instant::now();
        for _ in 0..reps {
            f();
        }
        s.elapsed().as_secs_f64() * 1e3
    };

    let mut h_ms = 0.0;
    let mut jac_ms = 0.0;
    let mut gain_ms = 0.0;
    let mut solve_ms = 0.0;
    h_ms += t(&mut || {
        measurement_functions(&ms, &buses, se_net);
    });
    jac_ms += t(&mut || {
        measurement_jacobian(&ms, &buses, se_net, &layout);
    });

    let rows = measurement_jacobian(&ms, &buses, se_net, &layout);
    let resid: Vec<f64> = ms.iter().map(|m| m.value).collect();
    gain_ms += t(&mut || {
        gain_and_rhs(&rows, &ms, &resid);
    });

    let (triplets, mut rhs, _) = gain_and_rhs(&rows, &ms, &resid);
    rhs.resize(n, 0.0);
    let mut trip = triplets.clone();
    let (c_values, c_rows) = constraints.evaluate(&buses, se_net, &layout);
    gridoxide::se::jacobian::mask_untouched(&mut trip, &mut rhs, &[&rows, &c_rows], n);
    let (trip, rhs) = gridoxide::se::constraints::augment(trip, rhs, n, &c_values, &c_rows);
    let sys = RealSparseSystem::new(n + constraints.len(), &trip).unwrap();
    solve_ms += t(&mut || {
        sys.factor_and_solve(&trip, &rhs);
    });

    let total = h_ms + jac_ms + gain_ms + solve_ms;
    println!(
        "{case}: {} measurements, {n} unknowns, {reps} iterations",
        ms.len()
    );
    for (name, v) in [
        ("h(x)", h_ms),
        ("H assembly", jac_ms),
        ("gain assembly", gain_ms),
        ("factor+solve", solve_ms),
    ] {
        println!("   {name:<16} {v:7.1} ms  {:5.1}%", 100.0 * v / total);
    }
    println!("   {:<16} {total:7.1} ms", "total");
}
