//! The Rust examples that the book includes, compiled and run with the integration tests
//! (`crates/gridoxide/tests/all.rs`).

use gridoxide::model::Model;

mod ac_sensitivity;
mod ac_sensitivity_model;
#[cfg(feature = "opf")]
mod branch_and_bound;
mod cascade;
mod continuation;
#[cfg(feature = "opf")]
mod dc_opf;
#[cfg(feature = "cgmes")]
mod load_cgmes;
mod outer_loops;
mod power_flow;
mod qv;
#[cfg(all(feature = "rao", feature = "ucte"))]
mod remedial_actions;
mod short_circuit;
#[cfg(feature = "dynamics")]
mod simulation;
mod solver_reuse;
#[cfg(feature = "cgmes")]
mod switches;

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

fn case(name: &str) -> String {
    format!("{}/testdata/benchmark-grids/matpower/{name}", crate::REPO)
}

fn model(name: &str) -> Model {
    gridoxide::load::open(&case(name)).unwrap().0
}

/// A folder of CGMES-Test-Configurations, which CI does not have for the Rust tests.
#[cfg(feature = "cgmes")]
fn conformity(folder: &str) -> Option<String> {
    let path = format!(
        "{}/testdata/CGMES-Test-Configurations/v3.0/{folder}",
        crate::REPO
    );
    std::path::Path::new(&path).is_dir().then_some(path)
}
