use gridoxide::dynamics::json;

// ANCHOR: follow
use gridoxide::dynamics::{
    DynamicSystem, DynamicsOptions, DynamicsReport, Quantity, Recording, Simulation,
};

fn follow(system: DynamicSystem, options: DynamicsOptions) -> DynamicsReport {
    let machine = vec![Quantity::RotorAngle(0), Quantity::Speed(0)];
    let voltages = vec![Quantity::Voltage(0), Quantity::Voltage(1)];
    let mut simulation = Simulation::new(system, options)
        .record(Recording::new(machine, 0.0))
        .record(Recording::new(voltages, 0.04));
    while simulation.advance(10) {
        println!("{:.2} s", simulation.time());
    }
    let (_system, report) = simulation.finish();
    report
}
// ANCHOR_END: follow

#[test]
fn a_run_is_followed() {
    let path = format!("{}/testdata/dynamics/smib.json", crate::REPO);
    let text = std::fs::read_to_string(path).unwrap();
    let (system, events) = json::parse(&text).unwrap().build().unwrap();
    let options = DynamicsOptions {
        end_time: 1.0,
        events,
        ..Default::default()
    };
    assert_eq!(follow(system, options).recordings.len(), 2);
}
