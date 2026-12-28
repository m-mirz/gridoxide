use gridoxide::network::{Bus, BusType, Line};
use gridoxide::network::{YBusSparse, build_ybus, linear_initial_guess, power_injections};
use gridoxide::powerflow::outerloop::{OuterLoop, ReactiveLimits, SolveContext};
use gridoxide::powerflow::solver::{IslandReport, IslandStatus, JacobianBackend, newton_raphson};

/// Reactive-limit enforcement is one outer loop among the list
/// [`gridoxide::powerflow::outerloop::solve_with_loops`] drives. This wraps the set-up so
/// the assertions below stay about the physics — it is the whole of what the
/// deleted `newton_raphson_enforcing_q_limits` entry point used to do.
fn enforcing_q_limits(
    buses: &mut [Bus],
    ybus: &YBusSparse,
    tol: f64,
    max_iter: usize,
    backend: JacobianBackend,
    max_outer_iter: usize,
) -> Vec<IslandReport> {
    let mut ybus = ybus.clone();
    let mut qlim = ReactiveLimits::new();
    let mut ctx = SolveContext::new(buses, &mut ybus);

    let mut list: Vec<&mut dyn OuterLoop> = vec![&mut qlim];
    gridoxide::powerflow::outerloop::solve_with_loops(
        &mut ctx,
        tol,
        max_iter,
        backend,
        &mut list,
        max_outer_iter,
    )
    .0
}

/// The same 3-bus slack/PV/PQ network as `tests/powerflow_test.rs`, except
/// bus 1's `q_min` is tightened to -0.25 (below the -0.317 pu it actually
/// needs to hold 1.04 pu unconstrained — confirmed by
/// `test_unconstrained_violates_q_min` below) so it's guaranteed to trigger
/// PV->PQ switching.
fn three_bus_tight_q_min() -> (Vec<Bus>, Vec<Line>) {
    let buses = vec![
        Bus {
            idx: 0,
            bus_type: BusType::Slack,
            voltage_mag: 1.06,
            voltage_ang: 0.0,
            p_spec: 0.0,
            q_spec: 0.0,
            q_min: -999.0,
            q_max: 999.0,
            u_rated: 1.0,
            zip_terms: vec![],
        },
        Bus {
            idx: 1,
            bus_type: BusType::PV,
            voltage_mag: 1.04,
            voltage_ang: 0.0,
            p_spec: 0.5,
            q_spec: 0.0,
            q_min: -0.25,
            q_max: 0.5,
            u_rated: 1.0,
            zip_terms: vec![],
        },
        Bus {
            idx: 2,
            bus_type: BusType::PQ,
            voltage_mag: 1.0,
            voltage_ang: 0.0,
            p_spec: -0.6,
            q_spec: -0.25,
            q_min: -999.0,
            q_max: 999.0,
            u_rated: 1.0,
            zip_terms: vec![],
        },
    ];
    let lines = vec![
        Line {
            from: 0,
            to: 1,
            r: 0.02,
            x: 0.06,
            b_shunt: 0.03,
            g_shunt: 0.0,
        },
        Line {
            from: 0,
            to: 2,
            r: 0.08,
            x: 0.24,
            b_shunt: 0.025,
            g_shunt: 0.0,
        },
        Line {
            from: 1,
            to: 2,
            r: 0.06,
            x: 0.18,
            b_shunt: 0.02,
            g_shunt: 0.0,
        },
    ];
    (buses, lines)
}

#[test]
fn test_unconstrained_violates_q_min() {
    let (mut buses, lines) = three_bus_tight_q_min();
    let ybus = build_ybus(3, &lines, &[]).finish();
    linear_initial_guess(&mut buses, &ybus);
    newton_raphson(&mut buses, &ybus, 1e-6, 20);

    let (_, q_calc) = power_injections(&buses, &ybus);
    assert_eq!(
        buses[1].bus_type,
        BusType::PV,
        "plain newton_raphson never switches bus types"
    );
    assert!(
        q_calc[1] < buses[1].q_min,
        "fixture assumption broken: bus 1's unconstrained Q ({}) should violate q_min ({})",
        q_calc[1],
        buses[1].q_min
    );
}

#[test]
fn test_q_limit_enforcement_switches_pv_to_pq() {
    for backend in [
        JacobianBackend::Scalar,
        JacobianBackend::Block,
        #[cfg(feature = "klu")]
        JacobianBackend::Klu,
    ] {
        let (mut buses, lines) = three_bus_tight_q_min();
        let ybus = build_ybus(3, &lines, &[]).finish();
        linear_initial_guess(&mut buses, &ybus);
        let islands = enforcing_q_limits(&mut buses, &ybus, 1e-6, 20, backend, 10);

        assert_eq!(islands.len(), 1, "backend {backend:?}");
        assert_eq!(
            islands[0].status,
            IslandStatus::Converged,
            "backend {backend:?}"
        );
        assert_eq!(
            buses[1].bus_type,
            BusType::PQ,
            "bus 1 should switch PV -> PQ, backend {backend:?}"
        );
        assert!(
            (buses[1].q_spec - (-0.25)).abs() < 1e-12,
            "q_spec should be pinned at q_min, backend {backend:?}"
        );

        let (p_calc, q_calc) = power_injections(&buses, &ybus);
        // P is unaffected by the switch (same P-mismatch equation whether PV or PQ).
        assert!((p_calc[1] - 0.5).abs() < 1e-6, "backend {backend:?}");
        // Q should now sit exactly at the clamped limit.
        assert!((q_calc[1] - (-0.25)).abs() < 1e-6, "backend {backend:?}");
        // Values pinned from a known-good run (all three backends agree exactly).
        assert!(
            (buses[1].voltage_mag - 1.043469).abs() < 1e-5,
            "backend {backend:?}"
        );
        assert!(
            (buses[1].voltage_ang - 0.013207).abs() < 1e-5,
            "backend {backend:?}"
        );
        assert!(
            (buses[2].voltage_mag - 1.005454).abs() < 1e-5,
            "backend {backend:?}"
        );
        assert!(
            (buses[2].voltage_ang - (-0.043577)).abs() < 1e-5,
            "backend {backend:?}"
        );
    }
}

#[test]
fn test_q_limit_enforcement_no_violation_matches_unconstrained() {
    // Same network as tests/powerflow_test.rs (q_min = -0.5, well within what
    // bus 1 actually needs) — enforcement shouldn't switch anything or change
    // the converged answer at all.
    let mut buses = vec![
        Bus {
            idx: 0,
            bus_type: BusType::Slack,
            voltage_mag: 1.06,
            voltage_ang: 0.0,
            p_spec: 0.0,
            q_spec: 0.0,
            q_min: -999.0,
            q_max: 999.0,
            u_rated: 1.0,
            zip_terms: vec![],
        },
        Bus {
            idx: 1,
            bus_type: BusType::PV,
            voltage_mag: 1.04,
            voltage_ang: 0.0,
            p_spec: 0.5,
            q_spec: 0.0,
            q_min: -0.5,
            q_max: 0.5,
            u_rated: 1.0,
            zip_terms: vec![],
        },
        Bus {
            idx: 2,
            bus_type: BusType::PQ,
            voltage_mag: 1.0,
            voltage_ang: 0.0,
            p_spec: -0.6,
            q_spec: -0.25,
            q_min: -999.0,
            q_max: 999.0,
            u_rated: 1.0,
            zip_terms: vec![],
        },
    ];
    let lines = vec![
        Line {
            from: 0,
            to: 1,
            r: 0.02,
            x: 0.06,
            b_shunt: 0.03,
            g_shunt: 0.0,
        },
        Line {
            from: 0,
            to: 2,
            r: 0.08,
            x: 0.24,
            b_shunt: 0.025,
            g_shunt: 0.0,
        },
        Line {
            from: 1,
            to: 2,
            r: 0.06,
            x: 0.18,
            b_shunt: 0.02,
            g_shunt: 0.0,
        },
    ];
    let ybus = build_ybus(3, &lines, &[]).finish();
    linear_initial_guess(&mut buses, &ybus);
    let islands = enforcing_q_limits(&mut buses, &ybus, 1e-6, 20, JacobianBackend::Scalar, 10);

    assert_eq!(islands.len(), 1);
    assert_eq!(islands[0].status, IslandStatus::Converged);
    assert_eq!(
        buses[1].bus_type,
        BusType::PV,
        "no violation, should stay PV"
    );
    // Same expected voltages as tests/powerflow_test.rs's unconstrained run.
    assert!((buses[1].voltage_mag - 1.04).abs() < 1e-5);
    assert!((buses[1].voltage_ang - 0.014349).abs() < 1e-5);
    assert!((buses[2].voltage_mag - 1.003358).abs() < 1e-5);
    assert!((buses[2].voltage_ang - (-0.043141)).abs() < 1e-5);
}

/// A generator sharing its bus with a load saturates at its *own* limit, as
/// MATPOWER's and pandapower's `enforce_q_lims` have it: the bus's net
/// injection stops at the limit less the load, not at the limit.
#[cfg(feature = "matpower")]
#[test]
fn a_generator_beside_a_load_stops_at_its_own_limit() {
    // Bus 2 wants 1.05 p.u. over a 0.1 p.u. reactance, some 50 Mvar net; its
    // generator gives 20 at most, and its 30 Mvar load takes from that.
    let case = gridoxide::matpower::parse(
        "function mpc = shared
mpc.version = '2';
mpc.baseMVA = 100;
mpc.bus = [
\t1\t3\t0\t0\t0\t0\t1\t1\t0\t230\t1\t1.1\t0.9;
\t2\t2\t50\t30\t0\t0\t1\t1\t0\t230\t1\t1.1\t0.9;
];
mpc.gen = [
\t1\t0\t0\t999\t-999\t1.00\t100\t1;
\t2\t0\t0\t20\t-20\t1.05\t100\t1;
];
mpc.branch = [
\t1\t2\t0.01\t0.1\t0\t0\t0\t0\t0\t0\t1;
];
",
    )
    .unwrap();
    let net = gridoxide::matpower::to_network(&case).unwrap();
    let mut buses = net.buses.clone();
    let ybus = build_ybus(buses.len(), &net.lines, &net.transformers).finish();
    linear_initial_guess(&mut buses, &ybus);

    let islands = enforcing_q_limits(&mut buses, &ybus, 1e-10, 30, JacobianBackend::Scalar, 10);
    assert!(islands.iter().all(|i| i.status == IslandStatus::Converged));
    assert_eq!(buses[1].bus_type, BusType::PQ, "the generator saturates");
    let (_, q) = power_injections(&buses, &ybus);
    let generator = q[1] + 0.30;
    assert!(
        (generator - 0.20).abs() < 1e-8,
        "the generator gives {generator} p.u., not its 0.20 p.u. limit"
    );
    assert!(buses[1].voltage_mag < 1.05);
}

/// A `voltage_regulator`'s `q_min`/`q_max` bound its generator's own output;
/// a load and a second, unregulated generator at the node shift the bound on
/// the node's net injection by their own reactive power.
#[test]
fn a_regulator_s_limits_are_its_generator_s_own() {
    let input: gridoxide::pgm::PgmInput = serde_json::from_str(
        r#"{"data": {
            "node": [{"id": 1, "u_rated": 10000.0}],
            "source": [],
            "sym_load": [{"id": 2, "node": 1, "status": 1, "type": 0,
                          "p_specified": 1e6, "q_specified": 30e6}],
            "sym_gen": [{"id": 3, "node": 1, "status": 1, "type": 0,
                         "p_specified": 2e6, "q_specified": 5e6},
                        {"id": 4, "node": 1, "status": 1, "type": 0,
                         "p_specified": 0.0, "q_specified": 10e6}],
            "voltage_regulator": [{"id": 5, "regulated_object": 3, "status": 1,
                                   "u_ref": 1.02, "q_min": -20e6, "q_max": 40e6}]
        }}"#,
    )
    .expect("parse");
    let (buses, _, _) = gridoxide::pgm::pgm_to_buses_and_branches(input, 100e6, 50.0);
    let b = &buses[0];
    assert_eq!(b.bus_type, BusType::PV);
    // Other than generator 3: −30 Mvar of load and 10 of generator 4.
    assert!(
        (b.q_min - (-0.20 - 0.20)).abs() < 1e-12,
        "q_min {}",
        b.q_min
    );
    assert!((b.q_max - (0.40 - 0.20)).abs() < 1e-12, "q_max {}", b.q_max);
}
