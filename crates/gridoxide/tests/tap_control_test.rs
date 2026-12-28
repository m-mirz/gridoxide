//! Transformer tap control: the on-load tap changer as a control rather than a
//! constant.
//!
//! Three kinds of check, in increasing order of how much they depend on
//! anything outside this repository:
//!
//! 1. **Analytic.** A two-bus network whose right position is computable by
//!    hand from the step table. The loop must find it from every start.
//! 2. **Against an exhaustive sweep.** Solve at every position in range,
//!    record the controlled quantity, and check the loop's answer against what
//!    the sweep says. Depends on no reference tool, and it is the check that
//!    catches a sign error in `∂V/∂ρ` — which is otherwise entirely plausible
//!    in the output, since the voltage still moves.
//! 3. **Against the conformity fixtures' own data.** See
//!    `svedala_brings_every_controller_into_its_deadband` for why this is
//!    weaker evidence than it looks.

use gridoxide::model::{Model, PowerFlow, TapControl, TapResult};
use gridoxide::network::{Bus, BusType, Line, TapChanger, Transformer};
use gridoxide::powerflow::PowerFlowOptions;
use gridoxide::powerflow::outerloop::{ControllerOutcome, RegulationMode, TapRegulation};
use gridoxide::powerflow::solver::SolveStatus;
use gridoxide::powerflow::{NetworkView, PowerFlowReport, run_power_flow};

use num_complex::Complex;

mod cgmes_common;

// ---------------------------------------------------------------------------
// 1. Analytic
// ---------------------------------------------------------------------------

/// Slack — transformer — load. The transformer's ratio changer has eleven
/// positions from 0.90 to 1.10 in steps of 0.02, and the load bus's voltage is
/// monotone in the ratio, so the right position is a lookup.
fn two_bus(
    position: i32,
) -> (
    Vec<Bus>,
    Vec<Line>,
    Vec<Transformer>,
    Vec<Option<TapChanger>>,
) {
    let buses = vec![
        Bus {
            idx: 0,
            bus_type: BusType::Slack,
            voltage_mag: 1.0,
            voltage_ang: 0.0,
            p_spec: 0.0,
            q_spec: 0.0,
            q_min: f64::NEG_INFINITY,
            q_max: f64::INFINITY,
            u_rated: 1.0,
            zip_terms: Vec::new(),
        },
        Bus {
            idx: 1,
            bus_type: BusType::PQ,
            voltage_mag: 1.0,
            voltage_ang: 0.0,
            p_spec: -0.8,
            q_spec: -0.3,
            q_min: f64::NEG_INFINITY,
            q_max: f64::INFINITY,
            u_rated: 1.0,
            zip_terms: Vec::new(),
        },
    ];
    let steps: Vec<Complex<f64>> = (0..11)
        .map(|i| Complex::new(0.90 + 0.02 * i as f64, 0.0))
        .collect();
    let changer = TapChanger {
        low: 0,
        position,
        neutral: 5,
        steps,
        series: None,
    };
    let mut transformer = Transformer {
        from: 0,
        to: 1,
        from_status: 1,
        to_status: 1,
        y_series: Complex::new(1.0, 0.0) / Complex::new(0.01, 0.10),
        y_shunt: Complex::new(0.0, 0.0),
        tap: Complex::new(1.0, 0.0),
    };
    transformer.tap = changer.at(position).unwrap();
    (buses, Vec::new(), vec![transformer], vec![Some(changer)])
}

fn voltage_control(target: f64, deadband: f64) -> Vec<TapRegulation> {
    vec![TapRegulation {
        transformer: 0,
        controlled_bus: 1,
        mode: RegulationMode::Voltage,
        target,
        deadband,
        enabled: true,
        id: "analytic".into(),
    }]
}

fn solve(
    buses: Vec<Bus>,
    lines: &[Line],
    transformers: &[Transformer],
    changers: &[Option<TapChanger>],
    regulation: &[TapRegulation],
    control_taps: bool,
) -> PowerFlowReport {
    run_power_flow(
        buses,
        NetworkView {
            lines,
            transformers,
            changers,
            regulation,
            ..Default::default()
        },
        PowerFlowOptions {
            control_taps,
            max_outer_iter: 60,
            tol: 1e-10,
            max_iter: 40,
            ..Default::default()
        },
    )
}

/// Solve at every position and report the controlled bus's voltage — the
/// ground truth the loop is checked against, sharing no code with it.
fn sweep(
    buses: &[Bus],
    lines: &[Line],
    transformers: &[Transformer],
    changers: &[Option<TapChanger>],
    which: usize,
    controlled_bus: usize,
) -> Vec<(i32, f64)> {
    let changer = changers[which].as_ref().expect("a changer to sweep");
    let mut out = Vec::new();
    for p in changer.low..=changer.high() {
        let mut t = transformers.to_vec();
        let mut c = changer.clone();
        assert!(c.set_position(&mut t[which], p));
        let report = solve(buses.to_vec(), lines, &t, &[], &[], false);
        if report.stats.status == SolveStatus::Converged {
            out.push((p, report.buses[controlled_bus].voltage_mag));
        }
    }
    out
}

/// From every starting position, the loop reaches the position an exhaustive
/// sweep names — and reaches the *same* one regardless of where it started,
/// which is what makes the answer a property of the network rather than of the
/// path taken to it.
#[test]
fn the_loop_finds_the_position_a_sweep_names() {
    let (buses, lines, transformers, changers) = two_bus(5);
    let table = sweep(&buses, &lines, &transformers, &changers, 0, 1);
    assert_eq!(table.len(), 11, "every position should solve");

    let target = 1.0;
    let best = table
        .iter()
        .min_by(|a, b| (a.1 - target).abs().total_cmp(&(b.1 - target).abs()))
        .expect("a best position")
        .0;

    for start in 0..=10 {
        let (buses, lines, transformers, changers) = two_bus(start);
        // A deadband narrower than one step forces the loop to the argmin
        // rather than letting it stop at the first acceptable position.
        let report = solve(
            buses,
            &lines,
            &transformers,
            &changers,
            &voltage_control(target, 1e-6),
            true,
        );
        let outer = report.outer.as_ref().expect("loops ran");
        let landed = outer.changers[0].as_ref().unwrap().position;
        assert_eq!(
            landed, best,
            "started at {start}, landed at {landed}, sweep says {best}; table {table:?}"
        );
    }
}

/// The deadband is honoured rather than approximated away: a controller whose
/// bus is already inside it does not move, however far the target is from the
/// exact voltage.
#[test]
fn a_bus_inside_its_deadband_does_not_move() {
    let (buses, lines, transformers, changers) = two_bus(5);
    let table = sweep(&buses, &lines, &transformers, &changers, 0, 1);
    let at_five = table.iter().find(|(p, _)| *p == 5).unwrap().1;

    // A deadband wide enough to contain where it already is.
    let report = solve(
        buses,
        &lines,
        &transformers,
        &changers,
        &voltage_control(at_five + 0.01, 0.05),
        true,
    );
    let outer = report.outer.as_ref().expect("loops ran");
    assert_eq!(
        outer.changers[0].as_ref().unwrap().position,
        5,
        "nothing to do"
    );
    assert_eq!(outer.taps[0].outcome, ControllerOutcome::InDeadband);
    assert_eq!(outer.taps[0].steps_moved, 0);
}

/// A target no position can reach stops at the limit and says so, rather than
/// oscillating until the budget runs out or reporting success at the wrong
/// voltage.
///
/// Which limit is derived from the sweep rather than assumed. `Transformer::tap`
/// scales the *from* side, so on this network the highest ratio gives the
/// lowest controlled voltage — the opposite of the intuitive reading, and
/// exactly the kind of thing an assumed direction gets wrong.
#[test]
fn an_unreachable_target_stops_at_the_limit_and_reports_it() {
    let (buses, lines, transformers, changers) = two_bus(5);
    let table = sweep(&buses, &lines, &transformers, &changers, 0, 1);
    let highest = table.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0;

    let report = solve(
        buses,
        &lines,
        &transformers,
        &changers,
        &voltage_control(2.0, 1e-6),
        true,
    );
    let outer = report.outer.as_ref().expect("loops ran");
    let changer = outer.changers[0].as_ref().unwrap();
    assert_eq!(
        changer.position, highest,
        "it should have gone as far as it can: {table:?}"
    );
    assert!(
        changer.position == changer.low || changer.position == changer.high(),
        "and that is one end of the range"
    );
    assert_eq!(outer.taps[0].outcome, ControllerOutcome::AtLimit);
    assert!(
        outer.report.as_ref().unwrap().converged,
        "stopping at a limit is a settled answer"
    );
}

/// Tap control is opt-in. With `control_taps` off, the same network solves to
/// the same state it always did — bit for bit.
#[test]
fn control_taps_off_changes_nothing() {
    let (buses, lines, transformers, changers) = two_bus(3);
    let regulation = voltage_control(1.0, 1e-6);
    let plain = solve(
        buses.clone(),
        &lines,
        &transformers,
        &changers,
        &regulation,
        false,
    );
    let bare = run_power_flow(
        buses,
        NetworkView {
            lines: &lines,
            transformers: &transformers,
            ..Default::default()
        },
        PowerFlowOptions {
            tol: 1e-10,
            max_iter: 40,
            ..Default::default()
        },
    );
    assert!(
        plain.outer.is_none(),
        "no loop was configured, so none should be reported"
    );
    for (a, b) in plain.buses.iter().zip(&bare.buses) {
        assert_eq!(a.voltage_mag.to_bits(), b.voltage_mag.to_bits());
        assert_eq!(a.voltage_ang.to_bits(), b.voltage_ang.to_bits());
    }
}

// ---------------------------------------------------------------------------
// 2 & 3. The conformity fixtures
// ---------------------------------------------------------------------------

fn fixture(dir: &str) -> Option<Model> {
    use gridoxide::cgmes::{CgmesTopologyMode::BusBranchFromTp, model::to_model};
    let ds = cgmes_common::conformity(&[dir])?;
    Some(to_model(&ds, BusBranchFromTp).expect("a model"))
}

fn solve_fixture(model: &Model, control_taps: bool) -> PowerFlow<f64> {
    let options = PowerFlowOptions {
        control_taps,
        max_outer_iter: 60,
        tol: 1e-8,
        max_iter: 30,
        ..Default::default()
    };
    let flow = model.power_flow(options).expect("a power flow");
    assert!(flow.converged);
    flow
}

fn controls(model: &Model) -> Vec<(&str, &TapControl)> {
    let controls = model.transformers.iter();
    controls
        .filter_map(|(id, t)| Some((id, t.tap.as_ref()?.control.as_ref()?)))
        .filter(|(_, control)| control.enabled())
        .collect()
}

/// How far what a control holds is from its target, and how far it may be.
fn off_target(flow: &PowerFlow<f64>, control: &TapControl) -> (f64, f64) {
    match control {
        TapControl::Voltage {
            node,
            target,
            deadband,
            ..
        } => {
            let kv = flow.voltages.get(node).expect("a voltage").kv;
            ((kv - target).abs(), deadband / 2.0)
        }
        TapControl::ActivePower {
            branch,
            end,
            target,
            deadband,
            ..
        } => {
            let line = flow.lines.get(branch).map(|f| f[*end].p);
            let p = line.or_else(|| flow.transformers.get(branch).map(|f| f[*end].p));
            ((p.expect("a flow") - target).abs(), deadband / 2.0)
        }
    }
}

fn at_positions(model: &Model, taps: &[TapResult]) -> Model {
    let mut model = model.clone();
    for tap in taps {
        let t = model.transformers.get_mut(&tap.transformer).unwrap();
        t.tap.as_mut().unwrap().position = tap.position;
    }
    model
}

/// Svedala's published solution is 2 to 5% from the targets its own SSH has, against half-deadbands
/// of 1 to 2%, so its controls move, and reach their deadbands.
///
/// Each position is confirmed by a sweep of that changer's range with the others as they were left,
/// which catches a loop that moves the wrong way and still ends somewhere plausible.
#[test]
fn svedala_brings_every_controller_into_its_deadband() {
    let Some(model) = fixture("Svedala/Svedala-Merged") else {
        return;
    };
    let controls = controls(&model);
    assert_eq!(controls.len(), 11);
    let published = solve_fixture(&model, false);
    for (id, control) in &controls {
        let (off, allowed) = off_target(&published, control);
        assert!(off > allowed, "{id}");
    }

    let held = solve_fixture(&model, true);
    assert_eq!(held.taps.len(), 11);
    let moved = at_positions(&model, &held.taps);
    for (id, control) in &controls {
        let tap = held.taps.iter().find(|t| t.transformer == *id).unwrap();
        assert_eq!(tap.outcome, ControllerOutcome::InDeadband, "{id}");
        let (off, allowed) = off_target(&held, control);
        assert!(off <= allowed, "{id}: {off}");

        let (low, high) = model
            .transformers
            .get(id)
            .unwrap()
            .tap
            .as_ref()
            .unwrap()
            .range();
        assert!((low..=high).contains(&tap.position), "{id}");
        let mut probe = moved.clone();
        let acceptable: Vec<i32> = (low..=high)
            .filter(|position| {
                let t = probe.transformers.get_mut(id).unwrap();
                t.tap.as_mut().unwrap().position = *position;
                let (off, allowed) = off_target(&solve_fixture(&probe, false), control);
                off <= allowed
            })
            .collect();
        assert!(acceptable.contains(&tap.position), "{id}: {acceptable:?}");
    }
}

/// A tap changer without a control, or with one switched off, does not move.
#[test]
fn no_control_means_no_movement() {
    // SmallGrid's and MiniGrid's have none, and PowerFlow's is switched off.
    for name in [
        "SmallGrid/SmallGrid-Merged",
        "PowerFlow/PowerFlow",
        "MiniGrid/MiniGrid-Merged",
    ] {
        let Some(model) = fixture(name) else { continue };
        assert!(controls(&model).is_empty(), "{name}");
        assert!(solve_fixture(&model, true).taps.is_empty(), "{name}");
    }

    let (buses, lines, transformers, changers) = two_bus(3);
    let mut regulation = voltage_control(1.0, 1e-6);
    regulation[0].enabled = false;
    let report = solve(buses, &lines, &transformers, &changers, &regulation, true);
    let outer = report
        .outer
        .as_ref()
        .expect("control_taps was on with regulation present");
    assert!(
        outer.taps.is_empty(),
        "a disabled control must produce no controller"
    );
    assert_eq!(
        outer.changers[0].as_ref().unwrap().position,
        3,
        "a disabled control must not move its tap"
    );
}

/// Type 1 starts inside its deadband and does not move. Types 2 and 3 ask for no flow on a shifter
/// whose closest position leaves 11 MW, so no position satisfies them: they go to the best one, as a
/// sweep says, and it is reported as [`ControllerOutcome::Closest`].
#[test]
fn the_pst_fixtures_reach_the_best_position_their_table_offers() {
    for (name, moves, outcome) in [
        (
            "PST/PST_PhaseTapChangerLinear_Type1",
            false,
            ControllerOutcome::InDeadband,
        ),
        (
            "PST/PST_PhaseTapChangerLinear_Type2",
            true,
            ControllerOutcome::Closest,
        ),
        (
            "PST/PST_PhaseTapChangerTable_Type3",
            true,
            ControllerOutcome::Closest,
        ),
    ] {
        let Some(mut model) = fixture(name) else {
            continue;
        };
        let flow = solve_fixture(&model, true);
        let [tap] = flow.taps.as_slice() else {
            panic!("{name}: {:?}", flow.taps);
        };
        assert_eq!(tap.outcome, outcome, "{name}");
        assert_eq!(tap.position != tap.before, moves, "{name}: {tap:?}");

        let [(id, control)] = controls(&model)[..] else {
            panic!("{name}: one control");
        };
        let (id, control) = (id.to_string(), control.clone());
        let (low, high) = model
            .transformers
            .get(&id)
            .unwrap()
            .tap
            .as_ref()
            .unwrap()
            .range();
        let mut off = |position: i32| {
            let t = model.transformers.get_mut(&id).unwrap();
            t.tap.as_mut().unwrap().position = position;
            off_target(&solve_fixture(&model, false), &control).0
        };
        let best = (low..=high)
            .map(|position| (position, off(position)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        assert_eq!(tap.position, best.0, "{name}");
    }
}
