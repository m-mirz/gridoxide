//! Remedial actions by the ids of a model. What is expected comes from power flows of the model
//! with the actions made in it, not from the optimizer.

use gridoxide::model::{
    Contingency, Ends, ExternalGrid, Generator, Kind, Line, Load, Model, Node, Switch, TapChanger,
    TapStep, TemporaryLimit, Transformer,
};
use gridoxide::opf::ipm::IpmSolver;
use gridoxide::powerflow::linear::DcOptions;
use gridoxide::rao::{
    Action, After, Alteration, Change, FlowModel, Monitored, MonitoredLimit, RemedialOptions,
    RemedialPlan, RemedialProblem, Security, Taken, When, remedial_actions,
};

/// `a` feeds 500 MW at `c` by two lines, a third behind a phase shifter, and one by way of `b`,
/// where 200 MW are fed in. A line more is out of service.
fn grid() -> Model {
    let mut model = Model::default();
    for id in ["a", "b", "c", "c2", "m"] {
        model.nodes.insert(id, Node::new(220.0));
    }
    let external = ExternalGrid::ideal("a", 220.0);
    model.external_grids.insert("external", external);
    for (id, from, to, x) in [
        ("ab", "a", "b", 10.0),
        ("bc", "b", "c", 20.0),
        ("ac", "a", "c", 30.0),
        ("ac2", "a", "c2", 34.0),
        ("mc", "m", "c", 25.0),
        ("spare", "b", "c", 24.0),
    ] {
        model.lines.insert(id, Line::new(from, to, x / 10.0, x));
    }
    model.lines.get_mut("spare").unwrap().in_service = Ends([false; 2]);
    let coupler = Switch {
        name: None,
        from: "c".into(),
        to: "c2".into(),
        open: false,
    };
    model.switches.insert("coupler", coupler);
    let step = |k: i32| TapStep {
        ratio: 1.0,
        angle: f64::from(k) * 1.5,
        r: None,
        x: None,
    };
    let shifter = Transformer {
        tap: Some(TapChanger {
            winding: 0,
            position: 1,
            low: -8,
            high: 8,
            neutral: 0,
            step_kv: 0.0,
            table: Some((-8..=8).map(step).collect()),
            control: None,
            on_load: true,
        }),
        ..Transformer::new("a", "m", [220.0, 220.0], 0.1, 8.0)
    };
    model.transformers.insert("shifter", shifter);
    model.loads.insert("city", Load::new("c", 350.0, 40.0));
    model.loads.insert("town", Load::new("c2", 150.0, 20.0));
    let mut g = Generator::new("b", 200.0, 0.0);
    (g.p_min, g.p_max) = (Some(0.0), Some(400.0));
    model.generators.insert("g", g);
    let mut h = Generator::new("c", 20.0, 0.0);
    (h.p_min, h.p_max) = (Some(0.0), Some(300.0));
    model.generators.insert("h", h);
    model
}

const LINES: [&str; 5] = ["ab", "bc", "ac", "ac2", "mc"];

fn monitored(branch: &str, limit: MonitoredLimit) -> Monitored {
    Monitored {
        branch: branch.into(),
        when: When::ALWAYS,
        limit,
        margin: 0.0,
        secured: true,
    }
}

fn action(when: When, alterations: Vec<Alteration>) -> Action {
    Action {
        name: None,
        operator: None,
        when,
        alterations,
        cost: 0.0,
        cost_per_step: 0.0,
    }
}

fn close_spare() -> Alteration {
    Alteration::Branch {
        id: "spare".into(),
        in_service: None,
    }
}

fn open_coupler() -> Alteration {
    Alteration::Switch {
        id: "coupler".into(),
        open: None,
    }
}

fn shift() -> Alteration {
    Alteration::TapWithin {
        transformer: "shifter".into(),
        winding: 0,
        low: None,
        high: None,
    }
}

fn outage(out: &str) -> Contingency {
    Contingency {
        name: None,
        out: vec![out.into()],
    }
}

fn solve(model: &Model, problem: &RemedialProblem, options: RemedialOptions) -> RemedialPlan {
    remedial_actions(model, problem, &options, &mut IpmSolver::new()).unwrap()
}

fn with(model: &Model, taken: &[Taken]) -> Model {
    let mut model = model.clone();
    for t in taken {
        t.apply(&mut model).unwrap();
    }
    model
}

/// What each branch carries, MW, by a DC power flow of its own.
fn flow(model: &Model, branch: &str) -> f64 {
    let solved = model.dc_power_flow(DcOptions::default()).unwrap();
    let at = solved.branches().iter().position(|b| b == branch);
    at.map_or(0.0, |k| solved.flows()[k])
}

/// The smallest margin to `limit` over the lines.
fn smallest(model: &Model, limit: f64) -> f64 {
    LINES
        .map(|l| limit - flow(model, l).abs())
        .into_iter()
        .fold(f64::INFINITY, f64::min)
}

fn on_all_lines(limit: f64) -> Vec<Monitored> {
    LINES
        .map(|l| monitored(l, MonitoredLimit::ActivePower(limit)))
        .to_vec()
}

const BEST: RemedialOptions = RemedialOptions {
    flow_model: FlowModel::Dc,
    max_depth: 2,
    until_secure: false,
};

#[test]
fn the_best_actions_are_those_found_by_trying_all() {
    let model = grid();
    let mut problem = RemedialProblem {
        monitored: on_all_lines(150.0),
        ..Default::default()
    };
    for (id, alteration) in [
        ("close", close_spare()),
        ("split", open_coupler()),
        ("shift", shift()),
    ] {
        let action = action(When::NOW, vec![alteration]);
        problem.actions.insert(id, action);
    }
    let plan = solve(&model, &problem, BEST);

    let mut best = f64::NEG_INFINITY;
    for spare in [false, true] {
        for open in [false, true] {
            for position in -8..=8 {
                let mut tried = model.clone();
                tried.lines.get_mut("spare").unwrap().in_service = Ends([spare; 2]);
                tried.switches.get_mut("coupler").unwrap().open = open;
                let shifter = tried.transformers.get_mut("shifter").unwrap();
                shifter.tap.as_mut().unwrap().position = position;
                best = best.max(smallest(&tried, 150.0));
            }
        }
    }
    let found = smallest(&with(&model, &plan.now), 150.0);
    assert!(smallest(&model, 150.0) < 0.0 && best > 0.0);
    assert!((found - best).abs() < 1e-6, "{found} of {best}: {plan:?}");
    assert_eq!(plan.security, Security::Secure);
    assert!(plan.notes.is_empty() && plan.after.is_empty());
    // And the plan says of each line what the power flows say.
    for (checked, model) in [
        (&plan.without, model.clone()),
        (&plan.with, with(&model, &plan.now)),
    ] {
        assert_eq!(checked.len(), LINES.len());
        for c in checked {
            let p = flow(&model, &c.branch);
            assert!((c.p - p).abs() < 1e-6, "{c:?}: {p}");
            assert!((c.margin_mw - (150.0 - p.abs())).abs() < 1e-6, "{c:?}");
        }
    }
}

#[test]
fn nothing_is_done_where_every_limit_holds() {
    let mut problem = RemedialProblem {
        monitored: on_all_lines(1000.0),
        ..Default::default()
    };
    let shift = action(When::NOW, vec![shift()]);
    problem.actions.insert("shift", shift);
    let plan = solve(&grid(), &problem, RemedialOptions::default());
    assert!(plan.now.is_empty(), "{plan:?}");
    assert_eq!(plan.security, Security::Secure);
}

#[test]
fn an_action_after_a_contingency_is_taken_only_after_it() {
    let model = grid();
    let mut problem = RemedialProblem {
        monitored: on_all_lines(185.0),
        ..Default::default()
    };
    for line in ["ac", "ab"] {
        problem.contingencies.insert(line, outage(line));
    }
    let close = action(When::AFTER_ANY, vec![close_spare()]);
    problem.actions.insert("close", close);
    let shift = action(
        When {
            now: false,
            after: After::These(vec!["ac".into()]),
        },
        vec![shift()],
    );
    problem.actions.insert("shift", shift);
    let plan = solve(&model, &problem, BEST);
    assert!(plan.now.is_empty());
    let of = |id: &str| plan.after.get(id).map_or(&[][..], |t| t);
    assert!(!of("ac").is_empty(), "{plan:?}");
    assert!(of("ab").iter().all(|t| t.action == "close"));

    for c in plan.with.iter().filter(|c| c.contingency.is_some()) {
        let id = c.contingency.as_deref().unwrap();
        let mut after = with(&model, of(id));
        after.take_out(id).unwrap();
        let p = flow(&after, &c.branch);
        assert!((c.p - p).abs() < 1e-6, "{c:?}: {p}");
    }
    // What is out is not checked.
    let out = |c: &&gridoxide::rao::Checked| c.contingency.as_ref() == Some(&c.branch);
    assert_eq!(plan.with.iter().find(out), None);
}

#[test]
fn until_actions_have_worked_the_temporary_limit_holds() {
    let mut model = grid();
    let amps = |mw: f64| mw * 1e3 / (3f64.sqrt() * 220.0);
    let line = model.lines.get_mut("ac2").unwrap();
    line.rating_a = [Some(amps(170.0)); 2];
    let temporary = |mw, duration| TemporaryLimit {
        amps: amps(mw),
        duration: Some(duration),
    };
    line.temporary_a = [
        vec![temporary(200.0, 1200.0), temporary(300.0, 60.0)],
        Vec::new(),
    ];
    let mut problem = RemedialProblem {
        monitored: vec![monitored("ac2", MonitoredLimit::Rating)],
        ..Default::default()
    };
    problem.contingencies.insert("ac", outage("ac"));
    let limits = |action_time| {
        problem.action_time = action_time;
        let plan = solve(&model, &problem, RemedialOptions::default());
        let after = plan.with.iter().filter(|c| c.contingency.is_some());
        let mut limits: Vec<(bool, f64)> = after
            .map(|c| (c.right_after, (c.p.abs() + c.margin_mw).round()))
            .collect();
        limits.sort_by_key(|l| !l.0);
        limits
    };
    let mut limits = limits;
    assert_eq!(limits(900.0), [(true, 200.0), (false, 170.0)]);
    assert_eq!(limits(30.0), [(true, 300.0), (false, 170.0)]);
    // None that lasts so long.
    assert_eq!(limits(3600.0), [(true, 170.0), (false, 170.0)]);
}

#[test]
fn power_is_moved_between_machines_and_loads_in_their_own_terms() {
    let model = grid();
    let power = |id: &str| Alteration::PowerWithin {
        id: id.into(),
        low: None,
        high: None,
    };
    for partner in ["h", "town"] {
        let mut problem = RemedialProblem {
            monitored: on_all_lines(145.0),
            ..Default::default()
        };
        // `h` and `city` are at one node, which the coupler joins with that of `town`.
        for id in ["g", partner] {
            let action = action(When::NOW, vec![power(id)]);
            problem.actions.insert(id, action);
        }
        let plan = solve(&model, &problem, RemedialOptions::default());
        assert_eq!(plan.security, Security::Secure, "{partner}: {plan:?}");
        assert_eq!(plan.now.len(), 2, "{partner}: {plan:?}");
        let mut sum = 0.0;
        for taken in &plan.now {
            let [Change::Power { id, from, to }] = taken.changes.as_slice() else {
                panic!("{taken:?}");
            };
            let (own, sign) = match model.generators.get(id) {
                Some(g) => (g.p.total(), 1.0),
                None => (model.loads.get(id).unwrap().p.total(), -1.0),
            };
            assert!((from - own).abs() < 1e-6, "{taken:?}");
            sum += sign * (to - from);
        }
        assert!(sum.abs() < 1e-3, "{sum}");
        let found = smallest(&with(&model, &plan.now), 145.0);
        assert!(found > -1e-6, "{partner}: {found}");
    }
}

#[test]
fn a_branch_that_is_not_secured_is_not_overloaded_for_another() {
    let model = grid();
    let before = flow(&model, "mc").abs();
    let over = flow(&model, "ac2").abs();
    let run = |kept: bool| {
        let mut problem = RemedialProblem {
            monitored: vec![monitored("ac2", MonitoredLimit::ActivePower(over - 20.0))],
            ..Default::default()
        };
        if kept {
            problem.monitored.push(Monitored {
                secured: false,
                ..monitored("mc", MonitoredLimit::ActivePower(before + 10.0))
            });
        }
        let shift = action(When::NOW, vec![shift()]);
        problem.actions.insert("shift", shift);
        let plan = solve(&model, &problem, BEST);
        flow(&with(&model, &plan.now), "mc").abs()
    };
    assert!(run(false) > before + 10.0);
    assert!(run(true) <= before + 10.0 + 1e-6);
}

#[test]
fn what_the_method_cannot_take_is_named() {
    let model = grid();
    let mut problem = RemedialProblem {
        monitored: on_all_lines(1000.0),
        ..Default::default()
    };
    (problem.monitored).push(monitored("bc", MonitoredLimit::Rating));
    problem.contingencies.insert("machine", outage("g"));
    let power = |id: &str| Alteration::PowerWithin {
        id: id.into(),
        low: None,
        high: None,
    };
    for (id, alterations) in [
        (
            "unknown",
            vec![Alteration::Switch {
                id: "x".into(),
                open: None,
            }],
        ),
        ("two", vec![shift(), close_spare()]),
        ("empty", vec![]),
        ("city", vec![power("city")]),
        ("h", vec![power("h")]),
        (
            "past",
            vec![Alteration::Tap {
                transformer: "shifter".into(),
                winding: 0,
                position: 9,
            }],
        ),
        ("good", vec![shift()]),
    ] {
        problem.actions.insert(id, action(When::NOW, alterations));
    }
    let later = When {
        now: false,
        after: After::These(vec!["machine".into()]),
    };
    (problem.actions).insert("never", action(later, vec![close_spare()]));
    let plan = solve(&model, &problem, RemedialOptions::default());
    let named = |kind| -> Vec<&str> {
        let notes = plan.notes.iter().filter(|n| n.kind == kind);
        notes.flat_map(|n| &n.ids).map(String::as_str).collect()
    };
    assert_eq!(named(Kind::ContingencyLeftOut), ["machine"]);
    assert_eq!(named(Kind::LimitLeftOut), ["bc"]);
    let left_out = ["unknown", "two", "empty", "h", "past", "never"];
    assert_eq!(named(Kind::ActionLeftOut), left_out);
    assert_eq!(plan.security, Security::Undetermined);
}

#[test]
fn margins_in_ac_are_those_of_a_power_flow_with_the_actions_made() {
    let model = grid();
    let mut problem = RemedialProblem {
        monitored: (LINES.map(|l| monitored(l, MonitoredLimit::Current(420.0)))).to_vec(),
        ..Default::default()
    };
    for (id, alteration) in [("close", close_spare()), ("shift", shift())] {
        let action = action(When::NOW, vec![alteration]);
        problem.actions.insert(id, action);
    }
    let options = RemedialOptions {
        flow_model: FlowModel::Ac,
        ..Default::default()
    };
    let plan = solve(&model, &problem, options);
    assert!(!plan.now.is_empty());
    assert!(plan.diverged.is_empty());
    let solved = with(&model, &plan.now)
        .power_flow(Default::default())
        .unwrap();
    for c in &plan.with {
        let amps = solved.lines.get(&c.branch).unwrap().map(|f| f.p);
        assert!((c.p - amps[0]).abs() < 1e-3, "{c:?}: {amps:?}");
    }
    assert!(plan.with.iter().all(|c| c.margin_amps >= 0.0), "{plan:?}");
}
