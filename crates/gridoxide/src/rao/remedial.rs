//! Remedial actions by the ids of a [`Model`]: which ones keep its branches within their limits,
//! now and after each contingency.
//!
//! - An action may be there to be taken now, before anything has happened, or after a contingency.
//! - After a contingency a branch has to be within its permanent limit once the actions taken then
//!   have worked. Until they have, it may carry what it may carry for that long: see
//!   [`RemedialProblem::action_time`].
//! - An action without a target has the one its equipment allows: a switch its other position, a tap
//!   changer all of its positions, a machine the limits of its active power.
//! - What moves active power does so only together with others, so that the sum stays as it is.
//!
//! What the method cannot take is left out, and a note names it: a contingency of anything but lines,
//! transformers and switches, an action that changes more than one thing of which one has a range, and
//! two actions on the power of different equipment at one bus.

use std::collections::{BTreeMap, HashMap};

use super::{
    Case, ElementaryAction, FlowCnec, FlowModel, Instant, InstantKind, PerimeterPlan, Problem,
    RaUsageLimits, Range, RangeAction, RangeActionKind, RangeKind, SearchOptions, Security,
    SecurityResult, Side, State, Threshold, Unit, UsageRule, run,
};
use crate::model::{
    BranchEnd, Contingency, Kind, Limit, Model, ModelError, Note, Power, Table, TapChanger,
};
use crate::network::branch_flow::Terminal;
use crate::opf::Solver;

/// The instants of the method's problem, by their place in it.
const NOW: usize = 0;
const RIGHT_AFTER: usize = 1;
const ACTIONS_WORKED: usize = 2;

/// Before any contingency, after some, or both.
#[derive(Clone, Debug, PartialEq)]
pub struct When {
    pub now: bool,
    pub after: After,
}

/// After which contingencies.
#[derive(Clone, Debug, PartialEq)]
pub enum After {
    None,
    All,
    /// By id.
    These(Vec<String>),
}

impl When {
    pub const ALWAYS: Self = Self {
        now: true,
        after: After::All,
    };
    pub const NOW: Self = Self {
        now: true,
        after: After::None,
    };
    pub const AFTER_ANY: Self = Self {
        now: false,
        after: After::All,
    };
}

/// What a monitored branch may carry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MonitoredLimit {
    /// What the model says, at each end.
    Rating,
    /// At either end, A.
    Current(f64),
    /// In either direction, MW.
    ActivePower(f64),
}

/// A branch whose flow is held against a limit.
#[derive(Clone, Debug, PartialEq)]
pub struct Monitored {
    /// The id of a line or transformer.
    pub branch: String,
    pub when: When,
    pub limit: MonitoredLimit,
    /// The share of the limit to keep free, in percent of it.
    pub margin: f64,
    /// Whether actions are to bring it within its limit. If not, they only must not overload it, nor
    /// further where it already is.
    pub secured: bool,
}

/// One change an action makes.
#[derive(Clone, Debug, PartialEq)]
pub enum Alteration {
    /// `None`: to the position it is not in.
    Switch { id: String, open: Option<bool> },
    /// A line or transformer, at all its ends. `None`: to what it is not.
    Branch {
        id: String,
        in_service: Option<bool>,
    },
    /// A tap changer, to a position.
    Tap {
        transformer: String,
        /// Of three windings, which one it is on. Not read for two.
        winding: usize,
        position: i32,
    },
    /// A phase tap changer, to any position in this range. `None`: as far as it goes.
    TapWithin {
        transformer: String,
        winding: usize,
        low: Option<i32>,
        high: Option<i32>,
    },
    /// The active power of a generator or load, MW, as [`Generator::p`](crate::model::Generator::p)
    /// and [`Load::p`](crate::model::Load::p) count it. `None`: a generator's own limit, and for a
    /// load 0 and what it draws.
    PowerWithin {
        id: String,
        low: Option<f64>,
        high: Option<f64>,
    },
}

/// A remedial action.
#[derive(Clone, Debug, PartialEq)]
pub struct Action {
    pub name: Option<String>,
    pub operator: Option<String>,
    pub when: When,
    /// Taken together.
    pub alterations: Vec<Alteration>,
    /// For taking it at all.
    pub cost: f64,
    /// For each position or MW moved.
    pub cost_per_step: f64,
}

/// What may happen, what has to hold, and what can be done about it.
#[derive(Clone, Debug)]
pub struct RemedialProblem {
    pub contingencies: Table<Contingency>,
    pub monitored: Vec<Monitored>,
    pub actions: Table<Action>,
    /// How many may be taken now, and again after each contingency.
    pub max_actions: Option<usize>,
    /// The same of each operator.
    pub max_actions_of: HashMap<String, usize>,
    /// Seconds until an action taken after a contingency has worked. Until then a branch may carry
    /// its highest temporary limit that it may carry for that long, or for an unsaid time; its
    /// permanent limit if it has only shorter ones. One without any temporary limit is not checked
    /// until then.
    pub action_time: f64,
}

impl Default for RemedialProblem {
    fn default() -> Self {
        Self {
            contingencies: Table::default(),
            monitored: Vec::new(),
            actions: Table::default(),
            max_actions: None,
            max_actions_of: HashMap::new(),
            action_time: 900.0,
        }
    }
}

/// How remedial actions are searched for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RemedialOptions {
    pub flow_model: FlowModel,
    /// How many switching actions to combine now, and again after each contingency.
    pub max_depth: usize,
    /// Add no action once every limit holds. Those with a range are set to where the smallest margin
    /// is largest either way.
    pub until_secure: bool,
}

impl Default for RemedialOptions {
    fn default() -> Self {
        Self {
            flow_model: FlowModel::Dc,
            max_depth: 2,
            until_secure: true,
        }
    }
}

/// A change to make, by the ids of the model.
#[derive(Clone, Debug, PartialEq)]
pub enum Change {
    Switch {
        id: String,
        open: bool,
    },
    Branch {
        id: String,
        in_service: bool,
    },
    Tap {
        transformer: String,
        winding: usize,
        from: i32,
        to: i32,
    },
    /// MW, as the model counts the equipment's.
    Power {
        id: String,
        from: f64,
        to: f64,
    },
}

/// An action to take.
#[derive(Clone, Debug, PartialEq)]
pub struct Taken {
    pub action: String,
    pub changes: Vec<Change>,
}

/// How a monitored branch fares.
#[derive(Clone, Debug, PartialEq)]
pub struct Checked {
    pub branch: String,
    /// Of three windings, which one.
    pub winding: Option<usize>,
    /// `None` before any.
    pub contingency: Option<String>,
    /// Whether this is before the actions taken after the contingency have worked.
    pub right_after: bool,
    pub secured: bool,
    /// MW into it at its first end, and A.
    pub p: f64,
    pub amps: f64,
    /// How far it is from its limit, MW and A. Negative: overloaded.
    pub margin_mw: f64,
    pub margin_amps: f64,
}

/// What to do.
#[derive(Clone, Debug)]
pub struct RemedialPlan {
    pub now: Vec<Taken>,
    /// By contingency, those after which there is something to do.
    pub after: Table<Vec<Taken>>,
    /// Each limit without any action, and with those of this plan. A state whose power flow did not
    /// converge is in neither.
    pub without: Vec<Checked>,
    pub with: Vec<Checked>,
    /// The contingencies, `None` for before any, whose power flow did not converge with the plan.
    pub diverged: Vec<Option<String>>,
    /// Whether every limit holds with the plan. Undetermined where nothing is overloaded, but
    /// something was left out or diverged.
    pub security: Security,
    pub notes: Vec<Note>,
}

/// A power as the model counts it, and as the method does.
struct PowerRange {
    id: String,
    generator: bool,
    /// What it is, MW.
    now: f64,
    /// What its bus feeds in, MW: what the method counts.
    bus: f64,
}

/// What an action of the method is of.
enum Source {
    Fixed(Taken),
    Tap {
        action: String,
        transformer: String,
        winding: usize,
    },
    Power {
        action: String,
        range: PowerRange,
    },
}

/// The method's problem, and what each part of it is of.
struct Compiled {
    problem: Problem,
    /// By CNEC.
    checks: Vec<(String, Option<usize>)>,
    network: Vec<Source>,
    ranges: Vec<Source>,
    notes: Vec<Note>,
}

/// Finds the remedial actions to take.
pub fn remedial_actions(
    model: &Model,
    problem: &RemedialProblem,
    options: &RemedialOptions,
    solver: &mut dyn Solver,
) -> Result<RemedialPlan, ModelError> {
    let case = Case::new(model)?;
    let mut compiled = compile(model, &case, problem);
    let resolution = case.resolve(&compiled.problem);
    let mut search = SearchOptions {
        max_depth: options.max_depth,
        stop_at_target: options.until_secure.then_some(0.0),
        ..Default::default()
    };
    search.linear.flow_model = options.flow_model;
    search.linear.mnec.options.acceptable_margin_decrease = 0.0;
    let plan = run(
        &compiled.problem,
        &case.network(),
        &resolution,
        solver,
        &search,
    );

    let now = compiled.taken(model, &plan.preventive, &[]);
    let mut after = Table::default();
    for scenario in &plan.scenarios {
        let taken: Vec<Taken> = (scenario.perimeters.iter())
            .flat_map(|p| compiled.taken(model, p, &now))
            .collect();
        if !taken.is_empty() {
            let id = &compiled.problem.contingencies[scenario.contingency].id;
            after.insert(id.as_str(), taken);
        }
    }
    let left_out = (compiled.notes.iter())
        .any(|n| matches!(n.kind, Kind::ContingencyLeftOut | Kind::LimitLeftOut));
    let security = match plan.security() {
        Security::Secure if left_out => Security::Undetermined,
        security => security,
    };
    let mut diverged: Vec<_> = (plan.unassessed.diverged.iter())
        .map(|state| compiled.contingency(state))
        .collect();
    diverged.sort();
    diverged.dedup();
    let mut notes = case.notes;
    notes.append(&mut compiled.notes);
    Ok(RemedialPlan {
        now,
        after,
        without: compiled.checked(&plan.before),
        with: compiled.checked(&plan.after),
        diverged,
        security,
        notes,
    })
}

impl Taken {
    /// Makes the changes. An id the model does not have is an error, which leaves it half changed.
    pub fn apply(&self, model: &mut Model) -> Result<(), ModelError> {
        let missing =
            |id: &str| ModelError::Invalid(format!("the model has nothing with the id {id}"));
        for change in &self.changes {
            match change {
                Change::Switch { id, open } => {
                    model.switches.get_mut(id).ok_or_else(|| missing(id))?.open = *open;
                }
                Change::Branch { id, in_service: on } => {
                    if let Some(line) = model.lines.get_mut(id) {
                        line.in_service.0 = [*on; 2];
                    } else if let Some(t) = model.transformers.get_mut(id) {
                        t.in_service.0 = [*on; 2];
                    } else if let Some(t) = model.transformers3.get_mut(id) {
                        t.in_service.0 = [*on; 3];
                    } else {
                        return Err(missing(id));
                    }
                }
                Change::Tap {
                    transformer: id,
                    winding,
                    to,
                    ..
                } => {
                    let changer = if let Some(t) = model.transformers.get_mut(id) {
                        t.tap.as_mut()
                    } else {
                        let t = model.transformers3.get_mut(id);
                        t.and_then(|t| t.taps.iter_mut().find(|c| c.winding == *winding))
                    };
                    changer.ok_or_else(|| missing(id))?.position = *to;
                }
                Change::Power { id, from, to } => {
                    let power = if let Some(g) = model.generators.get_mut(id) {
                        &mut g.p
                    } else {
                        &mut model.loads.get_mut(id).ok_or_else(|| missing(id))?.p
                    };
                    *power = match *power {
                        Power::Balanced(_) => Power::Balanced(*to),
                        Power::Phases(p) => Power::Phases(p.map(|p| p + (to - from) / 3.0)),
                    };
                }
            }
        }
        Ok(())
    }
}

/// The tap changer of a transformer, on `winding` if it has three.
fn changer<'a>(model: &'a Model, transformer: &str, winding: usize) -> Option<&'a TapChanger> {
    match model.transformers.get(transformer) {
        Some(t) => t.tap.as_ref(),
        None => {
            let t = model.transformers3.get(transformer)?;
            t.taps.iter().find(|c| c.winding == winding)
        }
    }
}

/// The flat index of the branch a tap changer is on.
fn tap_branch(model: &Model, case: &Case, transformer: &str, winding: usize) -> Option<usize> {
    let end = if model.transformers.contains(transformer) {
        0
    } else {
        winding
    };
    let branch = transformer.to_string();
    Some(case.ends.get(&BranchEnd { branch, end })?.0)
}

/// The method's names of what goes out with an element. Empty if it is no branch it has.
fn branches_of(model: &Model, case: &Case, id: &str) -> Vec<String> {
    let mut found: Vec<String> = (0..3)
        .filter_map(|end| {
            let branch = id.to_string();
            let (k, _) = case.ends.get(&BranchEnd { branch, end })?;
            Some(case.branch_ids[*k].clone())
        })
        .collect();
    found.dedup();
    if model.switches.contains(id) && case.switches.iter().any(|&k| case.branch_ids[k] == id) {
        found.push(id.to_string());
    }
    found
}

fn compile(model: &Model, case: &Case, asked: &RemedialProblem) -> Compiled {
    let mut notes = Vec::new();
    let mut contingencies = Vec::new();
    for (id, c) in asked.contingencies.iter() {
        let out: Vec<Vec<String>> = (c.out.iter())
            .map(|e| branches_of(model, case, e))
            .collect();
        if out.is_empty() || out.iter().any(Vec::is_empty) {
            notes.push(Note::on(
                Kind::ContingencyLeftOut,
                id,
                format!("contingency {id}: takes out other than lines, transformers and switches"),
            ));
            continue;
        }
        contingencies.push(super::Contingency {
            id: id.to_string(),
            name: c.name.clone(),
            elements: out.concat(),
        });
    }
    let instant = |id: &str, kind| Instant {
        id: id.into(),
        kind,
    };
    let mut compiled = Compiled {
        problem: Problem {
            instants: vec![
                instant("now", InstantKind::Preventive),
                instant("right after", InstantKind::Outage),
                instant("actions worked", InstantKind::Curative),
            ],
            contingencies,
            usage_limits: [NOW, ACTIONS_WORKED]
                .map(|instant| RaUsageLimits {
                    instant,
                    max_ra: asked.max_actions,
                    max_ra_per_tso: asked.max_actions_of.clone(),
                    ..Default::default()
                })
                .to_vec(),
            ..Default::default()
        },
        checks: Vec::new(),
        network: Vec::new(),
        ranges: Vec::new(),
        notes,
    };
    let limits = model.branch_limits();
    for monitored in &asked.monitored {
        compiled.monitor(case, &limits, monitored, asked.action_time);
    }
    let mut bus_moved = HashMap::new();
    for (id, action) in asked.actions.iter() {
        if let Err(why) = compiled.offer(model, case, id, action, &mut bus_moved) {
            let note = format!("remedial action {id}: {why}");
            compiled.notes.push(Note::on(Kind::ActionLeftOut, id, note));
        }
    }
    compiled
}

impl Compiled {
    /// The contingencies, by their place, that `after` names and the method takes.
    fn after(&self, after: &After) -> Vec<usize> {
        match after {
            After::None => Vec::new(),
            After::All => (0..self.problem.contingencies.len()).collect(),
            After::These(ids) => {
                let mut found: Vec<usize> = (ids.iter())
                    .filter_map(|id| self.problem.contingency(id))
                    .collect();
                found.sort_unstable();
                found.dedup();
                found
            }
        }
    }

    fn monitor(
        &mut self,
        case: &Case,
        limits: &BTreeMap<BranchEnd, Vec<Limit>>,
        monitored: &Monitored,
        action_time: f64,
    ) {
        let id = &monitored.branch;
        let ends: Vec<_> = (0..3)
            .filter_map(|end| {
                let at = BranchEnd {
                    branch: id.clone(),
                    end,
                };
                let found = case.ends.get(&at)?;
                Some((at, *found))
            })
            .collect();
        // Two ends of one branch, or the ends of three.
        let mut branches: BTreeMap<usize, Vec<(BranchEnd, Terminal)>> = BTreeMap::new();
        for (at, (branch, terminal)) in ends {
            branches.entry(branch).or_default().push((at, terminal));
        }
        let windings = branches.len() > 1;
        let mut limited = false;
        for (branch, ends) in branches {
            let (mut permanent, mut at_first) = (Vec::new(), Vec::new());
            for (at, terminal) in &ends {
                let kv = case.buses[case.terminal_bus(branch, *terminal)].u_rated / 1e3;
                let threshold = |unit, limit: f64| {
                    let limit = limit * (1.0 - monitored.margin / 100.0);
                    Threshold {
                        unit,
                        min: Some(-limit),
                        max: Some(limit),
                        side: match terminal {
                            Terminal::From => Side::One,
                            Terminal::To => Side::Two,
                        },
                    }
                };
                match monitored.limit {
                    MonitoredLimit::Current(a) => permanent.push(threshold(Unit::Ampere, a)),
                    MonitoredLimit::ActivePower(p) => permanent.push(threshold(Unit::Megawatt, p)),
                    MonitoredLimit::Rating => {
                        let of_end = limits.get(at).map_or(&[][..], |l| l);
                        let mut for_good = Vec::new();
                        let (mut temporary, mut highest) = (false, None::<f64>);
                        for limit in of_end {
                            match limit {
                                Limit::Current(a) => for_good.push(threshold(Unit::Ampere, *a)),
                                // At the nominal voltage, as the method has none on apparent power.
                                Limit::Power(s) => {
                                    let a = s * 1e3 / (3f64.sqrt() * kv);
                                    for_good.push(threshold(Unit::Ampere, a));
                                }
                                Limit::Temporary(t) => {
                                    temporary = true;
                                    if t.duration.is_none_or(|d| d >= action_time) {
                                        highest = Some(highest.map_or(t.amps, |h| h.max(t.amps)));
                                    }
                                }
                            }
                        }
                        match highest {
                            Some(a) => at_first.push(threshold(Unit::Ampere, a)),
                            None if temporary => at_first.extend(&for_good),
                            None => {}
                        }
                        permanent.extend(for_good);
                    }
                }
            }
            let winding = windings.then(|| ends[0].0.end);
            limited |= !(permanent.is_empty() && at_first.is_empty());
            if monitored.when.now {
                self.check(case, branch, winding, monitored, NOW, None, &permanent);
            }
            for c in self.after(&monitored.when.after) {
                let c = Some(c);
                self.check(case, branch, winding, monitored, RIGHT_AFTER, c, &at_first);
                self.check(
                    case,
                    branch,
                    winding,
                    monitored,
                    ACTIONS_WORKED,
                    c,
                    &permanent,
                );
            }
        }
        if !limited {
            self.notes.push(Note::on(
                Kind::LimitLeftOut,
                id,
                format!("branch {id}: is not in the grid, or has no limit"),
            ));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check(
        &mut self,
        case: &Case,
        branch: usize,
        winding: Option<usize>,
        monitored: &Monitored,
        instant: usize,
        contingency: Option<usize>,
        thresholds: &[Threshold],
    ) {
        let element = &case.branch_ids[branch];
        // What is out carries nothing.
        let out =
            contingency.is_some_and(|c| (self.problem.contingencies[c].elements).contains(element));
        if thresholds.is_empty() || out {
            return;
        }
        self.checks.push((monitored.branch.clone(), winding));
        self.problem.flow_cnecs.push(FlowCnec {
            id: self.problem.flow_cnecs.len().to_string(),
            network_element: element.clone(),
            state: State {
                instant,
                contingency,
            },
            thresholds: thresholds.to_vec(),
            reliability_margin: 0.0,
            optimized: monitored.secured,
            monitored: !monitored.secured,
            operator: None,
            i_max: None,
            nominal_v: Some([Terminal::From, Terminal::To].map(|terminal| {
                Some(case.buses[case.terminal_bus(branch, terminal)].u_rated / 1e3)
            })),
        });
    }

    /// Adds an action, or says why it cannot be taken.
    fn offer(
        &mut self,
        model: &Model,
        case: &Case,
        id: &str,
        action: &Action,
        bus_moved: &mut HashMap<usize, String>,
    ) -> Result<(), String> {
        let mut usage_rules = Vec::new();
        if action.when.now {
            usage_rules.push(UsageRule::OnInstant { instant: NOW });
        }
        usage_rules.extend(self.after(&action.when.after).into_iter().map(|c| {
            let state = State {
                instant: ACTIONS_WORKED,
                contingency: Some(c),
            };
            UsageRule::OnContingencyState { state }
        }));
        if usage_rules.is_empty() {
            return Err("there is no time at which it may be taken".into());
        }
        let (kind, range, source) = match action.alterations.as_slice() {
            [
                Alteration::TapWithin {
                    transformer,
                    winding,
                    low,
                    high,
                },
            ] => {
                let found = changer(model, transformer, *winding).zip(tap_branch(
                    model,
                    case,
                    transformer,
                    *winding,
                ));
                let (tap, branch) = found.ok_or(format!("{transformer} has no tap changer"))?;
                let table =
                    super::linear::tap_table(&[], &case.tap_changers, branch, case.lines.len());
                if !table.windows(2).any(|t| (t[0].1 - t[1].1).abs() > 1e-9) {
                    return Err(format!(
                        "the tap changer of {transformer} does not change the angle, and only those \
                         that do are moved within a range"
                    ));
                }
                let kind = RangeActionKind::Pst {
                    element: case.branch_ids[branch].clone(),
                    initial_tap: tap.position,
                    tap_to_angle: table,
                };
                let (lowest, highest) = tap.range();
                let range = (
                    f64::from(low.unwrap_or(lowest).max(lowest)),
                    f64::from(high.unwrap_or(highest).min(highest)),
                );
                let source = Source::Tap {
                    action: id.into(),
                    transformer: transformer.clone(),
                    winding: *winding,
                };
                (kind, range, source)
            }
            [Alteration::PowerWithin { id: of, low, high }] => {
                let generator = model.generators.get(of);
                let (now, own) = match (generator, model.loads.get(of)) {
                    (Some(g), _) => (g.p.total(), (g.p_min, g.p_max)),
                    (None, Some(l)) => {
                        let p = l.p.total();
                        (p, (Some(p.min(0.0)), Some(p.max(0.0))))
                    }
                    (None, None) => return Err(format!("{of} is no generator and no load")),
                };
                let (Some(low), Some(high)) = (low.or(own.0), high.or(own.1)) else {
                    return Err(format!("the active power of {of} has no limits"));
                };
                let bus = (case.injections.iter())
                    .find_map(|(i, bus)| (i == of).then_some(*bus))
                    .ok_or(format!("{of} is out of service"))?;
                match bus_moved.get(&bus) {
                    Some(other) if other != of => {
                        return Err(format!("moves the power of the same bus as {other}"));
                    }
                    _ => bus_moved.insert(bus, of.clone()),
                };
                let at_bus = case.buses[bus].p_spec * case.base_mva;
                let power = PowerRange {
                    id: of.clone(),
                    generator: generator.is_some(),
                    now,
                    bus: at_bus,
                };
                let ends = (power.to_bus(low), power.to_bus(high));
                let kind = RangeActionKind::Injection {
                    distribution: vec![(of.clone(), 1.0)],
                };
                let range = (ends.0.min(ends.1), ends.0.max(ends.1));
                let source = Source::Power {
                    action: id.into(),
                    range: power,
                };
                (kind, range, source)
            }
            several => {
                let (mut elementary, mut changes) = (Vec::new(), Vec::new());
                for alteration in several {
                    let (elements, change) = fixed(model, case, alteration)?;
                    elementary.extend(elements);
                    changes.push(change);
                }
                if elementary.is_empty() {
                    return Err("it changes nothing".into());
                }
                self.problem
                    .network_actions
                    .push(super::problem::NetworkAction {
                        id: id.into(),
                        name: action.name.clone(),
                        operator: action.operator.clone(),
                        speed: None,
                        activation_cost: Some(action.cost),
                        elementary,
                        usage_rules,
                    });
                self.network.push(Source::Fixed(Taken {
                    action: id.into(),
                    changes,
                }));
                return Ok(());
            }
        };
        if range.0 > range.1 {
            return Err("its range is empty".into());
        }
        self.problem.range_actions.push(RangeAction {
            id: id.into(),
            name: action.name.clone(),
            operator: action.operator.clone(),
            speed: None,
            activation_cost: Some(action.cost),
            variation_cost: Some(super::problem::VariationCost {
                up: action.cost_per_step,
                down: action.cost_per_step,
            }),
            group: None,
            kind,
            ranges: vec![Range {
                kind: RangeKind::Absolute,
                min: Some(range.0),
                max: Some(range.1),
            }],
            usage_rules,
        });
        self.ranges.push(source);
        Ok(())
    }

    /// The actions of one stage of the plan. `before` are those already taken in it.
    fn taken(&self, model: &Model, plan: &PerimeterPlan, before: &[Taken]) -> Vec<Taken> {
        let mut taken: Vec<Taken> = (plan.network_actions.iter())
            .filter_map(|&a| match &self.network[a] {
                Source::Fixed(taken) => Some(taken.clone()),
                _ => None,
            })
            .collect();
        for set in plan.setpoints.iter().filter(|s| s.moved()) {
            let earlier = || (before.iter().chain(&taken)).flat_map(|t| &t.changes);
            let (action, change) = match &self.ranges[set.action] {
                Source::Fixed(_) => continue,
                Source::Tap {
                    action,
                    transformer: id,
                    winding,
                } => {
                    let at = earlier().filter_map(|c| match c {
                        Change::Tap {
                            transformer,
                            winding: w,
                            to,
                            ..
                        } if transformer == id && w == winding => Some(*to),
                        _ => None,
                    });
                    let own = || changer(model, id, *winding).map(|c| c.position);
                    let (Some(from), Some(to)) = (at.last().or_else(own), set.tap) else {
                        continue;
                    };
                    let change = Change::Tap {
                        transformer: id.clone(),
                        winding: *winding,
                        from,
                        to,
                    };
                    (action, (from != to).then_some(change))
                }
                Source::Power { action, range } => {
                    let change = Change::Power {
                        id: range.id.clone(),
                        from: range.of_bus(set.initial),
                        to: range.of_bus(set.value),
                    };
                    (action, Some(change))
                }
            };
            taken.extend(change.map(|change| Taken {
                action: action.clone(),
                changes: vec![change],
            }));
        }
        taken
    }

    fn contingency(&self, state: &State) -> Option<String> {
        (state.contingency).map(|c| self.problem.contingencies[c].id.clone())
    }

    fn checked(&self, result: &SecurityResult) -> Vec<Checked> {
        (result.perimeters.iter().filter(|p| !p.diverged))
            .flat_map(|p| p.cnecs.iter().map(move |c| (p, c)))
            .map(|(p, c)| {
                let (branch, winding) = &self.checks[c.cnec];
                Checked {
                    branch: branch.clone(),
                    winding: *winding,
                    contingency: self.contingency(&p.state),
                    right_after: p.state.instant == RIGHT_AFTER,
                    secured: self.problem.flow_cnecs[c.cnec].optimized,
                    p: c.flow_mw,
                    amps: c.current_a,
                    margin_mw: c.margin_mw,
                    margin_amps: c.margin_a,
                }
            })
            .collect()
    }
}

impl PowerRange {
    /// What the bus feeds in where the equipment is at `p`.
    fn to_bus(&self, p: f64) -> f64 {
        match self.generator {
            true => self.bus + (p - self.now),
            false => self.bus - (p - self.now),
        }
    }

    /// The reverse.
    fn of_bus(&self, bus: f64) -> f64 {
        match self.generator {
            true => self.now + (bus - self.bus),
            false => self.now - (bus - self.bus),
        }
    }
}

/// A change to one value, as the method and as the model have it.
fn fixed(
    model: &Model,
    case: &Case,
    alteration: &Alteration,
) -> Result<(Vec<ElementaryAction>, Change), String> {
    match alteration {
        Alteration::Switch { id, open } => {
            let switch = (model.switches.get(id)).ok_or(format!("{id} is no switch"))?;
            if branches_of(model, case, id).is_empty() {
                return Err(format!("the switch {id} is not in the grid"));
            }
            let open = open.unwrap_or(!switch.open);
            let id = id.clone();
            let element = id.clone();
            let action = ElementaryAction::Switch { element, open };
            Ok((vec![action], Change::Switch { id, open }))
        }
        Alteration::Branch { id, in_service } => {
            let all_on = |ends: &[bool]| ends.iter().all(|e| *e);
            let on = (model.lines.get(id).map(|l| all_on(&l.in_service.0)))
                .or(model.transformers.get(id).map(|t| all_on(&t.in_service.0)))
                .or(model.transformers3.get(id).map(|t| all_on(&t.in_service.0)))
                .ok_or(format!("{id} is no line and no transformer"))?;
            let connected = in_service.unwrap_or(!on);
            let elements = branches_of(model, case, id);
            if elements.is_empty() {
                return Err(format!("{id} is not in the grid"));
            }
            let actions = (elements.into_iter())
                .map(|element| ElementaryAction::TerminalsConnection { element, connected })
                .collect();
            let change = Change::Branch {
                id: id.clone(),
                in_service: connected,
            };
            Ok((actions, change))
        }
        Alteration::Tap {
            transformer: id,
            winding,
            position,
        } => {
            let (tap, branch) = changer(model, id, *winding)
                .zip(tap_branch(model, case, id, *winding))
                .ok_or(format!("{id} has no tap changer"))?;
            let (low, high) = tap.range();
            if !(low..=high).contains(position) {
                return Err(format!("{id} has no position {position}"));
            }
            let action = ElementaryAction::PstTapPosition {
                element: case.branch_ids[branch].clone(),
                tap: *position,
            };
            let change = Change::Tap {
                transformer: id.clone(),
                winding: *winding,
                from: tap.position,
                to: *position,
            };
            Ok((vec![action], change))
        }
        Alteration::TapWithin { .. } | Alteration::PowerWithin { .. } => {
            Err("it has a range beside something else to change".into())
        }
    }
}
