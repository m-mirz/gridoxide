//! What the optimizer solves: contingencies, the branches whose limits matter, and the actions an
//! operator may take.
//!
//! None of it follows from the network. The actions are what operators have agreed on, with owners,
//! costs and rules about when each may be used. That is the difference from an optimal power flow,
//! which may move whatever the physics admits.
//!
//! An [`Instant`] is data, not one of four fixed moments: there may be several curative ones, each
//! optimized after the one before it, and what an action may do can depend on where the previous
//! instant left it. Whether an action is offered or forced follows from the [`InstantKind`]: those at
//! [`InstantKind::Auto`] happen by themselves and are simulated, all others are for the optimizer to
//! choose.
//!
//! Elements are named by the ids of the network. [`Resolution`](super::evaluate::Resolution) finds
//! them, and reports those it does not: a limit or an outage that goes missing in silence makes a
//! wrong answer look right.

use std::collections::HashMap;

/// The kind of moment an [`Instant`] represents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstantKind {
    /// Before any contingency — the base case.
    Preventive,
    /// Immediately after a contingency, too soon for any action.
    Outage,
    /// After automatic devices have acted. Actions here are **forced and
    /// simulated**, never optimized: a protection scheme fires whether or not
    /// it helps.
    Auto,
    /// Late enough for a human to act. A problem may declare several, optimized in
    /// chronological order.
    Curative,
}

/// A named moment in the chronology following a contingency.
#[derive(Clone, Debug, PartialEq)]
pub struct Instant {
    pub id: String,
    pub kind: InstantKind,
}

/// A contingency: the simultaneous loss of one or more network elements.
#[derive(Clone, Debug, PartialEq)]
pub struct Contingency {
    pub id: String,
    pub name: Option<String>,
    /// Ids of the elements that trip together. More than one is an N-k
    /// contingency, which the model allows because problems contain them.
    pub elements: Vec<String>,
}

/// A moment in a particular future: an instant, and the contingency (if any)
/// that led to it.
///
/// `contingency: None` at a preventive instant is the base case.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct State {
    /// Index into [`Problem::instants`].
    pub instant: usize,
    /// Index into [`Problem::contingencies`].
    pub contingency: Option<usize>,
}

impl State {
    pub fn preventive(instant: usize) -> Self {
        Self {
            instant,
            contingency: None,
        }
    }

    pub fn is_preventive(&self) -> bool {
        self.contingency.is_none()
    }
}

/// Which end of a branch a threshold applies to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    One,
    Two,
    /// The source did not say. Taken to mean both ends.
    Both,
}

/// The unit a threshold is expressed in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    Ampere,
    Megawatt,
    /// A fraction of the branch's own `iMax`. **Despite the name this is a
    /// fraction, not a percentage** — `1.0` means 100%, as the reference's own
    /// `ThresholdAdder` javadoc states. Reading it as a percentage makes every
    /// such threshold a hundred times too tight.
    PercentImax,
    Degree,
    Kilovolt,
}

/// One limit on a monitored quantity.
///
/// `min` and `max` are both optional and at least one is present: a CNEC may be
/// limited in one direction only, which is common for a flow whose reverse
/// direction is unconstrained.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Threshold {
    pub unit: Unit,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub side: Side,
}

/// A Critical Network Element and Contingency: a branch flow that matters, in a
/// particular state, against a particular limit.
///
/// The two flags are not the same question and both are load-bearing:
///
/// - `optimized` — its margin enters the objective, so the optimizer will spend
///   remedial actions to improve it.
/// - `monitored` — its margin must not *get worse*, enforced as a penalized
///   soft constraint rather than as something to maximize. An MNEC.
///
/// A CNEC can be both, either, or neither.
#[derive(Clone, Debug, PartialEq)]
pub struct FlowCnec {
    pub id: String,
    /// The branch, by the id its network uses.
    pub network_element: String,
    pub state: State,
    pub thresholds: Vec<Threshold>,
    /// Subtracted from every threshold before use — the operator's own safety
    /// margin against model error.
    pub reliability_margin: f64,
    pub optimized: bool,
    pub monitored: bool,
    pub operator: Option<String>,
    /// Rated current per side, where the source gave it. Needed to interpret a
    /// [`Unit::PercentImax`] threshold at all.
    pub i_max: Option<[Option<f64>; 2]>,
    pub nominal_v: Option<[Option<f64>; 2]>,
}

/// One indivisible change to the network.
///
/// The vocabulary is powsybl-core's `action-api`, reduced to what a problem
/// actually contains across the vendored corpus.
#[derive(Clone, Debug, PartialEq)]
pub enum ElementaryAction {
    /// Open or close a switch.
    Switch { element: String, open: bool },
    /// Connect or disconnect a branch's terminals — the same idea for an
    /// element that has no switch of its own.
    TerminalsConnection { element: String, connected: bool },
    /// Move a phase shifter to a fixed tap.
    PstTapPosition { element: String, tap: i32 },
    /// Set a generator's active power target, in MW.
    GeneratorSetpoint { element: String, p: f64 },
    /// Set a load's active power target, in MW.
    LoadSetpoint { element: String, p: f64 },
    /// Move a shunt compensator to a fixed section count.
    ShuntSection { element: String, section: i32 },
    /// Open one switch and close another as a single act. Kept as one action
    /// rather than two because splitting it lets an optimizer choose the half
    /// that islands a substation.
    SwitchPair { open: String, close: String },
}

impl RangeActionKind {
    /// The angle a phase shifter reaches at `tap`, if the table has it.
    pub fn angle_at(&self, tap: i32) -> Option<f64> {
        match self {
            RangeActionKind::Pst { tap_to_angle, .. } => tap_to_angle
                .binary_search_by_key(&tap, |(t, _)| *t)
                .ok()
                .map(|i| tap_to_angle[i].1),
            _ => None,
        }
    }

    /// The tap whose angle is closest to `angle_deg` — the rounding step every
    /// continuous relaxation needs before anyone can act on it.
    pub fn nearest_tap(&self, angle_deg: f64) -> Option<i32> {
        match self {
            RangeActionKind::Pst { tap_to_angle, .. } => tap_to_angle
                .iter()
                .min_by(|a, b| (a.1 - angle_deg).abs().total_cmp(&(b.1 - angle_deg).abs()))
                .map(|(t, _)| *t),
            _ => None,
        }
    }
}

impl ElementaryAction {
    /// Every network element this action touches.
    pub fn elements(&self) -> Vec<&str> {
        match self {
            ElementaryAction::Switch { element, .. }
            | ElementaryAction::TerminalsConnection { element, .. }
            | ElementaryAction::PstTapPosition { element, .. }
            | ElementaryAction::GeneratorSetpoint { element, .. }
            | ElementaryAction::LoadSetpoint { element, .. }
            | ElementaryAction::ShuntSection { element, .. } => vec![element],
            ElementaryAction::SwitchPair { open, close } => vec![open, close],
        }
    }
}

/// When a remedial action may be used.
#[derive(Clone, Debug, PartialEq)]
pub enum UsageRule {
    /// Available in every state of this instant.
    OnInstant { instant: usize },
    /// Available only in this exact state.
    OnContingencyState { state: State },
    /// Available at this instant *if* the named CNEC is constrained — a
    /// condition on the flow result, not on the topology, so it can only be
    /// evaluated during optimization.
    OnConstraint { instant: usize, cnec: String },
    /// Available at this instant if any CNEC in the country is constrained.
    OnFlowConstraintInCountry {
        instant: usize,
        country: String,
        contingency: Option<usize>,
    },
}

impl UsageRule {
    pub fn instant(&self) -> usize {
        match self {
            UsageRule::OnInstant { instant }
            | UsageRule::OnConstraint { instant, .. }
            | UsageRule::OnFlowConstraintInCountry { instant, .. } => *instant,
            UsageRule::OnContingencyState { state } => state.instant,
        }
    }

    /// Whether this rule *could* make its action available in `state`.
    ///
    /// "Could", not "does": [`UsageRule::OnConstraint`] and
    /// [`UsageRule::OnFlowConstraintInCountry`] additionally require a CNEC to
    /// be constrained, which depends on a flow result this model does not have.
    /// So this is the topological half of the test, and the optimizer applies
    /// the rest.
    pub fn covers(&self, state: &State) -> bool {
        match self {
            UsageRule::OnInstant { instant } => state.instant == *instant,
            UsageRule::OnContingencyState { state: s } => s == state,
            UsageRule::OnConstraint { instant, .. } => state.instant == *instant,
            UsageRule::OnFlowConstraintInCountry {
                instant,
                contingency,
                ..
            } => {
                state.instant == *instant
                    && contingency.is_none_or(|c| state.contingency == Some(c))
            }
        }
    }
}

/// A remedial action that is either applied or not — no degree of freedom.
///
/// A network action is a *set* of elementary actions applied together. That is
/// what makes "split this busbar" one decision rather than six.
#[derive(Clone, Debug, PartialEq)]
pub struct NetworkAction {
    pub id: String,
    pub name: Option<String>,
    pub operator: Option<String>,
    /// Seconds until this action takes effect. Only meaningful at an auto
    /// instant, where it orders the simulation.
    pub speed: Option<i64>,
    /// Cost of using it at all, for a cost-minimizing objective.
    pub activation_cost: Option<f64>,
    pub elementary: Vec<ElementaryAction>,
    pub usage_rules: Vec<UsageRule>,
}

/// How a range action's bounds are interpreted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeKind {
    /// Bounds are absolute set-points.
    Absolute,
    /// Bounds are relative to the set-point in the network as imported.
    RelativeToInitialNetwork,
    /// Bounds are relative to wherever the previous instant left it — which is
    /// what chains a curative range action to the preventive one before it.
    RelativeToPreviousInstant,
    /// Multi-timestamp only, and not modelled by the optimizer.
    RelativeToPreviousTimeStep,
}

/// One bound pair on a range action. A range action carries several, which are
/// intersected.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Range {
    pub kind: RangeKind,
    pub min: Option<f64>,
    pub max: Option<f64>,
}

/// What a range action actually moves.
#[derive(Clone, Debug, PartialEq)]
pub enum RangeActionKind {
    /// A phase shifter. Its set-point is an **angle** and its decision variable
    /// is a **tap**; the map between them is nonlinear and is carried here
    /// because it cannot be reconstructed from a step size.
    Pst {
        element: String,
        initial_tap: i32,
        /// Tap position and its angle in degrees, ascending by tap.
        ///
        /// Not a map, whose order is unspecified: two runs over one problem
        /// would disagree on tie-breaks.
        tap_to_angle: Vec<(i32, f64)>,
    },
    /// A redispatch: one scalar in MW, distributed over generators and loads by
    /// keys that sum to the shift.
    Injection { distribution: Vec<(String, f64)> },
    /// An HVDC set-point in MW.
    Hvdc { element: String },
    /// A cross-border exchange adjustment. Carried so a problem round-trips, but
    /// the optimizer does not model it — it has no network sensitivity, which
    /// is why the reference implementation leaves it out of the LP too.
    CounterTrade {
        exporting: String,
        importing: String,
    },
}

/// A remedial action with a continuous degree of freedom.
#[derive(Clone, Debug, PartialEq)]
pub struct RangeAction {
    pub id: String,
    pub name: Option<String>,
    pub operator: Option<String>,
    pub speed: Option<i64>,
    pub activation_cost: Option<f64>,
    /// What *moving* it costs, per unit of set-point, up and down separately.
    ///
    /// Distinct from [`activation_cost`](Self::activation_cost), which is paid
    /// once for using the action at all: a shifter with an activation cost of 5
    /// and a variation cost of 10 costs 55 to move five taps and 105 to move
    /// ten, which is what makes a cost objective stop at the tap that secures
    /// the network rather than the tap that maximizes the margin — the
    /// reference's own scenario 3.4.2.1.
    ///
    /// Up and down are separate because a problem may price them so; every
    /// vendored one states them equal.
    pub variation_cost: Option<VariationCost>,
    /// Actions sharing a group id must move together — aligned phase shifters
    /// on parallel circuits, typically.
    pub group: Option<String>,
    pub kind: RangeActionKind,
    pub ranges: Vec<Range>,
    pub usage_rules: Vec<UsageRule>,
}

/// What a range action charges per unit of movement, by direction.
///
/// **Per tap** for a phase shifter, and MW for a redispatch — the unit the problem
/// states, carried through unconverted, with [`Costly::activation`] measuring
/// movement in taps to match. The reference's 3.4.2.1 is what fixes it: an
/// activation cost of 5 and a variation cost of 10 make five taps cost 55, where
/// reading the number per degree would give 24.5.
///
/// [`Costly::activation`]: super::costly::Costly::activation
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VariationCost {
    pub up: f64,
    pub down: f64,
}

/// Caps on how many remedial actions may be used in one state.
///
/// These are what stop an optimizer returning a mathematically optimal answer
/// no control room would carry out.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RaUsageLimits {
    pub instant: usize,
    pub max_ra: Option<usize>,
    pub max_tso: Option<usize>,
    pub max_topo_per_tso: HashMap<String, usize>,
    pub max_pst_per_tso: HashMap<String, usize>,
    pub max_ra_per_tso: HashMap<String, usize>,
    pub max_elementary_actions_per_tso: HashMap<String, usize>,
}

/// A complete contingency and remedial-action definition.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Problem {
    pub id: String,
    pub name: Option<String>,
    /// In chronological order. An [`Instant`]'s index *is* its order.
    pub instants: Vec<Instant>,
    pub contingencies: Vec<Contingency>,
    pub flow_cnecs: Vec<FlowCnec>,
    pub network_actions: Vec<NetworkAction>,
    pub range_actions: Vec<RangeAction>,
    pub usage_limits: Vec<RaUsageLimits>,
    /// Angle and voltage CNECs are **counted, not modelled**. The reference
    /// optimizer does not put them in its LP either — it checks them in a
    /// separate monitoring pass after the fact — so carrying them as a count
    /// keeps the boundary honest without pretending to optimize them.
    pub angle_cnecs: usize,
    pub voltage_cnecs: usize,
}

impl Problem {
    pub fn instant(&self, id: &str) -> Option<usize> {
        self.instants.iter().position(|i| i.id == id)
    }

    pub fn contingency(&self, id: &str) -> Option<usize> {
        self.contingencies.iter().position(|c| c.id == id)
    }

    /// The one preventive instant, if the problem declares one.
    pub fn preventive_instant(&self) -> Option<usize> {
        self.instants
            .iter()
            .position(|i| i.kind == InstantKind::Preventive)
    }

    /// Curative instants in chronological order.
    pub fn curative_instants(&self) -> Vec<usize> {
        self.instants
            .iter()
            .enumerate()
            .filter(|(_, i)| i.kind == InstantKind::Curative)
            .map(|(i, _)| i)
            .collect()
    }

    /// Every state any CNEC is defined at, deduplicated and ordered by instant.
    ///
    /// This is the set of perimeters an optimization has to visit, and deriving
    /// it here rather than asking the caller to assemble it keeps the two from
    /// disagreeing.
    pub fn states(&self) -> Vec<State> {
        let mut states: Vec<State> = Vec::new();
        for cnec in &self.flow_cnecs {
            if !states.contains(&cnec.state) {
                states.push(cnec.state.clone());
            }
        }
        states.sort_by_key(|s| (s.instant, s.contingency));
        states
    }

    /// Every network element id the problem refers to, deduplicated.
    ///
    /// The input to resolution against a real network, and the thing to report
    /// on when resolution fails.
    pub fn network_elements(&self) -> Vec<&str> {
        let mut ids: Vec<&str> = Vec::new();
        for c in &self.contingencies {
            ids.extend(c.elements.iter().map(String::as_str));
        }
        for c in &self.flow_cnecs {
            ids.push(&c.network_element);
        }
        for a in &self.network_actions {
            ids.extend(a.elementary.iter().flat_map(ElementaryAction::elements));
        }
        for a in &self.range_actions {
            match &a.kind {
                RangeActionKind::Pst { element, .. } | RangeActionKind::Hvdc { element } => {
                    ids.push(element)
                }
                RangeActionKind::Injection { distribution } => {
                    ids.extend(distribution.iter().map(|(e, _)| e.as_str()))
                }
                RangeActionKind::CounterTrade { .. } => {}
            }
        }
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    /// Remedial actions available in `state`, by the topological half of their
    /// usage rules.
    pub fn network_actions_for(&self, state: &State) -> Vec<&NetworkAction> {
        self.network_actions
            .iter()
            .filter(|a| a.usage_rules.iter().any(|r| r.covers(state)))
            .collect()
    }

    pub fn range_actions_for(&self, state: &State) -> Vec<&RangeAction> {
        self.range_actions
            .iter()
            .filter(|a| a.usage_rules.iter().any(|r| r.covers(state)))
            .collect()
    }
}
