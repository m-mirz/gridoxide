//! Cascading outages: what is out overloads other branches, which trip and overload more, round by
//! round.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::balanced::capability;
use super::security::{joined, past_limits};
use super::{BranchEnd, EndFlow, ImbalanceSharing, Limit, Model, ModelError, PastLimit, PowerFlow};
use crate::network::{BusType, effective_injection};
use crate::powerflow::PowerFlowOptions;
use crate::powerflow::solver::IslandStatus;

/// How a branch past its trip limit before anything is out has to rise above what it carries then
/// to trip: a grid that runs so is not one where it trips at once.
const RISE: f64 = 1.05;

/// How often a round may be solved again to share the imbalance and hold the reactive limits. The
/// two take turns, and sharing alone takes some ten solves each time: with fewer than both need, a
/// solve ends with the limits not held.
const SOLVES: usize = 200;

#[derive(Clone, Copy, Debug)]
pub struct CascadeOptions {
    /// Where a branch without a temporary limit trips, in percent of its permanent one. One with
    /// temporary limits trips above the highest of them.
    pub trip_at: f64,
    /// How many rounds after the first may trip something.
    pub max_rounds: usize,
    /// As [`SecurityOptions::enforce_q_limits`](super::SecurityOptions::enforce_q_limits).
    pub enforce_q_limits: bool,
    pub tol: f64,
    pub max_iter: usize,
}

impl Default for CascadeOptions {
    fn default() -> Self {
        let PowerFlowOptions { tol, max_iter, .. } = Default::default();
        Self {
            trip_at: 120.0,
            max_rounds: 100,
            enforce_q_limits: false,
            tol,
            max_iter,
        }
    }
}

/// A branch that went out for what it carried.
#[derive(Clone, Debug, PartialEq)]
pub struct Trip {
    /// The end that was furthest past where it trips.
    pub at: BranchEnd,
    /// The limit it was held against. A permanent one is exceeded by more than
    /// [`CascadeOptions::trip_at`].
    pub limit: Limit,
    /// What it carried in the round before.
    pub flow: EndFlow,
}

/// The grid after the outages of one round.
#[derive(Clone, Debug)]
pub struct CascadeRound {
    /// What tripped; empty in the first round, whose outages are the ones given.
    pub tripped: Vec<Trip>,
    /// Load taken off in this round where the generators of an island cannot feed all of it, MW.
    pub shed: f64,
    /// Load without supply that had one before the cascade, MW: of all rounds so far, without what
    /// was shed of it before.
    pub dark: f64,
    /// Load that is still fed, MW.
    pub served: f64,
    /// The generators past a limit for the imbalance they share.
    pub past_limits: Vec<PastLimit>,
    /// Not a solution if the cascade ended [`Unsolved`](CascadeEnd::Unsolved) with this round.
    pub flow: PowerFlow<f64>,
}

/// Why a cascade goes no further.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CascadeEnd {
    /// Nothing else is past where it trips.
    Settled,
    /// The power flow of the last round found no solution. The nodes of the islands without one.
    Unsolved(Vec<String>),
    /// [`CascadeOptions::max_rounds`] were not enough.
    Rounds,
}

/// A cascade under way, from [`Model::cascade`]: an iterator over its rounds, each solved when it is
/// asked for. After an error there are no more.
#[derive(Debug)]
pub struct Cascade {
    model: Model,
    options: CascadeOptions,
    /// Where each limited end trips, as a share of [`Held::share`].
    trips_at: BTreeMap<BranchEnd, f64>,
    limits: BTreeMap<BranchEnd, Vec<Limit>>,
    base: PowerFlow<f64>,
    /// The angles of the last solution, for the nodes that become references.
    angles: HashMap<String, f64>,
    /// What trips in the next round.
    next: Vec<Trip>,
    rounds: usize,
    end: Option<CascadeEnd>,
    failed: bool,
}

impl Model {
    /// Takes `out` out of service, whatever it is ([`take_out`](Self::take_out)), and then in each
    /// round every line and transformer that carries more than it trips at, until none does.
    ///
    /// Before each solve, a part of the grid cut off from its angle reference gets another: the node
    /// of its largest generator that holds a voltage. A part without one is dark. Where the
    /// generators of a part cannot feed its loads, all of these are cut alike to what they can. The
    /// rest of the imbalance the generators share by capability; where no generator can, it stays at
    /// the angle reference.
    ///
    /// An error if the model does not have all of `out`, or its power flow before the outages does
    /// not converge.
    pub fn cascade(&self, out: &[String], options: CascadeOptions) -> Result<Cascade, ModelError> {
        if !(options.trip_at > 0.0 && options.trip_at.is_finite()) {
            return Err(ModelError::Invalid(format!(
                "branches are to trip at {} % of their permanent limit",
                options.trip_at
            )));
        }
        let base = solve(self, &options)?;
        if !base.converged {
            return Err(ModelError::Invalid(format!(
                "the power flow before the outages does not converge in {} iterations",
                base.iterations
            )));
        }
        let limits = self.branch_limits();
        let flows = base.end_flows(self);
        let mut trips_at = BTreeMap::new();
        for (at, limits) in &limits {
            let before = (flows.get(at))
                .and_then(|flow| furthest(limits, flow, options.trip_at))
                .map_or(0.0, |(share, _)| share);
            let trips = if before > 1.0 { before * RISE } else { 1.0 };
            trips_at.insert(at.clone(), trips);
        }
        let mut model = self.clone();
        for id in out {
            if !model.take_out(id)? {
                return Err(ModelError::Invalid(format!(
                    "\"{id}\" is to go out, but the model does not have it"
                )));
            }
        }
        Ok(Cascade {
            angles: angles(&base),
            model,
            options,
            trips_at,
            limits,
            base,
            next: Vec::new(),
            rounds: 0,
            end: None,
            failed: false,
        })
    }
}

impl Cascade {
    /// The power flow before the outages, solved as the rounds are.
    pub fn base(&self) -> &PowerFlow<f64> {
        &self.base
    }

    /// The grid as the last round left it: what tripped out of service, the loads as they were cut.
    /// It is the one that round's flow is of.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// Why there are no more rounds; `None` while there may be.
    pub fn end(&self) -> Option<&CascadeEnd> {
        self.end.as_ref()
    }

    fn round(&mut self) -> Result<CascadeRound, ModelError> {
        let tripped = std::mem::take(&mut self.next);
        for trip in &tripped {
            self.model.take_out(&trip.at.branch)?;
        }
        self.refer()?;
        let shed = self.shed()?;
        let flow = solve(&self.model, &self.options)?;

        let (mut dark, mut served) = (0.0, 0.0);
        for (_, load) in self.model.loads.iter().filter(|(_, l)| l.in_service) {
            let p = load.p.total().max(0.0);
            if flow.voltages.contains(&load.node) {
                served += p;
            } else if self.base.voltages.contains(&load.node) {
                dark += p;
            }
        }
        if flow.converged {
            self.angles = angles(&flow);
            self.next = self.overloaded(&flow);
            if self.next.is_empty() {
                self.end = Some(CascadeEnd::Settled);
            } else if self.rounds >= self.options.max_rounds {
                self.end = Some(CascadeEnd::Rounds);
            }
        } else {
            let failed = |status| {
                !matches!(
                    status,
                    IslandStatus::Converged | IslandStatus::NoReferenceBus
                )
            };
            let islands = flow.islands.iter().filter(|i| failed(i.status));
            let nodes = islands.flat_map(|i| i.nodes.iter().cloned()).collect();
            self.end = Some(CascadeEnd::Unsolved(nodes));
        }
        self.rounds += 1;
        let past_limits = if flow.converged {
            past_limits(&self.model, &flow, None)
        } else {
            Vec::new()
        };
        Ok(CascadeRound {
            tripped,
            shed,
            dark,
            served,
            past_limits,
            flow,
        })
    }

    /// The branches past where they trip, each at the end furthest past it.
    fn overloaded(&self, flow: &PowerFlow<f64>) -> Vec<Trip> {
        let flows = flow.end_flows(&self.model);
        let mut found: BTreeMap<&str, (f64, Trip)> = BTreeMap::new();
        for (at, trips_at) in &self.trips_at {
            let Some(flow) = flows.get(at) else { continue };
            let Some((share, limit)) = furthest(&self.limits[at], flow, self.options.trip_at)
            else {
                continue;
            };
            let past = share / trips_at;
            if past > 1.0 && found.get(at.branch.as_str()).is_none_or(|(p, _)| past > *p) {
                let trip = Trip {
                    at: at.clone(),
                    limit,
                    flow: *flow,
                };
                found.insert(&at.branch, (past, trip));
            }
        }
        found.into_values().map(|(_, trip)| trip).collect()
    }

    /// Gives each part of the grid without an angle reference one, if a generator there holds a
    /// voltage.
    fn refer(&mut self) -> Result<(), ModelError> {
        let network = self.model.balanced()?;
        let mut parts = joined(&network);
        let topology = &network.topology;
        let bus_of = |node: &str| {
            let at = self.model.nodes.position(node)?;
            topology.bus_of_node[at]
        };
        let references: Vec<usize> = (0..network.buses.len())
            .filter(|&bus| network.buses[bus].bus_type == BusType::Slack)
            .collect();
        let supplied: HashSet<usize> = references.iter().map(|&bus| parts.find(bus)).collect();
        let mut best: BTreeMap<usize, (f64, &str)> = BTreeMap::new();
        for (_, g) in self.model.generators.iter() {
            let Some(bus) = bus_of(&g.node).filter(|_| g.in_service && g.voltage.is_some()) else {
                continue;
            };
            // What had no supply before the outages gets none by them.
            if !self.base.voltages.contains(&g.node) {
                continue;
            }
            let part = parts.find(bus);
            let p = g.p_max.unwrap_or_else(|| g.p.total());
            if !supplied.contains(&part) && best.get(&part).is_none_or(|(most, _)| p > *most) {
                best.insert(part, (p, &g.node));
            }
        }
        if best.is_empty() {
            return Ok(());
        }
        let mut new: Vec<String> = best.values().map(|(_, node)| node.to_string()).collect();
        // A model without a reference is solved from the first bus where a voltage is held, but only
        // while no node is one. That bus stays the reference of its part.
        let stated = (self.model.nodes.iter()).any(|(id, n)| {
            n.reference.is_some() && bus_of(id).is_some_and(|bus| references.contains(&bus))
        });
        if !stated {
            let grids = self.model.external_grids.iter();
            let at_grids: HashSet<usize> = grids
                .filter(|(_, g)| g.in_service)
                .filter_map(|(_, g)| bus_of(&g.node))
                .collect();
            let assumed = references.iter().filter(|bus| !at_grids.contains(bus));
            new.extend(assumed.filter_map(|&bus| {
                let at = topology.bus_of_node.iter().position(|b| *b == Some(bus))?;
                Some(self.model.nodes.ids()[at].clone())
            }));
        }
        for node in new {
            let angle = self.angles.get(&node).copied().unwrap_or(0.0);
            let node = self.model.nodes.get_mut(&node).expect("a node of a bus");
            node.reference = Some(angle);
        }
        Ok(())
    }

    /// Cuts the loads of each part of the grid whose generators cannot feed them, all alike, and
    /// returns by how much together, MW. Losses are not counted.
    fn shed(&mut self) -> Result<f64, ModelError> {
        let network = self.model.balanced()?;
        let mut parts = joined(&network);
        let bus_of = |node: &str| {
            let at = self.model.nodes.position(node)?;
            network.topology.bus_of_node[at]
        };
        // An external grid feeds whatever it takes, and has its own bus where it has an impedance.
        let mut unlimited: HashSet<usize> = HashSet::new();
        for (_, grid) in self.model.external_grids.iter() {
            if let Some(bus) = bus_of(&grid.node).filter(|_| grid.in_service) {
                unlimited.insert(parts.find(bus));
            }
        }
        let referenced = (network.buses.iter().enumerate())
            .filter(|(_, bus)| bus.bus_type == BusType::Slack)
            .map(|(k, _)| parts.find(k));
        let supplied: HashSet<usize> = referenced.collect();
        // What each part has left over with its generators at the most they can do.
        let mut left: HashMap<usize, f64> = HashMap::new();
        for (k, bus) in network.buses.iter().enumerate() {
            *left.entry(parts.find(k)).or_default() +=
                effective_injection(bus).0 * self.model.base_mva;
        }
        for (_, g) in self.model.generators.iter().filter(|(_, g)| g.in_service) {
            if let Some(bus) = bus_of(&g.node) {
                *left.entry(parts.find(bus)).or_default() += (capability(g) - g.p.total()).max(0.0);
            }
        }
        let mut drawn: HashMap<usize, f64> = HashMap::new();
        let mut loads: Vec<(String, usize, f64)> = Vec::new();
        for (id, load) in self.model.loads.iter().filter(|(_, l)| l.in_service) {
            let p = load.p.total();
            if let Some(bus) = bus_of(&load.node).filter(|_| p > 0.0) {
                let part = parts.find(bus);
                if left[&part] < 0.0 && supplied.contains(&part) && !unlimited.contains(&part) {
                    *drawn.entry(part).or_default() += p;
                    loads.push((id.to_string(), part, p));
                }
            }
        }
        let mut shed = 0.0;
        for (id, part, p) in loads {
            let kept = (1.0 + left[&part] / drawn[&part]).max(0.0);
            let load = self.model.loads.get_mut(&id).expect("listed above");
            load.p = scaled(load.p, kept);
            load.q = scaled(load.q, kept);
            shed += p * (1.0 - kept);
        }
        Ok(shed)
    }
}

impl Iterator for Cascade {
    type Item = Result<CascadeRound, ModelError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.end.is_some() || self.failed {
            return None;
        }
        let round = self.round();
        self.failed = round.is_err();
        Some(round)
    }
}

fn scaled(power: super::Power, by: f64) -> super::Power {
    use super::Power;
    match power {
        Power::Balanced(p) => Power::Balanced(p * by),
        Power::Phases(p) => Power::Phases(p.map(|p| p * by)),
    }
}

fn angles(flow: &PowerFlow<f64>) -> HashMap<String, f64> {
    (flow.voltages.iter())
        .map(|(id, v)| (id.to_string(), v.angle))
        .collect()
}

/// The limit that decides whether an end trips, and what flows as a share of where it does: of the
/// temporary limits the highest, and of the others the nearest, `trip_at` percent of it.
fn furthest(limits: &[Limit], flow: &EndFlow, trip_at: f64) -> Option<(f64, Limit)> {
    let highest = (limits.iter())
        .filter_map(|l| match l {
            Limit::Temporary(t) => Some(t.amps),
            _ => None,
        })
        .reduce(f64::max);
    (limits.iter())
        .filter_map(|limit| {
            let trips = match limit {
                Limit::Temporary(t) => (Some(t.amps) == highest).then_some(100.0)?,
                // For a while it carries more current than for good.
                Limit::Current(_) => highest.is_none().then_some(trip_at)?,
                Limit::Power(_) => trip_at,
            };
            Some((limit.percent(flow) / trips, *limit))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
}

fn solve(model: &Model, options: &CascadeOptions) -> Result<PowerFlow<f64>, ModelError> {
    let distribute_slack = match model.slack_distribution(ImbalanceSharing::Capability) {
        // No generator participates, as in a grid fed from outside.
        Err(ModelError::Missing { .. }) => None,
        found => found?,
    };
    model.power_flow(PowerFlowOptions {
        enforce_q_limits: options.enforce_q_limits,
        distribute_slack,
        tol: options.tol,
        max_iter: options.max_iter,
        max_outer_iter: SOLVES,
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ExternalGrid, Generator, Line, Load, Node, TemporaryLimit};

    /// Three like lines from `a`, which a grid feeds, to `b`, where 120 MW are drawn: 40 each.
    /// They may carry `mva`.
    fn three_lines(mva: [f64; 3]) -> Model {
        let mut model = Model::default();
        for id in ["a", "b"] {
            model.nodes.insert(id, Node::new(110.0));
        }
        (model.external_grids).insert("grid", ExternalGrid::ideal("a", 110.0));
        for (id, mva) in ["one", "two", "three"].into_iter().zip(mva) {
            let mut line = Line::new("a", "b", 0.01, 0.1);
            line.rating_mva = Some(mva);
            model.lines.insert(id, line);
        }
        model.loads.insert("load", Load::new("b", 120.0, 0.0));
        model
    }

    fn generator(node: &str, p: f64, p_max: f64) -> Generator {
        let mut g = Generator::new(node, p, 0.0);
        g.voltage = Some(110.0);
        (g.p_min, g.p_max) = (Some(0.0), Some(p_max));
        g
    }

    /// Two pairs of a machine and a load, joined by one line that carries 40 MW from `a` to `b`.
    fn two_halves(p_max_b: f64) -> Model {
        let mut model = Model::default();
        for id in ["a", "a2", "b", "b2"] {
            model.nodes.insert(id, Node::new(110.0));
        }
        model.nodes.get_mut("a").unwrap().reference = Some(0.0);
        for (id, from, to) in [
            ("in a", "a", "a2"),
            ("tie", "a2", "b2"),
            ("in b", "b", "b2"),
        ] {
            model.lines.insert(id, Line::new(from, to, 0.01, 0.1));
        }
        model.generators.insert("ga", generator("a", 100.0, 200.0));
        (model.generators).insert("gb", generator("b", 20.0, p_max_b));
        model.loads.insert("la", Load::new("a2", 60.0, 6.0));
        model.loads.insert("lb", Load::new("b2", 60.0, 6.0));
        model
    }

    fn run(model: &Model, out: &str, options: CascadeOptions) -> (Vec<CascadeRound>, CascadeEnd) {
        let mut cascade = model.cascade(&[out.to_string()], options).unwrap();
        let rounds = cascade.by_ref().map(|r| r.unwrap()).collect();
        (rounds, cascade.end().unwrap().clone())
    }

    fn tripped(round: &CascadeRound) -> Vec<&str> {
        round.tripped.iter().map(|t| &*t.at.branch).collect()
    }

    #[test]
    fn overloads_trip_round_by_round_until_the_load_is_dark() {
        // 60 on each of two trips the second at 48; 120 on the last trips it at 96.
        let model = three_lines([100.0, 40.0, 80.0]);
        let (rounds, end) = run(&model, "one", CascadeOptions::default());
        let by_round: Vec<_> = rounds.iter().map(tripped).collect();
        assert_eq!(by_round, [vec![], vec!["two"], vec!["three"]]);
        assert_eq!(end, CascadeEnd::Settled);
        let limit = rounds[1].tripped[0].limit;
        assert_eq!(limit, Limit::Power(40.0));
        let percent = limit.percent(&rounds[1].tripped[0].flow);
        assert!((percent - 150.0).abs() < 1.0, "{percent}");
        let load: Vec<_> = rounds.iter().map(|r| (r.served, r.dark, r.shed)).collect();
        assert_eq!(
            load,
            [(120.0, 0.0, 0.0), (120.0, 0.0, 0.0), (0.0, 120.0, 0.0)]
        );
    }

    #[test]
    fn a_branch_trips_only_past_where_it_does() {
        let (rounds, end) = run(&three_lines([60.0; 3]), "one", CascadeOptions::default());
        assert_eq!((rounds.len(), end), (1, CascadeEnd::Settled));
        let options = CascadeOptions {
            trip_at: 95.0,
            ..Default::default()
        };
        let (rounds, _) = run(&three_lines([60.0; 3]), "one", options);
        assert_eq!(tripped(&rounds[1]), ["three", "two"]);
    }

    #[test]
    fn the_highest_temporary_limit_decides_over_the_permanent_one() {
        let mut model = three_lines([1000.0; 3]);
        // 60 MW are 315 A, more than 120 % of 250.
        let two = model.lines.get_mut("two").unwrap();
        two.rating_a = [Some(250.0), None];
        let of = |amps, seconds| TemporaryLimit {
            amps,
            duration: Some(seconds),
        };
        two.temporary_a[0] = vec![of(350.0, 60.0), of(305.0, 600.0)];
        let (rounds, _) = run(&model, "one", CascadeOptions::default());
        assert_eq!(rounds.len(), 1);
        (model.lines.get_mut("two").unwrap()).temporary_a[0] = vec![of(310.0, 60.0)];
        let (rounds, _) = run(&model, "one", CascadeOptions::default());
        assert_eq!(tripped(&rounds[1]), ["two"]);
    }

    #[test]
    fn what_is_overloaded_before_trips_only_if_it_rises() {
        // `two` carries 40 on 20 before, and as much after `far` is out.
        let mut model = three_lines([1000.0, 20.0, 1000.0]);
        model.nodes.insert("c", Node::new(110.0));
        (model.lines).insert("far", Line::new("a", "c", 0.01, 0.1));
        let (rounds, _) = run(&model, "far", CascadeOptions::default());
        assert_eq!(rounds.len(), 1);
        let (rounds, _) = run(&model, "one", CascadeOptions::default());
        assert_eq!(tripped(&rounds[1]), ["two"]);
    }

    #[test]
    fn both_parts_of_a_split_grid_run_on() {
        for stated in [true, false] {
            let mut model = two_halves(100.0);
            if !stated {
                model.nodes.get_mut("a").unwrap().reference = None;
            }
            let (rounds, end) = run(&model, "tie", CascadeOptions::default());
            let [round] = rounds.as_slice() else {
                panic!("{}", rounds.len())
            };
            assert_eq!(end, CascadeEnd::Settled);
            assert_eq!((round.served, round.shed, round.dark), (120.0, 0.0, 0.0));
            let p = |id: &str| round.flow.generators.get(id).unwrap().p;
            assert!((p("ga") - 60.0).abs() < 0.1, "{}", p("ga"));
            assert!((p("gb") - 60.0).abs() < 0.1, "{}", p("gb"));
        }
    }

    #[test]
    fn what_had_no_supply_before_gets_none() {
        let mut model = two_halves(100.0);
        for id in ["c", "c2"] {
            model.nodes.insert(id, Node::new(110.0));
        }
        (model.lines).insert("apart", Line::new("c", "c2", 0.01, 0.1));
        (model.generators).insert("gc", generator("c", 10.0, 50.0));
        model.loads.insert("lc", Load::new("c2", 10.0, 0.0));
        let (rounds, _) = run(&model, "tie", CascadeOptions::default());
        assert_eq!((rounds[0].served, rounds[0].dark), (120.0, 0.0));
        assert!(!rounds[0].flow.voltages.contains("c"));
    }

    #[test]
    fn load_is_cut_to_what_the_generators_left_can_feed() {
        let model = two_halves(45.0);
        let mut cascade = (model.cascade(&["tie".into()], CascadeOptions::default())).unwrap();
        let round = cascade.next().unwrap().unwrap();
        assert!((round.shed - 15.0).abs() < 1e-9, "{}", round.shed);
        assert!((round.served - 105.0).abs() < 1e-9, "{}", round.served);
        let load = cascade.model().loads.get("lb").unwrap();
        assert!((load.q.total() - 4.5).abs() < 1e-9);
        assert!((cascade.model().loads.get("la").unwrap().p.total() - 60.0).abs() < 1e-9);
        // Without a generator there, none of it is.
        let mut model = two_halves(45.0);
        model.generators.remove("gb");
        let (rounds, _) = run(&model, "tie", CascadeOptions::default());
        assert_eq!((rounds[0].shed, rounds[0].dark), (0.0, 60.0));
    }

    #[test]
    fn a_round_without_a_solution_is_the_last() {
        // 1000 MW over 50 ohm at 110 kV: more than the line can bring.
        let mut model = three_lines([1e6; 3]);
        model.lines.get_mut("two").unwrap().x = 50.0;
        model.lines.remove("three");
        model.loads.get_mut("load").unwrap().p = 1000.0.into();
        let (rounds, end) = run(&model, "one", CascadeOptions::default());
        assert_eq!(rounds.len(), 1);
        assert!(!rounds[0].flow.converged);
        assert_eq!(end, CascadeEnd::Unsolved(vec!["a".into(), "b".into()]));
    }

    #[test]
    fn reactive_limits_hold_while_the_imbalance_is_shared() {
        let mut model = two_halves(100.0);
        model.loads.get_mut("lb").unwrap().q = 40.0.into();
        let gb = model.generators.get_mut("gb").unwrap();
        (gb.q_min, gb.q_max) = (Some(-10.0), Some(10.0));
        let q = |enforce_q_limits| {
            let options = CascadeOptions {
                enforce_q_limits,
                ..Default::default()
            };
            let cascade = model.cascade(&[], options).unwrap();
            cascade.base().generators.get("gb").unwrap().q
        };
        assert!(q(false) > 15.0, "{}", q(false));
        assert!((q(true) - 10.0).abs() < 1e-6, "{}", q(true));
    }

    #[test]
    fn it_ends_after_the_rounds_it_may_take() {
        let options = CascadeOptions {
            max_rounds: 1,
            ..Default::default()
        };
        let (rounds, end) = run(&three_lines([100.0, 40.0, 80.0]), "one", options);
        assert_eq!((rounds.len(), end), (2, CascadeEnd::Rounds));
    }

    #[test]
    fn what_the_model_does_not_have_cannot_go_out() {
        let model = three_lines([100.0; 3]);
        assert!(
            model
                .cascade(&["elsewhere".into()], Default::default())
                .is_err()
        );
    }
}
