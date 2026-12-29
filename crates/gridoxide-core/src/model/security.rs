//! Security analysis: the grid as it is and after each contingency, held against what its branches
//! may carry.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::str::FromStr;

use rayon::prelude::*;

use super::{Ends, Model, ModelError, PowerFlow, Table, TemporaryLimit};
use crate::network::topology::UnionFind;
use crate::powerflow::PowerFlowOptions;
use crate::powerflow::outerloop::SlackDistribution;

/// Who takes up the difference between what is scheduled and what the grid needs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ImbalanceSharing {
    /// The generators in service that participate, by their `p_max`.
    #[default]
    Capability,
    /// What is at the angle reference.
    Reference,
    /// The nodes where a generator holds a voltage, each alike.
    Equal,
}

impl ImbalanceSharing {
    pub fn name(self) -> &'static str {
        match self {
            Self::Capability => "capability",
            Self::Reference => "reference",
            Self::Equal => "equal",
        }
    }
}

impl FromStr for ImbalanceSharing {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, String> {
        [Self::Capability, Self::Reference, Self::Equal]
            .into_iter()
            .find(|sharing| sharing.name() == name)
            .ok_or_else(|| {
                format!(
                    "unknown imbalance sharing '{name}', expected 'capability', 'reference' or \
                     'equal'"
                )
            })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SecurityOptions {
    pub sharing: ImbalanceSharing,
    /// Off by default: a grid whose voltage targets its reactive limits cannot all hold does not
    /// converge with them, in the base case and so everywhere.
    pub enforce_q_limits: bool,
    pub tol: f64,
    pub max_iter: usize,
}

impl Default for SecurityOptions {
    fn default() -> Self {
        let PowerFlowOptions { tol, max_iter, .. } = Default::default();
        Self {
            sharing: ImbalanceSharing::default(),
            enforce_q_limits: false,
            tol,
            max_iter,
        }
    }
}

/// Equipment that goes out of service together.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Contingency {
    pub name: Option<String>,
    /// Ids of whatever the model has: branches, generators, loads, nodes, switches, DC equipment.
    pub out: Vec<String>,
}

/// Remedial actions applied after a contingency.
#[derive(Clone, Debug)]
pub struct Curative {
    /// What they are called.
    pub actions: Vec<String>,
    /// The grid with them applied. The contingency's equipment goes out of service in it as well.
    pub model: Model,
}

/// One end of a line or transformer, counted from 0 in the order the model has them.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BranchEnd {
    pub branch: String,
    pub end: usize,
}

/// What flows into a branch at one end.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EndFlow {
    /// MW and MVAr.
    pub p: f64,
    pub q: f64,
    pub amps: f64,
}

/// What a branch may carry at one end.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Limit {
    /// For good, A.
    Current(f64),
    /// For a while.
    Temporary(TemporaryLimit),
    /// For good, MVA.
    Power(f64),
}

impl Limit {
    /// What flows as a share of the limit, in percent: 1100 A on 1000 A is 110.
    pub fn percent(&self, flow: &EndFlow) -> f64 {
        100.0
            * match self {
                Self::Current(amps) => flow.amps / amps,
                Self::Temporary(limit) => flow.amps / limit.amps,
                Self::Power(mva) => flow.p.hypot(flow.q) / mva,
            }
    }
}

/// A limit a branch exceeds at one end.
#[derive(Clone, Debug, PartialEq)]
pub struct Violation {
    /// `None` in the base case.
    pub contingency: Option<String>,
    /// The remedial actions applied after the contingency; empty before any.
    pub applied: Vec<String>,
    pub at: BranchEnd,
    pub limit: Limit,
    pub flow: EndFlow,
}

impl Violation {
    pub fn percent(&self) -> f64 {
        self.limit.percent(&self.flow)
    }
}

/// The highest current at an end with a limit after any one contingency: how close one within its
/// limits after all of them comes to them.
#[derive(Clone, Debug, PartialEq)]
pub struct Worst {
    pub contingency: String,
    pub flow: EndFlow,
}

impl Worst {
    /// Whether this is worse than `other`. Of as much after two contingencies it is the one whose
    /// id comes first, so that analyses of parts of the contingencies merge into what one gives, in
    /// any order.
    pub fn beats(&self, other: &Self) -> bool {
        let key = |w: &Self| (w.flow.amps, std::cmp::Reverse(w.contingency.clone()));
        key(self) > key(other)
    }
}

/// A generator that balancing the grid moved past one of its limits.
#[derive(Clone, Debug, PartialEq)]
pub struct PastLimit {
    pub contingency: Option<String>,
    pub generator: String,
    /// MW.
    pub p: f64,
    pub limit: f64,
}

#[derive(Clone, Debug)]
pub struct SecurityAnalysis {
    pub sharing: ImbalanceSharing,
    pub base: PowerFlow<f64>,
    /// What flows at each end in the base case.
    pub base_flows: BTreeMap<BranchEnd, EndFlow>,
    /// By contingency, the base case first, and then by branch.
    pub violations: Vec<Violation>,
    /// By end with a limit, before curative actions. What a contingency takes out is not counted
    /// after it.
    pub worst: BTreeMap<BranchEnd, Worst>,
    pub solved: usize,
    /// The contingencies whose power flow did not converge.
    pub stalled: Vec<String>,
    /// The contingencies of equipment the model does not have: these were not solved.
    pub absent: Vec<String>,
    /// The contingencies solved again after their curative actions.
    pub curative_solved: usize,
    pub curative_stalled: Vec<String>,
    pub past_limits: Vec<PastLimit>,
}

impl PowerFlow<f64> {
    /// What flows into each line and transformer at each of its ends. `model` is the one this is
    /// the result of.
    pub fn end_flows(&self, model: &Model) -> BTreeMap<BranchEnd, EndFlow> {
        let mut found = BTreeMap::new();
        let mut add = |branch: &str, end: usize, node: &String, p: f64, q: f64| {
            let kv = self.voltages.get(node).map_or(0.0, |v| v.kv);
            let amps = if kv > 0.0 {
                p.hypot(q) * 1e3 / (3f64.sqrt() * kv)
            } else {
                0.0
            };
            let branch = branch.to_string();
            found.insert(BranchEnd { branch, end }, EndFlow { p, q, amps });
        };
        for ((id, l), (_, flows)) in model.lines.iter().zip(self.lines.iter()) {
            for (end, (node, f)) in [&l.from, &l.to].into_iter().zip(flows).enumerate() {
                add(id, end, node, f.p, f.q);
            }
        }
        for ((id, t), (_, flows)) in model.transformers.iter().zip(self.transformers.iter()) {
            for (end, (node, f)) in [&t.from, &t.to].into_iter().zip(flows).enumerate() {
                add(id, end, node, f.p, f.q);
            }
        }
        for ((id, t), (_, flows)) in model.transformers3.iter().zip(self.transformers3.iter()) {
            for (end, (node, f)) in t.nodes.iter().zip(flows).enumerate() {
                add(id, end, node, f.p, f.q);
            }
        }
        found
    }
}

impl Model {
    /// What each line and transformer may carry at each end. An end without a limit is not in it.
    ///
    /// A temporary limit allows more than the permanent one, so one that does not is left out. So is
    /// one of zero, which files write where they have none.
    pub fn branch_limits(&self) -> BTreeMap<BranchEnd, Vec<Limit>> {
        let mut found = BTreeMap::new();
        let mut add = |branch: &str,
                       mva: Option<f64>,
                       permanent: &[Option<f64>],
                       temporary: &[Vec<TemporaryLimit>]| {
            for (end, (amps, temporary)) in permanent.iter().zip(temporary).enumerate() {
                let amps = amps.filter(|a| *a > 0.0);
                let mut limits: Vec<Limit> = amps.map(Limit::Current).into_iter().collect();
                let above = |t: &&TemporaryLimit| t.amps > amps.unwrap_or(0.0);
                limits.extend(
                    temporary
                        .iter()
                        .filter(above)
                        .copied()
                        .map(Limit::Temporary),
                );
                limits.extend(mva.filter(|s| *s > 0.0).map(Limit::Power));
                if !limits.is_empty() {
                    let branch = branch.to_string();
                    found.insert(BranchEnd { branch, end }, limits);
                }
            }
        };
        for (id, l) in self.lines.iter() {
            add(id, l.rating_mva, &l.rating_a, &l.temporary_a);
        }
        for (id, t) in self.transformers.iter() {
            add(id, t.rating_mva, &t.rating_a, &t.temporary_a);
        }
        for (id, t) in self.transformers3.iter() {
            add(id, None, &t.rating_a, &t.temporary_a);
        }
        found
    }

    /// What [`PowerFlowOptions::distribute_slack`] takes for the generators to share the imbalance;
    /// `None` leaves it to the angle reference. Generators at one node share by their `p_max`.
    pub fn slack_distribution(
        &self,
        sharing: ImbalanceSharing,
    ) -> Result<Option<SlackDistribution>, ModelError> {
        self.balanced()?.slack_distribution(self, sharing)
    }

    /// Takes equipment out of service, of whatever kind it is; a switch is opened. Whether the model
    /// has it. An error if two kinds have an element with this id.
    pub fn take_out(&mut self, id: &str) -> Result<bool, ModelError> {
        let has = [
            self.nodes.contains(id),
            self.switches.contains(id),
            self.lines.contains(id),
            self.transformers.contains(id),
            self.transformers3.contains(id),
            self.loads.contains(id),
            self.generators.contains(id),
            self.external_grids.contains(id),
            self.shunts.contains(id),
            self.dc_lines.contains(id),
            self.converters.contains(id),
        ];
        match has.iter().filter(|has| **has).count() {
            0 => return Ok(false),
            1 => {}
            _ => {
                return Err(ModelError::Invalid(format!(
                    "\"{id}\" is the id of more than one kind of element, so which is out of \
                     service is not clear"
                )));
            }
        }
        if let Some(e) = self.nodes.get_mut(id) {
            e.in_service = false;
        } else if let Some(e) = self.switches.get_mut(id) {
            e.open = true;
        } else if let Some(e) = self.lines.get_mut(id) {
            e.in_service = Ends([false; 2]);
        } else if let Some(e) = self.transformers.get_mut(id) {
            e.in_service = Ends([false; 2]);
        } else if let Some(e) = self.transformers3.get_mut(id) {
            e.in_service = Ends([false; 3]);
        } else if let Some(e) = self.loads.get_mut(id) {
            e.in_service = false;
        } else if let Some(e) = self.generators.get_mut(id) {
            e.in_service = false;
        } else if let Some(e) = self.external_grids.get_mut(id) {
            e.in_service = false;
        } else if let Some(e) = self.shunts.get_mut(id) {
            e.in_service = false;
        } else if let Some(e) = self.dc_lines.get_mut(id) {
            e.in_service = false;
        } else if let Some(e) = self.converters.get_mut(id) {
            e.in_service = false;
        }
        Ok(true)
    }

    /// The contingencies of an N-1 analysis: each line and each transformer in service, alone, under
    /// its own id.
    pub fn single_outages(&self) -> Table<Contingency> {
        let lines = self
            .lines
            .iter()
            .map(|(id, l)| (id, &l.name, l.in_service.0.contains(&true)));
        let two =
            (self.transformers.iter()).map(|(id, t)| (id, &t.name, t.in_service.0.contains(&true)));
        let three = (self.transformers3.iter())
            .map(|(id, t)| (id, &t.name, t.in_service.0.contains(&true)));
        let mut found = Table::default();
        for (id, name, _) in lines.chain(two).chain(three).filter(|(_, _, on)| *on) {
            let contingency = Contingency {
                name: name.clone(),
                out: vec![id.to_string()],
            };
            found.insert(id, contingency);
        }
        found
    }

    /// Solves the grid as it is and after each contingency, and after each in `curative` once more,
    /// and holds what flows against the limits of the branches.
    ///
    /// Each state is a balanced power flow of its own, from the model: one contingency knows nothing
    /// of another. What a contingency cuts off from every source carries nothing. Where it takes
    /// what held the angle reference, the largest generator left takes its place.
    ///
    /// A contingency that does not converge is in [`SecurityAnalysis::stalled`]. A base case that
    /// does not is an error.
    pub fn security_analysis(
        &self,
        contingencies: &Table<Contingency>,
        curative: &Table<Curative>,
        options: SecurityOptions,
    ) -> Result<SecurityAnalysis, ModelError> {
        let limits = self.branch_limits();
        let base = self.state(options)?;
        if !base.converged {
            return Err(ModelError::Invalid(format!(
                "the base case does not converge in {} iterations",
                base.iterations
            )));
        }
        let base_flows = base.end_flows(self);
        let mut analysis = SecurityAnalysis {
            sharing: options.sharing,
            violations: violations(&base_flows, &limits, None, &[]),
            past_limits: past_limits(self, &base, None),
            worst: BTreeMap::new(),
            solved: 0,
            stalled: Vec::new(),
            absent: Vec::new(),
            curative_solved: 0,
            curative_stalled: Vec::new(),
            base,
            base_flows,
        };
        // Each contingency is a model and a power flow of its own, so they run in parallel; what
        // they found is gathered in their order.
        let found: Vec<_> = (contingencies.iter().collect::<Vec<_>>())
            .into_par_iter()
            .map(|(id, contingency)| {
                let after = self.after(contingency, options)?;
                let converged = after.as_ref().is_some_and(|(_, _, state)| state.converged);
                let cured = match curative.get(id).filter(|_| converged) {
                    Some(curative) => Some(curative.model.after(contingency, options)?),
                    None => None,
                };
                Ok((id, after, cured))
            })
            .collect::<Result<_, ModelError>>()?;
        for (id, after, cured) in found {
            let Some((model, flows, state)) = after else {
                analysis.absent.push(id.to_string());
                continue;
            };
            if !state.converged {
                analysis.stalled.push(id.to_string());
                continue;
            }
            analysis.solved += 1;
            analysis
                .violations
                .extend(violations(&flows, &limits, Some(id), &[]));
            analysis
                .past_limits
                .extend(past_limits(&model, &state, Some(id)));
            for (at, flow) in flows {
                if !limits.contains_key(&at) {
                    continue;
                }
                let contingency = id.to_string();
                let candidate = Worst { contingency, flow };
                if (analysis.worst.get(&at)).is_none_or(|kept| candidate.beats(kept)) {
                    analysis.worst.insert(at, candidate);
                }
            }

            let (Some(curative), Some(cured)) = (curative.get(id), cured) else {
                continue;
            };
            let Some((model, flows, state)) = cured else {
                return Err(ModelError::Invalid(format!(
                    "the grid after the curative actions of contingency \"{id}\" does not have what \
                     it takes out"
                )));
            };
            if !state.converged {
                analysis.curative_stalled.push(id.to_string());
                continue;
            }
            analysis.curative_solved += 1;
            let limits = curative.model.branch_limits();
            analysis
                .violations
                .extend(violations(&flows, &limits, Some(id), &curative.actions));
            analysis
                .past_limits
                .extend(past_limits(&model, &state, Some(id)));
        }
        analysis.violations.sort_by(|a, b| {
            (&a.contingency, &a.applied, &a.at).cmp(&(&b.contingency, &b.applied, &b.at))
        });
        Ok(analysis)
    }

    fn state(&self, options: SecurityOptions) -> Result<PowerFlow<f64>, ModelError> {
        self.power_flow(PowerFlowOptions {
            enforce_q_limits: options.enforce_q_limits,
            distribute_slack: self.slack_distribution(options.sharing)?,
            tol: options.tol,
            max_iter: options.max_iter,
            ..Default::default()
        })
    }

    /// The grid after a contingency, what its branches carry but for those that are out, and its
    /// power flow. `None` if the model does not have all that is to go out.
    #[allow(clippy::type_complexity)]
    fn after(
        &self,
        contingency: &Contingency,
        options: SecurityOptions,
    ) -> Result<Option<(Model, BTreeMap<BranchEnd, EndFlow>, PowerFlow<f64>)>, ModelError> {
        let mut model = self.clone();
        for id in &contingency.out {
            if !model.take_out(id)? {
                return Ok(None);
            }
        }
        model.move_references(self)?;
        let state = model.state(options)?;
        let mut flows = state.end_flows(&model);
        let out: HashSet<&String> = contingency.out.iter().collect();
        flows.retain(|at, _| !out.contains(&at.branch));
        Ok(Some((model, flows, state)))
    }

    /// Gives a part of the grid that lost what held its angle reference another one: the largest
    /// generator that holds a voltage, in the largest piece if the part is in pieces now.
    fn move_references(&mut self, before: &Model) -> Result<(), ModelError> {
        let old = before.balanced()?;
        let bus_before = |node: &str| {
            let at = before.nodes.position(node)?;
            old.topology.bus_of_node[at]
        };
        let held_by = |g: &super::Generator| g.voltage_node.as_ref().unwrap_or(&g.node).clone();
        let mut held: HashSet<usize> = HashSet::new();
        for (_, grid) in self.external_grids.iter().filter(|(_, g)| g.in_service) {
            held.extend(bus_before(&grid.node));
        }
        for (_, g) in self.generators.iter() {
            let on = |node: &str| self.nodes.get(node).is_some_and(|n| n.in_service);
            if g.in_service && g.voltage.is_some() && on(&g.node) && on(&held_by(g)) {
                // It can have the reference at its own node too, and holds the other from there.
                held.extend(bus_before(&held_by(g)));
                held.extend(bus_before(&g.node));
            }
        }
        let lost: Vec<(String, f64, usize)> = (before.nodes.iter())
            .filter_map(|(id, node)| Some((id.to_string(), node.reference?, bus_before(id)?)))
            .filter(|(_, _, bus)| !held.contains(bus))
            .collect();
        if lost.is_empty() {
            return Ok(());
        }
        let new = self.balanced()?;
        let (mut parts, mut pieces) = (joined(&old), joined(&new));
        let mut size: HashMap<usize, usize> = HashMap::new();
        for bus in 0..new.buses.len() {
            *size.entry(pieces.find(bus)).or_default() += 1;
        }
        for (reference, angle, bus) in lost {
            let part = parts.find(bus);
            let mut best: Option<(usize, f64, String)> = None;
            for (_, g) in self.generators.iter() {
                let node = &g.node;
                let after = self.nodes.position(node).expect("a generator's node");
                let Some(after) = new.topology.bus_of_node[after]
                    .filter(|_| g.in_service && g.voltage.is_some())
                    .filter(|_| bus_before(node).is_some_and(|b| parts.find(b) == part))
                else {
                    continue;
                };
                let piece = size[&pieces.find(after)];
                let p = g.p_max.unwrap_or_else(|| g.p.total());
                if best.as_ref().is_none_or(|b| (piece, p) > (b.0, b.1)) {
                    best = Some((piece, p, node.clone()));
                }
            }
            if let Some((_, _, node)) = best {
                let old = self.nodes.get_mut(&reference).expect("a node of both");
                old.reference = None;
                let new = self.nodes.get_mut(&node).expect("found above");
                new.reference = Some(angle);
            }
        }
        Ok(())
    }
}

/// The buses that branches join.
pub(super) fn joined(network: &super::BalancedNetwork) -> UnionFind {
    let mut found = UnionFind::new(network.buses.len());
    for line in &network.lines {
        found.union(line.from, line.to);
    }
    for t in &network.transformers {
        if t.from_status != 0 && t.to_status != 0 {
            found.union(t.from, t.to);
        }
    }
    found
}

fn violations(
    flows: &BTreeMap<BranchEnd, EndFlow>,
    limits: &BTreeMap<BranchEnd, Vec<Limit>>,
    contingency: Option<&str>,
    applied: &[String],
) -> Vec<Violation> {
    let mut found = Vec::new();
    for (at, limits) in limits {
        let Some(flow) = flows.get(at) else { continue };
        for limit in limits.iter().filter(|l| l.percent(flow) > 100.0) {
            found.push(Violation {
                contingency: contingency.map(str::to_string),
                applied: applied.to_vec(),
                at: at.clone(),
                limit: *limit,
                flow: *flow,
            });
        }
    }
    found
}

/// The generators that feed in other than scheduled, and past a limit.
pub(super) fn past_limits(
    model: &Model,
    state: &PowerFlow<f64>,
    contingency: Option<&str>,
) -> Vec<PastLimit> {
    // MW: above what the solves leave open at their tolerance.
    const NOTICED: f64 = 1e-3;
    let mut found = Vec::new();
    for (id, g) in model.generators.iter() {
        let Some(p) = state.generators.get(id).map(|f| f.p) else {
            continue;
        };
        if (p - g.p.total()).abs() < NOTICED {
            continue;
        }
        let above = g.p_max.filter(|max| p > max + NOTICED);
        if let Some(limit) = above.or(g.p_min.filter(|min| p < min - NOTICED)) {
            found.push(PastLimit {
                contingency: contingency.map(str::to_string),
                generator: id.to_string(),
                p,
                limit,
            });
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ExternalGrid, Generator, Line, Load, Node};

    fn at(branch: &str, end: usize) -> BranchEnd {
        BranchEnd {
            branch: branch.into(),
            end,
        }
    }

    /// A grid at `a`, and two like lines to `b`, where 80 MW are drawn: 40 each, about 210 A.
    fn two_lines() -> Model {
        let mut model = Model::default();
        for id in ["a", "b"] {
            model.nodes.insert(id, Node::new(110.0));
        }
        let grid = ExternalGrid::ideal("a", 110.0);
        model.external_grids.insert("grid", grid);
        for id in ["one", "two"] {
            model.lines.insert(id, Line::new("a", "b", 0.1, 1.0));
        }
        model.loads.insert("load", Load::new("b", 80.0, 0.0));
        model
    }

    fn analyse(model: &Model, curative: &Table<Curative>) -> SecurityAnalysis {
        let options = SecurityOptions {
            sharing: ImbalanceSharing::Reference,
            ..Default::default()
        };
        let outages = model.single_outages();
        model
            .security_analysis(&outages, curative, options)
            .unwrap()
    }

    #[test]
    fn a_line_is_overloaded_once_the_other_is_out() {
        let mut model = two_lines();
        let one = model.lines.get_mut("one").unwrap();
        one.rating_a = [Some(300.0), None];
        one.temporary_a[0] = vec![
            TemporaryLimit {
                amps: 400.0,
                duration: Some(600.0),
            },
            TemporaryLimit {
                amps: 500.0,
                duration: Some(60.0),
            },
            // Not above the permanent one, so none.
            TemporaryLimit {
                amps: 200.0,
                duration: None,
            },
        ];
        let found = analyse(&model, &Table::default());
        assert_eq!((found.solved, found.stalled.len()), (2, 0));
        let amps = 80e3 / (3f64.sqrt() * 110.0);
        assert!((found.base_flows[&at("one", 0)].amps - amps / 2.0).abs() < 1.0);
        let [permanent, temporary] = found.violations.as_slice() else {
            panic!("{:?}", found.violations);
        };
        assert_eq!(permanent.contingency.as_deref(), Some("two"));
        assert_eq!(permanent.limit, Limit::Current(300.0));
        assert!((permanent.percent() - amps / 3.0).abs() < 1.0);
        let Limit::Temporary(limit) = temporary.limit else {
            panic!("{temporary:?}");
        };
        assert_eq!(limit.duration, Some(600.0));
        // Only where there is a limit, and not the line that is out.
        assert_eq!(found.worst.keys().collect::<Vec<_>>(), [&at("one", 0)]);
        assert_eq!(found.worst[&at("one", 0)].contingency, "two");
    }

    #[test]
    fn a_limit_is_exceeded_only_above_it() {
        let flow = EndFlow {
            p: 30.0,
            q: 40.0,
            amps: 1000.0,
        };
        let exceeds = |limit: Limit| {
            let limits = BTreeMap::from([(at("l", 0), vec![limit])]);
            let flows = BTreeMap::from([(at("l", 0), flow)]);
            !violations(&flows, &limits, None, &[]).is_empty()
        };
        assert!(!exceeds(Limit::Current(1000.0)) && exceeds(Limit::Current(999.0)));
        assert!(!exceeds(Limit::Power(50.0)) && exceeds(Limit::Power(49.0)));
    }

    #[test]
    fn a_tie_goes_to_the_first_contingency_in_any_order() {
        let after = |contingency: &str, amps| Worst {
            contingency: contingency.into(),
            flow: EndFlow {
                amps,
                ..Default::default()
            },
        };
        assert!(after("b", 900.0).beats(&after("a", 400.0)));
        assert!(after("a", 900.0).beats(&after("b", 900.0)));
        assert!(!after("b", 900.0).beats(&after("a", 900.0)));
    }

    #[test]
    fn curative_actions_are_solved_after_their_contingency() {
        let mut model = two_lines();
        model.lines.get_mut("one").unwrap().rating_mva = Some(60.0);
        let mut curtailed = model.clone();
        curtailed.loads.get_mut("load").unwrap().p = 70.0.into();
        let mut curative = Table::default();
        let actions = vec!["curtail".to_string()];
        curative.insert(
            "two",
            Curative {
                actions: actions.clone(),
                model: curtailed,
            },
        );
        let found = analyse(&model, &curative);
        assert_eq!(found.curative_solved, 1);
        let p = |applied: &[String]| -> Vec<f64> {
            let of = found.violations.iter().filter(|v| v.applied == applied);
            of.map(|v| v.flow.p.abs()).collect()
        };
        let (before, after) = (p(&[]), p(&actions));
        assert_eq!((before.len(), after.len()), (2, 2), "both ends of it");
        assert!(before.iter().all(|p| (p - 80.0).abs() < 0.5), "{before:?}");
        assert!(after.iter().all(|p| (p - 70.0).abs() < 0.5), "{after:?}");
    }

    #[test]
    fn what_the_model_does_not_have_is_not_solved() {
        let model = two_lines();
        let mut contingencies = Table::default();
        let contingency = Contingency {
            name: None,
            out: vec!["one".into(), "elsewhere".into()],
        };
        contingencies.insert("c", contingency);
        let options = SecurityOptions {
            sharing: ImbalanceSharing::Reference,
            ..Default::default()
        };
        let found = model
            .security_analysis(&contingencies, &Table::default(), options)
            .unwrap();
        assert_eq!((found.solved, found.absent), (0, vec!["c".to_string()]));

        let mut twice = two_lines();
        twice.loads.insert("one", Load::new("b", 1.0, 0.0));
        assert!(twice.take_out("one").is_err());
    }

    /// Machines of 100 and 900 MW at `a`, one of 500 MW at `b`, and 1 MW of load less than is fed
    /// in.
    fn machines() -> Model {
        let mut model = two_lines();
        model.external_grids.remove("grid");
        model.nodes.get_mut("a").unwrap().reference = Some(0.0);
        for (id, node, p, p_max) in [
            ("small", "a", 10.0, 100.0),
            ("big", "a", 50.0, 900.0),
            ("other", "b", 20.0, 500.0),
        ] {
            let mut g = Generator::new(node, p, 0.0);
            g.voltage = Some(110.0);
            (g.p_min, g.p_max) = (Some(0.0), Some(p_max));
            model.generators.insert(id, g);
        }
        model.loads.get_mut("load").unwrap().p = 230.0.into();
        model
    }

    #[test]
    fn the_imbalance_goes_by_capability_to_those_in_service() {
        let mut model = machines();
        let options = SecurityOptions::default();
        let moved = |model: &Model| -> Vec<f64> {
            let state = model.state(options).unwrap();
            assert!(state.converged);
            let of = |id| state.generators.get(id).map(|f| f.p).unwrap_or(0.0);
            vec![of("small") - 10.0, of("big") - 50.0, of("other") - 20.0]
        };
        let [small, big, other] = moved(&model)[..] else {
            unreachable!()
        };
        assert!((small - 10.0).abs() < 0.1, "{small}");
        assert!((big / small - 9.0).abs() < 1e-3 && (other / small - 5.0).abs() < 1e-3);

        model.take_out("big").unwrap();
        let [small, _, other] = moved(&model)[..] else {
            unreachable!()
        };
        assert!((other / small - 5.0).abs() < 1e-3);
        // 200 MW for 600 MW of machines.
        assert!((small - 200.0 / 6.0).abs() < 0.2, "{small}");

        model.generators.get_mut("small").unwrap().p_max = Some(40.0);
        let state = model.state(options).unwrap();
        assert!(past_limits(&model, &state, None).is_empty());
        model.generators.get_mut("small").unwrap().p_min = Some(30.0);
        let state = model.state(options).unwrap();
        let [past] = &past_limits(&model, &state, Some("c"))[..] else {
            panic!("the small machine is below its least");
        };
        assert_eq!((past.generator.as_str(), past.limit), ("small", 30.0));
    }

    #[test]
    fn another_generator_takes_the_place_of_the_angle_reference() {
        let mut model = machines();
        let mut third = Generator::new("b", 0.0, 0.0);
        third.voltage = Some(110.0);
        third.p_max = Some(10.0);
        model.nodes.insert("c", Node::new(110.0));
        third.node = "c".into();
        model.lines.insert("three", Line::new("b", "c", 0.1, 1.0));
        model.generators.insert("third", third);
        let contingency = Contingency {
            name: None,
            out: vec!["small".into(), "big".into()],
        };
        let (after, _, state) = model
            .after(&contingency, SecurityOptions::default())
            .unwrap()
            .unwrap();
        assert!(state.converged);
        assert_eq!(state.voltages.len(), 3, "everything is supplied");
        assert_eq!(after.nodes.get("a").unwrap().reference, None);
        assert_eq!(after.nodes.get("b").unwrap().reference, Some(0.0));
    }

    /// The generator behind the transformer has the reference and holds the far side.
    #[test]
    fn a_generator_at_the_reference_holds_another_node() {
        let mut model = two_lines();
        model.external_grids.remove("grid");
        model.nodes.insert("g", Node::new(10.0));
        let t = crate::model::Transformer::new("g", "a", [10.0, 110.0], 0.5, 12.0);
        model.transformers.insert("step-up", t);
        let mut g = Generator::new("g", 0.0, 0.0);
        g.voltage = Some(112.0);
        g.voltage_node = Some("a".into());
        model.generators.insert("g", g);
        model.nodes.get_mut("g").unwrap().reference = Some(0.0);
        let result = model.power_flow(PowerFlowOptions::default()).unwrap();
        assert!(result.converged);
        assert!((result.voltages.get("a").unwrap().kv - 112.0).abs() < 0.02);
        assert_eq!(result.voltages.get("g").unwrap().angle, 0.0);
        assert!(result.generators.get("g").unwrap().p > 80.0);

        // Cut off from the reference, one that holds a node elsewhere does not supply its own.
        let mut other = Generator::new("far", 5.0, 0.0);
        (other.voltage, other.voltage_node) = (Some(111.0), Some("b".into()));
        model.nodes.insert("far", Node::new(110.0));
        model
            .lines
            .insert("to far", Line::new("b", "far", 0.1, 1.0));
        model.generators.insert("other", other);
        model.take_out("to far").unwrap();
        let result = model.power_flow(PowerFlowOptions::default()).unwrap();
        assert!(result.converged && result.voltages.get("far").is_none());
        model.generators.remove("other");

        // An external grid there leaves it nothing to hold it with.
        let grid = ExternalGrid::ideal("g", 10.0);
        model.external_grids.insert("grid", grid);
        let result = model.power_flow(PowerFlowOptions::default()).unwrap();
        assert!((result.voltages.get("g").unwrap().kv - 10.0).abs() < 1e-9);
        assert!(
            result
                .notes
                .iter()
                .any(|n| n.kind == crate::model::Kind::StatedReactive)
        );
    }

    #[test]
    fn an_unknown_sharing_is_refused() {
        assert_eq!("capability".parse(), Ok(ImbalanceSharing::Capability));
        assert!("nonsense".parse::<ImbalanceSharing>().is_err());
    }
}
