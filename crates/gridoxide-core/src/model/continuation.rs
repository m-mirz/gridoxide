//! How far the loads of a [`Model`] can grow before the voltage collapses, by
//! [`crate::analysis::continuation`].

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use super::security::{joined, past_limits};
use super::topology::invalid;
use super::{BalancedNetwork, ImbalanceSharing, Model, ModelError, PastLimit, PowerFlow};
use crate::analysis::continuation::{
    self as walk, ContinuationError, ContinuationEvent, ContinuationStatus, CriticalPointKind,
    CurveBranch, CurvePoint, LoadingDirection, QLimitKind, StopCriterion, Walk,
};
use crate::network::{Bus, BusType, without_supply};
use crate::powerflow::outerloop::SlackDistributionReport;
use crate::powerflow::solver::{SolveStats, SolveStatus};
use crate::powerflow::{OuterLoopOutcome, PowerFlowOptions, PowerFlowReport};

#[derive(Clone, Debug)]
pub struct ContinuationOptions {
    /// The ids of the loads that grow; `None` for all. Those that feed in do not grow.
    pub loads: Option<Vec<String>>,
    /// Who feeds what the loads draw more, and the imbalance before they do. The further losses are
    /// the angle reference's.
    pub sharing: ImbalanceSharing,
    /// Whether generators stop holding their voltage at a reactive limit. Without, the margin is
    /// larger than the grid has.
    pub enforce_q_limits: bool,
    /// The most steps along the curve. Each generator that reaches a limit takes a few.
    pub max_steps: usize,
    pub tol: f64,
    /// Newton's iterations, before the loads grow and at each step.
    pub max_iter: usize,
}

impl Default for ContinuationOptions {
    fn default() -> Self {
        let PowerFlowOptions { tol, max_iter, .. } = Default::default();
        Self {
            loads: None,
            sharing: ImbalanceSharing::Capability,
            enforce_q_limits: false,
            max_steps: 2000,
            tol,
            max_iter,
        }
    }
}

/// Why the loads grow no further.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContinuationEnd {
    /// The curve turns: with more load no voltage solves the power flow.
    Fold,
    /// A generator reached a reactive limit, and with its voltage no longer held the load is past
    /// what the grid can take already. The first node of its bus.
    GeneratorLimit(String),
    /// The curve was not followed further, for want of steps, as none of any length was solved, or as
    /// it was given up. The margin is a lower bound.
    Stopped,
}

/// The grid with the loads grown by one factor.
#[derive(Clone, Debug, PartialEq)]
pub struct ContinuationPoint {
    /// How much the growing loads draw more, as a share of what they drew: 0.5 is half as much
    /// again.
    pub growth: f64,
    /// The voltage of each of [`Continuation::nodes`], per unit of its nominal one.
    pub voltages: Vec<f64>,
}

/// How much a node takes part in the collapse.
#[derive(Clone, Debug, PartialEq)]
pub struct WeakNode {
    /// The first of its bus.
    pub node: String,
    /// How fast its voltage falls at the end, as a share of the one that falls fastest.
    pub participation: f64,
    /// Its voltage at the end, per unit of the nominal one.
    pub voltage: f64,
}

/// Generators that stopped holding the voltage of a node.
#[derive(Clone, Debug, PartialEq)]
pub struct AtQLimit {
    /// The node, the first of its bus.
    pub node: String,
    pub generators: Vec<String>,
    /// Whether they feed in the most they can, rather than the least.
    pub highest: bool,
    /// The growth at which they did; 0 where they do before.
    pub growth: f64,
    /// The growth at which the voltage was back at what they hold, and they held it again. From
    /// then on they are off the limit, unless they are listed once more.
    pub until: Option<f64>,
}

/// How far the loads can grow: what [`Model::continuation`] found.
#[derive(Clone, Debug)]
pub struct Continuation {
    pub end: ContinuationEnd,
    /// What the growing loads draw before they grow, MW.
    pub load: f64,
    /// How much they can grow, as a share of that.
    pub growth: f64,
    /// The same in MW.
    pub margin: f64,
    /// The nodes with supply, as [`ContinuationPoint::voltages`] has them.
    pub nodes: Vec<String>,
    /// From the grid as it is to the end.
    pub points: Vec<ContinuationPoint>,
    /// The nodes whose voltage falls at the end, the fastest first. Those of a generator that holds
    /// its voltage are not among them. Empty if [`Stopped`](ContinuationEnd::Stopped).
    pub weakest: Vec<WeakNode>,
    /// In the order they got there.
    pub at_q_limit: Vec<AtQLimit>,
    /// The generators that feed in more than they can at the end, as nothing stops them.
    pub past_limits: Vec<PastLimit>,
    /// The grid at the end. All islands grow alike, so all but the one of the
    /// [`weakest`](Self::weakest) node could go on.
    pub flow: PowerFlow<f64>,
}

impl Model {
    /// Lets the loads grow, all by one factor and each at its power factor, until the voltage
    /// collapses. See [`crate::analysis::continuation`] for the method.
    ///
    /// Tap changers stay where they are. A generator that holds the voltage of another node is taken
    /// to feed its reactive power in there.
    ///
    /// An error if no load can grow, the power flow before does not converge, or a load depends on
    /// the voltage, which the method has no way to take.
    pub fn continuation(&self, options: ContinuationOptions) -> Result<Continuation, ModelError> {
        let mut growth = self.load_growth(options)?;
        while !growth.ended() {
            growth.advance();
        }
        growth.finish()
    }

    /// [`continuation`](Self::continuation) step by step, to show how far it is, or to stop it.
    pub fn load_growth(&self, options: ContinuationOptions) -> Result<LoadGrowth, ModelError> {
        let network = self.balanced()?;
        let mut start = network.buses.clone();
        without_supply(&mut start, &network.ybus());
        let growing = self.growing(&network, &start, options.loads.as_deref())?;
        let distribute_slack = self.slack_distribution(options.sharing)?;
        let weights = distribute_slack.as_ref().map(|d| &d.factors[..]);
        let fed = fed_by(&network, &start, &growing, weights);
        let direction = LoadingDirection {
            d_p: fed.iter().zip(&growing).map(|(f, g)| f - g.0).collect(),
            d_q: growing.iter().map(|g| -g.1).collect(),
        };

        // A step's length is over all unknowns together, so the same one is less of each the more
        // there are.
        let step_max = (0.25 * (2.0 * start.len() as f64).sqrt()).max(1.0);
        let walk = walk::begin(
            start,
            &network.lines,
            &network.transformers,
            &network.shunts,
            walk::ContinuationOptions {
                power_flow: PowerFlowOptions {
                    enforce_q_limits: options.enforce_q_limits,
                    distribute_slack,
                    tol: options.tol,
                    max_iter: options.max_iter,
                    ..Default::default()
                },
                direction,
                step: 0.1 * step_max,
                step_max,
                max_steps: options.max_steps,
                stop: StopCriterion::default(),
                base_mva: self.base_mva,
                ..Default::default()
            },
        );
        let first = first_nodes(self, &network);
        let named = |bus: usize| first[bus].clone().unwrap_or_default();
        let walk = walk.map_err(|curve| match curve.status {
            ContinuationStatus::BaseCaseFailed(_) => {
                ModelError::Invalid("the power flow before the loads grow does not converge".into())
            }
            ContinuationStatus::Rejected(ContinuationError::ZipTermsUnsupported { buses }) => {
                ModelError::Unsupported(format!(
                    "how far the loads can grow is only found where none depends on the voltage, \
                     as they do at {} buses, the first \"{}\"",
                    buses.len(),
                    named(buses[0])
                ))
            }
            ContinuationStatus::Rejected(ContinuationError::EmptyDirection) => ModelError::Invalid(
                "the generators feed the growth of the loads where they are: it changes no \
                 voltage"
                    .into(),
            ),
            ContinuationStatus::Rejected(why) => {
                ModelError::Unsupported(format!("the growth of the loads: {why:?}"))
            }
            ContinuationStatus::Singular => {
                ModelError::Invalid("the grid is at the most it can take already".into())
            }
            status => ModelError::Unsupported(format!("the growth of the loads: {status:?}")),
        })?;
        Ok(LoadGrowth {
            model: self.clone(),
            network,
            growing,
            fed,
            walk,
        })
    }

    /// What the loads that grow draw at each bus, active and reactive, per unit.
    fn growing(
        &self,
        network: &BalancedNetwork,
        start: &[Bus],
        chosen: Option<&[String]>,
    ) -> Result<Vec<(f64, f64)>, ModelError> {
        if let Some(id) = (chosen.into_iter().flatten()).find(|id| !self.loads.contains(id)) {
            return Err(ModelError::Invalid(format!("there is no load \"{id}\"")));
        }
        let chosen: Option<HashSet<&str>> = chosen.map(|c| c.iter().map(String::as_str).collect());
        let mut growing = vec![(0.0, 0.0); start.len()];
        for (id, load) in self.loads.iter() {
            let grows = load.in_service && load.p.total() > 0.0;
            if !grows || chosen.as_ref().is_some_and(|c| !c.contains(id)) {
                continue;
            }
            let Some(bus) = network.topology.bus(self, "load", id, &load.node)? else {
                continue;
            };
            if start[bus].voltage_mag == 0.0 {
                continue;
            }
            // One at the angle reference is fed there, whatever it draws.
            if start[bus].bus_type == BusType::Slack {
                if chosen.is_some() {
                    return Err(invalid(
                        "load",
                        id,
                        "is at the angle reference, where it changes no voltage",
                    ));
                }
                continue;
            }
            growing[bus].0 += load.p.total() / self.base_mva;
            growing[bus].1 += load.q.total() / self.base_mva;
        }
        if growing.iter().all(|g| g.0 == 0.0) {
            return Err(ModelError::Invalid(
                "there is no load in service, with supply, that can grow".into(),
            ));
        }
        Ok(growing)
    }
}

/// The loads of a model growing, from [`Model::load_growth`]: a walk along the curve of the voltages
/// that takes a step at a time.
pub struct LoadGrowth {
    model: Model,
    network: Arc<BalancedNetwork>,
    /// What the loads that grow draw at each bus, active and reactive, per unit.
    growing: Vec<(f64, f64)>,
    /// What is fed in at each bus for each time they grow by as much.
    fed: Vec<f64>,
    walk: Walk,
}

impl LoadGrowth {
    /// One step on, unless it has [`ended`](Self::ended).
    pub fn advance(&mut self) {
        self.walk.advance();
    }

    /// Whether the loads grow no further.
    pub fn ended(&self) -> bool {
        self.walk.ended()
    }

    /// How much the loads have grown, as a share of what they drew. The last step can be past the
    /// most they can.
    pub fn growth(&self) -> f64 {
        self.walk.lambda()
    }

    /// What was found up to here: [`Stopped`](ContinuationEnd::Stopped) unless it has ended.
    pub fn finish(self) -> Result<Continuation, ModelError> {
        let Self {
            model,
            network,
            growing,
            fed,
            walk,
        } = self;
        let curve = walk.curve();
        let first = first_nodes(&model, &network);
        let named = |bus: usize| first[bus].clone().unwrap_or_default();
        let end = match curve.critical.as_ref().map(|c| c.kind) {
            Some(CriticalPointKind::SaddleNode) => ContinuationEnd::Fold,
            Some(CriticalPointKind::LimitInduced { bus }) => {
                ContinuationEnd::GeneratorLimit(named(bus))
            }
            None => ContinuationEnd::Stopped,
        };

        // The last step to a fold lands past it: the point located in it takes its place.
        let mut points: Vec<&CurvePoint> = (curve.points.iter())
            .filter(|p| p.branch == CurveBranch::Upper)
            .collect();
        if let Some(critical) = &curve.critical {
            points.retain(|p| p.lambda < critical.lambda_max);
            points.push(&critical.point);
        }
        let last = *points.last().expect("the point before the loads grow");
        let growth = last.lambda;

        let supplied: Vec<(usize, usize, f64)> = (model.nodes.iter().enumerate())
            .zip(&network.topology.bus_of_node)
            .filter_map(|((at, (_, node)), bus)| {
                let bus = bus.filter(|&bus| curve.base[bus].voltage_mag != 0.0)?;
                Some((at, bus, network.topology.kv[bus] / node.kv))
            })
            .collect();
        let load: f64 = growing.iter().map(|g| g.0).sum::<f64>() * model.base_mva;
        let flow = model.grown(&network, &curve, last, &growing, &fed)?;
        Ok(Continuation {
            end,
            load,
            growth,
            margin: growth * load,
            nodes: (supplied.iter())
                .map(|(at, ..)| model.nodes.ids()[*at].clone())
                .collect(),
            points: (points.iter())
                .map(|p| ContinuationPoint {
                    growth: p.lambda,
                    voltages: (supplied.iter())
                        .map(|(_, bus, to_node)| p.voltage_mag[*bus] * to_node)
                        .collect(),
                })
                .collect(),
            weakest: (curve.critical.iter().flat_map(|c| &c.weakest))
                .filter_map(|w| {
                    let node = first[w.bus].clone()?;
                    let kv = model.nodes.get(&node).expect("a node of a bus").kv;
                    Some(WeakNode {
                        voltage: w.voltage_mag * network.topology.kv[w.bus] / kv,
                        participation: w.participation,
                        node,
                    })
                })
                .collect(),
            at_q_limit: model.at_q_limit(&network, &curve, &named)?,
            past_limits: past_limits(&model, &flow, None),
            flow,
        })
    }
}

impl Model {
    /// The power flow at `point`, read as one solved with the loads that much larger.
    fn grown(
        &self,
        network: &BalancedNetwork,
        curve: &walk::ContinuationCurve,
        point: &CurvePoint,
        growing: &[(f64, f64)],
        fed: &[f64],
    ) -> Result<PowerFlow<f64>, ModelError> {
        let mut grown = network.clone();
        for (bus, (p, q)) in grown.buses.iter_mut().zip(growing) {
            bus.p_spec -= point.lambda * p;
            bus.q_spec -= point.lambda * q;
        }
        let mut buses = curve.base.clone();
        for (k, bus) in buses.iter_mut().enumerate() {
            bus.voltage_mag = point.voltage_mag[k];
            bus.voltage_ang = point.voltage_ang[k];
            bus.bus_type = point.bus_type[k];
        }
        // What the generators took of the imbalance before, and of the growth.
        let shift = (curve.base.iter().zip(&network.buses).zip(fed))
            .map(|((base, stated), fed)| match base.voltage_mag == 0.0 {
                true => 0.0,
                false => base.p_spec - stated.p_spec + point.lambda * fed,
            })
            .collect();
        let limited = (buses.iter().zip(&network.buses).enumerate())
            .filter(|(_, (now, stated))| {
                stated.bus_type == BusType::PV && now.bus_type == BusType::PQ
            })
            .map(|(bus, _)| bus)
            .collect();
        let report = PowerFlowReport {
            buses,
            islands: curve.islands.clone(),
            stats: SolveStats::from_loop(SolveStatus::Converged, Vec::new()),
            dc: None,
            linear: None,
            outer: Some(OuterLoopOutcome {
                q_limit_switches: limited,
                slack: Some(SlackDistributionReport {
                    shift,
                    converged: true,
                    ..Default::default()
                }),
                ..Default::default()
            }),
        };
        grown.read(self, &grown.ybus(), &report)
    }

    fn at_q_limit(
        &self,
        network: &BalancedNetwork,
        curve: &walk::ContinuationCurve,
        named: impl Fn(usize) -> String,
    ) -> Result<Vec<AtQLimit>, ModelError> {
        let mut holding: BTreeMap<usize, Vec<String>> = BTreeMap::new();
        for (id, g) in self.generators.iter().filter(|(_, g)| g.in_service) {
            if g.voltage.is_none() {
                continue;
            }
            let held = g.voltage_node.as_ref().unwrap_or(&g.node);
            if let Some(bus) = network.topology.bus(self, "generator", id, held)? {
                holding.entry(bus).or_default().push(id.to_string());
            }
        }
        let before = (curve.base.iter().zip(&network.buses).enumerate())
            .filter(|(_, (now, stated))| {
                stated.bus_type == BusType::PV && now.bus_type == BusType::PQ
            })
            .map(|(bus, (now, _))| (bus, now.q_spec >= now.q_max, 0.0));
        let during = curve.events.iter().filter_map(|e| match e {
            ContinuationEvent::QLimit {
                bus, limit, lambda, ..
            } => Some((*bus, *limit == QLimitKind::Max, *lambda)),
            _ => None,
        });
        let mut found: Vec<AtQLimit> = Vec::new();
        for (bus, highest, growth) in before.chain(during) {
            found.push(AtQLimit {
                node: named(bus),
                generators: holding.get(&bus).cloned().unwrap_or_default(),
                highest,
                growth,
                until: None,
            });
        }
        // Each does so once, and what it was at before is listed before.
        for e in &curve.events {
            if let ContinuationEvent::HeldAgain { bus, lambda } = e {
                let first = (found.iter_mut()).find(|a| a.node == named(*bus));
                if let Some(first) = first {
                    first.until = Some(*lambda);
                }
            }
        }
        // The power flow before the loads grow never lets one off a limit, which some then come off
        // at once.
        found.retain(|a| a.until.is_none_or(|until| until > a.growth));
        Ok(found)
    }
}

/// The first node of each bus; `None` for one that is no node.
fn first_nodes(model: &Model, network: &BalancedNetwork) -> Vec<Option<String>> {
    let mut first = vec![None; network.buses.len()];
    for (id, bus) in model.nodes.ids().iter().zip(&network.topology.bus_of_node) {
        if let Some(bus) = *bus {
            first[bus].get_or_insert_with(|| id.clone());
        }
    }
    first
}

/// What each bus feeds in more, per unit, for the loads to grow by what they are: in each part of
/// the grid by `weights`, and where none has any there, nothing, which leaves it to the angle
/// reference. The share of a bus with the reference is its own to feed in, whatever this says.
fn fed_by(
    network: &BalancedNetwork,
    start: &[Bus],
    growing: &[(f64, f64)],
    weights: Option<&[f64]>,
) -> Vec<f64> {
    let Some(weights) = weights else {
        return vec![0.0; start.len()];
    };
    let mut parts = joined(network);
    let part: Vec<usize> = (0..start.len()).map(|bus| parts.find(bus)).collect();
    let (mut drawn, mut all) = (vec![0.0; start.len()], vec![0.0; start.len()]);
    for (bus, &part) in part.iter().enumerate() {
        drawn[part] += growing[bus].0;
        all[part] += weights[bus];
    }
    (part.iter().zip(weights))
        .map(|(&part, w)| match all[part] > 0.0 {
            true => drawn[part] * w / all[part],
            false => 0.0,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ExternalGrid, Generator, Line, Load, Node};
    use crate::network::ZipKind;

    /// A grid at `a`, and `mw` drawn at `b` over a line without losses of 0.1 per unit.
    fn two_nodes(mw: f64) -> Model {
        let mut model = Model::default();
        for id in ["a", "b"] {
            model.nodes.insert(id, Node::new(110.0));
        }
        (model.external_grids).insert("grid", ExternalGrid::ideal("a", 110.0));
        let z = 110.0 * 110.0 / model.base_mva;
        model
            .lines
            .insert("line", Line::new("a", "b", 0.0, 0.1 * z));
        model.loads.insert("load", Load::new("b", mw, 0.0));
        model
    }

    #[test]
    fn two_nodes_collapse_where_arithmetic_says() {
        let model = two_nodes(100.0);
        let found = model.continuation(Default::default());
        // No generator shares: `Capability` needs one.
        assert!(matches!(found, Err(ModelError::Missing { .. })));
        let options = ContinuationOptions {
            sharing: ImbalanceSharing::Reference,
            ..Default::default()
        };
        let found = model.continuation(options.clone()).unwrap();
        // E²/2x is 5 per unit, at a voltage of 1/√2.
        let most = 5.0 * model.base_mva;
        assert_eq!(found.end, ContinuationEnd::Fold);
        assert_eq!(found.load, 100.0);
        assert!(
            (found.margin - (most - 100.0)).abs() < 1e-3 * most,
            "{}",
            found.margin
        );
        assert!((found.growth * found.load - found.margin).abs() < 1e-9);
        assert_eq!(found.weakest[0].node, "b");
        assert!((found.weakest[0].voltage - 0.5f64.sqrt()).abs() < 2e-2);
        // The flow is that of the end, and the curve goes from today to it.
        assert_eq!(found.nodes, ["a", "b"]);
        let last = found.points.last().unwrap();
        assert_eq!((found.points[0].growth, last.growth), (0.0, found.growth));
        assert!(found.points.windows(2).all(|w| w[0].growth < w[1].growth));
        assert_eq!(found.flow.voltages.get("b").unwrap().pu, last.voltages[1]);
        let fed = found.flow.external_grids.get("grid").unwrap().p;
        assert!((fed - 100.0 - found.margin).abs() < 1e-3, "{fed}");
        // Too few steps: what there is of the curve is a lower bound.
        let few = ContinuationOptions {
            max_steps: 3,
            ..options
        };
        let few = model.continuation(few).unwrap();
        assert_eq!(few.end, ContinuationEnd::Stopped);
        assert!(few.margin > 0.0 && few.margin < found.margin && few.weakest.is_empty());
    }

    #[test]
    fn only_the_loads_chosen_grow_and_what_has_no_supply_does_not() {
        let mut model = two_nodes(50.0);
        model.loads.insert("other", Load::new("b", 50.0, 0.0));
        model.nodes.insert("dark", Node::new(110.0));
        model.loads.insert("unfed", Load::new("dark", 70.0, 0.0));
        let options = |loads: Option<&str>| ContinuationOptions {
            loads: loads.map(|id| vec![id.to_string()]),
            sharing: ImbalanceSharing::Reference,
            ..Default::default()
        };
        let all = model.continuation(options(None)).unwrap();
        let one = model.continuation(options(Some("load"))).unwrap();
        assert_eq!((all.load, one.load), (100.0, 50.0));
        assert!(
            (all.margin - one.margin).abs() < 1.0,
            "{} {}",
            all.margin,
            one.margin
        );
        assert_eq!(all.nodes, ["a", "b"]);
        assert!(!all.flow.voltages.contains("dark"));
        for (id, says) in [("nothing", "no load \"nothing\""), ("unfed", "with supply")] {
            let error = model
                .continuation(options(Some(id)))
                .unwrap_err()
                .to_string();
            assert!(error.contains(says), "{error}");
        }
        model.loads.get_mut("other").unwrap().kind = ZipKind::ConstImpedance;
        let error = model.continuation(options(None)).unwrap_err().to_string();
        assert!(error.contains("the first \"b\""), "{error}");
        let error = two_nodes(600.0).continuation(options(None)).unwrap_err();
        assert!(error.to_string().contains("does not converge"));
    }

    #[test]
    fn a_generator_that_runs_out_holds_the_load_no_longer() {
        let mut model = two_nodes(400.0);
        let mut g = Generator::new("b", 100.0, 0.0);
        g.voltage = Some(110.0);
        (g.p_max, g.q_min, g.q_max) = (Some(150.0), Some(-300.0), Some(100.0));
        model.generators.insert("g", g);
        let error = model.continuation(Default::default()).unwrap_err();
        assert!(error.to_string().contains("changes no voltage"), "{error}");
        let options = |enforce_q_limits| ContinuationOptions {
            enforce_q_limits,
            sharing: ImbalanceSharing::Reference,
            ..Default::default()
        };
        let free = model.continuation(options(false)).unwrap();
        let held = model.continuation(options(true)).unwrap();
        assert!(free.at_q_limit.is_empty());
        assert!(held.margin < free.margin, "{} {}", held.margin, free.margin);
        let [at] = &held.at_q_limit[..] else {
            panic!("{:?}", held.at_q_limit)
        };
        assert_eq!((at.node.as_str(), at.highest), ("b", true));
        assert_eq!(at.generators, ["g"]);
        assert!(at.growth > 0.0 && at.growth <= held.growth);
        assert_eq!(held.flow.q_limited, ["b"]);
        assert!((held.flow.generators.get("g").unwrap().q - 100.0).abs() < 0.1);
    }

    #[test]
    fn generators_feed_the_growth_and_are_named_where_they_cannot() {
        let mut model = two_nodes(200.0);
        model.nodes.insert("c", Node::new(110.0));
        let z = 110.0 * 110.0 / model.base_mva;
        (model.lines).insert("other", Line::new("c", "b", 0.0, 0.1 * z));
        let mut g = Generator::new("c", 100.0, 0.0);
        (g.voltage, g.p_max) = (Some(110.0), Some(150.0));
        model.generators.insert("g", g);
        let found = model.continuation(Default::default()).unwrap();
        let p = |id: &str| found.flow.generators.get(id).unwrap().p;
        // The line has no losses, so what the grid feeds in stays.
        let grid = found.flow.external_grids.get("grid").unwrap().p;
        assert!((p("g") + grid - 200.0 - found.margin).abs() < 1e-2);
        assert!(grid.abs() < 1e-2, "{grid}");
        assert_eq!(found.past_limits.len(), 1);
        assert_eq!(
            (found.past_limits[0].p, found.past_limits[0].limit),
            (p("g"), 150.0)
        );
    }

    #[test]
    fn a_generator_at_its_lowest_output_holds_its_voltage_again() {
        // Without load the voltage at `b` is that of the grid, above what the generator holds, and
        // it can take in too little to lower it.
        let mut model = two_nodes(20.0);
        let mut g = Generator::new("b", 0.0, 0.0);
        g.voltage = Some(0.98 * 110.0);
        (g.q_min, g.q_max) = (Some(-10.0), Some(200.0));
        model.generators.insert("g", g);
        let options = ContinuationOptions {
            sharing: ImbalanceSharing::Reference,
            enforce_q_limits: true,
            ..Default::default()
        };
        let found = model.continuation(options).unwrap();
        let [low, high] = &found.at_q_limit[..] else {
            panic!("{:?}", found.at_q_limit)
        };
        assert_eq!((low.highest, low.growth), (false, 0.0));
        assert_eq!((high.highest, high.until), (true, None));
        let until = low.until.unwrap();
        assert!(
            until > 0.0 && until < high.growth,
            "{until} {}",
            high.growth
        );
        for p in &found.points {
            let held = p.growth >= until && p.growth <= high.growth;
            assert_eq!((p.voltages[1] - 0.98).abs() < 1e-9, held, "{p:?}");
        }
    }

    #[test]
    fn a_generator_that_the_first_power_flow_left_at_a_limit_needlessly_holds_from_the_start() {
        // `g` holds more than the grid and `h` less, each against the other past its limit. Once
        // `g` gives in, `h` has enough to hold its voltage, but was put at its limit with it.
        let mut model = two_nodes(150.0);
        model.nodes.insert("c", Node::new(110.0));
        let z = 110.0 * 110.0 / model.base_mva;
        (model.lines).insert("other", Line::new("b", "c", 0.0, 0.1 * z));
        for (id, node, held, low, high) in
            [("g", "b", 1.02, -10.0, 10.0), ("h", "c", 0.97, -30.0, 30.0)]
        {
            let mut g = Generator::new(node, 0.0, 0.0);
            g.voltage = Some(held * 110.0);
            (g.q_min, g.q_max) = (Some(low), Some(high));
            model.generators.insert(id, g);
        }
        let found = model.power_flow(PowerFlowOptions {
            enforce_q_limits: true,
            ..Default::default()
        });
        assert_eq!(found.unwrap().q_limited, ["b", "c"]);

        let options = ContinuationOptions {
            sharing: ImbalanceSharing::Reference,
            enforce_q_limits: true,
            ..Default::default()
        };
        let found = model.continuation(options).unwrap();
        let at: Vec<_> = (found.at_q_limit.iter())
            .map(|a| (a.node.as_str(), a.highest, a.growth > 0.0, a.until))
            .collect();
        assert_eq!(at, [("b", true, false, None), ("c", true, true, None)]);
        let held = found.points.iter().skip(1);
        for p in held.filter(|p| p.growth < found.at_q_limit[1].growth) {
            assert!((p.voltages[2] - 0.97).abs() < 1e-9, "{p:?}");
        }
    }
}
