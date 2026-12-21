//! The Q-V curve of a node of a [`Model`], by [`crate::analysis::qv`].

use super::topology::invalid;
use super::{Model, ModelError};
use crate::analysis::qv::{self, QvError};
use crate::network::without_supply;
use crate::powerflow::PowerFlowOptions;

/// What a sweep of [`Model::qv_curve`] covers. Voltages are per unit of the node's nominal one.
#[derive(Clone, Debug)]
pub struct QvOptions {
    /// The power flow of every point. Only Newton's method traces a curve.
    pub power_flow: PowerFlowOptions,
    /// The highest voltage held.
    pub v_max: f64,
    /// The lowest. A curve still falling there has no nose, only a bound on the margin.
    pub v_min: f64,
    /// How far apart the voltages held are.
    pub step: f64,
    /// Whether the nose is found from a parabola through the three points around the lowest.
    pub refine: bool,
}

impl Default for QvOptions {
    fn default() -> Self {
        let sweep = qv::QvOptions::default();
        Self {
            power_flow: sweep.pf,
            v_max: sweep.v_max,
            v_min: sweep.v_min,
            step: sweep.step,
            refine: sweep.refine,
        }
    }
}

/// How a sweep ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QvStatus {
    /// The curve turns within the voltages swept.
    NoseFound,
    /// The curve still falls at `v_min`: the nose's margin is a lower bound on the true one.
    NoseNotReached,
    /// Too few points converged to say where the curve goes.
    Failed,
}

/// One voltage held at the node, and the reactive power that took.
#[derive(Clone, Debug, PartialEq)]
pub struct QvPoint {
    /// Per unit of the node's nominal voltage.
    pub voltage: f64,
    /// MVAr fed in at the node to hold it there. Negative is drawn.
    pub q: f64,
    /// Newton's iterations for this point.
    pub iterations: usize,
}

/// The bottom of the curve: the most reactive power the node can take in.
#[derive(Clone, Debug, PartialEq)]
pub struct QvNose {
    /// Per unit of the node's nominal voltage.
    pub voltage: f64,
    /// MVAr.
    pub q: f64,
    /// `-q`, MVAr: larger is a stronger node.
    pub margin: f64,
    /// Whether `voltage` and `q` are from the parabola rather than a point swept.
    pub refined: bool,
}

/// The Q-V curve of a node.
#[derive(Clone, Debug, PartialEq)]
pub struct QvCurve {
    pub node: String,
    pub status: QvStatus,
    /// The points that converged, from the highest voltage down.
    pub points: Vec<QvPoint>,
    pub nose: Option<QvNose>,
    /// The voltages held whose power flow did not converge.
    pub failed: Vec<f64>,
    /// The node's voltage without anything added, per unit of its nominal one. NaN if that power
    /// flow does not converge.
    pub base_voltage: f64,
    /// Whether a generator holds the node's voltage already. Then the curve moves its set-point,
    /// and `q` includes what it fed in before.
    pub already_controlled: bool,
}

impl Model {
    /// The reactive power it takes to hold a node at each voltage from `v_max` down to `v_min`:
    /// its Q-V curve, and the margin at its nose. See [`crate::analysis::qv`] for the method.
    ///
    /// What holds the node is a condenser without limits, so that the curve says what holding the
    /// voltage takes rather than where a limit cuts it off. Everything else keeps its limits if
    /// [`PowerFlowOptions::enforce_q_limits`] says so.
    ///
    /// A node that holds the angle reference, is out of service or has no supply has no curve.
    pub fn qv_curve(&self, node: &str, options: QvOptions) -> Result<QvCurve, ModelError> {
        let network = self.balanced()?;
        let Some(at) = self.nodes.position(node) else {
            return Err(ModelError::Invalid(format!("there is no node \"{node}\"")));
        };
        let Some(bus) = network.topology.bus_of_node[at] else {
            return Err(invalid("node", node, "is out of service"));
        };
        // The sweep is per unit of the bus's base, which joined nodes may not share.
        let to_bus = self.nodes.get(node).expect("found above").kv / network.topology.kv[bus];
        let ybus = network.ybus();
        let mut start = network.buses.clone();
        without_supply(&mut start, &ybus);
        if start[bus].voltage_mag == 0.0 {
            return Err(invalid("node", node, "has no supply"));
        }
        let curve = qv::qv_curve(
            &start,
            &network.lines,
            &network.transformers,
            &network.shunts,
            bus,
            qv::QvOptions {
                pf: options.power_flow,
                v_max: options.v_max * to_bus,
                v_min: options.v_min * to_bus,
                step: options.step * to_bus,
                refine: options.refine,
            },
        );
        let status = match curve.status {
            qv::QvStatus::NoseFound => QvStatus::NoseFound,
            qv::QvStatus::NoseNotReached => QvStatus::NoseNotReached,
            qv::QvStatus::Failed => QvStatus::Failed,
            qv::QvStatus::Rejected(QvError::SlackBus(_)) => {
                return Err(invalid(
                    "node",
                    node,
                    "holds the angle reference, which fixes its voltage already",
                ));
            }
            qv::QvStatus::Rejected(QvError::EmptyRange) => {
                return Err(ModelError::Invalid(format!(
                    "a Q-V curve needs v_min below v_max and a step above zero, not v_min {}, \
                     v_max {}, step {}",
                    options.v_min, options.v_max, options.step
                )));
            }
            qv::QvStatus::Rejected(why) => {
                return Err(ModelError::Unsupported(format!("a Q-V curve: {why:?}")));
            }
        };
        let base = self.base_mva;
        Ok(QvCurve {
            node: node.to_string(),
            status,
            points: (curve.points.iter())
                .map(|p| QvPoint {
                    voltage: p.voltage / to_bus,
                    q: p.q * base,
                    iterations: p.iterations,
                })
                .collect(),
            nose: curve.nose.map(|n| QvNose {
                voltage: n.voltage / to_bus,
                q: n.q * base,
                margin: n.margin_pu * base,
                refined: n.refined,
            }),
            failed: curve.failed.iter().map(|v| v / to_bus).collect(),
            base_voltage: curve.base_voltage / to_bus,
            already_controlled: curve.already_controlled,
        })
    }
}
