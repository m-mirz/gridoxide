//! How the power flow of a [`Model`] answers to small changes, by the model's ids: the method is
//! [`crate::analysis::ac_sensitivity`]'s.

use std::collections::{BTreeMap, HashMap};

use num_complex::Complex;

use super::{BalancedNetwork, BranchEnd, Model, ModelError, PowerFlow};
use crate::analysis::ac_sensitivity::{self, Function, Variable};
use crate::network::branch_flow::Terminal;
use crate::network::{admittance_matrix, without_supply};
use crate::powerflow::PowerFlowOptions;

/// Something that may change, and by how much.
#[derive(Clone, Debug, PartialEq)]
pub enum AcChange {
    /// Power fed in more at a node, MW and MVAr; negative is drawn.
    ///
    /// Active power at the angle reference is taken up where it is fed in, and so is reactive power
    /// where a voltage is held: neither changes anything elsewhere.
    Injection { node: String, p: f64, q: f64 },
    /// A tap changer moved by this many positions from where the power flow has it.
    Tap {
        transformer: String,
        /// As in [`TapChanger::winding`](super::TapChanger::winding).
        winding: usize,
        by: i32,
    },
}

/// What a change does.
#[derive(Clone, Debug, PartialEq)]
pub struct AcResponse {
    /// By place in [`AcSensitivity::nodes`]: the change of the voltage, kV, and of its angle,
    /// degrees.
    pub voltages: Vec<(f64, f64)>,
    /// At each end of each line and transformer in service, the change of what flows into it, MW
    /// and MVAr.
    pub flows: BTreeMap<BranchEnd, (f64, f64)>,
    /// How much more the lines and transformers lose, MW.
    pub losses: f64,
}

/// What can be asked what moves it.
#[derive(Clone, Debug, PartialEq)]
pub enum AcQuantity {
    /// The active power into a line or transformer at an end, MW.
    ActivePower(BranchEnd),
    /// The reactive power into it, MVAr.
    ReactivePower(BranchEnd),
    /// The voltage of a node, kV.
    Voltage(String),
}

/// What moves an [`AcQuantity`], in its unit.
#[derive(Clone, Debug, PartialEq)]
pub struct AcEffects {
    /// By place in [`AcSensitivity::nodes`]: per MW and per MVAr fed in there.
    pub nodes: Vec<(f64, f64)>,
    /// By place in [`AcSensitivity::taps`]: of one position up, or, from the highest, of what one
    /// position down does the opposite.
    pub taps: Vec<f64>,
}

/// A tap changer, and where the power flow has it.
#[derive(Clone, Debug, PartialEq)]
pub struct AcTap {
    pub transformer: String,
    /// As in [`TapChanger::winding`](super::TapChanger::winding).
    pub winding: usize,
    pub position: i32,
    pub low: i32,
    pub high: i32,
    /// Its place among the solver's branches.
    branch: usize,
    /// The winding's ratio at each position, from `low`.
    steps: Vec<Complex<f64>>,
}

/// A solved power flow of a model, and how it answers to small changes: each answer is one linear
/// solve. [`Model::ac_sensitivity`] makes one.
///
/// The answers are derivatives where the power flow is. Machines that hold a voltage there go on
/// holding it, those at a reactive limit stay at it, and tap changers stay where they are; the
/// angle reference takes up what does not add up to zero, with the change of the losses.
///
/// It is of the model as it was: a later change does not reach it.
pub struct AcSensitivity {
    flow: PowerFlow<f64>,
    base_mva: f64,
    inner: ac_sensitivity::AcSensitivity,
    nodes: Vec<String>,
    /// By place in `nodes`.
    bus: Vec<usize>,
    bus_of: HashMap<String, usize>,
    /// Per bus, its nominal voltage, kV.
    kv: Vec<f64>,
    ends: BTreeMap<BranchEnd, (usize, Terminal)>,
    taps: Vec<AcTap>,
}

impl Model {
    /// Solves the power flow, and factorizes its Jacobian where it ends, for what a small change
    /// there does to voltages, flows and losses.
    ///
    /// An error where the power flow does not converge: there is nothing to answer from then.
    pub fn ac_sensitivity(&self, options: PowerFlowOptions) -> Result<AcSensitivity, ModelError> {
        // With the buses `balanced` gives, which the options may be by.
        let network = BalancedNetwork::with_all_taps(self, self.balanced()?.topology.clone())?;
        let solved = network.solve(self, options)?;
        if !solved.flow.converged {
            return Err(ModelError::Invalid(
                "the power flow does not converge, so there is no state to change".into(),
            ));
        }
        let (lines, transformers) = (&network.lines, &solved.transformers);
        let mut buses = solved.buses;
        let ybus = admittance_matrix(buses.len(), lines, transformers, &network.shunts);
        without_supply(&mut buses, &ybus);
        let inner = ac_sensitivity::AcSensitivity::new(&buses, &ybus, lines, transformers)
            .ok_or_else(|| {
                ModelError::Invalid("the Jacobian is singular where the power flow ends".into())
            })?;

        let mut nodes = Vec::new();
        let mut bus = Vec::new();
        for (id, at) in self.nodes.ids().iter().zip(&network.topology.bus_of_node) {
            if let Some(at) = at.filter(|_| solved.flow.voltages.contains(id)) {
                nodes.push(id.clone());
                bus.push(at);
            }
        }
        let bus_of = nodes.iter().cloned().zip(bus.iter().copied()).collect();

        let mut ends = BTreeMap::new();
        let mut add = |id: &String, places: &[Option<(usize, Terminal)>]| {
            for (end, place) in places.iter().enumerate() {
                if let Some(place) = place {
                    let branch = id.clone();
                    ends.insert(BranchEnd { branch, end }, *place);
                }
            }
        };
        for (id, places) in self.lines.ids().iter().zip(&network.line_ends) {
            add(id, places);
        }
        for (id, places) in (self.transformers.ids().iter()).zip(&network.transformer_ends) {
            add(id, places);
        }
        for (id, places) in (self.transformers3.ids().iter()).zip(&network.transformer3_ends) {
            add(id, places);
        }

        let mut taps = Vec::new();
        for (k, (leg, changer)) in network.leg_of.iter().zip(&network.changers).enumerate() {
            let (Some(changer), (id, Some(tap))) = (changer, leg.changer(self)) else {
                continue;
            };
            let moved = (solved.flow.taps.iter())
                .find(|t| t.transformer == id && t.winding == tap.winding)
                .map(|t| t.position);
            taps.push(AcTap {
                transformer: id.to_string(),
                winding: tap.winding,
                position: moved.unwrap_or(changer.position),
                low: changer.low,
                high: changer.low + changer.steps.len() as i32 - 1,
                branch: lines.len() + k,
                steps: changer.steps.clone(),
            });
        }
        Ok(AcSensitivity {
            flow: solved.flow,
            base_mva: self.base_mva,
            inner,
            nodes,
            bus,
            bus_of,
            kv: network.topology.kv.clone(),
            ends,
            taps,
        })
    }
}

impl AcTap {
    /// What moving it by so many positions does to the ratio's magnitude and its angle, radians.
    /// `None` past its last position.
    fn moved(&self, by: i32) -> Option<(f64, f64)> {
        let at = |position: i32| {
            let k = position.checked_sub(self.low)?;
            self.steps.get(usize::try_from(k).ok()?)
        };
        let (from, to) = (at(self.position)?, at(self.position.checked_add(by)?)?);
        Some((to.norm() - from.norm(), (to / from).arg()))
    }

    fn variables(&self, (ratio, angle): (f64, f64)) -> [(Variable, f64); 2] {
        [
            (Variable::TransformerRatio(self.branch), ratio),
            (Variable::PhaseShift(self.branch), angle),
        ]
    }
}

impl AcSensitivity {
    /// The power flow the changes are to.
    pub fn flow(&self) -> &PowerFlow<f64> {
        &self.flow
    }

    /// The nodes with supply, in the order of what is per node.
    pub fn nodes(&self) -> &[String] {
        &self.nodes
    }

    /// The tap changers, in the order of what is per tap changer.
    pub fn taps(&self) -> &[AcTap] {
        &self.taps
    }

    fn bus(&self, node: &str) -> Result<usize, ModelError> {
        (self.bus_of.get(node).copied()).ok_or_else(|| {
            ModelError::Invalid(format!(
                "there is no node \"{node}\" with supply in the power flow"
            ))
        })
    }

    fn end(&self, end: &BranchEnd) -> Result<(usize, Terminal), ModelError> {
        (self.ends.get(end).copied()).ok_or_else(|| {
            ModelError::Invalid(format!(
                "there is no line or transformer \"{}\" in service at its end {}",
                end.branch, end.end
            ))
        })
    }

    /// What these changes do together, as far as the grid is linear: twice the change does twice as
    /// much.
    pub fn response(&self, changes: &[AcChange]) -> Result<AcResponse, ModelError> {
        let mut moves = Vec::new();
        for change in changes {
            match change {
                AcChange::Injection { node, p, q } => {
                    let bus = self.bus(node)?;
                    moves.push((Variable::ActiveInjection(bus), p / self.base_mva));
                    moves.push((Variable::ReactiveInjection(bus), q / self.base_mva));
                }
                AcChange::Tap {
                    transformer,
                    winding,
                    by,
                } => {
                    let tap = (self.taps.iter())
                        .find(|t| t.transformer == *transformer && t.winding == *winding)
                        .ok_or_else(|| {
                            ModelError::Invalid(format!(
                                "there is no tap changer on winding {winding} of a transformer \
                                 \"{transformer}\" in service"
                            ))
                        })?;
                    let moved = tap.moved(*by).ok_or_else(|| {
                        ModelError::Invalid(format!(
                            "the tap changer of \"{transformer}\" is at {} and goes from {} to {}: \
                             it cannot move by {by}",
                            tap.position, tap.low, tap.high
                        ))
                    })?;
                    moves.extend(tap.variables(moved));
                }
            }
        }
        let state = (self.inner.combined_response(&moves)).ok_or_else(singular)?;
        let from = self.inner.flows_of(&state, &moves, Terminal::From);
        let to = self.inner.flows_of(&state, &moves, Terminal::To);
        let flows = (self.ends.iter())
            .map(|(end, &(branch, terminal))| {
                let (p, q) = match terminal {
                    Terminal::From => from[branch],
                    Terminal::To => to[branch],
                };
                (end.clone(), (p * self.base_mva, q * self.base_mva))
            })
            .collect::<BTreeMap<_, _>>();
        Ok(AcResponse {
            voltages: (self.bus.iter())
                .map(|&b| (state.d_vmag[b] * self.kv[b], state.d_theta[b].to_degrees()))
                .collect(),
            losses: flows.values().map(|(p, _)| p).sum(),
            flows,
        })
    }

    /// What moves this: the effect of every node's injections and of every tap changer, by one
    /// solve.
    pub fn effects(&self, on: &AcQuantity) -> Result<AcEffects, ModelError> {
        // The quantity's unit per its per-unit value.
        let (function, unit) = match on {
            AcQuantity::ActivePower(end) => {
                let (branch, terminal) = self.end(end)?;
                let function = Function::BranchActivePower { branch, terminal };
                (function, self.base_mva)
            }
            AcQuantity::ReactivePower(end) => {
                let (branch, terminal) = self.end(end)?;
                let function = Function::BranchReactivePower { branch, terminal };
                (function, self.base_mva)
            }
            AcQuantity::Voltage(node) => {
                let bus = self.bus(node)?;
                (Function::VoltageMagnitude(bus), self.kv[bus])
            }
        };
        let row = self.inner.function_row(function).ok_or_else(singular)?;
        let per_mva = unit / self.base_mva;
        Ok(AcEffects {
            nodes: (self.bus.iter())
                .map(|&b| (row.d_active[b] * per_mva, row.d_reactive[b] * per_mva))
                .collect(),
            taps: (self.taps.iter())
                .map(|tap| {
                    let down = || tap.moved(-1).map(|(ratio, angle)| (-ratio, -angle));
                    let (ratio, angle) = tap.moved(1).or_else(down).unwrap_or_default();
                    unit * (row.d_ratio[tap.branch] * ratio + row.d_phase[tap.branch] * angle)
                })
                .collect(),
        })
    }
}

fn singular() -> ModelError {
    ModelError::Invalid("the Jacobian is singular where the power flow ends".into())
}
