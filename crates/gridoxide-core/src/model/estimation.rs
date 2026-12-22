//! State estimation: the state of the grid that its measurements fit best.
//!
//! An [`EstimationNetwork`] is either the balanced network or that of the phases, as the estimator
//! takes it; what follows is the same for both.

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;
use std::sync::Arc;

use num_complex::Complex;

use super::{
    BalancedNetwork, Flow, LazyEstimation, MeasuredAt, Measurement, Model, ModelError, Note,
    Reading, Revision, Table, Topology, UnbalancedNetwork, Voltage, lock,
};
use crate::network::Bus;
use crate::network::branch_flow::{Terminal, bus_voltages};
use crate::se::SeNetwork;
use crate::se::bad_data::{self, Candidates};
use crate::se::batch::{SeBatchSolver, align_scenarios};
use crate::se::constraints::Constraints;
use crate::se::functional::CurrentFunctional;
use crate::se::jacobian::StateLayout;
use crate::se::measurement::{AngleFrame, Measurement as Row, MeasurementKind, Target};
use crate::se::nr::{
    PersistentEstimator, SeOptions, SeReport, SeStatus, StartStates, estimate_from_starts,
    linear_start,
};
use crate::se::observability::{self, Quantity};

/// By how much each phase's angle differs from phase a's in a balanced grid.
const PHASE_ANGLE: [f64; 3] = [0.0, -2.0 * PI / 3.0, 2.0 * PI / 3.0];

#[derive(Clone, Copy, Debug)]
pub struct EstimationOptions {
    pub solver: SeOptions,
    /// Whether a bus with no load, generator, converter or external grid in service feeds in exactly
    /// nothing. Otherwise it feeds in what the measurements say, and one without any is not
    /// determined.
    pub zero_injection: bool,
    /// How many of the measurements that fit worst get a normalized residual.
    pub suspects: usize,
    /// Where the measurements do not determine the whole state, whether to estimate the part that
    /// they do. Not for a batch.
    pub partial: bool,
}

impl Default for EstimationOptions {
    fn default() -> Self {
        Self {
            solver: SeOptions::default(),
            zero_injection: true,
            suspects: 20,
            partial: false,
        }
    }
}

/// How a measured value compares with the estimate, in the units of the [`Measurement`]s: kV,
/// degrees, A, MW or MVAr, of phase `phase` where the estimate is by phase.
///
/// Several meters of one quantity are one value, weighted by their certainty, and those of all the
/// equipment at a bus are one sum, positive where it feeds in.
#[derive(Clone, Debug, PartialEq)]
pub struct Residual {
    pub measurements: Vec<String>,
    pub kind: MeasurementKind,
    pub phase: Option<usize>,
    pub value: f64,
    pub sigma: f64,
    /// The value less the estimate.
    pub residual: f64,
    /// By the standard deviation the residual has if nothing is wrong; above 3 is suspicious. Only
    /// of the [`suspects`](EstimationOptions::suspects).
    pub normalized: Option<f64>,
}

/// The chi-squared test of whether the measurements differ by no more than their uncertainty.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChiSquared {
    pub value: f64,
    pub degrees_of_freedom: usize,
    /// How likely a value this large is if nothing is wrong.
    pub p_value: f64,
}

/// What the measurements leave open.
#[derive(Clone, Debug, PartialEq)]
pub struct Undetermined {
    /// Where, as one node of the bus. Of several that depend on each other it is one of them.
    pub node: String,
    pub phase: Option<usize>,
    pub quantity: Quantity,
}

#[derive(Clone, Debug)]
pub struct Observability {
    pub undetermined: Vec<Undetermined>,
    /// Whether only what no measurement depends on was looked for, as the grid is too large for the
    /// rest.
    pub partial: bool,
    /// A current's angle is measured on the scale of the voltages', and no voltage's is, so that the
    /// scale is not known.
    pub current_without_reference: bool,
}

/// `T` is `f64` for a balanced estimate and `[f64; 3]` for phases a, b and c.
#[derive(Clone, Debug)]
pub struct StateEstimation<T> {
    /// Where this is not [`SeStatus::Converged`], what follows is where the solver stopped and not a
    /// state.
    pub status: SeStatus,
    pub iterations: usize,
    /// Half the sum of the squared residuals, each by its sigma.
    pub objective: f64,
    /// By node. One out of service, without a connection to a reference or
    /// [`undetermined`](Self::undetermined) is not in it.
    pub voltages: Table<Voltage<T>>,
    /// By node, what everything at its bus feeds in. Shunts are part of the grid.
    pub injections: Table<Flow<T>>,
    /// The power into the line at `from` and at `to`.
    pub lines: Table<[Flow<T>; 2]>,
    pub transformers: Table<[Flow<T>; 2]>,
    pub transformers3: Table<[Flow<T>; 3]>,
    /// Of the switches that are measured.
    pub switches: Table<[Flow<T>; 2]>,
    pub residuals: Vec<Residual>,
    /// Not of one in a batch, nor of one that did not converge.
    pub chi_squared: Option<ChiSquared>,
    /// Nodes whose voltage is not known: nothing measures it, or a
    /// [`partial`](EstimationOptions::partial) estimate found that the measurements do not determine
    /// it. What depends on it is not in the tables above.
    pub undetermined: Vec<String>,
    /// The measurements that have no influence, and why.
    pub unused: Table<String>,
    pub notes: Vec<Note>,
}

/// One value, or one per phase.
pub trait PerPhase: Copy + Send + Sync + 'static {
    const PHASES: usize;
    fn each(of: impl Fn(usize) -> f64) -> Self;
}

impl PerPhase for f64 {
    const PHASES: usize = 1;
    fn each(of: impl Fn(usize) -> f64) -> Self {
        of(0)
    }
}

impl PerPhase for [f64; 3] {
    const PHASES: usize = 3;
    fn each(of: impl Fn(usize) -> f64) -> Self {
        [0, 1, 2].map(of)
    }
}

/// A flat branch and which end of it.
type End = Option<(usize, Terminal)>;

/// The grid as the estimator takes it. With phases, what is bus or branch `k` of the topology is
/// `3·k + phase` in the estimator's numbers.
pub struct EstimationNetwork {
    /// 1 or 3.
    pub phases: usize,
    /// The start, not an estimate.
    pub buses: Vec<Bus>,
    pub network: SeNetwork,
    pub topology: Topology,
    line_ends: Vec<[End; 2]>,
    transformer_ends: Vec<[End; 2]>,
    transformer3_ends: Vec<[End; 3]>,
    grid_branch: Vec<Option<usize>>,
    switch_branch: Vec<Option<usize>>,
    /// What feeds in at each bus, but for grids behind an impedance.
    at_bus: Vec<Vec<Injecting>>,
    /// The nodes of each bus where something feeds in, by place in [`Model::nodes`].
    nodes_at_bus: Vec<Vec<usize>>,
    notes: Vec<Note>,
}

/// What a model keeps of its last state estimation.
pub(super) type KeptEstimation = Option<Prepared>;

/// How an estimate ended (its status, iterations and objective), and what works out the rest.
type Unread<T> = (
    (SeStatus, usize, f64),
    Box<dyn FnOnce() -> StateEstimation<T> + Send>,
);

/// What each row of the estimator measures, and where.
type Measured = Vec<(MeasurementKind, Target)>;

/// The network of an estimate, for the next of the model as it is, whatever its measurements read.
pub(super) struct Prepared {
    of: MadeFor,
    network: Arc<EstimationNetwork>,
    /// Made with the first estimate from them.
    states: Option<StartStates>,
    /// The estimator, with its factorization, and what the measurements it is for measure where.
    estimator: Option<(SeOptions, Measured, PersistentEstimator)>,
}

/// What an [`EstimationNetwork`] depends on.
#[derive(Clone, PartialEq)]
struct MadeFor {
    revision: Revision,
    /// The switches that are measured, in the model's order.
    switches: Vec<String>,
    zero_injection: bool,
    phases: usize,
}

impl Prepared {
    /// `last` if it is of the model as it is, or else a new one.
    fn of(
        last: KeptEstimation,
        model: &Model,
        zero_injection: bool,
        phases: usize,
    ) -> Result<Self, ModelError> {
        let measured = measured_switches(model);
        let ids = model.switches.ids().iter();
        let of = MadeFor {
            revision: model.revision(),
            switches: ids
                .filter(|id| measured.contains(id.as_str()))
                .cloned()
                .collect(),
            zero_injection,
            phases,
        };
        if let Some(last) = last.filter(|last| last.of == of) {
            return Ok(last);
        }
        let network = match phases {
            1 => EstimationNetwork::balanced(model, zero_injection)?,
            _ => EstimationNetwork::phases(model, zero_injection)?,
        };
        Ok(Self {
            of,
            network: Arc::new(network),
            states: None,
            estimator: None,
        })
    }

    /// Estimates from the network's own start, leaving the state in `buses`.
    fn estimate(&mut self, rows: &[Row], buses: &mut [Bus], options: SeOptions) -> SeReport {
        let network = &self.network.network;
        let measured = rows.iter().map(|row| (row.kind, row.target));
        let kept = self
            .estimator
            .take()
            .filter(|(of, there, _)| *of == options && there.iter().copied().eq(measured.clone()));
        let (_, _, estimator) = self.estimator.insert(kept.unwrap_or_else(|| {
            let estimator = PersistentEstimator::new(options);
            (options, measured.collect(), estimator)
        }));
        let states =
            (self.states).get_or_insert_with(|| StartStates::new(&self.network.buses, network));
        estimator.estimate_from_starts(rows, buses, network, states)
    }
}

/// Equipment by its place in its table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Injecting {
    Load(usize),
    Generator(usize),
    Converter(usize),
    Grid(usize),
}

/// The measurements as the estimator takes them.
pub struct EstimationRows {
    pub rows: Vec<Row>,
    /// By row, the places in the table of what it was made from.
    pub of: Vec<Vec<usize>>,
    pub unused: Table<String>,
}

/// The switches that have a measurement.
fn measured_switches(model: &Model) -> std::collections::HashSet<&str> {
    let branches = model.measurements.iter().filter_map(|(_, m)| match &m.at {
        MeasuredAt::Branch { id, .. } => Some(id.as_str()),
        _ => None,
    });
    branches
        .filter(|id| model.switches.contains(id) && !is_branch(model, id))
        .collect()
}

fn is_branch(model: &Model, id: &str) -> bool {
    model.lines.contains(id) || model.transformers.contains(id) || model.transformers3.contains(id)
}

/// What [`EstimationNetwork::assemble`] needs to know of either network.
struct Parts {
    topology: Topology,
    buses: usize,
    line_ends: Vec<[End; 2]>,
    transformer_ends: Vec<[End; 2]>,
    transformer3_ends: Vec<[End; 3]>,
    grid_branch: Vec<Option<usize>>,
    switch_branch: Vec<Option<usize>>,
    notes: Vec<Note>,
}

impl EstimationNetwork {
    /// The balanced network. A switch that is measured stays a branch of it.
    pub fn balanced(model: &Model, zero_injection: bool) -> Result<Self, ModelError> {
        let net = BalancedNetwork::retaining(model, &measured_switches(model))?;
        let ybus = net.ybus();
        let parts = Parts {
            topology: net.topology,
            buses: net.buses.len(),
            line_ends: net.line_ends,
            transformer_ends: net.transformer_ends,
            transformer3_ends: net.transformer3_ends,
            grid_branch: net.grid_branch,
            switch_branch: net.switch_branch,
            notes: net.notes,
        };
        let buses = net.buses.clone();
        Self::assemble(model, zero_injection, 1, buses, parts, |flags, grids| {
            SeNetwork::from_bus_network(
                &net.buses,
                ybus,
                &net.lines,
                &net.transformers,
                &net.shunts,
                grids,
                flags,
            )
        })
    }

    /// The network of phases a, b and c. A closed switch makes its nodes one bus, measured or not.
    pub fn phases(model: &Model, zero_injection: bool) -> Result<Self, ModelError> {
        let net = UnbalancedNetwork::for_estimation(model)?;
        let parts = Parts {
            notes: net.topology.notes.clone(),
            buses: net.buses.len() / 3,
            switch_branch: vec![None; model.switches.len()],
            line_ends: net.line_ends.clone(),
            transformer_ends: net.transformer_ends.clone(),
            transformer3_ends: net.transformer3_ends.clone(),
            grid_branch: net.grid_branch.clone(),
            topology: net.topology.clone(),
        };
        let buses = net.buses.clone();
        Self::assemble(model, zero_injection, 3, buses, parts, |flags, grids| {
            SeNetwork::from_3ph(
                &net.buses,
                net.ybus(),
                &net.branches,
                &net.shunts,
                grids,
                &flags,
            )
        })
    }

    /// `network` makes the estimator's from the buses that feed in nothing, and the branches of the
    /// grids behind an impedance.
    fn assemble(
        model: &Model,
        zero_injection: bool,
        phases: usize,
        buses: Vec<Bus>,
        parts: Parts,
        network: impl FnOnce(Vec<bool>, &[usize]) -> SeNetwork,
    ) -> Result<Self, ModelError> {
        let topology = &parts.topology;
        let real = topology.kv.len();
        let mut at_bus = vec![Vec::new(); real];
        let mut nodes_at_bus = vec![Vec::new(); real];
        let mut behind_impedance = vec![false; real];
        let mut feeds = |kind, id: &str, node: &str, what: Option<Injecting>| {
            let Some(bus) = topology.bus(model, kind, id, node)? else {
                return Ok(());
            };
            match what {
                Some(what) => at_bus[bus].push(what),
                None => behind_impedance[bus] = true,
            }
            let node = model.nodes.position(node).expect("it has a bus");
            if !nodes_at_bus[bus].contains(&node) {
                nodes_at_bus[bus].push(node);
            }
            Ok::<_, ModelError>(())
        };
        for (k, (id, e)) in model.loads.iter().enumerate() {
            if e.in_service {
                feeds("load", id, &e.node, Some(Injecting::Load(k)))?;
            }
        }
        for (k, (id, e)) in model.generators.iter().enumerate() {
            if e.in_service {
                feeds("generator", id, &e.node, Some(Injecting::Generator(k)))?;
            }
        }
        for (k, (id, e)) in model.converters.iter().enumerate() {
            if e.in_service {
                feeds("converter", id, &e.node, Some(Injecting::Converter(k)))?;
            }
        }
        for (k, (id, e)) in model.external_grids.iter().enumerate() {
            if e.in_service {
                let ideal = parts.grid_branch[k].is_none();
                let what = ideal.then_some(Injecting::Grid(k));
                feeds("external grid", id, &e.node, what)?;
            }
        }

        let grids: Vec<usize> = parts.grid_branch.iter().flatten().copied().collect();
        // After the buses of the topology come the star points, where nothing is connected, and then
        // the fixed voltages behind external grids, where their power comes from. Without its
        // constraint neither a star point nor the branch to a fixed voltage is determined.
        let flags = (0..parts.buses)
            .map(|bus| match at_bus.get(bus) {
                Some(there) => there.is_empty() && (zero_injection || behind_impedance[bus]),
                None => bus < parts.buses - grids.len(),
            })
            .collect();
        let network = network(flags, &grids);
        Ok(Self {
            phases,
            buses,
            network,
            topology: parts.topology,
            line_ends: parts.line_ends,
            transformer_ends: parts.transformer_ends,
            transformer3_ends: parts.transformer3_ends,
            grid_branch: parts.grid_branch,
            switch_branch: parts.switch_branch,
            at_bus,
            nodes_at_bus,
            notes: parts.notes,
        })
    }

    /// The bus a branch's end is at.
    fn bus_of_end(&self, (branch, terminal): (usize, Terminal)) -> usize {
        self.network.terminals[self.phases * branch][terminal as usize].at / self.phases
    }

    /// The model's measurements as rows of the estimator. `model` may have other measurements than
    /// when the network was made, but no other equipment.
    pub fn rows(&self, model: &Model) -> Result<EstimationRows, ModelError> {
        let mut sums = Sums::default();
        let mut unused: BTreeMap<usize, String> = BTreeMap::new();
        for (k, (id, m)) in model.measurements.iter().enumerate() {
            check(id, m)?;
            let place = match self.place(model, id, m)? {
                Ok(place) => place,
                Err(why) => {
                    unused.insert(k, why.to_string());
                    continue;
                }
            };
            if !self.network.energized[self.phases * place.bus()] {
                unused.insert(k, "nothing supplies where it is".into());
                continue;
            }
            for phase in 0..self.phases {
                self.add(model, &mut sums, (k, id, m), place, phase)?;
            }
        }
        for (end, (_, current, _)) in &sums.currents {
            let power = sums.powers.iter().find_map(|p| p.branches.get(end));
            if let Some(power) = power {
                let [a, b] = [&current.of, &power.of].map(|of| &model.measurements.ids()[of[0]]);
                return Err(ModelError::Invalid(format!(
                    "measurements \"{a}\" and \"{b}\" are a current and a power at one end of a \
                     branch, which the estimate would count as two meters"
                )));
            }
        }
        let (rows, of) = self.flatten(model, sums);

        let mut used = vec![false; model.measurements.len()];
        for &k in of.iter().flatten() {
            used[k] = true;
        }
        for (k, (_, m)) in model.measurements.iter().enumerate().filter(|m| !used[m.0]) {
            unused.entry(k).or_insert_with(|| match (&m.at, m.current) {
                (_, Some(_)) => "a current without its angle cannot be used".into(),
                (MeasuredAt::Node(_) | MeasuredAt::Bus(_), _) if m.voltage.is_none() => {
                    "what another node of its bus feeds in is not measured".into()
                }
                (
                    MeasuredAt::Load(_)
                    | MeasuredAt::Generator(_)
                    | MeasuredAt::Converter(_)
                    | MeasuredAt::ExternalGrid(_)
                    | MeasuredAt::Shunt(_),
                    _,
                ) => "not everything at its bus is measured".into(),
                _ => "it has no reading of each phase".into(),
            });
        }
        let mut reasons = Table::default();
        for (k, why) in unused {
            reasons.insert(&model.measurements.ids()[k], why);
        }
        Ok(EstimationRows {
            rows,
            of,
            unused: reasons,
        })
    }

    /// Where a measurement is in the network, or why it cannot be used there.
    fn place(
        &self,
        model: &Model,
        id: &str,
        m: &Measurement,
    ) -> Result<Result<Place, &'static str>, ModelError> {
        const OFF: &str = "what it measures is out of service";
        let none = |kind: &str, of: &str| invalid(id, format_args!("there is no {kind} \"{of}\""));
        let at_node = |kind: &str, of: &str, node: &str| self.topology.bus(model, kind, of, node);
        let injecting = |bus: Option<usize>, in_service: bool, what: Injecting| match bus {
            Some(bus) if in_service => Ok(Place::Equipment { bus, what }),
            _ => Err(OFF),
        };
        Ok(match &m.at {
            MeasuredAt::Node(node) | MeasuredAt::Bus(node) => {
                let Some(position) = model.nodes.position(node) else {
                    return Err(none("node", node));
                };
                match self.topology.bus_of_node[position] {
                    None => Err(OFF),
                    Some(bus) => Ok(match m.at {
                        MeasuredAt::Node(_) => Place::Node {
                            bus,
                            node: position,
                        },
                        _ => Place::Bus { bus },
                    }),
                }
            }
            MeasuredAt::Branch { id: branch, end } => {
                let ends = if let Some(k) = model.lines.position(branch) {
                    self.line_ends[k].to_vec()
                } else if let Some(k) = model.transformers.position(branch) {
                    self.transformer_ends[k].to_vec()
                } else if let Some(k) = model.transformers3.position(branch) {
                    self.transformer3_ends[k].to_vec()
                } else if let Some((k, switch)) =
                    (model.switches.position(branch)).zip(model.switches.get(branch))
                {
                    match self.switch_branch[k] {
                        Some(b) if !switch.open => {
                            vec![Some((b, Terminal::From)), Some((b, Terminal::To))]
                        }
                        Some(_) => vec![None; 2],
                        None => {
                            return Ok(Err(
                                "the switch makes its two nodes one, so its flow is not \
                                           part of the estimate",
                            ));
                        }
                    }
                } else {
                    return Err(none("branch", branch));
                };
                let Some(&end) = ends.get(*end) else {
                    let what = format_args!("\"{branch}\" has no end {end}, counted from 0");
                    return Err(invalid(id, what));
                };
                match end {
                    Some((branch, terminal)) => Ok(Place::Branch {
                        bus: self.bus_of_end((branch, terminal)),
                        branch,
                        terminal,
                    }),
                    None => Err("the branch is open there"),
                }
            }
            MeasuredAt::Load(of) => {
                let e = model.loads.get(of).ok_or_else(|| none("load", of))?;
                let what = Injecting::Load(model.loads.position(of).expect("it is there"));
                injecting(at_node("load", of, &e.node)?, e.in_service, what)
            }
            MeasuredAt::Generator(of) => {
                let table = &model.generators;
                let e = table.get(of).ok_or_else(|| none("generator", of))?;
                let what = Injecting::Generator(table.position(of).expect("it is there"));
                injecting(at_node("generator", of, &e.node)?, e.in_service, what)
            }
            MeasuredAt::Converter(of) => {
                let table = &model.converters;
                let e = table.get(of).ok_or_else(|| none("converter", of))?;
                let what = Injecting::Converter(table.position(of).expect("it is there"));
                injecting(at_node("converter", of, &e.node)?, e.in_service, what)
            }
            MeasuredAt::ExternalGrid(of) => {
                let table = &model.external_grids;
                let e = table.get(of).ok_or_else(|| none("external grid", of))?;
                let k = table.position(of).expect("it is there");
                let bus = at_node("external grid", of, &e.node)?;
                match (self.grid_branch[k], bus) {
                    (Some(branch), Some(bus)) => Ok(Place::Grid { bus, branch }),
                    _ => injecting(bus, e.in_service, Injecting::Grid(k)),
                }
            }
            MeasuredAt::Shunt(of) => {
                let e = model.shunts.get(of).ok_or_else(|| none("shunt", of))?;
                let shunt = model.shunts.position(of).expect("it is there");
                match at_node("shunt", of, &e.node)? {
                    Some(bus) if e.in_service => Ok(Place::Shunt { bus, shunt }),
                    _ => Err(OFF),
                }
            }
        })
    }

    /// Adds what a measurement says of one phase.
    fn add(
        &self,
        model: &Model,
        sums: &mut Sums,
        (k, id, m): (usize, &str, &Measurement),
        place: Place,
        phase: usize,
    ) -> Result<(), ModelError> {
        let of = (self.phases == 3).then_some(phase);
        let at = self.phases * place.bus() + phase;
        let branch_at = |branch: usize| self.phases * branch + phase;
        let kv = self.topology.kv[place.bus()];

        if let Some(value) = m.voltage {
            let bus = match place {
                Place::Node { .. } | Place::Bus { .. } => sums.voltages.entry(at).or_default(),
                _ => return Err(invalid(id, "a voltage is that of a node")),
            };
            let Some((size, sigma, angle)) = polar(id, m, value, [kv, kv / 3f64.sqrt()], of)?
            else {
                return Ok(());
            };
            match angle {
                None => bus.magnitude.add(size, sigma, k),
                Some(angle) => {
                    // As certain as the magnitude is a distance of that size to either side.
                    let sigma_angle = m.sigma_angle.map_or(sigma, f64::to_radians);
                    bus.phasor.add(Complex::from_polar(size, angle), sigma, k);
                    bus.angle.add(0.0, sigma_angle, k);
                }
            }
            return Ok(());
        }

        if let Some(value) = m.current {
            let Place::Branch {
                branch, terminal, ..
            } = place
            else {
                return Err(invalid(id, "a current is that into a branch at one end"));
            };
            let base = model.base_mva * 1e3 / (3f64.sqrt() * kv);
            let Some((size, sigma, Some(angle))) = polar(id, m, value, [base; 2], of)? else {
                return Ok(());
            };
            let Some(sigma_angle) = m.sigma_angle.map(f64::to_radians) else {
                return Err(invalid(id, "the angle of a current needs a sigma_angle"));
            };
            let frame = match m.lag {
                true => AngleFrame::Local,
                false => AngleFrame::Global,
            };
            let [re, im] = cartesian(size, angle, sigma, sigma_angle);
            let here = (sums.currents)
                .entry((branch_at(branch), terminal))
                .or_insert((frame, Merged::default(), Merged::default()));
            if here.0 != frame {
                return Err(invalid(
                    id,
                    "another current is measured there, and one of the two angles is a lag and the \
                     other is not",
                ));
            }
            here.1.add(re.0, re.1, k);
            here.2.add(im.0, im.1, k);
            return Ok(());
        }

        let bases = [model.base_mva, model.base_mva / 3.0];
        let read = |value: Option<Reading>, sigma: Reading| match value {
            Some(value) => component(id, value, sigma, bases, of),
            None => Ok(None),
        };
        let readings = [
            read(m.p, m.sigma)?,
            read(m.q, m.sigma_q.unwrap_or(m.sigma))?,
        ];
        for (part, reading) in readings.into_iter().enumerate() {
            let Some((value, sigma)) = reading else {
                continue;
            };
            let sums = &mut sums.powers[part];
            match place {
                Place::Node { bus, node } => {
                    debug_assert_eq!(at, self.phases * bus + phase);
                    (sums.nodes.entry((at, node)).or_default()).add(value, sigma, k)
                }
                Place::Bus { .. } => sums.buses.entry(at).or_default().add(value, sigma, k),
                Place::Branch {
                    branch, terminal, ..
                } => (sums
                    .branches
                    .entry((branch_at(branch), terminal))
                    .or_default())
                .add(value, sigma, k),
                Place::Grid { branch, .. } => {
                    (sums.grids.entry(branch_at(branch)).or_default()).add(value, sigma, k)
                }
                Place::Shunt { shunt, .. } => {
                    (sums.shunts.entry((at, shunt)).or_default()).add(-value, sigma, k)
                }
                Place::Equipment { what, .. } => {
                    let sign = match what {
                        Injecting::Load(_) | Injecting::Converter(_) => -1.0,
                        Injecting::Generator(_) | Injecting::Grid(_) => 1.0,
                    };
                    (sums.equipment.entry((at, what)).or_default()).add(sign * value, sigma, k)
                }
            }
        }
        Ok(())
    }

    fn flatten(&self, model: &Model, sums: Sums) -> (Vec<Row>, Vec<Vec<usize>>) {
        let (mut rows, mut of) = (Vec::new(), Vec::new());
        let mut push = |kind, target, (value, sigma): (f64, f64), from: Vec<usize>| {
            rows.push(Row {
                kind,
                target,
                value,
                sigma,
            });
            of.push(from);
        };
        for (at, mut v) in sums.voltages {
            let target = Target::Bus(at);
            let phasor = v.phasor.value();
            if let Some((value, sigma)) = phasor {
                v.magnitude.join(value.norm(), sigma, &v.phasor.of);
            }
            if let Some(value) = v.magnitude.value() {
                push(
                    MeasurementKind::VoltageMagnitude,
                    target,
                    value,
                    v.magnitude.of,
                );
            }
            if let (Some((value, _)), Some((_, sigma))) = (phasor, v.angle.value()) {
                let value = (value.arg(), sigma);
                push(MeasurementKind::VoltageAngle, target, value, v.angle.of);
            }
        }

        let kinds = [MeasurementKind::ActivePower, MeasurementKind::ReactivePower];
        let mut shunts_at: HashMap<usize, Vec<usize>> = HashMap::new();
        for (k, (_, shunt)) in model.shunts.iter().enumerate() {
            let node = model.nodes.position(&shunt.node);
            let bus = node.and_then(|node| self.topology.bus_of_node[node]);
            if let Some(bus) = bus.filter(|_| shunt.in_service) {
                shunts_at.entry(bus).or_default().push(k);
            }
        }
        for (kind, sums) in kinds.into_iter().zip(sums.powers) {
            for (bus, there) in self.at_bus.iter().enumerate() {
                for at in (0..self.phases).map(|phase| self.phases * bus + phase) {
                    // A part of what a bus feeds in says nothing of the rest, so a sum is one only
                    // where all its parts are measured.
                    let each = there.iter().map(|what| sums.equipment.get(&(at, *what)));
                    if let Some((value, from)) = total(each) {
                        push(kind, Target::Bus(at), value, from);
                    }

                    let mut whole = sums.buses.get(&at).cloned().unwrap_or_default();
                    let range = (at, 0)..=(at, usize::MAX);
                    let measured: Vec<_> = sums.nodes.range(range).collect();
                    let complete = (self.nodes_at_bus[bus].iter())
                        .all(|node| sums.nodes.contains_key(&(at, *node)));
                    if complete
                        && let Some(((value, sigma), from)) =
                            total(measured.into_iter().map(|(_, m)| Some(m)))
                    {
                        whole.join(value, sigma, &from);
                    }
                    if let Some(value) = whole.value() {
                        push(kind, Target::NodeInjection(at), value, whole.of);
                    }

                    let here = shunts_at.get(&bus).into_iter().flatten();
                    if let Some((value, from)) = total(here.map(|k| sums.shunts.get(&(at, *k)))) {
                        push(kind, Target::ShuntInjection { bus: at }, value, from);
                    }
                }
            }
            for (branch, m) in sums.grids {
                if let Some(value) = m.value() {
                    push(kind, Target::SourceInjection { branch }, value, m.of);
                }
            }
            for ((branch, terminal), m) in sums.branches {
                if let Some(value) = m.value() {
                    push(
                        kind,
                        Target::BranchTerminal { branch, terminal },
                        value,
                        m.of,
                    );
                }
            }
        }
        for ((branch, terminal), (frame, re, im)) in sums.currents {
            let target = Target::BranchTerminalCurrent {
                branch,
                terminal,
                frame,
            };
            for (kind, m) in [
                (MeasurementKind::CurrentReal, re),
                (MeasurementKind::CurrentImag, im),
            ] {
                if let Some(value) = m.value() {
                    push(kind, target, value, m.of);
                }
            }
        }
        (rows, of)
    }

    /// Estimates what the measurements determine, on the network without the rest.
    fn solve_partial<T: PerPhase>(
        mut self,
        model: &Model,
        options: &EstimationOptions,
    ) -> Result<Unread<T>, ModelError> {
        let mut rows = self.rows(model)?;
        some(&rows)?;
        let mut buses = self.buses.clone();
        let mut known = self.network.energized.clone();
        let part = observability::observable_part(
            &rows.rows,
            &buses,
            &self.network,
            &StateLayout::new(&buses, &rows.rows, &self.network),
            &Constraints::new(&self.network),
        );
        for unknown in &part.undetermined {
            known[unknown.bus] = false;
        }
        if !part.undetermined.is_empty() {
            rows.keep(model, &part.kept);
            some(&rows)?;
            part.restrict(&mut self.network);
        }
        let report = estimate_from_starts(&rows.rows, &mut buses, &self.network, &options.solver);
        Ok(Arc::new(self).later(model, rows, buses, report, known, options))
    }

    /// [`assessed`](Self::assessed) when it is read, of the model as it is now.
    fn later<T: PerPhase>(
        self: Arc<Self>,
        model: &Model,
        rows: EstimationRows,
        buses: Vec<Bus>,
        report: SeReport,
        known: Vec<bool>,
        options: &EstimationOptions,
    ) -> Unread<T> {
        let ended = (report.status, report.iterations, report.objective);
        let (measured, model, options) = (
            model.measurements.shared_ids(),
            model.for_results(),
            *options,
        );
        let read =
            move || self.assessed(&model, &measured, &rows, &buses, &report, &known, &options);
        (ended, Box::new(read))
    }

    /// [`result`](Self::result), with how well the measurements fit it.
    #[allow(clippy::too_many_arguments)]
    fn assessed<T: PerPhase>(
        &self,
        model: &Model,
        measured: &[String],
        rows: &EstimationRows,
        buses: &[Bus],
        report: &SeReport,
        known: &[bool],
        options: &EstimationOptions,
    ) -> StateEstimation<T> {
        let network = &self.network;
        let mut result = self.result(model, measured, rows, buses, report, known);
        if report.status == SeStatus::Converged {
            let bad = bad_data::analyze(
                &rows.rows,
                &report.residuals,
                buses,
                network,
                &StateLayout::new(buses, &rows.rows, network),
                &Constraints::new(network),
                Candidates {
                    limit: options.suspects,
                },
            );
            result.chi_squared = Some(ChiSquared {
                value: bad.chi_squared,
                degrees_of_freedom: bad.degrees_of_freedom,
                p_value: bad.p_value,
            });
            for suspect in bad.suspects {
                result.residuals[suspect.measurement].normalized =
                    Some(suspect.normalized_residual);
            }
        }
        result
    }

    fn observability(&self, model: &Model) -> Result<Observability, ModelError> {
        let rows = self.rows(model)?.rows;
        let mut buses = self.buses.clone();
        linear_start(&mut buses, &self.network, &rows);
        let report = observability::analyze(
            &rows,
            &buses,
            &self.network,
            &StateLayout::new(&buses, &rows, &self.network),
            &Constraints::new(&self.network),
        );
        let mut undetermined: Vec<Undetermined> = Vec::new();
        for unknown in report
            .unobservable
            .iter()
            .chain(&report.structurally_unmeasured)
        {
            let bus = Some(unknown.bus / self.phases);
            let node = self.topology.bus_of_node.iter().position(|b| *b == bus);
            // Star points and what is behind an external grid's impedance are not nodes.
            let Some(node) = node else { continue };
            let one = Undetermined {
                node: model.nodes.ids()[node].clone(),
                phase: (self.phases == 3).then_some(unknown.bus % 3),
                quantity: unknown.quantity,
            };
            if !undetermined.contains(&one) {
                undetermined.push(one);
            }
        }
        Ok(Observability {
            undetermined,
            partial: report.skipped_numerical,
            current_without_reference: report.global_current_without_angle_reference,
        })
    }

    /// The state `buses` by the ids of the model, as far as it is `known`.
    fn result<T: PerPhase>(
        &self,
        model: &Model,
        measured: &[String],
        rows: &EstimationRows,
        buses: &[Bus],
        report: &SeReport,
        known: &[bool],
    ) -> StateEstimation<T> {
        debug_assert_eq!(T::PHASES, self.phases);
        let mut known = known.to_vec();
        for bus in &report.unconstrained {
            known[*bus] = false;
        }
        let n = self.phases;
        let base = model.base_mva / n as f64;
        let v = bus_voltages(buses);
        let sees = |f: &CurrentFunctional| f.coefficients.iter().all(|(bus, _)| known[*bus]);
        // `None` where what it depends on is not known. One without supply has no flow.
        let flow = |end: End| {
            let Some((branch, terminal)) = end else {
                return Some(Flow {
                    p: T::each(|_| 0.0),
                    q: T::each(|_| 0.0),
                });
            };
            let of = |p: usize| &self.network.terminals[n * branch + p][terminal as usize];
            let dead = !self.network.energized[of(0).at];
            if !dead && !(0..n).all(|p| sees(of(p))) {
                return None;
            }
            let s = |p: usize| match dead {
                true => Complex::default(),
                false => of(p).power(&v) * base,
            };
            Some(Flow {
                p: T::each(|p| s(p).re),
                q: T::each(|p| s(p).im),
            })
        };
        let mut voltages = Table::default();
        let mut injections = Table::default();
        let mut undetermined = Vec::new();
        for ((id, node), at) in model.nodes.iter().zip(&self.topology.bus_of_node) {
            let Some(at) = at.filter(|&at| self.network.energized[n * at]) else {
                continue;
            };
            if !(0..n).all(|p| known[n * at + p]) {
                undetermined.push(id.to_string());
                continue;
            }
            let kv = self.topology.kv[at];
            let of = |f: &dyn Fn(&Bus) -> f64| T::each(|p| f(&buses[n * at + p]));
            voltages.insert(
                id,
                Voltage {
                    pu: of(&|b| b.voltage_mag * (kv / node.kv)),
                    kv: of(&|b| b.voltage_mag * kv),
                    angle: of(&|b| {
                        let turn = b.voltage_ang.to_degrees();
                        turn - 360.0 * (turn / 360.0).round()
                    }),
                },
            );
            let total = |p: usize| self.network.functional(Target::NodeInjection(n * at + p));
            if (0..n).all(|p| total(p).is_none_or(|f| sees(&f))) {
                let s = |p: usize| total(p).map_or(Complex::default(), |f| f.power(&v)) * base;
                let flow = Flow {
                    p: T::each(|p| s(p).re),
                    q: T::each(|p| s(p).im),
                };
                injections.insert(id, flow);
            }
        }
        let mut switches = Table::default();
        for (id, branch) in model.switches.ids().iter().zip(&self.switch_branch) {
            if let Some(k) = *branch
                && let Some(from) = flow(Some((k, Terminal::From)))
                && let Some(to) = flow(Some((k, Terminal::To)))
            {
                switches.insert(id, [from, to]);
            }
        }
        let residuals = (rows.rows.iter().zip(&rows.of).zip(&report.residuals))
            .filter(|((row, _), _)| row.sigma.is_finite())
            .map(|((row, of), residual)| {
                let at = match row.target {
                    Target::Bus(at) | Target::NodeInjection(at) => at,
                    Target::ShuntInjection { bus } => bus,
                    Target::SourceInjection { branch } => branch,
                    Target::BranchTerminal { branch, .. }
                    | Target::BranchTerminalCurrent { branch, .. } => branch,
                };
                let unit = match (row.kind, row.target) {
                    (MeasurementKind::VoltageMagnitude, _) => self.topology.kv[at / n],
                    (MeasurementKind::VoltageAngle, _) => 1f64.to_degrees(),
                    (_, Target::BranchTerminalCurrent { terminal, .. }) => {
                        let kv = self.topology.kv[self.bus_of_end((at / n, terminal))];
                        model.base_mva * 1e3 / (3f64.sqrt() * kv)
                    }
                    _ => base,
                };
                Residual {
                    measurements: of.iter().map(|&k| measured[k].clone()).collect(),
                    kind: row.kind,
                    phase: (n == 3).then_some(at % 3),
                    value: row.value * unit,
                    sigma: row.sigma * unit,
                    residual: residual * unit,
                    normalized: None,
                }
            })
            .collect();
        StateEstimation {
            status: report.status,
            iterations: report.iterations,
            objective: report.objective,
            voltages,
            injections,
            lines: known_flows(&model.lines, &self.line_ends, flow),
            transformers: known_flows(&model.transformers, &self.transformer_ends, flow),
            transformers3: known_flows(&model.transformers3, &self.transformer3_ends, flow),
            switches,
            residuals,
            chi_squared: None,
            undetermined,
            unused: rows.unused.clone(),
            notes: self.notes.clone(),
        }
    }
}

impl EstimationRows {
    /// Leaves out the rows that are not `kept`.
    fn keep(&mut self, model: &Model, kept: &[bool]) {
        let mut of = self.of.iter().zip(kept).filter(|(_, kept)| **kept);
        let still: std::collections::HashSet<usize> =
            of.by_ref().flat_map(|(of, _)| of.iter().copied()).collect();
        for k in self.of.iter().flatten().filter(|k| !still.contains(k)) {
            let why = "the measurements do not determine what it depends on";
            (self.unused).insert(&model.measurements.ids()[*k], why.to_string());
        }
        let mut keep = kept.iter();
        self.rows.retain(|_| *keep.next().expect("one per row"));
        let mut keep = kept.iter();
        self.of.retain(|_| *keep.next().expect("one per row"));
    }
}

/// What flows in at each element's ends, of those where all of it is known.
fn known_flows<E, T: Clone, const N: usize>(
    table: &Table<E>,
    ends: &[[End; N]],
    flow: impl Fn(End) -> Option<Flow<T>>,
) -> Table<[Flow<T>; N]> {
    Table::per(table, |(at, _)| {
        let flows: Vec<Flow<T>> = ends[at].iter().filter_map(|end| flow(*end)).collect();
        flows.try_into().ok()
    })
}

fn some(rows: &EstimationRows) -> Result<(), ModelError> {
    if !rows.rows.is_empty() {
        return Ok(());
    }
    let why = match rows.unused.iter().next() {
        Some((id, why)) => format!("none of its measurements can be used: of \"{id}\", {why}"),
        None => "it has no measurements".into(),
    };
    Err(ModelError::Invalid(format!(
        "there is nothing to estimate the model's state from: {why}"
    )))
}

impl Model {
    /// The state its [`measurements`](Self::measurements) fit best, of the balanced grid. A reading by
    /// phase counts with its mean, or with its positive sequence where it has angles.
    ///
    /// What the loads and generators are stated to have is only a start, and the same is true of what
    /// holds a voltage.
    ///
    /// An estimate that does not converge is not an error: [`StateEstimation::status`] says so. Where
    /// the measurements do not determine the state it is [`SeStatus::Singular`], or by rounding one of
    /// the many states that fit them. [`observability`](Self::observability) has what is missing, and
    /// [`partial`](EstimationOptions::partial) estimates the rest.
    pub fn state_estimation(
        &self,
        options: &EstimationOptions,
    ) -> Result<StateEstimation<f64>, ModelError> {
        let (_, state) = self.estimate(options)?;
        Ok(state())
    }

    /// As [`state_estimation`](Self::state_estimation), of phases a, b and c. A reading of the phases
    /// together counts for each as if they were balanced. It needs the zero sequence, as
    /// [`power_flow_3ph`](Self::power_flow_3ph) does.
    pub fn state_estimation_3ph(
        &self,
        options: &EstimationOptions,
    ) -> Result<StateEstimation<[f64; 3]>, ModelError> {
        let (_, state) = self.estimate(options)?;
        Ok(state())
    }

    /// The estimate, of `f64` for a balanced grid or `[f64; 3]` for its phases, with the result
    /// worked out when it is read.
    pub fn state_estimation_lazy<T: PerPhase>(
        &self,
        options: &EstimationOptions,
    ) -> Result<LazyEstimation<T>, ModelError> {
        let (ended, state) = self.estimate(options)?;
        Ok(LazyEstimation::new(ended, state))
    }

    /// The network, its start and the estimator stay with the model for the next estimate: new
    /// readings of the same meters change none of them.
    fn estimate<T: PerPhase>(&self, options: &EstimationOptions) -> Result<Unread<T>, ModelError> {
        if options.partial {
            let network = match T::PHASES {
                1 => EstimationNetwork::balanced(self, options.zero_injection)?,
                _ => EstimationNetwork::phases(self, options.zero_injection)?,
            };
            return network.solve_partial(self, options);
        }
        let last = lock(&self.kept.estimation).take();
        let mut kept = Prepared::of(last, self, options.zero_injection, T::PHASES)?;
        let network = kept.network.clone();
        let solved = network.rows(self).and_then(|rows| {
            some(&rows)?;
            let mut buses = network.buses.clone();
            let report = kept.estimate(&rows.rows, &mut buses, options.solver);
            let known = network.network.energized.clone();
            Ok((network.clone()).later(self, rows, buses, report, known, options))
        });
        *lock(&self.kept.estimation) = Some(kept);
        solved
    }

    /// What the measurements do not determine.
    pub fn observability(
        &self,
        three_phase: bool,
        zero_injection: bool,
    ) -> Result<Observability, ModelError> {
        let network = match three_phase {
            true => EstimationNetwork::phases(self, zero_injection)?,
            false => EstimationNetwork::balanced(self, zero_injection)?,
        };
        network.observability(self)
    }

    /// Estimates the grid once for each of these sets of measurements, on `threads` threads, or as
    /// many as there are cores for 0. The model's own are not used.
    ///
    /// They share one factorization's structure, so either all or none may measure a voltage's angle.
    pub fn state_estimation_batch(
        &self,
        scenarios: Vec<Table<Measurement>>,
        options: &EstimationOptions,
        threads: usize,
    ) -> Result<Vec<StateEstimation<f64>>, ModelError> {
        self.batch(scenarios, options, threads, false)
    }

    /// As [`state_estimation_batch`](Self::state_estimation_batch), of phases a, b and c.
    pub fn state_estimation_batch_3ph(
        &self,
        scenarios: Vec<Table<Measurement>>,
        options: &EstimationOptions,
        threads: usize,
    ) -> Result<Vec<StateEstimation<[f64; 3]>>, ModelError> {
        self.batch(scenarios, options, threads, true)
    }

    fn batch<T: PerPhase>(
        &self,
        scenarios: Vec<Table<Measurement>>,
        options: &EstimationOptions,
        threads: usize,
        three_phase: bool,
    ) -> Result<Vec<StateEstimation<T>>, ModelError> {
        if options.partial {
            return Err(ModelError::Invalid(
                "a batch shares what is estimated, so none of it can be partial".into(),
            ));
        }
        let mut model = self.clone();
        // A switch is a branch where any scenario measures it.
        model.measurements = Table::default();
        for (k, scenario) in scenarios.iter().enumerate() {
            for (id, m) in scenario.iter() {
                model.measurements.insert(format!("{k} {id}"), m.clone());
            }
        }
        let network = match three_phase {
            true => EstimationNetwork::phases(&model, options.zero_injection)?,
            false => EstimationNetwork::balanced(&model, options.zero_injection)?,
        };
        let mut read = Vec::with_capacity(scenarios.len());
        for measurements in &scenarios {
            model.measurements = measurements.clone();
            let rows = network.rows(&model)?;
            some(&rows)?;
            read.push(rows);
        }
        let failed = |e: crate::se::batch::SeBatchError| ModelError::Invalid(e.to_string());
        let each: Vec<Vec<Row>> = read.iter().map(|r| r.rows.clone()).collect();
        let (template, overrides) = align_scenarios(&each).map_err(failed)?;
        let solver = match threads {
            0 => SeBatchSolver::new(options.solver),
            n => SeBatchSolver::with_threads(options.solver, n).map_err(failed)?,
        };
        let solved = solver
            .estimate(&network.buses, &network.network, &template, &overrides)
            .map_err(failed)?;

        let mut results = Vec::with_capacity(solved.len());
        for ((measurements, rows), mut one) in scenarios.into_iter().zip(read).zip(solved) {
            // The residuals are of all the scenarios' rows together.
            let of_all: HashMap<_, _> = (template.iter().zip(&one.report.residuals))
                .map(|(row, residual)| ((row.kind, row.target), *residual))
                .collect();
            let own = rows.rows.iter().map(|row| of_all[&(row.kind, row.target)]);
            one.report.residuals = own.collect();
            let known = &network.network.energized;
            results.push(network.result(
                &model,
                measurements.ids(),
                &rows,
                &one.buses,
                &one.report,
                known,
            ));
        }
        Ok(results)
    }
}

#[derive(Clone, Copy, Debug)]
enum Place {
    Node {
        bus: usize,
        node: usize,
    },
    Bus {
        bus: usize,
    },
    Branch {
        bus: usize,
        branch: usize,
        terminal: Terminal,
    },
    /// An external grid behind its impedance.
    Grid {
        bus: usize,
        branch: usize,
    },
    Shunt {
        bus: usize,
        shunt: usize,
    },
    Equipment {
        bus: usize,
        what: Injecting,
    },
}

impl Place {
    fn bus(self) -> usize {
        match self {
            Place::Node { bus, .. }
            | Place::Bus { bus }
            | Place::Branch { bus, .. }
            | Place::Grid { bus, .. }
            | Place::Shunt { bus, .. }
            | Place::Equipment { bus, .. } => bus,
        }
    }
}

/// Several readings of one quantity: the mean by certainty, which is more certain than any of them.
#[derive(Clone, Debug, Default)]
struct Merged<T = f64> {
    weighted: T,
    weight: f64,
    of: Vec<usize>,
}

impl<T: Copy + std::ops::AddAssign + std::ops::Mul<f64, Output = T>> Merged<T> {
    fn add(&mut self, value: T, sigma: f64, from: usize) {
        self.join(value, sigma, &[from]);
    }

    fn join(&mut self, value: T, sigma: f64, from: &[usize]) {
        let weight = 1.0 / (sigma * sigma);
        self.weighted += value * weight;
        self.weight += weight;
        for k in from {
            if !self.of.contains(k) {
                self.of.push(*k);
            }
        }
    }

    fn value(&self) -> Option<(T, f64)> {
        (self.weight > 0.0).then(|| {
            (
                self.weighted * (1.0 / self.weight),
                self.weight.sqrt().recip(),
            )
        })
    }
}

/// The sum of different quantities, if there are any and all are measured.
fn total<'a>(parts: impl Iterator<Item = Option<&'a Merged>>) -> Option<((f64, f64), Vec<usize>)> {
    let (mut value, mut variance, mut of) = (0.0, 0.0, Vec::new());
    for part in parts {
        let part = part?;
        let (v, sigma) = part.value()?;
        value += v;
        variance += sigma * sigma;
        of.extend(&part.of);
    }
    (!of.is_empty()).then(|| ((value, variance.sqrt()), of))
}

#[derive(Default)]
struct VoltageSums {
    magnitude: Merged,
    /// Those with an angle: the mean of phasors that differ is shorter than that of their sizes.
    phasor: Merged<Complex<f64>>,
    /// Only for its certainty.
    angle: Merged,
}

/// What active or reactive power adds up from. Equipment and shunts count as they feed in.
#[derive(Default)]
struct PowerSums {
    equipment: BTreeMap<(usize, Injecting), Merged>,
    shunts: BTreeMap<(usize, usize), Merged>,
    nodes: BTreeMap<(usize, usize), Merged>,
    buses: BTreeMap<usize, Merged>,
    grids: BTreeMap<usize, Merged>,
    branches: BTreeMap<(usize, Terminal), Merged>,
}

#[derive(Default)]
struct Sums {
    voltages: BTreeMap<usize, VoltageSums>,
    powers: [PowerSums; 2],
    currents: BTreeMap<(usize, Terminal), (AngleFrame, Merged, Merged)>,
}

fn invalid(id: &str, what: impl std::fmt::Display) -> ModelError {
    ModelError::Invalid(format!("measurement \"{id}\": {what}"))
}

/// That a measurement is one of a voltage, a current or a power, in numbers.
fn check(id: &str, m: &Measurement) -> Result<(), ModelError> {
    let kinds = [
        m.voltage.is_some(),
        m.current.is_some(),
        m.p.is_some() || m.q.is_some(),
    ];
    if kinds.iter().filter(|k| **k).count() != 1 {
        let what =
            "it needs to be of a voltage, of a current, or of p and q, and only one of these";
        return Err(invalid(id, what));
    }
    if m.angle.is_some() && kinds[2] {
        return Err(invalid(id, "a power has no angle"));
    }
    let values = |r: Reading| match r {
        Reading::One(v) => vec![v],
        Reading::Phases(v) => v.into_iter().flatten().collect(),
    };
    let readings = [m.voltage, m.current, m.angle, m.p, m.q];
    for v in readings.into_iter().flatten().flat_map(values) {
        if !v.is_finite() {
            return Err(invalid(id, format_args!("{v} is not a value")));
        }
    }
    let one = m.sigma_angle.map(Reading::One);
    for s in [Some(m.sigma), m.sigma_q, one]
        .into_iter()
        .flatten()
        .flat_map(values)
    {
        if !(s > 0.0 && s.is_finite()) {
            let what = format_args!("a sigma is {s}, and has to be a positive number");
            return Err(invalid(id, what));
        }
    }
    Ok(())
}

/// A reading's value and sigma in per unit, of one phase or, for `None`, of the balanced grid. The
/// bases are those of the phases together and of one. `None` if a phase it needs is missing.
fn component(
    id: &str,
    value: Reading,
    sigma: Reading,
    [one, each]: [f64; 2],
    phase: Option<usize>,
) -> Result<Option<(f64, f64)>, ModelError> {
    let values = match (value, sigma) {
        (Reading::One(v), Reading::One(s)) => return Ok(Some((v / one, s / one))),
        (Reading::One(_), Reading::Phases(_)) => {
            return Err(invalid(id, "its sigma is by phase and its reading is not"));
        }
        (Reading::Phases(v), _) => v,
    };
    let mut pairs = [None; 3];
    for (k, pair) in pairs.iter_mut().enumerate() {
        let sigma = match sigma {
            Reading::One(s) => Some(s),
            Reading::Phases(s) => s[k],
        };
        if let Some(v) = values[k] {
            let s = sigma.ok_or_else(|| invalid(id, "a phase has a reading and no sigma"))?;
            *pair = Some((v / each, s / each));
        }
    }
    Ok(match (phase, pairs) {
        (Some(k), _) => pairs[k],
        // The mean of the variances and not that of the mean: power-grid-model's choice, which does
        // not take one instrument's three readings for independent.
        (None, [Some(a), Some(b), Some(c)]) => Some((
            (a.0 + b.0 + c.0) / 3.0,
            ((a.1 * a.1 + b.1 * b.1 + c.1 * c.1) / 3.0).sqrt(),
        )),
        (None, _) => None,
    })
}

/// As [`component`] for what may have an angle: its size, the sigma of that, and the angle in
/// radians.
#[allow(clippy::type_complexity)]
fn polar(
    id: &str,
    m: &Measurement,
    value: Reading,
    bases: [f64; 2],
    phase: Option<usize>,
) -> Result<Option<(f64, f64, Option<f64>)>, ModelError> {
    let Some((size, sigma)) = component(id, value, m.sigma, bases, phase)? else {
        return Ok(None);
    };
    // A lag is against the phase's own voltage, which is turned as the current is.
    let turn = |k: usize| if m.lag { 0.0 } else { PHASE_ANGLE[k] };
    Ok(Some(match (m.angle, value) {
        (None, _) => (size, sigma, None),
        (Some(Reading::One(a)), Reading::One(_)) => {
            (size, sigma, Some(a.to_radians() + phase.map_or(0.0, turn)))
        }
        (Some(Reading::Phases(angles)), Reading::Phases(sizes)) => match phase {
            Some(k) => (size, sigma, angles[k].map(f64::to_radians)),
            None => {
                let mut sum = Complex::new(0.0, 0.0);
                for k in 0..3 {
                    let (Some(v), Some(a)) = (sizes[k], angles[k]) else {
                        return Ok(Some((size, sigma, None)));
                    };
                    sum += Complex::from_polar(v / bases[1], a.to_radians() - turn(k));
                }
                let mean = sum / 3.0;
                (mean.norm(), sigma, Some(mean.arg()))
            }
        },
        _ => {
            return Err(invalid(
                id,
                "its reading and the angle have to be both by phase or both not",
            ));
        }
    }))
}

/// The real and the imaginary part of a phasor, each with its sigma, from the variances of its size
/// and angle up to their second order, as power-grid-model has them.
fn cartesian(size: f64, angle: f64, sigma: f64, sigma_angle: f64) -> [(f64, f64); 2] {
    let (sin, cos) = angle.sin_cos();
    let (along, turned) = (sigma * sigma, sigma_angle * sigma_angle);
    let squared = size * size;
    let variance = |own: f64, other: f64| {
        along * own
            + squared * turned * other
            + 0.5 * squared * turned * turned * own
            + along * turned * other
    };
    let (sin2, cos2) = (sin * sin, cos * cos);
    [
        (size * cos, variance(cos2, sin2).sqrt()),
        (size * sin, variance(sin2, cos2).sqrt()),
    ]
}
