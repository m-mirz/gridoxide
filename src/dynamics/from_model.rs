//! The simulation of a [`Model`] over time: [`build`] makes a [`DynamicSystem`] of it at the
//! operating point its power flow finds.
//!
//! - A generator does what its [`GeneratorDynamics`] says. One without is refused, not guessed at,
//!   unless [`Options::typical_data`] asks for the typical machine of its kind.
//!   A wind or solar unit needs none: it is a constant current.
//! - An external grid is an infinite bus, at its node or behind its impedance.
//! - A load with exponents follows its voltage by them.
//! - What else there is at a bus is a constant admittance, or where it feeds in active power, as a
//!   DC link or the neighbour behind a boundary does, a constant current.
//! - An island without a machine or an infinite bus has nothing that swings. Its voltages are held.
//!
//! Each generator starts from its output in the power flow, also where several are at one bus.

use std::collections::{HashMap, HashSet};

use num_complex::Complex;
use serde::Deserialize;

use super::events::{Event, EventKind};
use super::init::{DeviceSpec, SystemSpec};
use super::json::UnitSpec;
use super::models::InitError;
use super::models::load::{ExponentialLoad, ZipLoad};
use super::{DynamicSystem, Trajectory, typical};
use crate::model::dynamics::{EnergySource, GeneratorDynamics, MachineSpec, UnitDynamics};
use crate::model::{Kind, Model, ModelError, Note, Solved};
use crate::network::{admittance_matrix, connected_components, power_injections};
use crate::powerflow::PowerFlowOptions;

/// Below this voltage, per unit, a source's current falls with the voltage.
const SOURCE_CUTOFF: f64 = 0.5;

/// The voltage a load with exponents becomes a constant impedance below, per unit. At a bus this
/// low is a fault, and what its load draws is nothing beside it.
const LOAD_CUTOFF: f64 = 1e-3;

/// What a bus has to feed in beside its generators to be a source, MW.
const FEEDS_IN: f64 = 1e-3;

#[derive(Clone, Debug)]
pub struct Options {
    /// The nominal frequency, Hz.
    pub f_nom: f64,
    /// Whether the machines carry the rotor speed on their speed voltages and write the swing
    /// equation in torque, as Dynawo does. See [`super::models::machine`].
    pub speed_voltages: bool,
    /// Whether a generator that is not known to do anything is taken as a typical machine of its
    /// kind, which [`ModelDynamics::notes`] then says. Off, it is refused.
    pub typical_data: bool,
    /// For the power flow the simulation starts from.
    pub power_flow: PowerFlowOptions,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            f_nom: 50.0,
            speed_voltages: false,
            typical_data: false,
            power_flow: PowerFlowOptions {
                // What the power flow leaves open moves the machines before any event.
                tol: 1e-10,
                ..Default::default()
            },
        }
    }
}

/// A machine of the system.
#[derive(Clone, Debug)]
pub struct Unit {
    /// The generator's id, which its states have in their names.
    pub id: String,
    pub bus: usize,
    pub dynamics: UnitDynamics,
    /// Whether it is a typical machine and not the model's own data.
    pub typical: bool,
    /// What it feeds in at the start, per unit.
    pub s: Complex<f64>,
}

/// A model as a dynamic system at its operating point.
#[derive(Debug)]
pub struct ModelDynamics {
    pub system: DynamicSystem,
    /// In the order of the system's devices, of which they are the first.
    pub units: Vec<Unit>,
    /// The generators that are a constant current, in an island that swings.
    pub sources: Vec<String>,
    /// The infinite buses, each with the generator or external grid that makes it one.
    pub infinite_buses: Vec<(usize, String)>,
    /// What was assumed, and what does otherwise than the model says.
    pub notes: Vec<Note>,
    /// By bus, the id it has in the [`trajectory`](Self::name_buses): its node's, the first of those
    /// that switches join.
    pub bus_ids: Vec<String>,
    bus_of_node: HashMap<String, usize>,
    branches: HashMap<String, Vec<usize>>,
    /// The place of a generator among the devices.
    generators: HashMap<String, usize>,
    base_mva: f64,
    /// By bus, ohm.
    base_ohm: Vec<f64>,
}

/// Something that happens during a simulation, to an element of the model.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Disturbance {
    /// Seconds from the start.
    pub t: f64,
    #[serde(flatten)]
    pub what: What,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum What {
    /// A three-phase fault through this impedance, ohm.
    Fault {
        node: String,
        #[serde(default)]
        r: f64,
        #[serde(default)]
        x: f64,
    },
    ClearFault {
        node: String,
    },
    /// A line or transformer goes out of service.
    BranchTrip {
        branch: String,
    },
    /// One that tripped comes back.
    BranchClose {
        branch: String,
    },
    GeneratorTrip {
        generator: String,
    },
    /// What a node draws rises by this much, MW and MVAr.
    LoadStep {
        node: String,
        p: f64,
        #[serde(default)]
        q: f64,
    },
}

/// What a generator is in the simulation.
enum Role {
    /// And whether it is a typical one.
    Machine(Box<UnitDynamics>, bool),
    Current,
    Rest,
}

fn invalid(what: impl std::fmt::Display) -> ModelError {
    ModelError::Invalid(what.to_string())
}

/// Solves the power flow of `model` and builds its dynamic system there.
pub fn build(model: &Model, options: &Options) -> Result<ModelDynamics, ModelError> {
    let network = model.balanced()?;
    let Solved {
        flow,
        buses,
        transformers,
    } = network.solve(model, options.power_flow.clone())?;
    if !flow.converged {
        return Err(invalid(format!(
            "the power flow the simulation starts from does not converge in {} iterations",
            flow.iterations
        )));
    }
    let base = model.base_mva;
    let mut notes = flow.notes.clone();
    let energized: Vec<bool> = buses.iter().map(|b| b.voltage_mag > 0.0).collect();
    let bus_of_node: HashMap<String, usize> = (model.nodes.ids().iter())
        .zip(&network.topology.bus_of_node)
        .filter_map(|(id, at)| Some((id.clone(), (*at)?)))
        .collect();

    let mut infinite: Vec<Option<&str>> = vec![None; buses.len()];
    for (k, id) in model.external_grids.ids().iter().enumerate() {
        if let Some(at) = network
            .external_grid_bus(model, k)
            .filter(|&at| energized[at])
        {
            infinite[at].get_or_insert(id);
        }
    }
    // Those with an output in the power flow are in service and supplied.
    let running = || {
        (model.generators.iter()).filter_map(|(id, g)| {
            let out = flow.generators.get(id)?;
            let s = Complex::new(out.p, out.q) / base;
            Some((id, g, *bus_of_node.get(&g.node)?, s))
        })
    };
    for (id, g, at, _) in running() {
        if g.dynamics == Some(GeneratorDynamics::InfiniteBus) {
            infinite[at].get_or_insert(id);
        }
    }

    let mut placed = Vec::new();
    let mut unknown = Vec::new();
    for (id, g, at, s) in running() {
        if let Some(by) = infinite[at] {
            if matches!(g.dynamics, Some(GeneratorDynamics::SynchronousMachine(_))) {
                notes.push(Note::new(
                    Kind::NoSwing,
                    vec![id.to_string(), by.to_string()],
                    format!(
                        "generator \"{id}\" does not swing: it is at the infinite bus of \"{by}\""
                    ),
                ));
            }
            continue;
        }
        let role = match &g.dynamics {
            Some(GeneratorDynamics::SynchronousMachine(unit)) => Role::Machine(unit.clone(), false),
            Some(GeneratorDynamics::ConstantCurrent) => Role::Current,
            Some(GeneratorDynamics::ConstantAdmittance) => Role::Rest,
            Some(GeneratorDynamics::InfiniteBus) => unreachable!("its bus is infinite"),
            None if matches!(g.source, Some(EnergySource::Wind | EnergySource::Solar)) => {
                Role::Current
            }
            None => match typical::machine(g).filter(|_| options.typical_data) {
                Some((machine, what)) => {
                    notes.push(Note::on(
                        Kind::TypicalMachine,
                        id.to_string(),
                        format!("generator \"{id}\" has no dynamic data, and is taken as {what}"),
                    ));
                    let unit = UnitDynamics {
                        machine: MachineSpec::GenCls(machine),
                        avr: None,
                        gov: None,
                        pss: None,
                        step_up: None,
                    };
                    Role::Machine(Box::new(unit), true)
                }
                None => {
                    unknown.push(id.to_string());
                    continue;
                }
            },
        };
        placed.push((id, at, s, role));
    }
    if !unknown.is_empty() {
        return Err(ModelError::Missing {
            what: if options.typical_data {
                "a typical machine needs rated_mva, which is"
            } else {
                "a simulation needs to know what each generator does, so dynamics is"
            },
            elements: unknown,
        });
    }
    let driven: HashSet<usize> = (placed.iter())
        .filter(|(.., role)| matches!(role, Role::Machine(..)))
        .map(|(_, at, ..)| *at)
        .collect();
    if driven.is_empty() {
        return Err(invalid(
            "no synchronous machine is in service away from an infinite bus: nothing can swing",
        ));
    }

    let ybus = admittance_matrix(buses.len(), &network.lines, &transformers, &network.shunts);
    let bus_ids = network.bus_ids(model);
    let mut held: Vec<bool> = (0..buses.len())
        .map(|i| !energized[i] || infinite[i].is_some())
        .collect();
    for island in connected_components(&ybus) {
        let swings = |i: &usize| driven.contains(i) || infinite[*i].is_some();
        if island.iter().any(|&i| energized[i]) && !island.iter().any(swings) {
            notes.push(Note::new(
                Kind::VoltagesHeld,
                island.iter().map(|&i| bus_ids[i].clone()).collect(),
                format!(
                    "the voltages of {} bus(es) at \"{}\" are held: no machine is connected to them",
                    island.len(),
                    bus_ids[island[0]]
                ),
            ));
            island.iter().for_each(|&i| held[i] = true);
        }
    }

    // What each bus feeds in, and once the devices have theirs, what the rest of it does.
    let (p, q) = power_injections(&buses, &ybus);
    let mut rest: Vec<Complex<f64>> = (p.iter().zip(&q))
        .map(|(p, q)| Complex::new(*p, *q))
        .collect();
    let (mut units, mut sources) = (Vec::new(), Vec::new());
    let (mut devices, mut currents) = (Vec::new(), Vec::new());
    for (id, bus, s, role) in placed {
        match role {
            Role::Machine(dynamics, typical) => {
                rest[bus] -= s;
                let spec = UnitSpec::new(id.to_string(), bus, *dynamics);
                let model = spec
                    .into_model(base, options.f_nom, options.speed_voltages)
                    .map_err(|e| invalid(format!("generator \"{id}\": {e}")))?;
                let id = id.to_string();
                devices.push(DeviceSpec {
                    id: id.clone(),
                    bus,
                    s,
                    model,
                });
                units.push(Unit {
                    id,
                    bus,
                    dynamics: *dynamics,
                    typical,
                    s,
                });
            }
            Role::Current if !held[bus] => {
                rest[bus] -= s;
                currents.push(constant_current(id.to_string(), bus, s).map_err(invalid)?);
                sources.push(id.to_string());
            }
            Role::Current | Role::Rest => {}
        }
    }
    for (id, load) in model.loads.iter().filter(|(_, l)| l.in_service) {
        let (Some([alpha, beta]), Some(&bus)) = (load.exponents, bus_of_node.get(&load.node))
        else {
            continue;
        };
        let drawn = Complex::new(load.p.total(), load.q.total()) / base;
        let s = -drawn * load.kind.follows(buses[bus].voltage_mag);
        if held[bus] || s.norm() == 0.0 {
            continue;
        }
        rest[bus] -= s;
        let model = ExponentialLoad::new(alpha, beta, LOAD_CUTOFF)
            .map_err(|e| invalid(format!("load \"{id}\": {e}")))?;
        devices.push(DeviceSpec {
            id: id.to_string(),
            bus,
            s,
            model: Box::new(model),
        });
    }
    let machines = units.iter().map(|u| u.id.clone()).zip(0..);
    let generators = machines
        .chain(sources.iter().cloned().zip(devices.len()..))
        .collect();
    devices.append(&mut currents);
    for bus in (0..buses.len()).filter(|&i| !held[i] && rest[i].re * base > FEEDS_IN) {
        notes.push(Note::on(
            Kind::ConstantCurrent,
            bus_ids[bus].clone(),
            format!(
                "node \"{}\" feeds in {:.1} MW beside its generators: a constant current",
                bus_ids[bus],
                rest[bus].re * base
            ),
        ));
        devices.push(constant_current(bus_ids[bus].clone(), bus, rest[bus]).map_err(invalid)?);
    }

    let system = super::build(SystemSpec {
        buses: &buses,
        lines: &network.lines,
        transformers: &transformers,
        shunts: &network.shunts,
        devices,
        fixed_buses: (0..buses.len()).filter(|&i| held[i]).collect(),
    })
    .map_err(invalid)?;

    let mut branches: HashMap<String, Vec<usize>> = HashMap::new();
    for (k, (id, _)) in network.branch_ids(model).into_iter().enumerate() {
        branches.entry(id.to_string()).or_default().push(k);
    }
    Ok(ModelDynamics {
        system,
        units,
        sources,
        infinite_buses: (infinite.iter().enumerate())
            .filter_map(|(bus, by)| Some((bus, (*by)?.to_string())))
            .collect(),
        notes,
        bus_ids,
        bus_of_node,
        branches,
        generators,
        base_mva: base,
        base_ohm: (buses.iter())
            .map(|b| (b.u_rated / 1e3).powi(2) / base)
            .collect(),
    })
}

fn constant_current(id: String, bus: usize, s: Complex<f64>) -> Result<DeviceSpec, InitError> {
    let model = ZipLoad::new(0.0, 1.0, 0.0, SOURCE_CUTOFF)?;
    Ok(DeviceSpec {
        id,
        bus,
        s,
        model: Box::new(model),
    })
}

impl ModelDynamics {
    /// The bus of a node in service.
    pub fn bus(&self, node: &str) -> Option<usize> {
        self.bus_of_node.get(node).copied()
    }

    /// The branches of a line or transformer, as events count them. One with three windings has
    /// three.
    pub fn branches(&self, id: &str) -> &[usize] {
        self.branches.get(id).map_or(&[], Vec::as_slice)
    }

    /// `disturbance` as what happens in [`system`](Self::system). An error if the simulation does not
    /// have what it names.
    pub fn events(&self, disturbance: &Disturbance) -> Result<Vec<Event>, ModelError> {
        let bus = |node: &str| {
            let at = self.bus(node);
            at.ok_or_else(|| {
                invalid(format!(
                    "an event is at node \"{node}\", which is not there"
                ))
            })
        };
        let branches = |id: &str| match self.branches(id) {
            [] => Err(invalid(format!(
                "an event switches \"{id}\", which is no line or transformer in service"
            ))),
            found => Ok(found.to_vec()),
        };
        let t = disturbance.t;
        let one = |kind| Ok(vec![Event::new(t, kind)]);
        match &disturbance.what {
            What::Fault { node, r, x } => {
                let bus = bus(node)?;
                let z = Complex::new(*r, *x) / self.base_ohm[bus];
                if z.norm() == 0.0 {
                    return Ok(vec![Event::bolted_fault(t, bus)]);
                }
                one(EventKind::BusFault { bus, y: z.inv() })
            }
            What::ClearFault { node } => one(EventKind::ClearFault { bus: bus(node)? }),
            What::BranchTrip { branch } => Ok((branches(branch)?.into_iter())
                .map(|branch| Event::new(t, EventKind::BranchTrip { branch }))
                .collect()),
            What::BranchClose { branch } => Ok((branches(branch)?.into_iter())
                .map(|branch| Event::new(t, EventKind::BranchClose { branch }))
                .collect()),
            What::GeneratorTrip { generator } => {
                let unit = self.generators.get(generator).copied().ok_or_else(|| {
                    invalid(format!(
                        "an event trips \"{generator}\", which is no machine or source of the \
                         simulation"
                    ))
                })?;
                one(EventKind::UnitTrip { unit })
            }
            What::LoadStep { node, p, q } => one(EventKind::LoadStep {
                bus: bus(node)?,
                ds: -Complex::new(*p, *q) / self.base_mva,
            }),
        }
    }

    /// Names the voltages of a trajectory after the nodes: `bus3.vmag` becomes `<node>.vmag`.
    pub fn name_buses(&self, trajectory: &mut Trajectory) {
        for name in &mut trajectory.names {
            let Some((bus, what)) = name.strip_prefix("bus").and_then(|n| n.split_once('.')) else {
                continue;
            };
            if let Some(id) = bus.parse().ok().and_then(|i: usize| self.bus_ids.get(i))
                && ["vmag", "vang"].contains(&what)
            {
                *name = format!("{id}.{what}");
            }
        }
    }
}
