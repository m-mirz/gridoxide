//! A CGMES dataset as a [`Model`].
//!
//! The equipment is as the documents have it, so that any of it can be changed, and with it is what
//! is out of service.
//!
//! - **Nodes** are the `ConnectivityNode`s where the EQ has them, joined by the switches, so that
//!   operating a switch changes the grid. Else they are the TP's `TopologicalNode`s.
//! - **`EnergyConsumer`s, `AsynchronousMachine`s and `EquivalentInjection`s** are loads: what they
//!   draw is stated, and nothing about them regulates.
//! - **`SynchronousMachine`s, `PowerElectronicsConnection`s, `ExternalNetworkInjection`s and
//!   `StaticVarCompensator`s** are generators. The last has no active power.
//! - **The angle reference** is the one the SV's `TopologicalIsland` names, else the machine of the
//!   highest `referencePriority`. [`Model`] wants a generator to hold its voltage, or one there to
//!   hold another node's. Where none does, a generator there is given the SV's voltage to hold, or
//!   the nominal one without an SV; where there is no generator either, an external grid holds it.
//! - **IGMs merged at their boundary** bring a reference each, and that of the largest island is
//!   kept. Where two of them meet at a node, the `EquivalentInjection`s standing in for each other
//!   there are out of service. A single one faces an IGM that is not loaded and stays.
//! - **Limits**: of a machine's power from its `GeneratingUnit` and its capability curve, of a
//!   node's voltage from its `VoltageLimit`s or its voltage level, and of a branch's current from
//!   its `CurrentLimit`s: permanent ones and, with their `acceptableDuration`, temporary ones.
//! - **Areas** are the `ControlArea`s for interchange. A `TieFlow` names where an area ends, and its
//!   nodes are what is connected up to there. One without any has no nodes to find and is left out.
//! - **What machines do over time** is read from the DY profile, by `cgmes/dynamics.rs`. A
//!   `PowerElectronicsConnection` is a constant current, a `StaticVarCompensator` a constant
//!   admittance and an `ExternalNetworkInjection` an infinite bus. Loads have the exponents of their
//!   `LoadResponseCharacteristic`.
//! - **HVDC**: the `DCNode`s, what is between them, and the converters between two of them and an AC
//!   node. A converter whose control [`Model`] has no like of keeps its stated power. Its reactive
//!   power is its `q`, also where it has a `targetQpcc`, which is for another place.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::limits::{self, Bounds};
use super::measurements::add_measurements;
use super::taps::{TapChangerIndex, TapEffect};
use super::*;
use crate::measurement_file::Place;
use crate::model::dynamics::{EnergySource, GeneratorDynamics};
use crate::model::{
    Area, Converter, ConverterControl, DcLine, DcNode, Ends, ExternalGrid, Generator, Infeed,
    InfeedLevel, Kind, Limit, Line, Load, Model, Node, Note, Shunt, Switch, TapChanger, TapControl,
    TapStep, Topology, Transformer, Transformer3, Winding, ZeroSequence,
};
use crate::network::topology::UnionFind;

/// The switching devices. A `Junction` joins what it is between for good.
const SWITCHES: [&str; 10] = [
    "Switch",
    "Breaker",
    "LoadBreakSwitch",
    "DisconnectingCircuitBreaker",
    "Disconnector",
    "GroundDisconnector",
    "Jumper",
    "Cut",
    "Fuse",
    "Junction",
];

/// What feeds in or draws power and is not read.
const LEFT_OUT: [&str; 2] = ["StationSupply", "EnergySource"];

/// The equipment of `ds`, in physical units, its per-unit base 100 MVA.
pub fn to_model(ds: &CimDataset, mode: CgmesTopologyMode) -> Result<Model, CgmesError> {
    let terminals = Terminals::new(ds, mode)?;
    let mut reader = Reader {
        ds,
        model: Model::new(100.0),
        terminals,
        without_node: Vec::new(),
        motors_without_rating: Vec::new(),
        normal_steps: (0, Vec::new()),
        droops: HashSet::new(),
        flow_ends: HashMap::new(),
    };
    reader.nodes();
    reader.switches()?;
    reader.loads()?;
    reader.generators()?;
    reader.lines()?;
    reader.transformers()?;
    reader.shunts()?;
    reader.dc()?;
    reader.missing_voltages();
    reader.references()?;
    reader.voltage_limits();
    reader.ratings();
    reader.areas()?;

    let mut model = reader.model;
    let motors = reader.motors_without_rating;
    if !motors.is_empty() {
        let text = format!(
            "{} asynchronous machines have no rated power: they feed nothing into a short circuit",
            motors.len()
        );
        model
            .notes
            .push(Note::new(Kind::NoRatedPower, motors, text));
    }
    let (changers, transformers) = reader.normal_steps;
    if changers > 0 {
        let text =
            format!("{changers} tap changer(s) have no step in the SSH: read at their normalStep");
        model
            .notes
            .push(Note::new(Kind::NormalStep, transformers, text));
    }
    let without_node = reader.without_node;
    if !without_node.is_empty() {
        let text = format!(
            "{} element(s) with a terminal at no node are left out",
            without_node.len()
        );
        model
            .notes
            .push(Note::new(Kind::NoNode, without_node, text));
    }
    for class in LEFT_OUT {
        let ids = sorted_mrids(ds, class);
        if !ids.is_empty() {
            let text = format!(
                "{} {class}(s) are left out: they are not read yet",
                ids.len()
            );
            model.notes.push(Note::new(Kind::NotRead, ids, text));
        }
    }
    Ok(model)
}

/// Gives `model`, made from `ds`, the costs, the angle limits and the measurements of a
/// `.gridox.json` file. Entries for what the model does not have are named in its notes.
pub fn add_gridox(model: &mut Model, ds: &CimDataset, file: &crate::gridox_file::GridoxFile) {
    let (mut file, fit) = super::gridox::fit(file, ds);
    let measured: HashSet<&str> = (fit.missing.iter())
        .filter(|(section, _)| *section == "measurements")
        .map(|(_, id)| id.as_str())
        .collect();
    if !measured.is_empty() {
        let has = |id: &str| !measured.contains(id);
        file.measurements.meters.retain(|m| match &m.at {
            Place::Node(id) | Place::Terminal(id) => has(id),
            Place::Bus(_) | Place::BranchRow { .. } => true,
        });
        file.measurements.readings.retain(|r| has(&r.analog));
        for id in &measured {
            (model.notes).push(Note::on(
                Kind::MeasurementUnused,
                *id,
                format!("the model has no \"{id}\", which has a measurement"),
            ));
        }
    }
    if let Err(e) = add_measurements(model, ds, &file.measurements) {
        (model.notes).push(Note::about(
            Kind::MeasurementUnused,
            format!("the measurements are not used: {e}"),
        ));
    }
    #[cfg(feature = "opf")]
    add_costs(model, ds, file);
}

#[cfg(feature = "opf")]
fn add_costs(model: &mut Model, ds: &CimDataset, file: crate::gridox_file::GridoxFile) {
    let mut unused = Vec::new();
    for entry in file.costs {
        match model.generators.get_mut(&entry.machine) {
            Some(g) => g.cost = Some(entry.cost),
            None => unused.push(Note::on(
                Kind::CostUnused,
                entry.machine.clone(),
                format!(
                    "the cost of \"{}\" is not used: there is no such generator",
                    entry.machine
                ),
            )),
        }
    }
    let terminals_of = equipment_terminals(ds);
    for limit in file.angle_limits {
        let id = limit.branch.as_str();
        if let Some(line) = model.lines.get_mut(id) {
            (line.angle_min, line.angle_max) = (limit.min, limit.max);
        } else if let Some(t) = model.transformers.get_mut(id) {
            // The file has the first terminal's angle less the second's, and the model that at
            // `from`, which is end 2.
            let first = terminals_of.get(id).and_then(|t| t.first()).copied();
            let from_is_first = by_type(ds, "PowerTransformerEnd")
                .iter()
                .filter_map(|end| get(ds, end, "PowerTransformerEnd"))
                .find(|end| first.is_some() && end.get_ref("TransformerEnd.Terminal") == first)
                .is_some_and(|end| end.get_i64("TransformerEnd.endNumber") == Some(2));
            (t.angle_min, t.angle_max) = match from_is_first {
                true => (limit.min, limit.max),
                false => (limit.max.map(|a| -a), limit.min.map(|a| -a)),
            };
        } else {
            unused.push(Note::on(
                Kind::AngleLimitsUnused,
                id,
                format!(
                    "the angle limits of \"{id}\" are not used: there is no such line or \
                     two-winding transformer"
                ),
            ));
        }
    }
    model.notes.extend(unused);
}

fn name(e: &Element) -> Option<String> {
    let name = e.get_str("IdentifiedObject.name")?.trim();
    (!name.is_empty()).then(|| name.to_string())
}

fn base_kv(ds: &CimDataset, base: Option<&str>) -> Option<f64> {
    get(ds, base?, "BaseVoltage")?.get_f64("BaseVoltage.nominalVoltage")
}

struct Terminals<'a> {
    /// Each node, and its `TopologicalNode` where it is not one itself.
    nodes: Vec<(String, Option<String>)>,
    node_of: HashMap<&'a str, String>,
    /// By equipment, by `sequenceNumber`.
    of: HashMap<&'a str, Vec<&'a str>>,
    connected: HashMap<&'a str, bool>,
}

impl<'a> Terminals<'a> {
    fn new(ds: &'a CimDataset, mode: CgmesTopologyMode) -> Result<Self, CgmesError> {
        let switched = mode.resolve(ds) == CgmesTopologyMode::NodeBreakerFromEq;
        let mut tn_of_cn: HashMap<&str, &str> = HashMap::new();
        for cn in by_type(ds, "ConnectivityNode") {
            if let Some(tn) =
                own(ds, cn, "ConnectivityNode")?.get_ref("ConnectivityNode.TopologicalNode")
            {
                tn_of_cn.insert(cn, tn);
            }
        }
        let class = if switched {
            "ConnectivityNode"
        } else {
            "TopologicalNode"
        };
        let mut nodes: Vec<(String, Option<String>)> = sorted_mrids(ds, class)
            .into_iter()
            .map(|id| {
                let tn = switched.then(|| tn_of_cn.get(id.as_str())).flatten();
                let tn = tn.map(|tn| tn.to_string());
                (id, tn)
            })
            .collect();
        if nodes.is_empty() {
            return Err(CgmesError::NoTopologicalNodes);
        }
        let mut known: HashSet<String> = nodes.iter().map(|(id, _)| id.clone()).collect();

        let mut node_of = HashMap::new();
        let mut of: HashMap<&str, Vec<(i64, &str)>> = HashMap::new();
        let mut connected = HashMap::new();
        // Terminals at a `ConnectivityNode` the topology does not have.
        let mut beyond: BTreeMap<&str, Vec<(&str, Option<&str>)>> = BTreeMap::new();
        for id in by_type(ds, "Terminal") {
            let t = own(ds, id, "Terminal")?;
            let equipment = t.get_ref("Terminal.ConductingEquipment");
            if let Some(equipment) = equipment {
                let place = t.get_i64("ACDCTerminal.sequenceNumber").unwrap_or(1);
                of.entry(equipment).or_default().push((place, id));
            }
            let in_service = equipment.and_then(|e| ds.entries.get(e)).is_none_or(|e| {
                equipment_in_service(
                    e.get_bool("Equipment.inService"),
                    e.get_bool("Equipment.normallyInService"),
                )
            });
            connected.insert(
                id.as_str(),
                in_service && t.get_bool("ACDCTerminal.connected").unwrap_or(true),
            );
            let cn = t.get_ref("Terminal.ConnectivityNode");
            let node = if switched {
                cn
            } else {
                t.get_ref("Terminal.TopologicalNode")
                    .or_else(|| cn.and_then(|cn| tn_of_cn.get(cn).copied()))
            };
            match (node, cn) {
                (Some(node), _) if known.contains(node) => {
                    node_of.insert(id.as_str(), node.to_string());
                }
                (None, Some(cn)) => beyond.entry(cn).or_default().push((id, equipment)),
                _ => {}
            }
        }
        // One with an `EquivalentInjection` is where the model ends, and a node. Any other is in a
        // part of a substation the topology leaves out.
        for (cn, at) in beyond {
            let boundary = at.iter().any(|(_, equipment)| {
                equipment.is_some_and(|e| get(ds, e, "EquivalentInjection").is_some())
            });
            if boundary {
                if known.insert(cn.to_string()) {
                    nodes.push((cn.to_string(), None));
                }
                for (terminal, _) in at {
                    node_of.insert(terminal, cn.to_string());
                }
            }
        }
        let of = of
            .into_iter()
            .map(|(equipment, mut terminals)| {
                terminals.sort_by_key(|(place, _)| *place);
                (equipment, terminals.into_iter().map(|(_, t)| t).collect())
            })
            .collect();
        Ok(Self {
            nodes,
            node_of,
            of,
            connected,
        })
    }

    fn is_connected(&self, terminal: &str) -> bool {
        self.connected.get(terminal).copied().unwrap_or(true)
    }

    /// The node of an equipment's `which`-th terminal, and whether it is connected there.
    fn at(&self, equipment: &str, which: usize) -> Option<(String, bool)> {
        let terminal = *self.of.get(equipment)?.get(which)?;
        let node = self.node_of.get(terminal)?.clone();
        Some((node, self.is_connected(terminal)))
    }

    fn ends(&self, equipment: &str) -> Option<([String; 2], Ends<2>)> {
        let (from, a) = self.at(equipment, 0)?;
        let (to, b) = self.at(equipment, 1)?;
        Some(([from, to], Ends([a, b])))
    }
}

struct Reader<'a> {
    ds: &'a CimDataset,
    model: Model,
    terminals: Terminals<'a>,
    /// What has a terminal at no node, left out.
    without_node: Vec<String>,
    /// Motors in service without a rated power.
    motors_without_rating: Vec<String>,
    /// Tap changers of the transformers read that the SSH gives no step, at their `normalStep`:
    /// how many, and their transformers.
    normal_steps: (usize, Vec<String>),
    /// The compensators whose voltage droops below the one they are set to.
    droops: HashSet<String>,
    /// The transformer each terminal is of, and which end of it: 0 is `from`.
    flow_ends: HashMap<&'a str, (&'a str, usize)>,
}

impl<'a> Reader<'a> {
    fn nodes(&mut self) {
        let ds = self.ds;
        for (id, tn) in &self.terminals.nodes {
            let volts = connectivity_node_voltage(ds, id)
                .or_else(|| topological_node_voltage(ds, tn.as_deref().unwrap_or(id)));
            // Not a number until `missing_voltages`.
            let mut node = Node::new(volts.map_or(f64::NAN, |v| v / 1e3));
            node.name = ds.entries.get(id).and_then(name);
            self.model.nodes.insert(id.as_str(), node);
        }
    }

    fn switches(&mut self) -> Result<(), CgmesError> {
        for class in SWITCHES {
            for id in sorted_mrids(self.ds, class) {
                let e = own(self.ds, &id, class)?;
                let Some(([from, to], _)) = self.terminals.ends(&id) else {
                    self.without_node.push(id.to_string());
                    continue;
                };
                // Both at one `TopologicalNode`, which is joined whatever the switch does.
                if from == to {
                    continue;
                }
                let in_service = equipment_in_service(
                    e.get_bool("Equipment.inService"),
                    e.get_bool("Equipment.normallyInService"),
                );
                let switch = Switch {
                    name: name(e),
                    from,
                    to,
                    open: !in_service || e.get_bool("Switch.open").unwrap_or(false),
                };
                self.model.switches.insert(id, switch);
            }
        }
        Ok(())
    }

    fn loads(&mut self) -> Result<(), CgmesError> {
        for (class, p, q) in [
            ("EnergyConsumer", "EnergyConsumer.p", "EnergyConsumer.q"),
            ("ConformLoad", "EnergyConsumer.p", "EnergyConsumer.q"),
            ("NonConformLoad", "EnergyConsumer.p", "EnergyConsumer.q"),
            (
                "AsynchronousMachine",
                "RotatingMachine.p",
                "RotatingMachine.q",
            ),
            (
                "EquivalentInjection",
                "EquivalentInjection.p",
                "EquivalentInjection.q",
            ),
        ] {
            for id in sorted_mrids(self.ds, class) {
                let e = own(self.ds, &id, class)?;
                let Some((node, in_service)) = self.terminals.at(&id, 0) else {
                    self.without_node.push(id.to_string());
                    continue;
                };
                let value = |key: &str| e.get_f64(key).unwrap_or(0.0);
                let infeed = match class {
                    "AsynchronousMachine" => self.motor(e, in_service),
                    "EquivalentInjection" => equivalent(e),
                    _ => None,
                };
                let load = Load {
                    name: name(e),
                    in_service,
                    infeed,
                    exponents: self.exponents(e),
                    ..Load::new(node, value(p), value(q))
                };
                self.model.loads.insert(id, load);
            }
        }
        Ok(())
    }

    /// How a load follows its voltage. The characteristic is relative to the nominal voltage, but
    /// the power a load has in the SSH is the one at its operating point.
    fn exponents(&self, e: &Element) -> Option<[f64; 2]> {
        let response = e.get_ref("EnergyConsumer.LoadResponse")?;
        let response = self.ds.entries.get(response)?;
        let of = |power: &str| {
            let attr = format!("LoadResponseCharacteristic.{power}VoltageExponent");
            response.get_f64(&attr).unwrap_or(0.0)
        };
        (response.get_bool("LoadResponseCharacteristic.exponentModel") == Some(true))
            .then(|| [of("p"), of("q")])
    }

    /// What a motor feeds into a short circuit.
    fn motor(&mut self, e: &Element, in_service: bool) -> Option<Infeed> {
        // IEC 60909-0, 6.8.2: only reversible static converter drives feed one.
        if e.get_bool("AsynchronousMachine.converterFedDrive") == Some(true)
            && e.get_bool("AsynchronousMachine.reversible") != Some(true)
        {
            return None;
        }
        let own = |key: &str| given(e, &format!("AsynchronousMachine.{key}"));
        let rated_mw = e.get_f64("AsynchronousMachine.ratedMechanicalPower");
        // IEC 60909-0 defines `S_rM = P_rM / (η_r·cos φ_r)`; `ratedS` is that value as the model
        // rounded it, so it is the fallback.
        let derived = rated_mw
            .zip(own("efficiency"))
            .zip(given(e, "RotatingMachine.ratedPowerFactor"))
            .map(|((mw, percent), cos)| mw / (percent / 100.0 * cos))
            .filter(|s| s.is_finite() && *s > 0.0);
        let Some(rated_mva) =
            derived.or_else(|| given(e, "RotatingMachine.ratedS").filter(|s| *s > 0.0))
        else {
            if in_service {
                self.motors_without_rating.push(e.mrid().to_string());
            }
            return None;
        };
        Some(Infeed::AsynchronousMachine {
            rated_mva,
            rated_kv: given(e, "RotatingMachine.ratedU"),
            locked_rotor_current: own("iaIrRatio").filter(|r| *r > 0.0),
            r_over_x: e.get_f64("AsynchronousMachine.rxLockedRotorRatio"),
            rated_mw,
            pole_pairs: own("polePairNumber"),
        })
    }

    /// How many machines in service each `GeneratingUnit` has.
    fn machines_of_units(&self) -> Result<HashMap<&'a str, usize>, CgmesError> {
        let mut count = HashMap::new();
        for id in by_type(self.ds, "SynchronousMachine") {
            let unit =
                own(self.ds, id, "SynchronousMachine")?.get_ref("RotatingMachine.GeneratingUnit");
            if let Some(unit) = unit.filter(|_| self.terminals.at(id, 0).is_some_and(|at| at.1)) {
                *count.entry(unit).or_default() += 1;
            }
        }
        Ok(count)
    }

    /// Class by class, as the last of several that hold one node at different voltages decides.
    fn generators(&mut self) -> Result<(), CgmesError> {
        let machines_of = self.machines_of_units()?;
        let mut data = super::dynamics::DynamicData::new(self.ds, self.model.base_mva);
        let mut assumed: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (class, p, q, q_min, q_max) in [
            (
                "PowerElectronicsConnection",
                Some("PowerElectronicsConnection.p"),
                "PowerElectronicsConnection.q",
                "PowerElectronicsConnection.minQ",
                "PowerElectronicsConnection.maxQ",
            ),
            (
                "SynchronousMachine",
                Some("RotatingMachine.p"),
                "RotatingMachine.q",
                "SynchronousMachine.minQ",
                "SynchronousMachine.maxQ",
            ),
            (
                "StaticVarCompensator",
                None,
                "StaticVarCompensator.q",
                "StaticVarCompensator.inductiveRating",
                "StaticVarCompensator.capacitiveRating",
            ),
            (
                "ExternalNetworkInjection",
                Some("ExternalNetworkInjection.p"),
                "ExternalNetworkInjection.q",
                "ExternalNetworkInjection.minQ",
                "ExternalNetworkInjection.maxQ",
            ),
        ] {
            for id in sorted_mrids(self.ds, class) {
                let e = own(self.ds, &id, class)?;
                let Some((node, in_service)) = self.terminals.at(&id, 0) else {
                    self.without_node.push(id.to_string());
                    continue;
                };
                // CGMES counts what flows out of the node.
                let out = |key: &str| -e.get_f64(key).unwrap_or(0.0);
                let mut g = Generator::new(node, p.map_or(0.0, out), out(q));
                if class == "StaticVarCompensator" {
                    // Its ratings are reactances in ohm.
                    let kv = self.model.nodes.get(&g.node).map(|n| n.kv);
                    let mvar = |key: &str| {
                        let x = e.get_f64(key).filter(|x| *x != 0.0)?;
                        kv.map(|kv| kv * kv / x).filter(|q| q.is_finite())
                    };
                    (g.q_min, g.q_max) = (mvar(q_min), mvar(q_max));
                    (g.p_min, g.p_max) = (Some(0.0), Some(0.0));
                    if e.get_f64("StaticVarCompensator.slope")
                        .is_some_and(|slope| slope != 0.0)
                    {
                        self.droops.insert(id.clone());
                    }
                } else {
                    (g.q_min, g.q_max) = (e.get_f64(q_min), e.get_f64(q_max));
                }
                g.name = name(e);
                g.in_service = in_service;
                // The `maxP` of a grid beyond the model is no capacity: 100,000 MW in many files.
                g.participates = class != "ExternalNetworkInjection";
                g.infeed = match class {
                    "SynchronousMachine" => synchronous(e),
                    "ExternalNetworkInjection" => network(e),
                    _ => None,
                };
                g.dynamics = match class {
                    "SynchronousMachine" => {
                        g.rated_mva = given(e, "RotatingMachine.ratedS").filter(|s| *s > 0.0);
                        g.source = (e.get_ref("RotatingMachine.GeneratingUnit"))
                            .and_then(|unit| source(self.ds.entries.get(unit)?));
                        g.x_transient = given(e, "SynchronousMachine.satDirectTransX");
                        (data.of(e))
                            .map(|unit| GeneratorDynamics::SynchronousMachine(Box::new(unit)))
                    }
                    "ExternalNetworkInjection" => Some(GeneratorDynamics::InfiniteBus),
                    "StaticVarCompensator" => Some(GeneratorDynamics::ConstantAdmittance),
                    _ => Some(GeneratorDynamics::ConstantCurrent),
                };
                if let Some((holds, kv)) = self.held_voltage(e, class, in_service)? {
                    g.voltage = Some(kv);
                    g.voltage_node = (holds != g.node).then_some(holds);
                }
                let mut notes = Vec::new();
                let p_range = match class {
                    "SynchronousMachine" => {
                        let share = (e.get_ref("RotatingMachine.GeneratingUnit"))
                            .and_then(|unit| machines_of.get(unit).copied())
                            .unwrap_or(1);
                        let finite = |q: f64| Some(q).filter(|q| q.is_finite());
                        let (low, high) = limits::machine_q_range(self.ds, e, &mut Vec::new());
                        (g.q_min, g.q_max) = (finite(low), finite(high));
                        limits::machine_p_range(self.ds, e, share, &mut notes).ok()
                    }
                    "ExternalNetworkInjection" => limits::injection_p_range(e).ok(),
                    _ => None,
                };
                if let Some((low, high)) = p_range {
                    (g.p_min, g.p_max) = (Some(low), Some(high));
                }
                for note in notes.into_iter().filter(|_| in_service) {
                    assumed.entry(note).or_default().push(id.to_string());
                }
                self.model.generators.insert(id, g);
            }
        }
        self.model.notes.extend(data.notes());
        self.sequence_units();
        for (note, machines) in assumed {
            let text = format!("{} machine(s): {note}", machines.len());
            self.model
                .notes
                .push(Note::new(Kind::MachineLimits, machines, text));
        }
        Ok(())
    }

    /// Brings the machines' `r2`, `x2`, `r0` and `x0` to per unit.
    ///
    /// CGMES 3.0 has them in ohm and 2.4.15 had them in per unit, which many 3.0 files still do,
    /// ENTSO-E's own among them. The subtransient reactance is per unit in both, and `x2` is close
    /// to it, so the unit is the one that brings them closer. Where the two units are nearly the
    /// same the machine says little, and goes with the others.
    fn sequence_units(&mut self) {
        /// How much closer, as a factor, one unit has to bring a machine for it to decide.
        const CLEAR: f64 = 1.5;

        let mut machines = Vec::new();
        for (id, g) in self.model.generators.iter() {
            let Some(Infeed::SynchronousMachine {
                rated_mva,
                x,
                rated_kv,
                negative,
                zero,
                ..
            }) = &g.infeed
            else {
                continue;
            };
            if !(negative.iter().chain(zero).flatten()).any(|v| *v != 0.0) {
                continue;
            }
            // Without either voltage its node is out of service, and the values are of no use.
            let Some(kv) = rated_kv
                .or_else(|| self.model.nodes.get(&g.node).map(|n| n.kv))
                .filter(|kv| *kv > 0.0)
            else {
                continue;
            };
            let base = kv * kv / rated_mva;
            // Positive for per unit, negative for ohm.
            let score = negative.map_or(0.0, |[_, x2]| {
                let apart = |x2: f64| (x2 / x).abs().ln().abs();
                apart(x2 / base) - apart(x2)
            });
            machines.push((id.to_string(), base, score));
        }

        let together: f64 = machines.iter().map(|(_, _, score)| score).sum();
        let (mut per_unit, mut unknown) = (Vec::new(), Vec::new());
        for (id, base, score) in machines {
            let deciding = if score.abs() > CLEAR.ln() {
                score
            } else {
                together
            };
            if deciding > 0.0 {
                per_unit.push(id);
                continue;
            }
            if let Some(Infeed::SynchronousMachine { negative, zero, .. }) =
                (self.model.generators.get_mut(&id)).and_then(|g| g.infeed.as_mut())
            {
                for v in negative.iter_mut().chain(zero).flatten() {
                    *v /= base;
                }
            }
            if deciding == 0.0 {
                unknown.push(id);
            }
        }
        if !per_unit.is_empty() {
            let text = format!(
                "{} synchronous machine(s) have r2, x2, r0 and x0 in per unit, by their subtransient \
                 reactance, and not in ohm as CGMES 3.0 has them: read as per unit",
                per_unit.len()
            );
            (self.model.notes).push(Note::new(Kind::SequenceUnits, per_unit, text));
        }
        if !unknown.is_empty() {
            let text = format!(
                "{} synchronous machine(s) do not tell the unit of their r2, x2, r0 and x0: read in \
                 ohm, as CGMES 3.0 has them",
                unknown.len()
            );
            (self.model.notes).push(Note::new(Kind::SequenceUnits, unknown, text));
        }
    }

    /// The node whose voltage the equipment holds, and that voltage in kV.
    fn held_voltage(
        &self,
        e: &Element,
        class: &'static str,
        in_service: bool,
    ) -> Result<Option<(String, f64)>, CgmesError> {
        let Some(control) = e.get_ref("RegulatingCondEq.RegulatingControl") else {
            return Ok(None);
        };
        if e.get_bool("RegulatingCondEq.controlEnabled") != Some(true) {
            return Ok(None);
        }
        let found = get(self.ds, control, "RegulatingControl");
        // What is out of service may refer to what the set does not have.
        if found.is_none() && !in_service {
            return Ok(None);
        }
        let rc = match found {
            Some(rc) => rc,
            None => require(
                self.ds,
                control,
                "RegulatingControl",
                class,
                e.mrid(),
                "RegulatingControl",
            )?,
        };
        let of_voltage = rc
            .get_ref("RegulatingControl.mode")
            .is_some_and(|mode| mode.ends_with(".voltage"));
        if rc.get_bool("RegulatingControl.enabled") != Some(true) || !of_voltage {
            return Ok(None);
        }
        let Some(node) = rc
            .get_ref("RegulatingControl.Terminal")
            .and_then(|t| self.terminals.node_of.get(t))
        else {
            return Ok(None);
        };
        let Some(target) = rc.get_f64("RegulatingControl.targetValue") else {
            if in_service {
                return Err(missing("RegulatingControl", control, "targetValue"));
            }
            return Ok(None);
        };
        let unit = unit_multiplier(rc.get_ref("RegulatingControl.targetValueUnitMultiplier"));
        Ok(Some((node.clone(), target * unit / 1e3)))
    }

    fn lines(&mut self) -> Result<(), CgmesError> {
        for class in ["ACLineSegment", "SeriesCompensator", "EquivalentBranch"] {
            for id in sorted_mrids(self.ds, class) {
                let e = own(self.ds, &id, class)?;
                let Some(([from, to], in_service)) = self.terminals.ends(&id) else {
                    self.without_node.push(id.to_string());
                    continue;
                };
                // Of the whole line, not per km. Only an `ACLineSegment` has a shunt admittance.
                let value = |key: &str| e.get_f64(&format!("{class}.{key}")).unwrap_or(0.0);
                let zero = given(e, &format!("{class}.x0")).map(|x| ZeroSequence {
                    r: value("r0"),
                    x,
                    g: value("g0ch"),
                    b: value("b0ch"),
                });
                let line = Line {
                    name: name(e),
                    in_service,
                    g: value("gch"),
                    b: value("bch"),
                    zero,
                    end_temperature: e.get_f64("ACLineSegment.shortCircuitEndTemperature"),
                    ..Line::new(from, to, value("r"), value("x"))
                };
                self.model.lines.insert(id, line);
            }
        }
        Ok(())
    }

    fn transformers(&mut self) -> Result<(), CgmesError> {
        let changers = TapChangerIndex::build(self.ds);
        let mut ends_of: BTreeMap<&str, Vec<&Element>> = BTreeMap::new();
        for id in by_type(self.ds, "PowerTransformerEnd") {
            let end = own(self.ds, id, "PowerTransformerEnd")?;
            let of = end
                .get_ref("PowerTransformerEnd.PowerTransformer")
                .ok_or_else(|| missing("PowerTransformerEnd", id, "PowerTransformer"))?;
            ends_of.entry(of).or_default().push(end);
        }
        let mut windings = Vec::new();
        for (id, mut ends) in ends_of {
            ends.sort_by_key(|e| e.get_i64("TransformerEnd.endNumber").unwrap_or(0));
            let terminals = ends
                .iter()
                .map(|e| {
                    e.get_ref("TransformerEnd.Terminal")
                        .ok_or_else(|| missing("PowerTransformerEnd", e.mrid(), "Terminal"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let on_network = terminals
                .iter()
                .filter(|t| self.terminals.node_of.contains_key(**t))
                .count();
            match (ends.as_slice(), terminals.as_slice()) {
                ([one, two], [t1, t2]) => {
                    if on_network < 2 {
                        self.without_node.push(id.to_string());
                        continue;
                    }
                    let t = self.two_windings(&changers, id, [*one, *two], [*t1, *t2])?;
                    self.model.transformers.insert(id, t);
                }
                ([one, two, three], [t1, t2, t3]) => {
                    if on_network < 2 {
                        self.without_node.push(id.to_string());
                        continue;
                    }
                    let t =
                        self.three_windings(&changers, id, [*one, *two, *three], [*t1, *t2, *t3])?;
                    self.model.transformers3.insert(id, t);
                }
                _ => {
                    return Err(CgmesError::UnsupportedTransformer {
                        mrid: id.to_string(),
                        reason: format!(
                            "{} PowerTransformerEnds (only 2 or 3 supported)",
                            ends.len()
                        ),
                    });
                }
            }
            let at_normal: usize = (ends.iter())
                .map(|e| changers.at_normal_step(self.ds, e.mrid()))
                .sum();
            if at_normal > 0 {
                self.normal_steps.0 += at_normal;
                self.normal_steps.1.push(id.to_string());
            }
            // As `two_windings` has them, end 1 is `to`.
            let two = ends.len() == 2;
            for (k, (end, terminal)) in ends.iter().zip(&terminals).enumerate() {
                let winding = if two { 1 - k } else { k };
                self.flow_ends.insert(*terminal, (id, winding));
                windings.push((id, winding, end.mrid()));
            }
        }
        self.tap_controls(&changers, &windings);
        Ok(())
    }

    /// What each tap changer holds. After all transformers are read, since it may be the power
    /// into another one.
    fn tap_controls(&mut self, changers: &TapChangerIndex, windings: &[(&str, usize, &str)]) {
        for &(id, winding, end) in windings {
            let control = match self.tap_control(changers, end) {
                Ok(Some(control)) => control,
                Ok(None) => continue,
                Err(why) => {
                    self.model.notes.push(Note::on(
                        Kind::TapStays,
                        id.to_string(),
                        format!(
                            "transformer \"{id}\": its tap changer stays at its position, since {why}"
                        ),
                    ));
                    continue;
                }
            };
            let tap = if let Some(t) = self.model.transformers.get_mut(id) {
                t.tap.as_mut()
            } else if let Some(t) = self.model.transformers3.get_mut(id) {
                t.taps.iter_mut().find(|tap| tap.winding == winding)
            } else {
                None
            };
            if let Some(tap) = tap {
                tap.control = Some(control);
            }
        }
    }

    /// The control of the tap changer on an end, or why one that is switched on cannot be read.
    fn tap_control(
        &self,
        changers: &TapChangerIndex,
        end: &str,
    ) -> Result<Option<TapControl>, String> {
        let Some((Some(id), switched_on)) = changers.control_of(self.ds, end) else {
            return Ok(None);
        };
        let found = get(self.ds, &id, "TapChangerControl");
        let enabled = switched_on
            && found.is_none_or(|rc| rc.get_bool("RegulatingControl.enabled") == Some(true));
        let read = || -> Result<TapControl, String> {
            let rc = found.ok_or("its control is not in the files")?;
            let terminal = rc
                .get_ref("RegulatingControl.Terminal")
                .ok_or("its control names no terminal")?;
            let target = rc
                .get_f64("RegulatingControl.targetValue")
                .ok_or("its control has no target")?;
            let unit = unit_multiplier(rc.get_ref("RegulatingControl.targetValueUnitMultiplier"));
            let deadband = rc
                .get_f64("RegulatingControl.targetDeadband")
                .unwrap_or(0.0)
                .abs();
            let mode = rc.get_ref("RegulatingControl.mode").unwrap_or_default();
            match mode.rsplit('.').next() {
                Some("voltage") if target <= 0.0 => {
                    Err(format!("its control holds a voltage of {target}"))
                }
                Some("voltage") => Ok(TapControl::Voltage {
                    node: (self.terminals.node_of.get(terminal))
                        .ok_or("its control's terminal is at no node")?
                        .clone(),
                    target: target * unit / 1e3,
                    deadband: deadband * unit / 1e3,
                    enabled,
                }),
                Some("activePower") => {
                    let (branch, end) = self
                        .flow_end(terminal)
                        .ok_or("its control's terminal is at no line or transformer")?;
                    Ok(TapControl::ActivePower {
                        branch,
                        end,
                        target: target * unit / 1e6,
                        deadband: deadband * unit / 1e6,
                        enabled,
                    })
                }
                other => Err(format!(
                    "holding a control of mode \"{}\" is not supported",
                    other.unwrap_or_default()
                )),
            }
        };
        match read() {
            Ok(control) => Ok(Some(control)),
            Err(_) if !enabled => Ok(None),
            Err(why) => Err(why),
        }
    }

    /// The line or transformer a terminal is of, and which end of it.
    fn flow_end(&self, terminal: &str) -> Option<(String, usize)> {
        if let Some(&(id, end)) = self.flow_ends.get(terminal) {
            let known =
                self.model.transformers.contains(id) || self.model.transformers3.contains(id);
            return known.then(|| (id.to_string(), end));
        }
        let id = (self.ds.entries.get(terminal)?).get_ref("Terminal.ConductingEquipment")?;
        let end = (self.terminals.of.get(id)?.iter()).position(|t| *t == terminal)?;
        (self.model.lines.contains(id)).then(|| (id.to_string(), end))
    }

    /// End 1 has the impedance, so it is `to`.
    fn two_windings(
        &self,
        changers: &TapChangerIndex,
        id: &str,
        [one, two]: [&Element; 2],
        [t1, t2]: [&str; 2],
    ) -> Result<Transformer, CgmesError> {
        let unsupported = |reason: &str| CgmesError::UnsupportedTransformer {
            mrid: id.to_string(),
            reason: reason.to_string(),
        };
        let value = |key: &str| one.get_f64(&format!("PowerTransformerEnd.{key}"));
        let rated = rated_kv(one)?;
        let to = self.terminals.node_of[t1].clone();
        let from = self.terminals.node_of[t2].clone();
        let nominal = |node: &str| self.model.nodes.get(node).expect("a terminal's node").kv;
        // Without a rating of its own it is the node's.
        let rated_two = two
            .get_f64("PowerTransformerEnd.ratedU")
            .unwrap_or_else(|| nominal(&from));
        let tap = match (
            self.changer(changers, one, 1, rated)?,
            self.changer(changers, two, 0, rated_two)?,
        ) {
            (Some(_), Some(_)) => {
                return Err(unsupported(
                    "tap changers on both ends of a 2-winding transformer aren't supported",
                ));
            }
            (None, Some(mut tap)) => {
                // Its reactance is of an end that has none.
                for step in tap.table.iter_mut().flatten() {
                    step.x = None;
                }
                Some(tap)
            }
            (tap, None) => tap,
        };
        let (r, x) = (value("r").unwrap_or(0.0), value("x").unwrap_or(0.0));
        if r == 0.0 && x == 0.0 {
            return Err(unsupported(
                "end 1 has zero series impedance (expected all series impedance on end 1)",
            ));
        }
        Ok(Transformer {
            name: self.ds.entries.get(id).and_then(name),
            in_service: Ends([t2, t1].map(|t| self.terminals.is_connected(t))),
            from,
            to,
            rated_kv: [rated_two, rated],
            r,
            x,
            g: value("g").unwrap_or(0.0),
            b: value("b").unwrap_or(0.0),
            shift: 0.0,
            // End 1 is `to`.
            clock: hours(one) - hours(two),
            tap,
            windings: windings([two, one]),
            zero: zero_ohm([two, one]).map(|[from, to]| {
                let on_to = (rated / rated_two).powi(2);
                [0, 1].map(|k| from[k] * on_to + to[k])
            }),
            neutral: [two, one].map(neutral),
            rated_mva: rated_mva(one).or_else(|| rated_mva(two)),
            generator_unit: (self.ds.entries.get(id))
                .and_then(|t| t.get_bool("PowerTransformer.isPartOfGeneratorUnit"))
                .unwrap_or(false),
            rating_mva: None,
            rating_a: [None; 2],
            temporary_a: Default::default(),
            angle_min: None,
            angle_max: None,
        })
    }

    fn three_windings(
        &mut self,
        changers: &TapChangerIndex,
        id: &str,
        ends: [&Element; 3],
        terminals: [&str; 3],
    ) -> Result<Transformer3, CgmesError> {
        let value = |key: &str| {
            let key = format!("PowerTransformerEnd.{key}");
            ends.map(|end| end.get_f64(&key).unwrap_or(0.0))
        };
        let mut t = Transformer3 {
            name: self.ds.entries.get(id).and_then(name),
            nodes: Default::default(),
            in_service: Ends::default(),
            rated_kv: [rated_kv(ends[0])?, rated_kv(ends[1])?, rated_kv(ends[2])?],
            r: value("r"),
            x: value("x"),
            g: value("g"),
            b: value("b"),
            shift: [0.0; 2],
            clock: [1, 2].map(|w| hours(ends[w]) - hours(ends[0])),
            taps: Vec::new(),
            windings: windings(ends),
            zero: zero_ohm(ends),
            neutral: ends.map(neutral),
            rated_mva: ends.map(rated_mva),
            rating_a: [None; 3],
            temporary_a: Default::default(),
        };
        for w in 0..3 {
            let terminal = terminals[w];
            if let Some(node) = self.terminals.node_of.get(terminal) {
                t.nodes[w] = node.clone();
                t.in_service.0[w] = self.terminals.is_connected(terminal);
                // Off the network, the SSH has no reason to give the changer a position.
                t.taps
                    .extend(self.changer(changers, ends[w], w, t.rated_kv[w])?);
            } else {
                // The other two still couple through the star point.
                let id = format!("{terminal} (no node)");
                let mut node = Node::new(t.rated_kv[w]);
                node.in_service = false;
                self.model.nodes.insert(id.as_str(), node);
                t.nodes[w] = id;
                t.in_service.0[w] = false;
            }
        }
        Ok(t)
    }

    /// The tap changer on this end. Where a ratio and a phase tap changer share it, the positions
    /// are the phase changer's, with the ratio at its present step in each.
    fn changer(
        &self,
        changers: &TapChangerIndex,
        end: &Element,
        winding: usize,
        rated_kv: f64,
    ) -> Result<Option<TapChanger>, CgmesError> {
        let x = end.get_f64("PowerTransformerEnd.x").unwrap_or(0.0);
        let Some(now) = changers.effect_for_end(self.ds, end.mrid(), x)? else {
            return Ok(None);
        };
        let step = |effect: &TapEffect| TapStep {
            ratio: effect.tap.norm(),
            angle: effect.tap.arg().to_degrees(),
            x: effect.x_override,
        };
        let on_load = (changers.ratio.get(end.mrid()))
            .and_then(|id| get(self.ds, id, "RatioTapChanger"))
            .and_then(|e| e.get_bool("TapChanger.ltcFlag"))
            .unwrap_or(false);
        let table = changers.steps_for_end(self.ds, end.mrid(), x)?;
        let equal_steps = changers
            .ratio
            .get(end.mrid())
            .filter(|_| {
                let same = |of: &HashMap<String, String>| of.contains_key(end.mrid());
                !(same(&changers.phase_asym)
                    || same(&changers.phase_sym)
                    || same(&changers.phase_linear)
                    || changers.phase_tabular.contains_key(end.mrid()))
            })
            .and_then(|id| get(self.ds, id, "RatioTapChanger"))
            .filter(|e| {
                e.get_ref("RatioTapChanger.RatioTapChangerTable")
                    .is_none_or(|table| get(self.ds, table, "RatioTapChangerTable").is_none())
            });
        Ok(Some(match table {
            // The position may be out of the changer's range, or between two steps.
            Some(table)
                if usize::try_from(table.position - table.low)
                    .ok()
                    .and_then(|at| table.effects.get(at))
                    .is_some_and(|e| e.tap == now.tap && e.x_override == now.x_override) =>
            {
                let percent = equal_steps.map(|e| {
                    e.get_f64("RatioTapChanger.stepVoltageIncrement")
                        .unwrap_or(0.0)
                });
                TapChanger {
                    winding,
                    position: table.position,
                    low: table.low,
                    high: table.low + table.effects.len() as i32 - 1,
                    neutral: table.neutral,
                    step_kv: percent.map_or(0.0, |percent| percent / 100.0 * rated_kv),
                    table: match percent {
                        Some(_) => None,
                        None => Some(table.effects.iter().map(step).collect()),
                    },
                    control: None,
                    on_load,
                }
            }
            _ => TapChanger {
                winding,
                position: 0,
                low: 0,
                high: 0,
                neutral: 0,
                step_kv: 0.0,
                table: Some(vec![step(&now)]),
                control: None,
                on_load,
            },
        }))
    }

    /// A side from the `VoltageLimit`s at the node's terminals, else from the voltage level it is
    /// in.
    fn voltage_limits(&mut self) {
        let ds = self.ds;
        let mut limited: HashMap<&str, Bounds> = HashMap::new();
        for (terminal, low, high) in limits::terminal_voltage_limits(ds) {
            if let Some(node) = self.terminals.node_of.get(terminal) {
                limited.entry(node).or_default().tighten(low, high);
            }
        }
        let mut levels: HashMap<&str, Bounds> = HashMap::new();
        let mut level = |node, container| {
            let (low, high) = limits::level_voltage_limits(ds, container);
            levels.entry(node).or_default().tighten(low, high);
        };
        let container = |id: &str| {
            let node = ds.entries.get(id)?;
            node.get_ref("ConnectivityNode.ConnectivityNodeContainer")
                .or_else(|| node.get_ref("TopologicalNode.ConnectivityNodeContainer"))
        };
        for (id, tn) in &self.terminals.nodes {
            level(id.as_str(), container(id));
            level(id, tn.as_deref().and_then(container));
        }
        for (terminal, node) in &self.terminals.node_of {
            let cn = ds
                .entries
                .get(*terminal)
                .and_then(|t| t.get_ref("Terminal.ConnectivityNode"));
            level(node, cn.and_then(container));
        }
        for (id, level) in levels {
            let own = limited.get(id).copied().unwrap_or_default();
            let (low, high) = (own.low.or(level.low), own.high.or(level.high));
            let Some(node) = self.model.nodes.get_mut(id) else {
                continue;
            };
            if low.zip(high).is_some_and(|(low, high)| low > high) {
                self.model.notes.push(Note::on(
                    Kind::VoltageLimitsUnused,
                    id.to_string(),
                    format!(
                        "node \"{id}\": its lowest voltage is above its highest, and neither is \
                         taken"
                    ),
                ));
                continue;
            }
            (node.v_min, node.v_max) = (low, high);
        }
    }

    /// The current limits of the branches, permanent and temporary.
    fn ratings(&mut self) {
        for limit in limits::current_limits(self.ds) {
            let Some((id, end)) = self.flow_end(limit.terminal) else {
                continue;
            };
            let model = &mut self.model;
            let (permanent, temporary) = if let Some(line) = model.lines.get_mut(&id) {
                (&mut line.rating_a[..], &mut line.temporary_a[..])
            } else if let Some(t) = model.transformers.get_mut(&id) {
                (&mut t.rating_a[..], &mut t.temporary_a[..])
            } else if let Some(t) = model.transformers3.get_mut(&id) {
                (&mut t.rating_a[..], &mut t.temporary_a[..])
            } else {
                continue;
            };
            match limit.kind {
                Limit::Temporary(limit) => temporary[end].push(limit),
                // Of several the lowest, which is the one that binds.
                Limit::Current(amps) => {
                    permanent[end] = Some(permanent[end].map_or(amps, |other| amps.min(other)));
                }
                Limit::Power(_) => unreachable!("a CurrentLimit is in amperes"),
            }
        }
    }

    fn shunts(&mut self) -> Result<(), CgmesError> {
        let mut points: HashMap<(&str, i64), &Element> = HashMap::new();
        for id in by_type(self.ds, "NonlinearShuntCompensatorPoint") {
            let point = own(self.ds, id, "NonlinearShuntCompensatorPoint")?;
            if let (Some(of), Some(section)) = (
                point.get_ref("NonlinearShuntCompensatorPoint.NonlinearShuntCompensator"),
                point.get_i64("NonlinearShuntCompensatorPoint.sectionNumber"),
            ) {
                points.entry((of, section)).or_insert(point);
            }
        }
        for class in ["LinearShuntCompensator", "NonlinearShuntCompensator"] {
            for id in sorted_mrids(self.ds, class) {
                let e = own(self.ds, &id, class)?;
                let Some((node, in_service)) = self.terminals.at(&id, 0) else {
                    self.without_node.push(id.to_string());
                    continue;
                };
                let sections = e.get_f64("ShuntCompensator.sections").unwrap_or(0.0);
                let (g, b) = if class == "LinearShuntCompensator" {
                    let per_section = |key: &str| e.get_f64(key).unwrap_or(0.0) * sections;
                    (
                        per_section("LinearShuntCompensator.gPerSection"),
                        per_section("LinearShuntCompensator.bPerSection"),
                    )
                } else {
                    let point = points.get(&(id.as_str(), sections.round() as i64));
                    let value = |key: &str| point.and_then(|p| p.get_f64(key)).unwrap_or(0.0);
                    (
                        value("NonlinearShuntCompensatorPoint.g"),
                        value("NonlinearShuntCompensatorPoint.b"),
                    )
                };
                let shunt = Shunt {
                    name: name(e),
                    node,
                    in_service,
                    g,
                    b,
                    zero: None,
                };
                self.model.shunts.insert(id, shunt);
            }
        }
        Ok(())
    }

    fn dc(&mut self) -> Result<(), CgmesError> {
        let ds = self.ds;
        let (class, at_node) = if by_type(ds, "DCNode").is_empty() {
            ("DCTopologicalNode", "DCBaseTerminal.DCTopologicalNode")
        } else {
            ("DCNode", "DCBaseTerminal.DCNode")
        };
        for id in sorted_mrids(ds, class) {
            let node = DcNode {
                name: ds.entries.get(&id).and_then(name),
                ground: None,
            };
            self.model.dc_nodes.insert(id, node);
        }

        // By equipment: the order of each terminal, its node, and whether it is connected.
        type Place<'a> = (i64, &'a str, bool);
        let mut places: HashMap<&str, Vec<Place>> = HashMap::new();
        for class in ["DCTerminal", "ACDCConverterDCTerminal"] {
            for id in by_type(ds, class) {
                let t = own(ds, id, class)?;
                let (Some(equipment), Some(node)) = (
                    t.get_ref(&format!("{class}.DCConductingEquipment")),
                    t.get_ref(at_node),
                ) else {
                    continue;
                };
                if !self.model.dc_nodes.contains(node) {
                    continue;
                }
                // A converter's by polarity, from the higher voltage to the lower.
                let order = match t.get_ref("ACDCConverterDCTerminal.polarity") {
                    Some(p) if p.ends_with(".positive") => 0,
                    Some(p) if p.ends_with(".middle") => 1,
                    Some(_) => 2,
                    None => t.get_i64("ACDCTerminal.sequenceNumber").unwrap_or(1),
                };
                let connected = t.get_bool("ACDCTerminal.connected").unwrap_or(true);
                places
                    .entry(equipment)
                    .or_default()
                    .push((order, node, connected));
            }
        }
        for at in places.values_mut() {
            at.sort_unstable();
        }
        let in_service = |e: &Element| {
            equipment_in_service(
                e.get_bool("Equipment.inService"),
                e.get_bool("Equipment.normallyInService"),
            )
        };

        for (class, resistance) in [
            ("DCLineSegment", Some("DCLineSegment.resistance")),
            ("DCSeriesDevice", Some("DCSeriesDevice.resistance")),
            ("DCBreaker", None),
            ("DCDisconnector", None),
            ("DCSwitch", None),
        ] {
            for id in sorted_mrids(ds, class) {
                let e = own(ds, &id, class)?;
                let Some([(_, from, a), (_, to, b)]) = places.get(id.as_str()).map(Vec::as_slice)
                else {
                    self.without_node.push(id.to_string());
                    continue;
                };
                let r = match resistance {
                    Some(key) => {
                        (e.get_f64(key)).ok_or_else(|| missing(class, &id, "resistance"))?
                    }
                    None => 0.0,
                };
                let line = DcLine {
                    name: name(e),
                    in_service: in_service(e) && *a && *b,
                    ..DcLine::new(*from, *to, r)
                };
                self.model.dc_lines.insert(id, line);
            }
        }
        for (class, resistance) in [
            ("DCGround", "DCGround.r"),
            ("DCShunt", "DCShunt.resistance"),
        ] {
            for id in sorted_mrids(ds, class) {
                let e = own(ds, &id, class)?;
                let Some(&[(_, node, connected), ..]) = places.get(id.as_str()).map(Vec::as_slice)
                else {
                    self.without_node.push(id.to_string());
                    continue;
                };
                if !(in_service(e) && connected) {
                    continue;
                }
                let r = e.get_f64(resistance);
                if class == "DCShunt" && r.is_none_or(|r| r == 0.0) {
                    continue;
                }
                let r = r.unwrap_or(0.0);
                let node = self.model.dc_nodes.get_mut(node).expect("checked above");
                node.ground = Some(match node.ground {
                    Some(other) if r > 0.0 && other > 0.0 => 1.0 / (1.0 / r + 1.0 / other),
                    Some(_) => 0.0,
                    None => r,
                });
            }
        }

        for class in ["VsConverter", "CsConverter"] {
            for id in sorted_mrids(ds, class) {
                let e = own(ds, &id, class)?;
                let Some((node, ac_connected)) = self.terminals.at(&id, 0) else {
                    self.without_node.push(id.to_string());
                    continue;
                };
                let at = places.get(id.as_str()).map(Vec::as_slice);
                let Some([(_, plus, a), .., (_, minus, b)]) = at else {
                    self.without_node.push(id.to_string());
                    continue;
                };
                let value = |key: &str| e.get_f64(&format!("ACDCConverter.{key}"));
                let target = |key: &str| {
                    value(key).ok_or_else(|| missing("ACDCConverter", &id, "the target it holds"))
                };
                let mode = (e.get_ref(&format!("{class}.pPccControl")))
                    .and_then(|mode| mode.rsplit('.').next())
                    .unwrap_or("");
                let control = match mode {
                    "udc" | "dcVoltage" => ConverterControl::DcVoltage {
                        target: target("targetUdc")?,
                    },
                    "pPcc" | "activePower" => ConverterControl::Power {
                        target: target("targetPpcc")?,
                    },
                    "dcCurrent" => {
                        let current = e
                            .get_f64("CsConverter.targetIdc")
                            .ok_or_else(|| missing(class, &id, "targetIdc"))?;
                        let rectifies = e
                            .get_ref("CsConverter.operatingMode")
                            .is_some_and(|m| m.ends_with(".rectifier"));
                        ConverterControl::DcCurrent {
                            target: if rectifies { current } else { -current },
                        }
                    }
                    other => {
                        self.model.notes.push(Note::on(
                            Kind::ConverterStated,
                            id.to_string(),
                            format!(
                                "converter \"{id}\" is controlled by \"{other}\", which is not \
                                 read: it keeps its stated power"
                            ),
                        ));
                        ConverterControl::Power {
                            target: value("p").unwrap_or(0.0),
                        }
                    }
                };
                let mut converter = Converter {
                    name: name(e),
                    in_service: ac_connected && *a && *b,
                    q: value("q").unwrap_or(0.0),
                    line_commutated: class == "CsConverter",
                    loss_idle: value("idleLoss").unwrap_or(0.0),
                    ..Converter::new(node, *plus, *minus, control)
                };
                // The coefficients are for the current over the one at the base power and the rated
                // voltage, which is kA as MVA over kV.
                let positive = |v: Option<f64>| v.filter(|v| *v > 0.0);
                let rated = (positive(value("baseS")))
                    .zip(positive(value("ratedUdc")))
                    .map(|(s, u)| s / u)
                    .or(positive(e.get_f64("CsConverter.ratedIdc")).map(|amps| amps / 1e3));
                let switching = value("switchingLoss").unwrap_or(0.0);
                let resistive = value("resistiveLoss").unwrap_or(0.0);
                match rated {
                    Some(rated) => {
                        converter.loss_linear = switching / rated;
                        converter.loss_quadratic = resistive / (rated * rated);
                    }
                    None if switching != 0.0 || resistive != 0.0 => {
                        self.model.notes.push(Note::on(
                            Kind::ConverterLosses,
                            id.to_string(),
                            format!(
                                "converter \"{id}\" has no baseS or no ratedUdc, so of its losses \
                                 only the idle one counts"
                            ),
                        ));
                    }
                    None => {}
                }
                let holds = (e.get_ref("VsConverter.qPccControl"))
                    .is_some_and(|mode| mode.ends_with(".voltagePcc"));
                if holds && let Some(kv) = positive(e.get_f64("VsConverter.targetUpcc")) {
                    converter.voltage = Some(kv);
                    converter.voltage_node = e
                        .get_ref("ACDCConverter.PccTerminal")
                        .and_then(|t| self.terminals.node_of.get(t))
                        .filter(|at| **at != converter.node)
                        .cloned();
                }
                self.model.converters.insert(id, converter);
            }
        }
        Ok(())
    }

    fn areas(&mut self) -> Result<(), CgmesError> {
        let ds = self.ds;
        let mut seeds: Vec<(String, Vec<String>)> = Vec::new();
        for id in sorted_mrids(ds, "ControlArea") {
            let e = own(ds, &id, "ControlArea")?;
            // The others are for regulating frequency, within one for interchange.
            if (e.get_ref("ControlArea.type")).is_some_and(|kind| !kind.ends_with(".Interchange")) {
                continue;
            }
            let area = Area {
                name: name(e),
                // CGMES counts what flows in.
                export: e.get_f64("ControlArea.netInterchange").map(|p| 0.0 - p),
            };
            self.model.areas.insert(id.as_str(), area);
            seeds.push((id, Vec::new()));
        }
        if seeds.is_empty() {
            return Ok(());
        }

        let mut end_of: HashMap<&str, (&str, usize)> = HashMap::new();
        for (equipment, terminals) in &self.terminals.of {
            for (end, terminal) in terminals.iter().enumerate() {
                end_of.insert(terminal, (equipment, end));
            }
        }
        let mut ties: HashSet<String> = HashSet::new();
        let mut not_found = Vec::new();
        for id in sorted_mrids(ds, "TieFlow") {
            let tie = own(ds, &id, "TieFlow")?;
            let area = tie.get_ref("TieFlow.ControlArea");
            let Some((_, nodes)) = seeds.iter_mut().find(|(id, _)| Some(id.as_str()) == area)
            else {
                continue;
            };
            // Its terminal is at the boundary, which areas share, so the other end of what it is of
            // is in the area.
            let inside = tie.get_ref("TieFlow.Terminal").and_then(|terminal| {
                if let Some((branch, end)) = self.flow_end(terminal) {
                    let model = &self.model;
                    let inside = (model.lines.get(&branch))
                        .map(|l| [&l.from, &l.to])
                        .or(model.transformers.get(&branch).map(|t| [&t.from, &t.to]))?;
                    return Some((branch, inside[1 - end].clone()));
                }
                let &(switch, end) = end_of.get(terminal)?;
                self.model.switches.get(switch)?;
                let (inside, _) = self.terminals.at(switch, 1 - end)?;
                Some((switch.to_string(), inside))
            });
            match inside {
                Some((branch, node)) => {
                    ties.insert(branch);
                    nodes.push(node);
                }
                None => not_found.push(id.to_string()),
            }
        }
        if !not_found.is_empty() {
            let text = format!(
                "{} TieFlow(s) are at no line, transformer or switch with two ends, and not used \
                 to find the areas' nodes",
                not_found.len()
            );
            self.model
                .notes
                .push(Note::new(Kind::TieFlowUnused, not_found, text));
        }
        for (id, nodes) in &seeds {
            if nodes.is_empty() {
                self.model.areas.remove(id);
                self.model.notes.push(Note::on(
                    Kind::AreaLeftOut,
                    id.to_string(),
                    format!(
                        "control area \"{id}\" is left out: no TieFlow at a branch says where it \
                         ends"
                    ),
                ));
            }
        }

        // First what is connected as the grid is operated, then also through what is open or out of
        // service, so that a node has its area before it is switched in.
        let mut of_node: Vec<Option<&str>> = vec![None; self.model.nodes.len()];
        let mut contested = 0;
        for operated in [true, false] {
            let mut pieces = self.pieces(&ties, operated);
            let mut of_piece: HashMap<usize, Vec<&str>> = HashMap::new();
            let mut claim = |piece: usize, area| {
                let claims = of_piece.entry(piece).or_default();
                if !claims.contains(&area) {
                    claims.push(area);
                }
            };
            if operated {
                for (id, nodes) in &seeds {
                    for node in nodes {
                        let at = self.model.nodes.position(node).expect("a branch's node");
                        claim(pieces.find(at), id.as_str());
                    }
                }
            } else {
                for (at, area) in of_node.iter().enumerate() {
                    if let Some(area) = area {
                        claim(pieces.find(at), *area);
                    }
                }
            }
            contested += of_piece
                .values()
                .filter(|a| operated && a.len() > 1)
                .count();
            for (at, area) in of_node.iter_mut().enumerate().filter(|(_, a)| a.is_none()) {
                *area = match of_piece.get(&pieces.find(at)).map(Vec::as_slice) {
                    Some([only]) => Some(only),
                    Some([first, ..]) if operated => Some(first),
                    _ => None,
                };
            }
        }
        if contested > 0 {
            self.model.notes.push(Note::about(
                Kind::AreasContested,
                format!(
                    "{contested} connected part(s) of the grid are in several control areas by \
                     their TieFlows, and counted to the first"
                ),
            ));
        }
        let of_node: Vec<Option<String>> = (of_node.into_iter())
            .map(|area| area.map(str::to_string))
            .collect();
        let ids = self.model.nodes.ids().to_vec();
        for (id, area) in ids.iter().zip(of_node) {
            if area.is_some() {
                self.model.nodes.get_mut(id).expect("its id").area = area;
            }
        }
        Ok(())
    }

    /// The parts of the grid without `ties`, over the nodes by place: as it is operated, or as if
    /// all of it were closed and in service.
    fn pieces(&self, ties: &HashSet<String>, operated: bool) -> UnionFind {
        let model = &self.model;
        let mut pieces = UnionFind::new(model.nodes.len());
        let mut join = |id: &str, nodes: &[&String], on: &[bool]| {
            if ties.contains(id) {
                return;
            }
            let mut at = (nodes.iter().zip(on))
                .filter(|(_, on)| **on || !operated)
                .map(|(node, _)| model.nodes.position(node).expect("an element's node"));
            if let Some(first) = at.next() {
                at.for_each(|other| pieces.union(first, other));
            }
        };
        for (id, s) in model.switches.iter() {
            join(id, &[&s.from, &s.to], &[!s.open; 2]);
        }
        for (id, l) in model.lines.iter() {
            join(id, &[&l.from, &l.to], &l.in_service.0);
        }
        for (id, t) in model.transformers.iter() {
            join(id, &[&t.from, &t.to], &t.in_service.0);
        }
        for (id, t) in model.transformers3.iter() {
            join(id, &t.nodes.each_ref(), &t.in_service.0);
        }
        pieces
    }

    /// Gives the nodes in no voltage level, as those at a boundary, the nominal voltage of what is
    /// at them, or of what a line or a switch joins them to.
    fn missing_voltages(&mut self) {
        let mut kv: HashMap<String, f64> = HashMap::new();
        let known = |id: &str, model: &Model| {
            let node = model.nodes.get(id).expect("an element's node");
            Some(node.kv).filter(|kv| kv.is_finite())
        };
        for (equipment, terminals) in &self.terminals.of {
            let base = self.ds.entries.get(*equipment);
            let base = base.and_then(|e| e.get_ref("ConductingEquipment.BaseVoltage"));
            let Some(base) = base_kv(self.ds, base) else {
                continue;
            };
            for node in terminals
                .iter()
                .filter_map(|t| self.terminals.node_of.get(t))
            {
                if known(node, &self.model).is_none() {
                    // The highest, for one answer whatever the order.
                    let kv = kv.entry(node.clone()).or_insert(base);
                    *kv = kv.max(base);
                }
            }
        }
        let joined: Vec<[&String; 2]> = (self.model.lines.iter().map(|(_, l)| [&l.from, &l.to]))
            .chain(self.model.switches.iter().map(|(_, s)| [&s.from, &s.to]))
            .collect();
        loop {
            let before = kv.len();
            for [a, b] in &joined {
                for (from, to) in [(a, b), (b, a)] {
                    let of = |id: &str| known(id, &self.model).or(kv.get(id).copied());
                    if let (Some(value), None) = (of(from), of(to)) {
                        kv.insert(to.to_string(), value);
                    }
                }
            }
            if kv.len() == before {
                break;
            }
        }
        let mut unknown = Vec::new();
        for (id, _) in &self.terminals.nodes {
            if known(id, &self.model).is_some() {
                continue;
            }
            let node = self.model.nodes.get_mut(id).expect("every node is in it");
            match kv.get(id) {
                Some(kv) => node.kv = *kv,
                None => {
                    (node.kv, node.in_service) = (1.0, false);
                    unknown.push(id.to_string());
                }
            }
        }
        if !unknown.is_empty() {
            let text = format!(
                "{} node(s) whose nominal voltage nothing tells are out of service",
                unknown.len()
            );
            self.model
                .notes
                .push(Note::new(Kind::NoNominalVoltage, unknown, text));
        }
    }

    /// Decides who holds the angle, as [`Model`] needs it. See the [module](self).
    fn references(&mut self) -> Result<(), CgmesError> {
        struct Reference {
            /// A node of it.
            node: String,
            bus: usize,
            island_size: usize,
            kv: Option<f64>,
            angle: f64,
        }
        let ds = self.ds;
        let topology = Topology::new(&self.model)?;
        let bus_of = |model: &Model, node: &str| {
            topology.bus_of_node[model.nodes.position(node).expect("an element's node")]
        };

        let mut of_tn: HashMap<&str, Vec<&str>> = HashMap::new();
        for (id, tn) in &self.terminals.nodes {
            of_tn
                .entry(tn.as_deref().unwrap_or(id))
                .or_default()
                .push(id);
        }
        let holders = |model: &Model, bus: usize| -> Vec<String> {
            let holding = model.generators.iter().filter(|(_, g)| {
                let at = g.voltage_node.as_ref().unwrap_or(&g.node);
                g.in_service && g.voltage.is_some() && bus_of(model, at) == Some(bus)
            });
            holding.map(|(id, _)| id.to_string()).collect()
        };
        // Those at the bus that hold nothing yet, with their active power.
        let idle = |model: &Model, bus: usize| -> Vec<(String, f64)> {
            let at = model.generators.iter().filter(|(_, g)| {
                g.in_service && g.voltage.is_none() && bus_of(model, &g.node) == Some(bus)
            });
            at.map(|(id, g)| (id.to_string(), g.p.total())).collect()
        };

        let mut references: Vec<Reference> = Vec::new();
        for id in sorted_mrids(ds, "TopologicalIsland") {
            let island = own(ds, &id, "TopologicalIsland")?;
            let Some(tn) = island.get_ref("TopologicalIsland.AngleRefTopologicalNode") else {
                continue;
            };
            // Where an open switch splits the node, the part with whoever regulates it.
            let at = of_tn.get(tn).into_iter().flatten();
            let at = at.filter_map(|node| Some((*node, bus_of(&self.model, node)?)));
            let Some((node, bus)) = at.min_by_key(|(_, bus)| {
                if !holders(&self.model, *bus).is_empty() {
                    0
                } else if !idle(&self.model, *bus).is_empty() {
                    1
                } else {
                    2
                }
            }) else {
                continue;
            };
            let island_size = island.get_refs("TopologicalIsland.TopologicalNodes").len();
            if let Some(same) = references.iter_mut().find(|r| r.bus == bus) {
                same.island_size = same.island_size.max(island_size);
                continue;
            }
            let solved = by_type(ds, "SvVoltage")
                .iter()
                .filter_map(|sv| get(ds, sv, "SvVoltage"))
                .find(|sv| sv.get_ref("SvVoltage.TopologicalNode") == Some(tn));
            references.push(Reference {
                node: node.to_string(),
                bus,
                island_size,
                kv: solved.and_then(|sv| sv.get_f64("SvVoltage.v")),
                angle: solved
                    .and_then(|sv| sv.get_f64("SvVoltage.angle"))
                    .unwrap_or(0.0),
            });
        }
        if references.is_empty()
            && let Some(id) = machine_by_priority(ds, |id| self.terminals.at(id, 0).is_some())
            && let Some((node, _)) = self.terminals.at(&id, 0)
            && let Some(bus) = bus_of(&self.model, &node)
        {
            references.push(Reference {
                node,
                bus,
                island_size: 0,
                kv: None,
                angle: 0.0,
            });
        }

        // What a piece of the grid is, through branches in service.
        let mut joined = UnionFind::new(topology.kv.len());
        {
            let model = &self.model;
            let mut join = |nodes: Vec<&String>| {
                let mut buses = nodes.into_iter().filter_map(|n| bus_of(model, n));
                if let Some(first) = buses.next() {
                    buses.for_each(|bus| joined.union(first, bus));
                }
            };
            for (_, l) in model.lines.iter() {
                if l.in_service == Ends::default() {
                    join(vec![&l.from, &l.to]);
                }
            }
            for (_, t) in model.transformers.iter() {
                if t.in_service == Ends::default() {
                    join(vec![&t.from, &t.to]);
                }
            }
            for (_, t) in model.transformers3.iter() {
                let ends = t.nodes.iter().zip(t.in_service.0);
                join(ends.filter(|(_, on)| *on).map(|(n, _)| n).collect());
            }
        }

        references.sort_by_key(|r| (std::cmp::Reverse(r.island_size), r.bus));
        let mut kept: HashMap<usize, usize> = HashMap::new();
        for r in &references {
            let references_here = kept.entry(joined.find(r.bus)).or_default();
            *references_here += 1;
            let is_kept = *references_here == 1;

            let mut holding = holders(&self.model, r.bus);
            // One there that holds the voltage of another node has the reference as well.
            let holds_elsewhere = self.model.generators.iter().any(|(_, g)| {
                g.in_service
                    && g.voltage_node.is_some()
                    && bus_of(&self.model, &g.node) == Some(r.bus)
            });
            if holding.is_empty() && !holds_elsewhere {
                // Another than the kept one holds its voltage only if something generates there:
                // an IGM's reference is usually a machine whose Q its exporter never scheduled.
                let candidate = idle(&self.model, r.bus)
                    .into_iter()
                    .filter(|(_, p)| is_kept || *p > 0.0)
                    .max_by(|a, b| a.1.total_cmp(&b.1));
                let kv = r.kv.unwrap_or(topology.kv[r.bus]);
                if let Some((id, _)) = candidate {
                    let g = self.model.generators.get_mut(&id).expect("just found");
                    g.voltage = Some(kv);
                    self.model.notes.push(Note::on(
                        Kind::ReferenceVoltage,
                        id.to_string(),
                        format!(
                            "generator \"{id}\" is at an angle reference whose voltage nothing \
                             holds: it holds {kv} kV"
                        ),
                    ));
                    holding.push(id);
                } else if is_kept {
                    let grid = ExternalGrid {
                        angle: r.angle,
                        ..ExternalGrid::ideal(r.node.as_str(), kv)
                    };
                    let id = format!("reference {}", r.node);
                    self.model.external_grids.insert(id, grid);
                    self.model.notes.push(Note::on(
                        Kind::ReferenceVoltage,
                        r.node.clone(),
                        format!(
                            "the angle reference, node \"{}\", has no generator: an external grid \
                             holds {kv} kV there",
                            r.node
                        ),
                    ));
                    continue;
                }
            } else if is_kept
                && let Some(kv) = r.kv
                && holding.iter().any(|id| self.droops.contains(id))
            {
                // A compensator with a slope settles off its target as it produces, and the slope
                // is not modelled, so the solved voltage is the better one.
                for id in &holding {
                    let g = self.model.generators.get_mut(id).expect("just found");
                    g.voltage = Some(kv);
                }
            }
            if is_kept {
                let node = self.model.nodes.get_mut(&r.node).expect("its node");
                node.reference = Some(r.angle);
            }
        }

        // IGMs meet where one bus has several of their boundary injections: the ties themselves are
        // there, so the injections that stood in for them go.
        let mut at_boundary: BTreeMap<usize, Vec<String>> = BTreeMap::new();
        for id in sorted_mrids(ds, "EquivalentInjection") {
            let Some(load) = self.model.loads.get(&id).filter(|l| l.in_service) else {
                continue;
            };
            if let Some(bus) = bus_of(&self.model, &load.node)
                && kept.get(&joined.find(bus)).is_some_and(|n| *n > 1)
            {
                at_boundary.entry(bus).or_default().push(id);
            }
        }
        let mut replaced = Vec::new();
        for id in at_boundary.into_values().filter(|i| i.len() > 1).flatten() {
            let load = self.model.loads.get_mut(&id).expect("just found");
            load.in_service = false;
            replaced.push(id);
        }
        if !replaced.is_empty() {
            let text = format!(
                "{} equivalent injection(s) where merged models meet are out of service",
                replaced.len()
            );
            self.model
                .notes
                .push(Note::new(Kind::BoundaryInjection, replaced, text));
        }
        Ok(())
    }
}

/// What drives the machines of a generating unit.
fn source(unit: &Element) -> Option<EnergySource> {
    Some(match unit.type_name() {
        "HydroGeneratingUnit" => EnergySource::Hydro,
        "NuclearGeneratingUnit" => EnergySource::Nuclear,
        "ThermalGeneratingUnit" => EnergySource::Thermal,
        "WindGeneratingUnit" => EnergySource::Wind,
        "SolarGeneratingUnit" => EnergySource::Solar,
        _ => return None,
    })
}

/// A value where `0` means it was not given. Exports routinely write zeros for short-circuit data they
/// do not have, and a zero reactance or ratio is never meant.
fn given(e: &Element, key: &str) -> Option<f64> {
    e.get_f64(key).filter(|v| *v != 0.0 && v.is_finite())
}

fn hours(end: &Element) -> i32 {
    end.get_f64("PowerTransformerEnd.phaseAngleClock")
        .unwrap_or(0.0) as i32
}

fn rated_mva(end: &Element) -> Option<f64> {
    given(end, "PowerTransformerEnd.ratedS").filter(|s| *s > 0.0)
}

/// How the ends are connected. One of a kind without a like in the model, or that does not say, is
/// taken for a star without earthing, as long as another end says what it is.
fn windings<const N: usize>(ends: [&Element; N]) -> Option<[Winding; N]> {
    let known = ends.map(|end| {
        let grounded = end.get_bool("TransformerEnd.grounded").unwrap_or(true);
        match (
            end.get_ref("PowerTransformerEnd.connectionKind")?
                .rsplit('.')
                .next()?,
            grounded,
        ) {
            ("D", _) => Some(Winding::Delta),
            ("Yn", true) => Some(Winding::WyeGrounded),
            ("Y", _) | ("Yn", false) => Some(Winding::Wye),
            ("Zn", true) => Some(Winding::ZigzagGrounded),
            ("Z", _) | ("Zn", false) => Some(Winding::Zigzag),
            _ => None,
        }
    });
    (known.iter().any(Option::is_some)).then(|| known.map(|w| w.unwrap_or(Winding::Wye)))
}

/// Resistance and reactance of each end in the zero sequence, if any has one.
fn zero_ohm<const N: usize>(ends: [&Element; N]) -> Option<[[f64; 2]; N]> {
    let zero = ends.map(|end| {
        ["r0", "x0"].map(|key| {
            end.get_f64(&format!("PowerTransformerEnd.{key}"))
                .unwrap_or(0.0)
        })
    });
    zero.iter().flatten().any(|v| *v != 0.0).then_some(zero)
}

fn neutral(end: &Element) -> [f64; 2] {
    ["rground", "xground"].map(|key| end.get_f64(&format!("TransformerEnd.{key}")).unwrap_or(0.0))
}

/// `negative` and `zero` are as the file has them, for [`Reader::sequence_units`].
fn synchronous(e: &Element) -> Option<Infeed> {
    let own = |key: &str| {
        e.get_f64(&format!("SynchronousMachine.{key}"))
            .unwrap_or(0.0)
    };
    Some(Infeed::SynchronousMachine {
        rated_mva: given(e, "RotatingMachine.ratedS").filter(|s| *s > 0.0)?,
        x: given(e, "SynchronousMachine.satDirectSubtransX").filter(|x| *x > 0.0)?,
        r: given(e, "SynchronousMachine.r"),
        rated_kv: given(e, "RotatingMachine.ratedU"),
        power_factor: given(e, "RotatingMachine.ratedPowerFactor"),
        voltage_range: own("voltageRegulationRange"),
        negative: given(e, "SynchronousMachine.x2").map(|x2| [own("r2"), x2]),
        zero: (e.get_bool("SynchronousMachine.earthing") == Some(true))
            .then(|| [own("r0"), own("x0")]),
        neutral: [own("earthingStarPointR"), own("earthingStarPointX")],
    })
}

fn network(e: &Element) -> Option<Infeed> {
    let get = |key: &str| given(e, &format!("ExternalNetworkInjection.{key}")).filter(|v| *v > 0.0);
    let level = |side: &str| {
        let of = |key: &str| get(&format!("{side}{key}")).or_else(|| get(&format!("max{key}")));
        Some(InfeedLevel {
            current: get(&format!("{side}InitialSymShCCurrent"))?,
            r_over_x: of("R1ToX1Ratio"),
            z0_over_z1: of("Z0ToZ1Ratio"),
            r0_over_x0: of("R0ToX0Ratio"),
        })
    };
    let (max, min) = (level("max"), level("min"));
    (max.is_some() || min.is_some()).then(|| Infeed::Network {
        max,
        min,
        voltage_factor: get("voltageFactor"),
    })
}

/// An `EquivalentInjection` with an impedance is a source behind it.
fn equivalent(e: &Element) -> Option<Infeed> {
    let own = |key: &str| {
        e.get_f64(&format!("EquivalentInjection.{key}"))
            .unwrap_or(0.0)
    };
    let pair =
        |r: &str, x: &str| given(e, &format!("EquivalentInjection.{x}")).map(|x| [own(r), x]);
    let positive = [own("r"), own("x")];
    (positive != [0.0; 2]).then(|| Infeed::Impedance {
        positive,
        negative: pair("r2", "x2"),
        zero: pair("r0", "x0"),
    })
}

fn rated_kv(end: &Element) -> Result<f64, CgmesError> {
    end.get_f64("PowerTransformerEnd.ratedU")
        .ok_or_else(|| missing("PowerTransformerEnd", end.mrid(), "ratedU"))
}
