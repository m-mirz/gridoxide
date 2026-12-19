//! RMS dynamics on a CGMES model: [`cgmes_to_dynamics`] makes a [`DynamicSystem`] from a solved
//! power flow and the machines of the DY profile.
//!
//! - **Machines** are matched by `SynchronousMachineDynamics.SynchronousMachine`:
//!   `SynchronousMachineSimplified` is the classical machine, with its reactance in
//!   `statorLeakageReactance`, where that class keeps it; `SynchronousMachineTimeConstantReactance`
//!   is the sixth-order machine with a round rotor and the fifth-order one with salient poles.
//!   Everything per unit is on `RotatingMachine.ratedS`.
//! - **Saturation** is read from its factors at 1.0 and 1.2 per unit, as [`saturation`] says.
//! - **Controls**: `ExcSEXS` and `GovSteam0`. Without one, a machine's field voltage or mechanical
//!   power stays at what its operating point needs. Each control left out is in the report.
//! - **External injections** (`ExternalNetworkInjection`) are infinite buses: their voltage is
//!   held, in magnitude, angle and frequency.
//! - **Wind and solar units**, also where they are a `SynchronousMachine` in the model, and any
//!   other net injection at a bus are constant currents that follow the angle of their voltage:
//!   a converter has no rotor to swing, and as an admittance a source would grow with the square
//!   of the voltage.
//! - **Loads** whose `LoadResponseCharacteristic` has exponents follow their voltage by them, from
//!   the power and the voltage of the operating point.
//! - **Everything else** at a bus is a constant admittance.
//!
//! A machine in service without data for its model is refused, not guessed at, unless
//! [`CgmesDynamicsOptions::typical_data`] asks for the [typical machine](typical) of its kind.
//! [`share`] says how machines on one bus divide what the power flow has only as a sum.

use std::collections::{BTreeMap, HashMap, HashSet};

use num_complex::Complex;

use crate::dynamics::json::{AvrSpec, GovSpec, MachineSpec, UnitSpec};
use crate::dynamics::models::Limits;
use crate::dynamics::models::avr::SexsParams;
use crate::dynamics::models::gov::Tgov1Params;
use crate::dynamics::models::load::{ExponentialLoad, ZipLoad};
use crate::dynamics::models::machine::{GenClsParams, GenRoundParams, GenSalientParams};
use crate::dynamics::models::saturated::{
    GenRoundSaturatedParams, GenSalientSaturatedParams, Saturation,
};
use crate::dynamics::{DeviceSpec, DynamicSystem, SystemSpec, build};
use crate::network::{build_ybus, connected_components, power_injections, stamp_shunts};
use crate::types::Bus;

pub mod typical;

use super::{
    CgmesError, CgmesNetwork, CimDataset, Element, equipment_in_service, equipment_terminals, own,
    regulates_voltage, sorted_mrids,
};

/// How [`cgmes_to_dynamics`] builds a system.
#[derive(Clone, Copy, Debug)]
pub struct CgmesDynamicsOptions {
    /// The base the network was converted on.
    pub s_base_va: f64,
    /// The nominal frequency, Hz.
    pub f_nom: f64,
    /// Whether the machines carry the rotor speed on their speed voltages and write the swing
    /// equation in torque, as Dynawo does. See [`crate::dynamics::models::machine`].
    pub speed_voltages: bool,
    /// Whether a machine without data for its model is taken as a [typical](typical) one of its
    /// kind, and reported in [`DynamicsImportReport::assumed`]. Off, it is refused.
    pub typical_data: bool,
}

impl Default for CgmesDynamicsOptions {
    fn default() -> Self {
        Self {
            s_base_va: 100e6,
            f_nom: 50.0,
            speed_voltages: false,
            typical_data: false,
        }
    }
}

/// Something about one object the import had to decide.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DynamicsNote {
    pub mrid: String,
    pub note: String,
}

/// What the import did beyond reading the data.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DynamicsImportReport {
    /// Controls and machines in the model that are not in the system, and why.
    pub left_out: Vec<DynamicsNote>,
    /// Machines modelled otherwise than their data says, such as a variant of the model.
    pub simplified: Vec<DynamicsNote>,
    /// Machines on typical data, with the values and why.
    pub assumed: Vec<DynamicsNote>,
    /// Buses that inject active power beside their machines and [`DynamicSource`]s, and how much,
    /// MW: a converter's or a boundary injection's, net of the loads there. A constant current.
    pub injecting: Vec<(usize, f64)>,
    /// The buses of each energized island without a machine or an external injection. Nothing
    /// in it can swing; its voltages are held.
    pub held_islands: Vec<Vec<usize>>,
}

/// A machine of the system.
#[derive(Clone, Debug)]
pub struct DynamicMachine {
    /// The `SynchronousMachine`'s mRID. Its states are named after it in the trajectory.
    pub mrid: String,
    pub bus: usize,
    pub model: MachineSpec,
    /// What sets its field voltage; without, that is constant.
    pub avr: Option<AvrSpec>,
    /// What sets its mechanical power; without, that is constant.
    pub gov: Option<GovSpec>,
    /// Whether `model` is a [typical](typical) machine, not the model's own data.
    pub typical: bool,
    /// What it produces at the start, per unit on the network base.
    pub s: Complex<f64>,
}

/// A wind or solar unit: a constant current.
#[derive(Clone, Debug)]
pub struct DynamicSource {
    /// The `SynchronousMachine` the model has it as.
    pub mrid: String,
    pub bus: usize,
    /// What it produces at the start, per unit on the network base.
    pub s: Complex<f64>,
}

/// A CGMES model as a dynamic system at its operating point.
///
/// Buses and branches are the [`CgmesNetwork`]'s, by the same indices, so its `node_bus` and
/// `branch_ids` name what an event acts on.
#[derive(Debug)]
pub struct CgmesDynamics {
    pub system: DynamicSystem,
    /// In the order of the system's devices, of which they are the first: an event's `unit` is an
    /// index here.
    pub machines: Vec<DynamicMachine>,
    /// Those in an island that swings.
    pub sources: Vec<DynamicSource>,
    /// The infinite buses, each with the `ExternalNetworkInjection` that makes it one.
    pub infinite_buses: Vec<(usize, String)>,
    pub report: DynamicsImportReport,
}

/// Builds the dynamic system of `ds` at the operating point of `solved`.
///
/// `net` is the network as converted, before the solve: what each bus's loads draw is read from
/// it. If the solve moved taps, put the moved transformers in it. `solved` is the power flow's
/// buses, of which only the voltages are read.
pub fn cgmes_to_dynamics(
    ds: &CimDataset,
    net: &CgmesNetwork,
    solved: &[Bus],
    opts: &CgmesDynamicsOptions,
) -> Result<CgmesDynamics, CgmesError> {
    let n = net.buses.len();
    if solved.len() != n {
        return Err(CgmesError::Dynamics(format!(
            "the power flow has {} buses and the network {n}",
            solved.len()
        )));
    }
    let base_mva = opts.s_base_va / 1e6;
    let mut report = DynamicsImportReport::default();
    let energized: Vec<bool> = solved.iter().map(|b| b.voltage_mag > 0.0).collect();

    let in_service = in_service(ds, net)?;
    let mut infinite: HashMap<usize, &str> = HashMap::new();
    for (mrid, bus) in &in_service.injections {
        if energized[*bus] {
            infinite.entry(*bus).or_insert(mrid);
        }
    }

    // --- The machines, each with its model ---
    let data = machine_data(ds);
    let mut placed: Vec<Placed> = Vec::new();
    let mut without: Vec<String> = Vec::new();
    let mut modelled: HashSet<&str> = HashSet::new();
    for (mrid, bus) in &in_service.machines {
        if !energized[*bus] {
            report.left_out.push(note(mrid, "its bus is not energized"));
            continue;
        }
        if let Some(source) = infinite.get(bus) {
            report.left_out.push(note(
                mrid,
                format!("at the infinite bus of external injection {source}"),
            ));
            continue;
        }
        let sm = own(ds, mrid, "SynchronousMachine")?;
        let unit = sm
            .get_ref("RotatingMachine.GeneratingUnit")
            .and_then(|u| ds.entries.get(u))
            .map_or("", |u| u.type_name());
        let stated = match data.get(mrid.as_str()) {
            None => Err("no data in a DY profile".to_string()),
            Some(dy) => machine_spec(sm, dy).map(|found| (dy, found)),
        };
        let kind = match stated {
            Ok((dy, (spec, simplified))) => {
                modelled.insert(dy.mrid());
                let notes = simplified.into_iter().map(|what| note(mrid, what));
                report.simplified.extend(notes);
                Kind::Machine {
                    spec,
                    data: Some(dy.mrid()),
                }
            }
            Err(_) if ["WindGeneratingUnit", "SolarGeneratingUnit"].contains(&unit) => Kind::Source,
            Err(why) if opts.typical_data => match typical::machine(sm, unit) {
                Some((spec, what)) => {
                    report
                        .assumed
                        .push(note(mrid, format!("{why}; taken {what}")));
                    Kind::Machine {
                        spec: MachineSpec::GenCls(spec),
                        data: None,
                    }
                }
                None => {
                    without.push(format!("{mrid}: {why}, and no ratedS to assume any on"));
                    continue;
                }
            },
            Err(why) => {
                without.push(format!("{mrid}: {why}"));
                continue;
            }
        };
        placed.push(Placed {
            mrid,
            bus: *bus,
            kind,
            duty: Duty::of(ds, sm, base_mva),
        });
    }
    if !without.is_empty() {
        return Err(CgmesError::Dynamics(format!(
            "{} of {} machines in service cannot be modelled: {}",
            without.len(),
            in_service.machines.len(),
            without.join("; ")
        )));
    }
    let driven: HashSet<usize> = placed
        .iter()
        .filter(|m| matches!(m.kind, Kind::Machine { .. }))
        .map(|m| m.bus)
        .collect();
    if driven.is_empty() {
        return Err(CgmesError::Dynamics(
            "no synchronous machine in service: nothing can swing".into(),
        ));
    }
    let mut controls = controls(ds, &modelled, base_mva);
    report.left_out.append(&mut controls.left_out);

    // --- What is held: infinite buses, dead buses, islands nothing drives ---
    let mut ybus = build_ybus(n, &net.lines, &net.transformers);
    stamp_shunts(&mut ybus, &net.shunts);
    let ybus = ybus.finish();
    let mut held: Vec<bool> = (0..n)
        .map(|i| !energized[i] || infinite.contains_key(&i))
        .collect();
    for island in connected_components(&ybus) {
        if island.iter().any(|&i| energized[i])
            && !island
                .iter()
                .any(|i| driven.contains(i) || infinite.contains_key(i))
        {
            island.iter().for_each(|&i| held[i] = true);
            report.held_islands.push(island);
        }
    }

    // --- What each machine produces: what the solve puts into its bus, less what is scheduled
    //     there besides machines, shared among them ---
    let (p, q) = power_injections(solved, &ybus);
    let mut rest: Vec<Complex<f64>> = (0..n).map(|i| Complex::new(p[i], q[i])).collect();
    let mut on_bus: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (k, m) in placed.iter().enumerate() {
        on_bus.entry(m.bus).or_default().push(k);
    }
    let mut produced = vec![Complex::new(0.0, 0.0); placed.len()];
    for (&bus, on) in &on_bus {
        let duties: Vec<Duty> = on.iter().map(|&k| placed[k].duty).collect();
        let scheduled: Complex<f64> = duties.iter().map(|d| d.scheduled).sum();
        let others = Complex::new(net.buses[bus].p_spec, net.buses[bus].q_spec) - scheduled;
        for (&k, s) in on.iter().zip(share(rest[bus] - others, &duties)) {
            produced[k] = s;
        }
        rest[bus] = others;
    }
    let loads = responsive_loads(ds, &in_service.loads, base_mva);

    let mut machines = Vec::new();
    let mut sources = Vec::new();
    let mut devices = Vec::new();
    let mut currents = Vec::new();
    for (
        Placed {
            mrid, bus, kind, ..
        },
        s,
    ) in placed.into_iter().zip(produced)
    {
        match kind {
            Kind::Machine { spec, data } => {
                let avr = data.and_then(|dy| controls.avr.remove(dy));
                let gov = data.and_then(|dy| controls.gov.remove(dy));
                let unit = UnitSpec {
                    id: mrid.to_string(),
                    bus,
                    p: None,
                    q: None,
                    machine: spec,
                    avr,
                    gov,
                    pss: None,
                    step_up: None,
                };
                let model = unit
                    .into_model(base_mva, opts.f_nom, opts.speed_voltages)
                    .map_err(|e| CgmesError::Dynamics(format!("machine {mrid}: {e}")))?;
                devices.push(DeviceSpec {
                    id: mrid.to_string(),
                    bus,
                    s,
                    model,
                });
                machines.push(DynamicMachine {
                    mrid: mrid.to_string(),
                    bus,
                    model: spec,
                    avr,
                    gov,
                    typical: data.is_none(),
                    s,
                });
            }
            Kind::Source if held[bus] => {}
            Kind::Source => {
                currents.push(constant_current(mrid.to_string(), bus, s)?);
                sources.push(DynamicSource {
                    mrid: mrid.to_string(),
                    bus,
                    s,
                });
            }
        }
    }
    for (mrid, bus, s, exponents) in loads {
        if held[bus] {
            continue;
        }
        rest[bus] -= s;
        let model = ExponentialLoad::new(exponents[0], exponents[1], LOAD_CUTOFF)
            .map_err(|e| CgmesError::Dynamics(format!("load {mrid}: {e}")))?;
        devices.push(DeviceSpec {
            id: mrid,
            bus,
            s,
            model: Box::new(model),
        });
    }
    for i in (0..n).filter(|&i| !held[i] && rest[i].re * base_mva > 1e-3) {
        report.injecting.push((i, rest[i].re * base_mva));
        currents.push(constant_current(net.bus_ids[i].clone(), i, rest[i])?);
    }
    devices.extend(currents);

    let system = build(SystemSpec {
        buses: solved,
        lines: &net.lines,
        transformers: &net.transformers,
        shunts: &net.shunts,
        devices,
        fixed_buses: (0..n).filter(|&i| held[i]).collect(),
    })
    .map_err(|e| CgmesError::Dynamics(e.to_string()))?;

    let mut infinite_buses: Vec<(usize, String)> = infinite
        .into_iter()
        .map(|(bus, mrid)| (bus, mrid.to_string()))
        .collect();
    infinite_buses.sort();
    Ok(CgmesDynamics {
        system,
        machines,
        sources,
        infinite_buses,
        report,
    })
}

/// What a `SynchronousMachine` is here.
enum Kind<'a> {
    Machine {
        spec: MachineSpec,
        /// Its dynamic data's mRID; none for a typical machine.
        data: Option<&'a str>,
    },
    Source,
}

struct Placed<'a> {
    mrid: &'a str,
    bus: usize,
    kind: Kind<'a>,
    duty: Duty,
}

/// What a machine is scheduled to produce and how it takes part in what the power flow changes.
#[derive(Clone, Copy, Debug)]
struct Duty {
    /// Per unit on the network base, as produced.
    scheduled: Complex<f64>,
    /// MVA; zero if not stated.
    rated: f64,
    /// `maxQ - minQ`, Mvar; zero if not stated.
    q_range: f64,
    /// Whether its reactive power follows a voltage.
    regulates: bool,
    /// Whether its active power follows the slack's.
    follows: bool,
}

impl Duty {
    fn of(ds: &CimDataset, sm: &Element, base_mva: f64) -> Self {
        let get = |attr: &str| sm.get_f64(attr).filter(|v| v.is_finite());
        let unit = sm
            .get_ref("RotatingMachine.GeneratingUnit")
            .and_then(|u| ds.entries.get(u));
        Self {
            scheduled: -Complex::new(
                get("RotatingMachine.p").unwrap_or(0.0),
                get("RotatingMachine.q").unwrap_or(0.0),
            ) / base_mva,
            rated: get("RotatingMachine.ratedS").unwrap_or(0.0).max(0.0),
            q_range: get("SynchronousMachine.maxQ")
                .zip(get("SynchronousMachine.minQ"))
                .map_or(0.0, |(max, min)| (max - min).max(0.0)),
            regulates: regulates_voltage(ds, sm),
            follows: !unit.is_some_and(|u| {
                ["WindGeneratingUnit", "SolarGeneratingUnit"].contains(&u.type_name())
            }),
        }
    }
}

/// Divides `total`, what the machines of one bus produce together, among them.
///
/// Each keeps its schedule, and only what the solve added is shared: active power, which a slack
/// bus takes up, by rating among the machines that are not wind or solar; reactive power by the
/// width of their limits among those that regulate a voltage, or by rating where a limit is
/// missing. Where no machine qualifies, all do. At a bus the solve left at its schedule the
/// division is therefore the model's own.
fn share(total: Complex<f64>, duties: &[Duty]) -> Vec<Complex<f64>> {
    let surplus = total - duties.iter().map(|d| d.scheduled).sum::<Complex<f64>>();
    let by = |takes_part: fn(&Duty) -> bool, measure: fn(&Duty) -> f64| -> Option<Vec<f64>> {
        let any = duties.iter().any(takes_part);
        let part = |d: &Duty| !any || takes_part(d);
        if duties.iter().any(|d| part(d) && measure(d) <= 0.0) {
            return None;
        }
        let weights = duties
            .iter()
            .map(|d| if part(d) { measure(d) } else { 0.0 });
        let weights: Vec<f64> = weights.collect();
        let sum: f64 = weights.iter().sum();
        Some(weights.into_iter().map(|w| w / sum).collect())
    };
    let equal = || vec![1.0 / duties.len() as f64; duties.len()];
    let p = by(|d| d.follows, |d| d.rated).unwrap_or_else(equal);
    let q = by(|d| d.regulates, |d| d.q_range)
        .or_else(|| by(|d| d.regulates, |d| d.rated))
        .unwrap_or_else(equal);
    (duties.iter().zip(p.iter().zip(&q)))
        .map(|(d, (p, q))| d.scheduled + Complex::new(surplus.re * p, surplus.im * q))
        .collect()
}

/// Below this voltage, per unit, a source's current falls with the voltage.
const SOURCE_CUTOFF: f64 = 0.5;

fn constant_current(id: String, bus: usize, s: Complex<f64>) -> Result<DeviceSpec, CgmesError> {
    let model = ZipLoad::new(0.0, 1.0, 0.0, SOURCE_CUTOFF)
        .map_err(|e| CgmesError::Dynamics(e.to_string()))?;
    Ok(DeviceSpec {
        id,
        bus,
        s,
        model: Box::new(model),
    })
}

fn note(mrid: &str, note: impl Into<String>) -> DynamicsNote {
    DynamicsNote {
        mrid: mrid.to_string(),
        note: note.into(),
    }
}

/// The voltage a load with exponents becomes a constant impedance below, per unit. At a bus this
/// low is a fault, and what its load draws is nothing beside it.
const LOAD_CUTOFF: f64 = 1e-3;

/// The loads that follow their voltage by exponents: mRID, bus, what each injects per unit on the
/// network base, and its exponents for active and reactive power.
///
/// The characteristic is relative to the nominal voltage, but the power a load has in the model is
/// the one at its operating point, which the power flow takes as it is. So is this.
fn responsive_loads(
    ds: &CimDataset,
    loads: &[(String, usize)],
    base_mva: f64,
) -> Vec<(String, usize, Complex<f64>, [f64; 2])> {
    let mut out = Vec::new();
    for (mrid, bus) in loads {
        let Some(load) = ds.entries.get(mrid) else {
            continue;
        };
        let Some(response) = load
            .get_ref("EnergyConsumer.LoadResponse")
            .and_then(|r| ds.entries.get(r))
            .filter(|r| r.get_bool("LoadResponseCharacteristic.exponentModel") == Some(true))
        else {
            continue;
        };
        let exponent = |of: &str| {
            let attr = format!("LoadResponseCharacteristic.{of}VoltageExponent");
            response.get_f64(&attr).unwrap_or(0.0)
        };
        let drawn = |of: &str| load.get_f64(of).unwrap_or(0.0) / base_mva;
        let s = -Complex::new(drawn("EnergyConsumer.p"), drawn("EnergyConsumer.q"));
        if s.norm() > 0.0 {
            out.push((mrid.clone(), *bus, s, [exponent("p"), exponent("q")]));
        }
    }
    out
}

/// What is connected and in service, as `(mRID, bus)` in mRID order.
struct InService {
    machines: Vec<(String, usize)>,
    injections: Vec<(String, usize)>,
    loads: Vec<(String, usize)>,
}

fn in_service(ds: &CimDataset, net: &CgmesNetwork) -> Result<InService, CgmesError> {
    let terminals = equipment_terminals(ds);
    let of = |class: &'static str| -> Result<Vec<(String, usize)>, CgmesError> {
        let mut out = Vec::new();
        for mrid in sorted_mrids(ds, class) {
            let equipment = own(ds, &mrid, class)?;
            let Some(&terminal) = terminals.get(mrid.as_str()).and_then(|t| t.first()) else {
                continue;
            };
            let connected = super::get(ds, terminal, "Terminal")
                .and_then(|t| t.get_bool("ACDCTerminal.connected"))
                .unwrap_or(true);
            let on = equipment_in_service(
                equipment.get_bool("Equipment.inService"),
                equipment.get_bool("Equipment.normallyInService"),
            );
            if connected
                && on
                && let Some(&bus) = net.terminal_bus.get(terminal)
            {
                out.push((mrid, bus));
            }
        }
        Ok(out)
    };
    let mut loads = Vec::new();
    for class in ["EnergyConsumer", "ConformLoad", "NonConformLoad"] {
        loads.append(&mut of(class)?);
    }
    loads.sort();
    Ok(InService {
        machines: of("SynchronousMachine")?,
        injections: of("ExternalNetworkInjection")?,
        loads,
    })
}

/// Whether a dynamic function block is switched on. Absent, it is.
fn enabled(block: &Element) -> bool {
    block.get_bool("DynamicsFunctionBlock.enabled") != Some(false)
}

/// Each `SynchronousMachine`'s enabled dynamic model, of whichever class; the first by mRID if a
/// machine has several.
fn machine_data(ds: &CimDataset) -> HashMap<&str, &Element> {
    let mut out: HashMap<&str, &Element> = HashMap::new();
    for element in ds.entries.values() {
        let machine = element.get_ref("SynchronousMachineDynamics.SynchronousMachine");
        if let Some(machine) = machine
            && enabled(element)
        {
            out.entry(machine)
                .and_modify(|kept| {
                    if element.mrid() < kept.mrid() {
                        *kept = element;
                    }
                })
                .or_insert(element);
        }
    }
    out
}

/// The controls of the machines, each by the mRID of its machine's dynamic data.
#[derive(Default)]
struct Controls {
    avr: HashMap<String, AvrSpec>,
    gov: HashMap<String, GovSpec>,
    left_out: Vec<DynamicsNote>,
}

/// The enabled controls of the machines `modelled` (by the mRIDs of their dynamic data). The
/// first by mRID counts if a machine has two of a kind.
fn controls(ds: &CimDataset, modelled: &HashSet<&str>, base_mva: f64) -> Controls {
    const EXCITER_OF: &str = "ExcitationSystemDynamics.SynchronousMachineDynamics";
    const GOVERNOR_OF: &str = "TurbineGovernorDynamics.SynchronousMachineDynamics";
    let mut out = Controls::default();
    let mut enabled: Vec<&Element> = ds.entries.values().filter(|e| enabled(e)).collect();
    enabled.sort_by(|a, b| a.mrid().cmp(b.mrid()));
    let machine = |control: &Element, field: &str| {
        let dy = control.get_ref(field).filter(|m| modelled.contains(m))?;
        ds.entries.get(dy)
    };
    for control in enabled {
        let mut leave_out = |why: String| {
            let what = format!("{} {why}", control.type_name());
            out.left_out.push(note(control.mrid(), what));
        };
        if let Some(dy) = machine(control, EXCITER_OF) {
            match exciter(control, dy) {
                Ok(_) if out.avr.contains_key(dy.mrid()) => {
                    leave_out("is the machine's second exciter".into())
                }
                Ok(avr) => {
                    out.avr.insert(dy.mrid().to_string(), avr);
                }
                Err(why) => leave_out(format!("{why}: constant field voltage")),
            }
        }
        if let Some(dy) = machine(control, GOVERNOR_OF) {
            match governor(control, base_mva) {
                Ok(_) if out.gov.contains_key(dy.mrid()) => {
                    leave_out("is the machine's second governor".into())
                }
                Ok(gov) => {
                    out.gov.insert(dy.mrid().to_string(), gov);
                }
                Err(why) => leave_out(format!("{why}: constant mechanical power")),
            }
        }
        let exciter = control
            .get_ref("PowerSystemStabilizerDynamics.ExcitationSystemDynamics")
            .and_then(|e| ds.entries.get(e));
        if exciter.is_some_and(|e| machine(e, EXCITER_OF).is_some()) {
            leave_out("is not modelled".into());
        }
    }
    out
}

/// A control's model, or why it has none. The time constants the class requires above zero are.
fn exciter(control: &Element, dy: &Element) -> Result<AvrSpec, String> {
    if control.type_name() != "ExcSEXS" {
        return Err("is not modelled".into());
    }
    let of = |attr: &str| control.get_f64(&format!("ExcSEXS.{attr}"));
    let need = |attr: &str| of(attr).ok_or(format!("has no {attr}"));
    let positive = |attr: &str| match need(attr)? {
        v if v > 0.0 => Ok(v),
        v => Err(format!("has {attr} = {v}")),
    };
    if of("tc").is_some_and(|tc| tc != 0.0) {
        return Err("has a PI controller, which is not modelled".into());
    }
    if dy
        .get_f64("SynchronousMachineDetailed.efdBaseRatio")
        .is_some_and(|r| r != 1.0)
    {
        return Err("is on another field voltage base than its machine".into());
    }
    // The lag and the lead cancel where there is neither.
    let (tb, ratio) = match need("tb")? {
        tb if tb > 0.0 => (tb, need("tatb")?),
        _ => (1.0, 1.0),
    };
    // The output of the gain block and the clipping after it hold the same quantity.
    let tighter = |a: Option<f64>, b: Option<f64>, pick: fn(f64, f64) -> f64| match (a, b) {
        (Some(a), Some(b)) => Some(pick(a, b)),
        (a, b) => a.or(b),
    };
    Ok(AvrSpec::Sexs(SexsParams {
        k: positive("k")?,
        ta: ratio * tb,
        tb,
        te: positive("te")?,
        limits: Limits {
            min: tighter(of("emin"), of("efdmin"), f64::max),
            max: tighter(of("emax"), of("efdmax"), f64::min),
        },
    }))
}

/// As [`exciter`]. The class is per unit on its own `mwbase`, valve limits included, and the model
/// on the network base.
fn governor(control: &Element, base_mva: f64) -> Result<GovSpec, String> {
    if control.type_name() != "GovSteam0" {
        return Err("is not modelled".into());
    }
    let of = |attr: &str| control.get_f64(&format!("GovSteam0.{attr}"));
    let positive = |attr: &str| match of(attr) {
        Some(v) if v > 0.0 => Ok(v),
        Some(v) => Err(format!("has {attr} = {v}")),
        None => Err(format!("has no {attr}")),
    };
    let base = positive("mwbase")? / base_mva;
    Ok(GovSpec::Tgov1(Tgov1Params {
        r: positive("r")? / base,
        t1: positive("t1")?,
        t2: of("t2").unwrap_or(0.0),
        t3: positive("t3")?,
        dt: of("dt").unwrap_or(0.0) * base,
        limits: Limits {
            min: of("vmin").map(|v| v * base),
            max: of("vmax").map(|v| v * base),
        },
        rate: Limits::NONE,
    }))
}

/// One axis's `m` and `n` from its saturation factors at 1.0 and 1.2 per unit.
///
/// A factor is the field current beyond the air-gap line's, as a share of it, with no load: what
/// [`Saturation`] has as `m·ψ^n` at a flux of `ψ`. Two points determine the two. With load the
/// model takes the flux in the air gap, where others take the one behind the subtransient
/// reactance; the factors do not say which.
fn saturation(s1: f64, s12: f64) -> Option<(f64, f64)> {
    match (s1, s12) {
        (0.0, 0.0) => Some((0.0, 0.0)),
        _ if s1 > 0.0 && s12 >= s1 => Some((s1, (s12 / s1).ln() / 1.2f64.ln())),
        _ => None,
    }
}

/// A machine's model from its dynamic data `dy`, with what was simplified; or why there is none.
fn machine_spec(sm: &Element, dy: &Element) -> Result<(MachineSpec, Vec<String>), String> {
    let class = dy.type_name();
    let mbase = sm
        .get_f64("RotatingMachine.ratedS")
        .filter(|s| *s > 0.0)
        .ok_or("no ratedS, which its dynamic data is on")?;
    let need = |attr: &str| dy.get_f64(attr).ok_or(format!("its {class} has no {attr}"));
    let h = need("RotatingMachineDynamics.inertia")?;
    let d = dy.get_f64("RotatingMachineDynamics.damping").unwrap_or(0.0);
    let ra = dy
        .get_f64("RotatingMachineDynamics.statorResistance")
        .unwrap_or(0.0);
    let xl = need("RotatingMachineDynamics.statorLeakageReactance")?;
    if class == "SynchronousMachineSimplified" {
        return Ok((
            MachineSpec::GenCls(GenClsParams {
                h,
                d,
                ra,
                xdp: xl,
                mbase,
            }),
            Vec::new(),
        ));
    }
    if class != "SynchronousMachineTimeConstantReactance" {
        return Err(format!("no model for its {class}"));
    }

    let mut simplified = Vec::new();
    let of = |attr: &str| need(&format!("SynchronousMachineTimeConstantReactance.{attr}"));
    let kind = |attr: &str| {
        dy.get_ref(&format!("SynchronousMachineTimeConstantReactance.{attr}"))
            .and_then(|k| k.rsplit('.').next())
    };
    if let Some(variant) = kind("modelType").filter(|k| *k != "subtransient") {
        simplified.push(format!("{variant} modelled as subtransient"));
    }
    let factor = |attr: &str| dy.get_f64(attr).unwrap_or(0.0);
    let d_axis = saturation(
        factor("RotatingMachineDynamics.saturationFactor"),
        factor("RotatingMachineDynamics.saturationFactor120"),
    );
    let q_axis = saturation(
        factor("SynchronousMachineDetailed.saturationFactorQAxis"),
        factor("SynchronousMachineDetailed.saturationFactor120QAxis"),
    );
    if d_axis.is_none() || q_axis.is_none() {
        simplified.push("its saturation factors give no curve, and are not used".into());
    }
    let ((md, nd), (mq, nq)) = d_axis.zip(q_axis).unwrap_or_default();
    let saturation = Saturation { md, mq, nd, nq };
    let saturates = md > 0.0 || mq > 0.0;
    if dy
        .get_f64("SynchronousMachineTimeConstantReactance.tc")
        .is_some_and(|v| v != 0.0)
    {
        simplified.push("the Canay damping time constant is not modelled".into());
    }
    let spec = match kind("rotorType") {
        Some("roundRotor") => {
            let machine = GenRoundParams {
                h,
                d,
                ra,
                xd: of("xDirectSync")?,
                xq: of("xQuadSync")?,
                xdp: of("xDirectTrans")?,
                xqp: of("xQuadTrans")?,
                xdpp: of("xDirectSubtrans")?,
                xqpp: of("xQuadSubtrans")?,
                xl,
                td0p: of("tpdo")?,
                tq0p: of("tpqo")?,
                td0pp: of("tppdo")?,
                tq0pp: of("tppqo")?,
                mbase,
            };
            if saturates {
                MachineSpec::GenRoundSaturated(GenRoundSaturatedParams {
                    machine,
                    saturation,
                })
            } else {
                MachineSpec::GenRound(machine)
            }
        }
        Some("salientPole") => {
            let machine = GenSalientParams {
                h,
                d,
                ra,
                xd: of("xDirectSync")?,
                xq: of("xQuadSync")?,
                xdp: of("xDirectTrans")?,
                xdpp: of("xDirectSubtrans")?,
                xqpp: of("xQuadSubtrans")?,
                xl,
                td0p: of("tpdo")?,
                td0pp: of("tppdo")?,
                tq0pp: of("tppqo")?,
                mbase,
            };
            if saturates {
                MachineSpec::GenSalientSaturated(GenSalientSaturatedParams {
                    machine,
                    saturation,
                })
            } else {
                MachineSpec::GenSalient(machine)
            }
        }
        _ => return Err(format!("its {class} has no rotorType")),
    };
    Ok((spec, simplified))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn duty(p: f64, q: f64, rated: f64, q_range: f64, regulates: bool) -> Duty {
        Duty {
            scheduled: Complex::new(p, q),
            rated,
            q_range,
            regulates,
            follows: true,
        }
    }

    #[test]
    fn saturation_goes_through_both_factors() {
        let (m, n) = saturation(0.2, 0.7).unwrap();
        assert!((m - 0.2).abs() < 1e-12 && (m * 1.2f64.powf(n) - 0.7).abs() < 1e-12);
        assert_eq!(saturation(0.0, 0.0), Some((0.0, 0.0)));
        // No power of the flux is zero at 1.0, or falls.
        assert_eq!(saturation(0.0, 0.1), None);
        assert_eq!(saturation(0.2, 0.1), None);
    }

    #[test]
    fn what_the_solve_left_alone_is_divided_as_scheduled() {
        let duties = [
            duty(1.0, 0.5, 300.0, 100.0, true),
            duty(2.0, -0.1, 100.0, 400.0, true),
        ];
        let total = Complex::new(3.0, 0.4);
        for (s, d) in share(total, &duties).iter().zip(&duties) {
            assert!((s - d.scheduled).norm() < 1e-12);
        }
    }

    #[test]
    fn a_surplus_goes_by_rating_and_by_reactive_range() {
        let mut wind = duty(1.0, 0.0, 100.0, 50.0, false);
        wind.follows = false;
        let duties = [
            duty(1.0, 0.0, 300.0, 100.0, true),
            duty(1.0, 0.0, 100.0, 300.0, true),
            wind,
        ];
        let shared = share(Complex::new(7.0, 4.0), &duties);
        let expected = [(4.0, 1.0), (2.0, 3.0), (1.0, 0.0)];
        for (s, (p, q)) in shared.iter().zip(expected) {
            assert!((s - Complex::new(p, q)).norm() < 1e-12, "{shared:?}");
        }
    }

    #[test]
    fn a_surplus_without_limits_or_ratings_is_split_evenly() {
        let duties = [
            duty(0.0, 0.0, 0.0, 0.0, true),
            duty(0.0, 0.0, 5.0, 1.0, true),
        ];
        for s in share(Complex::new(2.0, 4.0), &duties) {
            assert!((s - Complex::new(1.0, 2.0)).norm() < 1e-12);
        }
    }
}
