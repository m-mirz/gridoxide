//! RMS dynamics on a CGMES model: [`cgmes_to_dynamics`] makes a [`DynamicSystem`] from a solved
//! power flow and the machines of the DY profile.
//!
//! - **Machines** are matched by `SynchronousMachineDynamics.SynchronousMachine`:
//!   `SynchronousMachineSimplified` is the classical machine, with its reactance in
//!   `statorLeakageReactance`, where that class keeps it; `SynchronousMachineTimeConstantReactance`
//!   is the sixth-order machine with a round rotor and the fifth-order one with salient poles.
//!   Everything per unit is on `RotatingMachine.ratedS`.
//! - **Controls** are not modelled yet: a machine's field voltage and mechanical power stay at
//!   what its operating point needs. Each control left out is in the report.
//! - **External injections** (`ExternalNetworkInjection`) are infinite buses: their voltage is
//!   held, in magnitude, angle and frequency.
//! - **Everything else** at a bus, loads above all, is a constant admittance.
//!
//! A machine in service without data for its model is refused, not guessed at, and so are two
//! machines on one bus: the power flow has only the bus's reactive power, not each machine's.

use std::collections::{HashMap, HashSet};

use num_complex::Complex;

use crate::dynamics::json::MachineSpec;
use crate::dynamics::models::machine::{GenClsParams, GenRoundParams, GenSalientParams};
use crate::dynamics::models::unit::GeneratingUnit;
use crate::dynamics::{DeviceSpec, DynamicSystem, SystemSpec, build};
use crate::network::{build_ybus, connected_components, power_injections, stamp_shunts};
use crate::types::Bus;

use super::{
    CgmesError, CgmesNetwork, CimDataset, Element, equipment_in_service, equipment_terminals, own,
    sorted_mrids,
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
}

impl Default for CgmesDynamicsOptions {
    fn default() -> Self {
        Self {
            s_base_va: 100e6,
            f_nom: 50.0,
            speed_voltages: false,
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
    /// Machines modelled otherwise than their data says: saturation, a variant of the model.
    pub simplified: Vec<DynamicsNote>,
    /// Buses whose constant admittance injects active power, and how much, MW: generation that
    /// is not a machine here, such as a converter's or a boundary injection's. It grows with
    /// the square of the voltage, as no source does.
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
    /// In the order of the system's devices: an event's `unit` is an index here.
    pub machines: Vec<DynamicMachine>,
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
    let mut placed: Vec<(&str, usize, MachineSpec)> = Vec::new();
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
        match data.get(mrid.as_str()) {
            None => without.push(format!("{mrid}: no data in a DY profile")),
            Some(dy) => match machine_spec(own(ds, mrid, "SynchronousMachine")?, dy) {
                Err(why) => without.push(format!("{mrid}: {why}")),
                Ok((spec, simplified)) => {
                    modelled.insert(dy.mrid());
                    let notes = simplified.into_iter().map(|what| note(mrid, what));
                    report.simplified.extend(notes);
                    placed.push((mrid, *bus, spec));
                }
            },
        }
    }
    if !without.is_empty() {
        return Err(CgmesError::Dynamics(format!(
            "{} of {} machines in service cannot be modelled: {}",
            without.len(),
            in_service.machines.len(),
            without.join("; ")
        )));
    }
    if placed.is_empty() {
        return Err(CgmesError::Dynamics(
            "no synchronous machine in service: nothing can swing".into(),
        ));
    }
    let mut at: HashMap<usize, &str> = HashMap::new();
    for (mrid, bus, _) in &placed {
        if let Some(other) = at.insert(*bus, mrid) {
            return Err(CgmesError::Dynamics(format!(
                "machines {other} and {mrid} share node {}, and the power flow has only their \
                 reactive power together",
                net.bus_ids[*bus]
            )));
        }
    }
    report.left_out.extend(controls(ds, &modelled));

    // --- What each bus's machine produces: what the solve puts into the bus, less what is
    //     scheduled there besides it ---
    let mut ybus = build_ybus(n, &net.lines, &net.transformers);
    stamp_shunts(&mut ybus, &net.shunts);
    let ybus = ybus.finish();
    let (p, q) = power_injections(solved, &ybus);
    let mut rest: Vec<Complex<f64>> = (0..n).map(|i| Complex::new(p[i], q[i])).collect();
    let mut machines = Vec::with_capacity(placed.len());
    let mut devices = Vec::with_capacity(placed.len());
    for (mrid, bus, spec) in placed {
        let sm = own(ds, mrid, "SynchronousMachine")?;
        let scheduled = |attr: &str| -sm.get_f64(attr).unwrap_or(0.0) / base_mva;
        let others = Complex::new(net.buses[bus].p_spec, net.buses[bus].q_spec)
            - Complex::new(
                scheduled("RotatingMachine.p"),
                scheduled("RotatingMachine.q"),
            );
        let s = rest[bus] - others;
        rest[bus] = others;
        let machine = spec
            .build(base_mva, opts.f_nom, opts.speed_voltages)
            .map_err(|e| CgmesError::Dynamics(format!("machine {mrid}: {e}")))?;
        devices.push(DeviceSpec {
            id: mrid.to_string(),
            bus,
            s,
            model: Box::new(GeneratingUnit::machine_only(machine)),
        });
        machines.push(DynamicMachine {
            mrid: mrid.to_string(),
            bus,
            model: spec,
            s,
        });
    }

    // --- What is held: infinite buses, dead buses, islands nothing drives ---
    let mut held: Vec<bool> = (0..n)
        .map(|i| !energized[i] || infinite.contains_key(&i))
        .collect();
    for island in connected_components(&ybus) {
        if island.iter().any(|&i| energized[i])
            && !island
                .iter()
                .any(|i| at.contains_key(i) || infinite.contains_key(i))
        {
            island.iter().for_each(|&i| held[i] = true);
            report.held_islands.push(island);
        }
    }
    for i in (0..n).filter(|&i| !held[i] && rest[i].re * base_mva > 1e-3) {
        report.injecting.push((i, rest[i].re * base_mva));
    }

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
        infinite_buses,
        report,
    })
}

fn note(mrid: &str, note: impl Into<String>) -> DynamicsNote {
    DynamicsNote {
        mrid: mrid.to_string(),
        note: note.into(),
    }
}

/// What is connected and in service, as `(mRID, bus)` in mRID order.
struct InService {
    machines: Vec<(String, usize)>,
    injections: Vec<(String, usize)>,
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
    Ok(InService {
        machines: of("SynchronousMachine")?,
        injections: of("ExternalNetworkInjection")?,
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

/// The enabled controls of the machines `modelled` (by the mRIDs of their dynamic data), by
/// class.
fn controls(ds: &CimDataset, modelled: &HashSet<&str>) -> Vec<DynamicsNote> {
    const OF_A_MACHINE: [(&str, &str); 2] = [
        (
            "ExcitationSystemDynamics.SynchronousMachineDynamics",
            "field voltage",
        ),
        (
            "TurbineGovernorDynamics.SynchronousMachineDynamics",
            "mechanical power",
        ),
    ];
    let mut out = Vec::new();
    for element in ds.entries.values().filter(|e| enabled(e)) {
        for (field, quantity) in OF_A_MACHINE {
            if element.get_ref(field).is_some_and(|m| modelled.contains(m)) {
                out.push(note(
                    element.mrid(),
                    format!(
                        "{} is not modelled: constant {quantity}",
                        element.type_name()
                    ),
                ));
            }
        }
        let exciter = element
            .get_ref("PowerSystemStabilizerDynamics.ExcitationSystemDynamics")
            .and_then(|e| ds.entries.get(e))
            .and_then(|e| e.get_ref(OF_A_MACHINE[0].0));
        if exciter.is_some_and(|m| modelled.contains(m)) {
            out.push(note(
                element.mrid(),
                format!("{} is not modelled, as its exciter", element.type_name()),
            ));
        }
    }
    out.sort_by(|a, b| a.mrid.cmp(&b.mrid));
    out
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
    if [
        "RotatingMachineDynamics.saturationFactor",
        "RotatingMachineDynamics.saturationFactor120",
        "SynchronousMachineDetailed.saturationFactorQAxis",
        "SynchronousMachineDetailed.saturationFactor120QAxis",
    ]
    .iter()
    .any(|attr| dy.get_f64(attr).is_some_and(|v| v != 0.0))
    {
        simplified.push("saturation is not modelled".into());
    }
    if dy
        .get_f64("SynchronousMachineTimeConstantReactance.tc")
        .is_some_and(|v| v != 0.0)
    {
        simplified.push("the Canay damping time constant is not modelled".into());
    }
    let spec = match kind("rotorType") {
        Some("roundRotor") => MachineSpec::GenRound(GenRoundParams {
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
        }),
        Some("salientPole") => MachineSpec::GenSalient(GenSalientParams {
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
        }),
        _ => return Err(format!("its {class} has no rotorType")),
    };
    Ok((spec, simplified))
}
