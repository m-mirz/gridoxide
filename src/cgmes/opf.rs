//! Optimal power flow on a CGMES model: [`cgmes_to_opf`] makes the networks [`crate::opf::ac`]
//! and [`crate::opf::dc`] optimize from the model and a cost file
//! ([`crate::opf::cost_file`]), since CGMES has no place for a cost curve.
//!
//! The buses and branches are the power flow's ([`super::cgmes_to_network_with`]), reduced to
//! the largest synchronous island: an OPF here holds one angle reference. On top of it:
//!
//! - **Dispatched** is every `SynchronousMachine` and `ExternalNetworkInjection` in service with
//!   a cost in the file, between its limits: P from the unit's `min/maxOperatingP` (an injection's
//!   `minP/maxP`), Q from `minQ/maxQ` or, without them, the widest the
//!   `ReactiveCapabilityCurve` gives.
//! - **Held** at the SSH is everything else: a machine without a cost, loads, shunts, taps, phase
//!   shifters, HVDC converters and static var compensators. A held machine that regulates voltage
//!   keeps its P only; its Q is free within its limits, as in a power flow.
//! - **Voltages** are within the `VoltageLimit`s on a node, else its `VoltageLevel`'s limits,
//!   else the options' default.
//! - **Branches** are within their permanent `CurrentLimit`s, each end by its own
//!   ([`CgmesOpfOptions::ratings`] says whether as a current or as an apparent power). `TATL`s
//!   are not used: a dispatch is meant to last.
//! - **Angle differences** are within the cost file's limits.
//!
//! Voltage targets are not held: the voltages are the optimization's to choose.
//!
//! [`OpfImportReport`] says what was held, assumed and left out. A model on which the file
//! prices nothing is refused: with every cost zero, any dispatch is optimal.

use std::collections::{HashMap, HashSet};

use crate::branch_flow::Terminal;
use crate::linear::{DcApproximation, DcOptions};
use crate::opf::ac::{AcGenerator, AcOpfNetwork, AngleLimit, EndLimit, RatedQuantity};
use crate::opf::cost_file::CostFile;
use crate::opf::dc::{DcGenerator, DcLoad, DcOpfNetwork};
use crate::opf::model::CostCurve;
use crate::types::{BusType, Line, Transformer};

use super::{
    CgmesError, CgmesNetwork, CgmesTopologyMode, CimDataset, Element, GetI64, by_type,
    cgmes_operational_limits, cgmes_to_network_with, equipment_in_service, own, sorted_mrids,
};

/// How [`cgmes_to_opf`] reads a model.
#[derive(Clone, Copy, Debug)]
pub struct CgmesOpfOptions {
    /// The bus view: from the TP or from the switches.
    pub topology: CgmesTopologyMode,
    pub s_base_va: f64,
    /// What a `CurrentLimit` bounds. [`RatedQuantity::Current`], the default, is what it says:
    /// a branch the optimum holds at its limit is loaded to 100% in amperes. With
    /// [`RatedQuantity::ApparentPower`] it is the MVA that current carries at nominal voltage,
    /// which is what a MATPOWER case's `RATE_A` was before it was converted. The DC-OPF has
    /// every voltage at nominal, so there the two are the same.
    pub ratings: RatedQuantity,
    /// How the DC-OPF's susceptances are formed.
    pub dc_approximation: DcApproximation,
    /// The voltage limits, per unit, of a bus the model gives none.
    pub default_v_min: f64,
    pub default_v_max: f64,
}

impl Default for CgmesOpfOptions {
    fn default() -> Self {
        Self {
            topology: CgmesTopologyMode::default(),
            s_base_va: 100e6,
            ratings: RatedQuantity::Current,
            dc_approximation: DcApproximation::IgnoreG,
            default_v_min: 0.9,
            default_v_max: 1.1,
        }
    }
}

/// Something about one object the import had to decide.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpfNote {
    pub mrid: String,
    pub note: String,
}

/// What the import did beyond reading the data.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OpfImportReport {
    /// Machines and external injections in service that are not dispatched, and why.
    pub held: Vec<OpfNote>,
    /// Data the model did not give, and what was used instead.
    pub assumed: Vec<OpfNote>,
    /// Entries of the cost file that were not used, and why.
    pub unused: Vec<OpfNote>,
    /// Buses with a default in place of a voltage limit the model does not give.
    pub default_voltage_limits: usize,
    /// Branches without a permanent current limit at either end: unlimited.
    pub unrated_branches: usize,
    /// Buses outside the largest island, and the net load on them, MW.
    pub left_out_buses: usize,
    pub left_out_load_mw: f64,
}

/// A CGMES model as the AC-OPF and the DC-OPF of one island, with the names of what is in them.
#[derive(Clone, Debug)]
pub struct CgmesOpf {
    pub ac: AcOpfNetwork,
    pub dc: DcOpfNetwork,
    /// Per bus, the `TopologicalNode` it came from ([`CgmesNetwork::bus_ids`]).
    pub bus_ids: Vec<String>,
    /// Per bus, the voltage 1 per unit is, kV.
    pub base_kv: Vec<f64>,
    /// Each `TopologicalNode`'s bus, by its mRID. A node of another island is not in it.
    pub node_bus: HashMap<String, usize>,
    /// Per generator, its mRID.
    pub generator_ids: Vec<String>,
    /// Per generator, what the SSH has it produce, MW and MVAr.
    pub scheduled: Vec<(f64, f64)>,
    /// Per branch, the equipment it came from ([`CgmesNetwork::branch_ids`]).
    pub branch_ids: Vec<String>,
    /// Each branch `Terminal`'s branch and end, by its mRID.
    pub terminal_branch: HashMap<String, (usize, Terminal)>,
    /// The reference bus's angle in the model, radians. The OPF holds it at zero; adding this
    /// gives the model's angles.
    pub reference_angle: f64,
    pub report: OpfImportReport,
}

impl CgmesOpf {
    /// What the SSH's own dispatch costs, per hour: the dispatched units' curves at their
    /// scheduled P. Compare an objective with it knowing that the SSH's dispatch need not meet
    /// the limits, nor the losses.
    pub fn scheduled_cost(&self) -> f64 {
        self.ac
            .generators
            .iter()
            .zip(&self.scheduled)
            .filter_map(|(g, (p, _))| Some(g.cost.as_ref()?.evaluate(p / self.ac.base_mva)))
            .sum()
    }
}

/// A unit in service, before it is decided what becomes of it. Positive producing, MW and MVAr.
struct Unit {
    mrid: String,
    bus: usize,
    p: f64,
    q: f64,
    p_range: Result<(f64, f64), String>,
    q_range: (f64, f64),
    regulates: bool,
    assumed: Vec<String>,
}

/// Builds the OPF of `ds` with the costs and angle limits of `costs`; see the module
/// documentation for what is read, held and assumed.
pub fn cgmes_to_opf(
    ds: &CimDataset,
    costs: &CostFile,
    opts: &CgmesOpfOptions,
) -> Result<CgmesOpf, CgmesError> {
    if costs.costs.is_empty() {
        return Err(CgmesError::Opf("no costs: the cost file is empty".into()));
    }
    let net = cgmes_to_network_with(ds, opts.s_base_va, opts.topology)?;
    let base = opts.s_base_va / 1e6;
    let mut report = OpfImportReport::default();

    // --- The island: its buses renumbered, in the network's order ---
    let island = largest_island(&net);
    let mut index = vec![None; net.buses.len()];
    let mut kept = Vec::new();
    for (i, _) in island.iter().enumerate().filter(|(_, inside)| **inside) {
        index[i] = Some(kept.len());
        kept.push(i);
    }
    let n = kept.len();
    // Without its boundary file, a national model has nodes of no nominal voltage: nothing on
    // them can be put in per unit.
    if let Some(&i) = kept.iter().find(|&&i| net.buses[i].u_rated <= 0.0) {
        return Err(CgmesError::Opf(format!(
            "node {} has no BaseVoltage: is a boundary file missing?",
            net.bus_ids[i]
        )));
    }
    for (_, bus) in net.buses.iter().enumerate().filter(|(i, _)| !island[*i]) {
        report.left_out_buses += 1;
        report.left_out_load_mw -= bus.p_spec * base;
    }

    // --- Units: dispatched, or held ---
    let mut p_load: Vec<f64> = kept.iter().map(|&i| -net.buses[i].p_spec).collect();
    let mut q_load: Vec<f64> = kept.iter().map(|&i| -net.buses[i].q_spec).collect();
    let cost_of: HashMap<&str, &CostCurve> = costs
        .costs
        .iter()
        .map(|c| (c.machine.as_str(), &c.cost))
        .collect();
    let mut generators = Vec::new();
    let mut generator_ids = Vec::new();
    let mut scheduled = Vec::new();
    let mut used: HashSet<&str> = HashSet::new();
    let mut dispatched = 0;
    for unit in units(ds, &net)? {
        let Some(bus) = index[unit.bus] else {
            continue;
        };
        let cost = cost_of.get_key_value(unit.mrid.as_str());
        if let Some((machine, _)) = cost {
            used.insert(machine);
        }
        let held = match (&cost, &unit.p_range) {
            (None, _) => Some("no cost".to_string()),
            (Some(_), Err(why)) => Some(why.clone()),
            (Some(_), Ok(_)) => None,
        };
        if let Some(why) = held {
            report.held.push(OpfNote {
                mrid: unit.mrid.clone(),
                note: why,
            });
            if !unit.regulates {
                continue;
            }
        }
        let (cost, (p_min, p_max)) = match (cost, &unit.p_range) {
            (Some((_, cost)), Ok(range)) => {
                dispatched += 1;
                (Some(cost.to_per_unit(base)), *range)
            }
            _ => (None, (unit.p, unit.p)),
        };
        for note in unit.assumed {
            report.assumed.push(OpfNote {
                mrid: unit.mrid.clone(),
                note,
            });
        }
        // The bus's load is its net injection without what is now a variable.
        p_load[bus] += unit.p / base;
        q_load[bus] += unit.q / base;
        generators.push(AcGenerator {
            index: generators.len(),
            bus,
            p_min: p_min / base,
            p_max: p_max / base,
            q_min: unit.q_range.0 / base,
            q_max: unit.q_range.1 / base,
            cost,
        });
        generator_ids.push(unit.mrid);
        scheduled.push((unit.p, unit.q));
    }
    for c in &costs.costs {
        if !used.contains(c.machine.as_str()) {
            let known = ["SynchronousMachine", "ExternalNetworkInjection"]
                .iter()
                .any(|class| super::get(ds, &c.machine, class).is_some());
            report.unused.push(OpfNote {
                mrid: c.machine.clone(),
                note: if known {
                    "not in service, or outside the largest island".into()
                } else {
                    "no SynchronousMachine or ExternalNetworkInjection with this mRID".into()
                },
            });
        }
    }
    if dispatched == 0 {
        return Err(CgmesError::Opf(format!(
            "no costs: none of the cost file's {} machine(s) can be dispatched",
            costs.costs.len()
        )));
    }

    // --- Branches: the island's, lines before transformers ---
    let mut branch_index = vec![None; net.lines.len() + net.transformers.len()];
    let mut branch_ids = Vec::new();
    let mut keep = |flat: usize| {
        branch_index[flat] = Some(branch_ids.len());
        branch_ids.push(net.branch_ids[flat].clone());
    };
    let mut lines: Vec<Line> = Vec::new();
    for (flat, l) in net.lines.iter().enumerate() {
        if let (Some(from), Some(to)) = (index[l.from], index[l.to]) {
            keep(flat);
            lines.push(Line {
                from,
                to,
                ..l.clone()
            });
        }
    }
    let mut transformers: Vec<Transformer> = Vec::new();
    for (k, t) in net.transformers.iter().enumerate() {
        if let (Some(from), Some(to)) = (index[t.from], index[t.to]) {
            keep(net.lines.len() + k);
            transformers.push(Transformer {
                from,
                to,
                ..t.clone()
            });
        }
    }
    let terminal_branch: HashMap<String, (usize, Terminal)> = net
        .terminal_branch
        .iter()
        .filter_map(|(t, &(flat, end))| Some((t.clone(), (branch_index[flat]?, end))))
        .collect();
    let bus_of_end = |branch: usize, end: Terminal| {
        let (from, to) = match branch.checked_sub(lines.len()) {
            None => (lines[branch].from, lines[branch].to),
            Some(k) => (transformers[k].from, transformers[k].to),
        };
        match end {
            Terminal::From => from,
            Terminal::To => to,
        }
    };

    // --- Ratings, by terminal ---
    let terminals_of = equipment_terminals(ds);
    let (limits, _) = cgmes_operational_limits(ds)?;
    let mut end_limits = Vec::new();
    for (equipment, limits) in &limits {
        for (terminal, rating) in terminals_of
            .get(equipment.as_str())
            .into_iter()
            .flatten()
            .zip(&limits.terminals)
        {
            let Some(&(branch, end)) = terminal_branch.get(*terminal) else {
                continue;
            };
            let Some(amps) = rating.patl_a.filter(|a| *a > 0.0) else {
                continue;
            };
            let volts = base_volts(&net, kept[bus_of_end(branch, end)]);
            end_limits.push(EndLimit {
                branch,
                terminal: end,
                rate: 3f64.sqrt() * amps * volts / opts.s_base_va,
                quantity: opts.ratings,
            });
        }
    }
    end_limits.sort_by_key(|l| (l.branch, l.terminal));
    // DC's flow is one per branch, so the tighter end rates it.
    let mut dc_limits: HashMap<usize, Option<f64>> = HashMap::new();
    for l in &end_limits {
        let rate = dc_limits.entry(l.branch).or_default();
        *rate = Some(rate.map_or(l.rate, |r: f64| r.min(l.rate)));
    }
    report.unrated_branches = branch_ids.len() - dc_limits.len();

    // --- Angle differences, in the order of the equipment's terminals ---
    let mut angle_limits = Vec::new();
    for limit in &costs.angle_limits {
        let ends: Vec<(usize, Terminal)> = terminals_of
            .get(limit.branch.as_str())
            .into_iter()
            .flatten()
            .filter_map(|t| terminal_branch.get(*t).copied())
            .collect();
        match ends[..] {
            [(a, first), (b, second)] if a == b => angle_limits.push(AngleLimit {
                from: bus_of_end(a, first),
                to: bus_of_end(b, second),
                min: limit.min.map_or(f64::NEG_INFINITY, f64::to_radians),
                max: limit.max.map_or(f64::INFINITY, f64::to_radians),
            }),
            _ => report.unused.push(OpfNote {
                mrid: limit.branch.clone(),
                note: "no line or two-winding transformer in service with this mRID in the \
                       largest island"
                    .into(),
            }),
        }
    }

    // --- Voltage limits ---
    let (v_min, v_max) = voltage_limits(ds, &net, &kept, opts, &mut report);

    // --- The reference: the model's, else the bus of the largest unit ---
    let reference = kept
        .iter()
        .position(|&i| net.buses[i].bus_type == BusType::Slack)
        .or_else(|| {
            generators
                .iter()
                .max_by(|a, b| a.p_max.total_cmp(&b.p_max))
                .map(|g| g.bus)
        })
        .unwrap_or(0);

    let shunts: Vec<_> = net
        .shunts
        .iter()
        .filter_map(|s| Some((index[s.at]?, s.y)))
        .collect();
    let dc = DcOpfNetwork {
        n_buses: n,
        reference,
        branches: crate::linear::btheta::dc_branches(
            &lines,
            &transformers,
            DcOptions {
                approximation: opts.dc_approximation,
                ..DcOptions::default()
            },
        ),
        limits: dc_limits,
        generators: generators
            .iter()
            .map(|g| DcGenerator {
                index: g.index,
                bus: g.bus,
                p_min: g.p_min,
                p_max: g.p_max,
                cost: g.cost.clone(),
            })
            .collect(),
        // A shunt's conductance is a load at 1 per unit, as MATPOWER and PowerModels have it.
        loads: {
            let mut p = p_load.clone();
            for (at, y) in &shunts {
                p[*at] += y.re;
            }
            p.into_iter()
                .enumerate()
                .filter(|(_, p)| *p != 0.0)
                .map(|(bus, p)| DcLoad { bus, p })
                .collect()
        },
        angle_limits: angle_limits.clone(),
        base_mva: base,
    };
    Ok(CgmesOpf {
        bus_ids: kept.iter().map(|&i| net.bus_ids[i].clone()).collect(),
        base_kv: kept.iter().map(|&i| net.buses[i].u_rated / 1e3).collect(),
        node_bus: net
            .node_bus
            .iter()
            .filter_map(|(node, &i)| Some((node.clone(), index[i]?)))
            .collect(),
        generator_ids,
        scheduled,
        branch_ids,
        terminal_branch,
        reference_angle: net.buses[kept[reference]].voltage_ang,
        report,
        dc,
        ac: AcOpfNetwork {
            n_buses: n,
            reference,
            lines,
            transformers,
            generators,
            p_load,
            q_load,
            v_min,
            v_max,
            limits: HashMap::new(),
            end_limits,
            shunts,
            base_mva: base,
            v_start: None,
            angle_limits,
        },
    })
}

/// The voltage 1 per unit is at bus `i`, volts.
fn base_volts(net: &CgmesNetwork, i: usize) -> f64 {
    net.buses[i].u_rated
}

/// Which buses are in the largest set a branch joins; of two alike, the one with the lowest bus.
fn largest_island(net: &CgmesNetwork) -> Vec<bool> {
    let n = net.buses.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let lines = net.lines.iter().map(|l| (l.from, l.to));
    let transformers = net
        .transformers
        .iter()
        .filter(|t| t.from_status != 0 && t.to_status != 0)
        .map(|t| (t.from, t.to));
    for (a, b) in lines.chain(transformers) {
        let (a, b) = (find(&mut parent, a), find(&mut parent, b));
        parent[a.max(b)] = a.min(b);
    }
    let mut size = vec![0usize; n];
    for i in 0..n {
        size[find(&mut parent, i)] += 1;
    }
    let largest = (0..n).rev().max_by_key(|&i| size[i]).unwrap_or(0);
    (0..n).map(|i| find(&mut parent, i) == largest).collect()
}

/// Every machine and external injection in service, by mRID within its class.
fn units(ds: &CimDataset, net: &CgmesNetwork) -> Result<Vec<Unit>, CgmesError> {
    let terminals_of = equipment_terminals(ds);
    let at = |mrid: &str, element: &Element| -> Option<usize> {
        let terminal = *terminals_of.get(mrid)?.first()?;
        let connected = super::get(ds, terminal, "Terminal")?
            .get_bool("ACDCTerminal.connected")
            .unwrap_or(true);
        let in_service = equipment_in_service(
            element.get_bool("Equipment.inService"),
            element.get_bool("Equipment.normallyInService"),
        );
        net.terminal_bus
            .get(terminal)
            .copied()
            .filter(|_| connected && in_service)
    };
    let machines = sorted_mrids(ds, "SynchronousMachine");

    // A unit's range is its machines' together.
    let mut sharing: HashMap<&str, usize> = HashMap::new();
    for mrid in &machines {
        let sm = own(ds, mrid, "SynchronousMachine")?;
        if at(mrid, sm).is_some()
            && let Some(unit) = sm.get_ref("RotatingMachine.GeneratingUnit")
        {
            *sharing.entry(unit).or_default() += 1;
        }
    }

    let mut out = Vec::new();
    for mrid in &machines {
        let sm = own(ds, mrid, "SynchronousMachine")?;
        let Some(bus) = at(mrid, sm) else { continue };
        let mut assumed = Vec::new();
        let unit_ref = sm.get_ref("RotatingMachine.GeneratingUnit");
        let unit = unit_ref.and_then(|u| ds.entries.get(u));
        let share = unit_ref.and_then(|u| sharing.get(u)).copied().unwrap_or(1) as f64;
        if share > 1.0 {
            assumed.push(format!(
                "its GeneratingUnit's P limits split evenly over the unit's {share} machines"
            ));
        }
        let p_range = match unit {
            None => Err("no GeneratingUnit to give its P limits".to_string()),
            Some(unit) => {
                let min = unit.get_f64("GeneratingUnit.minOperatingP");
                let max = unit.get_f64("GeneratingUnit.maxOperatingP");
                if min.is_none() && max.is_some() {
                    assumed.push("no minOperatingP: 0 MW".into());
                }
                match max {
                    None => Err("its GeneratingUnit has no maxOperatingP".into()),
                    Some(max) => range(min.unwrap_or(0.0f64.min(max)) / share, max / share),
                }
            }
        };
        let (min_q, max_q) = (
            sm.get_f64("SynchronousMachine.minQ"),
            sm.get_f64("SynchronousMachine.maxQ"),
        );
        let curve = match (min_q, max_q) {
            (Some(_), Some(_)) => None,
            _ => sm
                .get_ref("SynchronousMachine.InitialReactiveCapabilityCurve")
                .and_then(|c| curve_envelope(ds, c)),
        };
        let q_range = q_range(
            min_q.or(curve.map(|c| c.0)),
            max_q.or(curve.map(|c| c.1)),
            &mut assumed,
        );
        out.push(Unit {
            mrid: mrid.clone(),
            bus,
            // Load sign in the SSH.
            p: -sm.get_f64("RotatingMachine.p").unwrap_or(0.0),
            q: -sm.get_f64("RotatingMachine.q").unwrap_or(0.0),
            p_range,
            q_range,
            regulates: regulates_voltage(ds, sm),
            assumed,
        });
    }
    for mrid in sorted_mrids(ds, "ExternalNetworkInjection") {
        let eni = own(ds, &mrid, "ExternalNetworkInjection")?;
        let Some(bus) = at(&mrid, eni) else { continue };
        let mut assumed = Vec::new();
        let get = |attr: &str| eni.get_f64(&format!("ExternalNetworkInjection.{attr}"));
        let p_range = match (get("minP"), get("maxP")) {
            (Some(min), Some(max)) => range(min, max),
            _ => Err("no minP and maxP".into()),
        };
        let q_range = q_range(get("minQ"), get("maxQ"), &mut assumed);
        out.push(Unit {
            bus,
            p: -get("p").unwrap_or(0.0),
            q: -get("q").unwrap_or(0.0),
            p_range,
            q_range,
            regulates: regulates_voltage(ds, eni),
            assumed,
            mrid,
        });
    }
    Ok(out)
}

fn range(min: f64, max: f64) -> Result<(f64, f64), String> {
    if min <= max {
        Ok((min, max))
    } else {
        Err(format!(
            "its lowest P, {min} MW, is above its highest, {max}"
        ))
    }
}

fn q_range(min: Option<f64>, max: Option<f64>, assumed: &mut Vec<String>) -> (f64, f64) {
    if min.is_none() || max.is_none() {
        assumed.push("no Q limits, or only one: unlimited".into());
    }
    let (min, max) = (
        min.unwrap_or(f64::NEG_INFINITY),
        max.unwrap_or(f64::INFINITY),
    );
    if min > max {
        assumed.push("its lowest Q is above its highest: the two exchanged".into());
        return (max, min);
    }
    (min, max)
}

/// The lowest and highest Q a capability curve gives at any P.
fn curve_envelope(ds: &CimDataset, curve: &str) -> Option<(f64, f64)> {
    by_type(ds, "CurveData")
        .iter()
        .filter_map(|mrid| super::get(ds, mrid, "CurveData"))
        .filter(|point| point.get_ref("CurveData.Curve") == Some(curve))
        .filter_map(|point| {
            Some((
                point.get_f64("CurveData.y1value")?,
                point.get_f64("CurveData.y2value")?,
            ))
        })
        .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
}

/// Whether the SSH has `element` hold a voltage.
fn regulates_voltage(ds: &CimDataset, element: &Element) -> bool {
    element.get_bool("RegulatingCondEq.controlEnabled") == Some(true)
        && element
            .get_ref("RegulatingCondEq.RegulatingControl")
            .and_then(|rc| super::get(ds, rc, "RegulatingControl"))
            .is_some_and(|rc| {
                rc.get_bool("RegulatingControl.enabled") == Some(true)
                    && rc
                        .get_ref("RegulatingControl.mode")
                        .is_some_and(|m| m.ends_with(".voltage"))
            })
}

/// Each equipment's terminals in `sequenceNumber` order.
fn equipment_terminals(ds: &CimDataset) -> HashMap<&str, Vec<&str>> {
    let mut by_equipment: HashMap<&str, Vec<(i64, &str)>> = HashMap::new();
    for mrid in by_type(ds, "Terminal") {
        if let Some(t) = super::get(ds, mrid, "Terminal")
            && let Some(equipment) = t.get_ref("Terminal.ConductingEquipment")
        {
            by_equipment
                .entry(equipment)
                .or_default()
                .push((t.get_i64("ACDCTerminal.sequenceNumber").unwrap_or(1), mrid));
        }
    }
    by_equipment
        .into_iter()
        .map(|(equipment, mut terminals)| {
            terminals.sort();
            (equipment, terminals.into_iter().map(|(_, t)| t).collect())
        })
        .collect()
}

/// The tightest bounds found for one bus, kV.
#[derive(Clone, Copy, Default)]
struct Bounds {
    low: Option<f64>,
    high: Option<f64>,
}

impl Bounds {
    fn tighten(&mut self, low: Option<f64>, high: Option<f64>) {
        // A limit of 0 is no limit: exports write it for one they don't have.
        if let Some(low) = low.filter(|v| *v > 0.0) {
            self.low = Some(self.low.map_or(low, |l| l.max(low)));
        }
        if let Some(high) = high.filter(|v| *v > 0.0) {
            self.high = Some(self.high.map_or(high, |h| h.min(high)));
        }
    }
}

/// Per kept bus, its lowest and highest voltage, per unit: a side from the `VoltageLimit`s on its
/// terminals, else from its nodes' `VoltageLevel`s, else the default.
fn voltage_limits(
    ds: &CimDataset,
    net: &CgmesNetwork,
    kept: &[usize],
    opts: &CgmesOpfOptions,
    report: &mut OpfImportReport,
) -> (Vec<f64>, Vec<f64>) {
    let n = net.buses.len();

    let mut limits = vec![Bounds::default(); n];
    let terminals_of = equipment_terminals(ds);
    for mrid in by_type(ds, "VoltageLimit") {
        let Some(limit) = super::get(ds, mrid, "VoltageLimit") else {
            continue;
        };
        let Some(value) = limit
            .get_f64("VoltageLimit.value")
            .or(limit.get_f64("VoltageLimit.normalValue"))
        else {
            continue;
        };
        let Some(set) = limit
            .get_ref("OperationalLimit.OperationalLimitSet")
            .and_then(|s| super::get(ds, s, "OperationalLimitSet"))
        else {
            continue;
        };
        let Some(kind) = limit
            .get_ref("OperationalLimit.OperationalLimitType")
            .and_then(|t| super::get(ds, t, "OperationalLimitType"))
        else {
            continue;
        };
        let last = |attr: &str| kind.get_ref(attr).and_then(|v| v.rsplit('.').next());
        // Warnings and alarms are no limits.
        let (low, high) = match (
            last("OperationalLimitType.kind"),
            last("OperationalLimitType.direction"),
        ) {
            (Some("lowVoltage"), _) => (Some(value), None),
            (Some("highVoltage"), _) => (None, Some(value)),
            (Some("operationalVoltageLimit") | None, Some("low")) => (Some(value), None),
            (Some("operationalVoltageLimit") | None, Some("high")) => (None, Some(value)),
            _ => continue,
        };
        let terminals = match set.get_ref("OperationalLimitSet.Terminal") {
            Some(t) => vec![t],
            None => set
                .get_ref("OperationalLimitSet.Equipment")
                .and_then(|e| terminals_of.get(e))
                .cloned()
                .unwrap_or_default(),
        };
        for t in terminals {
            if let Some(&bus) = net.terminal_bus.get(t) {
                limits[bus].tighten(low, high);
            }
        }
    }

    // A bus's levels: of its topological nodes, and of its terminals' connectivity nodes.
    let mut levels = vec![Bounds::default(); n];
    let mut level = |bus: usize, container: Option<&str>| {
        let Some(vl) = container.and_then(|c| {
            super::get(ds, c, "VoltageLevel").or_else(|| {
                super::get(
                    ds,
                    super::get(ds, c, "Bay")?.get_ref("Bay.VoltageLevel")?,
                    "VoltageLevel",
                )
            })
        }) else {
            return;
        };
        levels[bus].tighten(
            vl.get_f64("VoltageLevel.lowVoltageLimit"),
            vl.get_f64("VoltageLevel.highVoltageLimit"),
        );
    };
    for (node, &bus) in &net.node_bus {
        let tn = super::get(ds, node, "TopologicalNode");
        level(
            bus,
            tn.and_then(|tn| tn.get_ref("TopologicalNode.ConnectivityNodeContainer")),
        );
    }
    for (terminal, &bus) in &net.terminal_bus {
        let cn = super::get(ds, terminal, "Terminal")
            .and_then(|t| t.get_ref("Terminal.ConnectivityNode"))
            .and_then(|cn| super::get(ds, cn, "ConnectivityNode"));
        level(
            bus,
            cn.and_then(|cn| cn.get_ref("ConnectivityNode.ConnectivityNodeContainer")),
        );
    }

    let named: HashSet<usize> = net
        .node_bus
        .values()
        .chain(net.terminal_bus.values())
        .copied()
        .collect();
    let (mut v_min, mut v_max) = (Vec::new(), Vec::new());
    for &i in kept {
        // A three-winding transformer's star point is no place to hold a voltage.
        if !named.contains(&i) {
            v_min.push(0.5);
            v_max.push(1.5);
            continue;
        }
        let base_kv = base_volts(net, i) / 1e3;
        let low = limits[i].low.or(levels[i].low).map(|v| v / base_kv);
        let high = limits[i].high.or(levels[i].high).map(|v| v / base_kv);
        let mut range = (
            low.unwrap_or(opts.default_v_min),
            high.unwrap_or(opts.default_v_max),
        );
        if low.is_none() || high.is_none() {
            report.default_voltage_limits += 1;
        }
        if range.0 > range.1 {
            report.assumed.push(OpfNote {
                mrid: net.bus_ids[i].clone(),
                note: format!(
                    "its lowest voltage, {:.4} p.u., is above its highest, {:.4}: the default \
                     limits",
                    range.0, range.1
                ),
            });
            range = (opts.default_v_min, opts.default_v_max);
        }
        v_min.push(range.0);
        v_max.push(range.1);
    }
    (v_min, v_max)
}
