//! Making the network from a model.

use std::collections::{HashMap, HashSet};

use num_complex::Complex;

use super::super::topology::{Branches, Leg, LegOf, PuLine, Topology, grid_impedance};
use super::super::{DcGrid, Kind, Model, ModelError, Note, Switch, TapControl};
use super::{BalancedNetwork, bus, check_power, inject, line};
use crate::network::branch_flow::Terminal;
use crate::network::topology::{UnionFind, switch_admittance};
use crate::network::{
    Bus, BusType, Line, RegulatingMachine, ShuntAdm, TapChanger, Transformer, ZipKind,
};
use crate::powerflow::outerloop::{RegulationMode, TapRegulation};

impl BalancedNetwork {
    pub(super) fn build(
        model: &Model,
        topology: Topology,
        retained: &HashSet<&str>,
        all_taps: bool,
    ) -> Result<Self, ModelError> {
        if let Some(id) = retained.iter().find(|id| !model.switches.contains(id)) {
            return Err(ModelError::Invalid(format!("there is no switch \"{id}\"")));
        }
        let branches = Branches::new(model, &topology, all_taps)?;
        let mut notes = topology.notes.clone();
        let dc = DcGrid::new(model)?;
        notes.extend(dc.notes.iter().cloned());

        let mut buses: Vec<Bus> = topology
            .kv
            .iter()
            .chain(&branches.stars)
            .enumerate()
            .map(|(i, &kv)| bus(i, kv))
            .collect();
        add_loads(model, &topology, &mut buses)?;

        let mut holders = Holders::new(model, &topology)?;
        holders.add_generators(model, &topology, &mut buses, &mut notes)?;
        holders.add_converters(model, &topology, &dc, &mut buses, &mut notes)?;
        holders.hold(&mut buses);
        let unheld = holders.place_references(model, &topology, retained, &mut buses)?;

        let (mut lines, line_ends) = solved_lines(model, &branches.lines);
        let grid_branch = add_external_grids(model, &topology, &mut buses, &mut lines)?;
        holders.take_first_generator_as_reference(model, &topology, &mut buses, &mut notes);
        let machines = holders.into_machines(model, &buses, &mut notes);
        for id in unheld {
            notes.push(Note::on(
                Kind::ReferenceUnheld,
                id.to_string(),
                format!(
                    "node \"{id}\" is an angle reference, but no generator in service holds its \
                     voltage"
                ),
            ));
        }

        let mut windings = Windings::new(model, branches.legs, lines.len());
        let switch_branch =
            add_switch_branches(model, &topology, retained, lines.len(), &mut windings)?;
        let regulation = regulation(model, &topology, &windings, &line_ends, &mut notes)?;
        let shunts = shunts(model, &topology)?;
        let (area_of_bus, dc_export) = areas(
            model,
            &topology,
            &dc,
            buses.len(),
            &windings,
            &lines,
            &grid_branch,
            &mut notes,
        )?;

        let Windings {
            transformers,
            transformer_ends,
            transformer3_ends,
            changers,
            leg_of,
        } = windings;
        start_at_reference(&mut buses, &lines, &transformers);
        Ok(Self {
            buses,
            lines,
            transformers,
            shunts,
            topology,
            line_ends,
            transformer_ends,
            transformer3_ends,
            grid_branch,
            switch_branch,
            machines,
            changers,
            regulation,
            dc,
            area_of_bus,
            dc_export,
            leg_of,
            notes,
        })
    }
}

/// Gives each bus the angle of the reference that supplies it, to start from.
///
/// Newton's method starts from these angles, and the linear solve that improves on them keeps
/// those of the buses with a held voltage. A reference far from zero, as the 98 degrees of
/// PSS/E's IEEE 30-bus case, would be that far from its neighbours, and the solve diverge.
fn start_at_reference(buses: &mut [Bus], lines: &[Line], transformers: &[Transformer]) {
    let references: Vec<(usize, f64)> = (buses.iter())
        .filter(|b| b.bus_type == BusType::Slack)
        .map(|b| (b.idx, b.voltage_ang))
        .collect();
    if references.iter().all(|(_, angle)| *angle == 0.0) {
        return;
    }
    let mut islands = UnionFind::new(buses.len());
    for l in lines {
        islands.union(l.from, l.to);
    }
    for t in transformers {
        if t.from_status != 0 && t.to_status != 0 {
            islands.union(t.from, t.to);
        }
    }
    let mut angle_of = HashMap::new();
    for (at, angle) in references {
        angle_of.entry(islands.find(at)).or_insert(angle);
    }
    for bus in buses.iter_mut().filter(|b| b.bus_type != BusType::Slack) {
        if let Some(angle) = angle_of.get(&islands.find(bus.idx)) {
            bus.voltage_ang = *angle;
        }
    }
}

/// Adds what the loads in service draw to the buses they are at.
fn add_loads(model: &Model, topology: &Topology, buses: &mut [Bus]) -> Result<(), ModelError> {
    let base = model.base_mva;
    for (id, load) in model.loads.iter() {
        let at = topology.bus(model, "load", id, &load.node)?;
        let s = Complex::new(load.p.total(), load.q.total()) / base;
        check_power("load", id, s)?;
        if let Some(at) = at.filter(|_| load.in_service) {
            inject(&mut buses[at], -s, load.kind);
        }
    }
    Ok(())
}

/// What holds a bus's voltage: the set-point in per unit, and the limits of the reactive power of
/// those that hold it.
struct Held {
    voltage: f64,
    q: f64,
    q_min: f64,
    q_max: f64,
    by_generator: bool,
}

/// What holds the voltages of the buses, while the network is made.
struct Holders {
    /// By bus of the topology.
    held: Vec<Option<Held>>,
    machines: Vec<RegulatingMachine>,
    /// The buses whose voltage an external grid without an impedance fixes.
    fixed_by_grid: HashSet<usize>,
    /// By bus, what a generator there that holds the voltage of another one starts with.
    holds_elsewhere: HashMap<usize, f64>,
}

impl Holders {
    fn new(model: &Model, topology: &Topology) -> Result<Self, ModelError> {
        let mut fixed_by_grid = HashSet::new();
        for (id, grid) in model.external_grids.iter() {
            if grid.in_service && grid_impedance(id, grid, model.base_mva)?.is_none() {
                fixed_by_grid.extend(topology.bus(model, "external grid", id, &grid.node)?);
            }
        }
        Ok(Self {
            held: (0..topology.kv.len()).map(|_| None).collect(),
            machines: Vec::new(),
            fixed_by_grid,
            holds_elsewhere: HashMap::new(),
        })
    }

    /// Whether a generator holds the voltage of `bus`. A converter moves the power its DC side
    /// gives it, so it cannot balance the grid.
    fn generates(&self, bus: usize) -> bool {
        (self.held.get(bus)).is_some_and(|h| h.as_ref().is_some_and(|h| h.by_generator))
    }

    /// Adds what the generators in service feed in, and takes on those that hold a voltage.
    fn add_generators(
        &mut self,
        model: &Model,
        topology: &Topology,
        buses: &mut [Bus],
        notes: &mut Vec<Note>,
    ) -> Result<(), ModelError> {
        let base = model.base_mva;
        for (id, g) in model.generators.iter() {
            let at = topology.bus(model, "generator", id, &g.node)?;
            let s = Complex::new(g.p.total(), g.q.total()) / base;
            check_power("generator", id, s)?;
            let Some(at) = at.filter(|_| g.in_service) else {
                continue;
            };
            inject(&mut buses[at], s, g.kind);
            let Some(kv) = g.voltage else { continue };
            if !(kv > 0.0 && kv.is_finite()) {
                return Err(ModelError::Invalid(format!(
                    "generator \"{id}\": it holds {kv} kV"
                )));
            }
            if g.kind != ZipKind::ConstPower {
                return Err(ModelError::Invalid(format!(
                    "generator \"{id}\": it holds a voltage, so its power cannot follow it"
                )));
            }
            let holds = g.voltage_node.as_ref().unwrap_or(&g.node);
            let Some(bus) = topology.bus(model, "generator", id, holds)? else {
                notes.push(Note::new(
                    Kind::StatedReactive,
                    vec![id.to_string(), holds.to_string()],
                    format!(
                        "generator \"{id}\" holds the voltage of node \"{holds}\", which is out \
                         of service: it feeds in its stated reactive power"
                    ),
                ));
                continue;
            };
            if bus != at && self.fixed_by_grid.contains(&at) {
                notes.push(Note::new(
                    Kind::StatedReactive,
                    vec![id.to_string(), holds.to_string()],
                    format!(
                        "generator \"{id}\" is to hold the voltage of node \"{holds}\", but an \
                         external grid fixes that of its own: it feeds in its stated reactive power"
                    ),
                ));
                continue;
            }
            let voltage = kv / topology.kv[bus];
            if bus != at {
                self.holds_elsewhere.entry(at).or_insert(voltage);
            }
            let (q_min, q_max) = (
                g.q_min.map_or(f64::NEG_INFINITY, |q| q / base),
                g.q_max.map_or(f64::INFINITY, |q| q / base),
            );
            self.machines.push(RegulatingMachine {
                id: id.to_string(),
                at_bus: at,
                controls_bus: bus,
                target_pu: voltage,
                q_min,
                q_max,
                q_scheduled: s.im,
                key: None,
            });
            let here = self.held[bus].get_or_insert(Held {
                voltage,
                q: 0.0,
                q_min: 0.0,
                q_max: 0.0,
                by_generator: true,
            });
            if here.voltage != voltage {
                notes.push(Note::new(
                    Kind::VoltageTargets,
                    vec![holds.to_string(), id.to_string()],
                    format!(
                        "generators hold different voltages at node \"{holds}\"; that of \"{id}\" \
                         is taken"
                    ),
                ));
            }
            here.voltage = voltage;
            if bus == at {
                here.q += s.im;
            }
            here.q_min += q_min;
            here.q_max += q_max;
        }
        Ok(())
    }

    /// Adds what the converters in service draw, and takes on those that hold a voltage.
    fn add_converters(
        &mut self,
        model: &Model,
        topology: &Topology,
        dc: &DcGrid,
        buses: &mut [Bus],
        notes: &mut Vec<Note>,
    ) -> Result<(), ModelError> {
        let base = model.base_mva;
        for ((id, c), point) in model.converters.iter().zip(&dc.converters) {
            let at = topology.bus(model, "converter", id, &c.node)?;
            let holds = c.voltage_node.as_ref().unwrap_or(&c.node);
            let bus = topology.bus(model, "converter", id, holds)?;
            let (Some(at), Some(point)) = (at, point) else {
                continue;
            };
            let s = -Complex::new(point.p, point.q) / base;
            check_power("converter", id, s)?;
            inject(&mut buses[at], s, ZipKind::ConstPower);
            let Some(kv) = c.voltage.filter(|_| point.runs) else {
                continue;
            };
            if !(kv > 0.0 && kv.is_finite()) {
                return Err(ModelError::Invalid(format!(
                    "converter \"{id}\": it holds {kv} kV"
                )));
            }
            let Some(bus) = bus else {
                notes.push(Note::new(
                    Kind::StatedReactive,
                    vec![id.to_string(), holds.to_string()],
                    format!(
                        "converter \"{id}\" holds the voltage of node \"{holds}\", which is out \
                         of service: it draws its stated reactive power"
                    ),
                ));
                continue;
            };
            // It draws what a generator feeds in.
            let (q_min, q_max) = (
                c.q_max.map_or(f64::NEG_INFINITY, |q| -q / base),
                c.q_min.map_or(f64::INFINITY, |q| -q / base),
            );
            let voltage = kv / topology.kv[bus];
            let here = self.held[bus].get_or_insert(Held {
                voltage,
                q: 0.0,
                q_min: 0.0,
                q_max: 0.0,
                by_generator: false,
            });
            if here.voltage != voltage {
                notes.push(Note::new(
                    Kind::VoltageTargets,
                    vec![id.to_string(), holds.to_string()],
                    format!(
                        "converter \"{id}\" is to hold another voltage at node \"{holds}\" than \
                         what holds it already, which is kept"
                    ),
                ));
            }
            self.machines.push(RegulatingMachine {
                id: id.to_string(),
                at_bus: at,
                controls_bus: bus,
                target_pu: here.voltage,
                q_min,
                q_max,
                q_scheduled: s.im,
                key: None,
            });
            if bus == at {
                here.q += s.im;
            }
            here.q_min += q_min;
            here.q_max += q_max;
        }
        Ok(())
    }

    /// Makes the buses whose voltage is held PV buses.
    fn hold(&self, buses: &mut [Bus]) {
        for (bus, held) in buses.iter_mut().zip(&self.held) {
            if let Some(held) = held {
                bus.bus_type = BusType::PV;
                bus.voltage_mag = held.voltage;
                bus.q_min = held.q_min;
                bus.q_max = held.q_max;
                // The limits are the machines'; the bus's net injection has the rest in it too.
                bus.limit_net_of(bus.q_spec - held.q);
            }
        }
    }

    /// Makes the buses of the nodes that are angle references slack buses, and returns the nodes
    /// that are one where nothing holds the voltage.
    ///
    /// What holds a reference may be at another node of the same busbar, with a closed switch
    /// between them that stays a branch.
    fn place_references<'m>(
        &self,
        model: &'m Model,
        topology: &Topology,
        retained: &HashSet<&str>,
        buses: &mut [Bus],
    ) -> Result<Vec<&'m str>, ModelError> {
        let mut across = UnionFind::new(topology.kv.len());
        let closed = |(id, s): &(&str, &Switch)| !s.open && retained.contains(id);
        for (id, switch) in model.switches.iter().filter(closed) {
            let from = topology.bus(model, "switch", id, &switch.from)?;
            let to = topology.bus(model, "switch", id, &switch.to)?;
            if let (Some(from), Some(to)) = (from, to) {
                across.union(from, to);
            }
        }
        let mut unheld = Vec::new();
        for ((id, node), at) in model.nodes.iter().zip(&topology.bus_of_node) {
            let (Some(angle), &Some(at)) = (node.reference, at) else {
                continue;
            };
            let holds = |bus: usize| self.generates(bus) || self.holds_elsewhere.contains_key(&bus);
            let busbar = across.find(at);
            let at = match holds(at) {
                true => at,
                false => (0..topology.kv.len())
                    .find(|&bus| holds(bus) && across.find(bus) == busbar)
                    .unwrap_or(at),
            };
            if !self.generates(at) {
                let Some(voltage) = self.holds_elsewhere.get(&at) else {
                    unheld.push(id);
                    continue;
                };
                buses[at].voltage_mag = *voltage;
            }
            buses[at].bus_type = BusType::Slack;
            buses[at].voltage_ang = angle.to_radians();
        }
        Ok(unheld)
    }

    /// Without an angle reference, makes the first bus where a generator holds the voltage one.
    fn take_first_generator_as_reference(
        &self,
        model: &Model,
        topology: &Topology,
        buses: &mut [Bus],
        notes: &mut Vec<Note>,
    ) {
        if !buses.iter().any(|b| b.bus_type == BusType::Slack)
            && let Some(first) = buses
                .iter()
                .position(|b| b.bus_type == BusType::PV && self.generates(b.idx))
        {
            buses[first].bus_type = BusType::Slack;
            let of_node = topology.bus_of_node.iter().position(|b| *b == Some(first));
            let node = &model.nodes.ids()[of_node.expect("a bus has a node")];
            notes.push(Note::on(
                Kind::ReferenceChosen,
                node.clone(),
                format!(
                    "no angle reference holds its voltage; node \"{node}\", the first where a \
                     generator does, is taken"
                ),
            ));
        }
    }

    /// The machines that hold a voltage, without those that are to hold that of an angle reference
    /// from another bus where it has a source of its own: nothing says how they would share the
    /// reactive power it takes.
    fn into_machines(
        self,
        model: &Model,
        buses: &[Bus],
        notes: &mut Vec<Note>,
    ) -> Vec<RegulatingMachine> {
        let mut supplied = self.fixed_by_grid;
        supplied.extend(
            (self.machines.iter())
                .filter(|m| m.at_bus == m.controls_bus)
                .map(|m| m.at_bus),
        );
        let mut machines = self.machines;
        machines.retain(|m| {
            let holds = !supplied.contains(&m.controls_bus)
                || m.at_bus == m.controls_bus
                || buses[m.controls_bus].bus_type != BusType::Slack;
            if !holds {
                let kind = match model.generators.contains(&m.id) {
                    true => "generator",
                    false => "converter",
                };
                notes.push(Note::on(
                    Kind::StatedReactive,
                    m.id.clone(),
                    format!(
                        "{kind} \"{}\" is to hold the voltage of the angle reference from another \
                         bus, but that has a source of its own: it feeds in its stated reactive \
                         power",
                        m.id
                    ),
                ));
            }
            holds
        });
        machines
    }
}

/// The lines as the solvers take them, and where the ends of each of the model's are.
#[allow(clippy::type_complexity)]
fn solved_lines(
    model: &Model,
    lines: &[PuLine],
) -> (Vec<Line>, Vec<[Option<(usize, Terminal)>; 2]>) {
    let (mut solved, mut line_ends) = (Vec::new(), vec![[None; 2]; model.lines.len()]);
    for l in lines {
        let (line, ends) = line(l);
        line_ends[l.line] = ends.map(|end| end.map(|end| (solved.len(), end)));
        solved.push(line);
    }
    (solved, line_ends)
}

/// Makes the bus of each external grid in service a slack bus, or, for one behind an impedance, a
/// bus of its own with a line to its node. Returns that line's index by external grid.
fn add_external_grids(
    model: &Model,
    topology: &Topology,
    buses: &mut Vec<Bus>,
    lines: &mut Vec<Line>,
) -> Result<Vec<Option<usize>>, ModelError> {
    let mut grid_branch = vec![None; model.external_grids.len()];
    let mut ideal = vec![false; topology.kv.len()];
    for (k, (id, grid)) in model.external_grids.iter().enumerate() {
        let at = topology.bus(model, "external grid", id, &grid.node)?;
        let z = grid_impedance(id, grid, model.base_mva)?;
        let Some(at) = at.filter(|_| grid.in_service) else {
            continue;
        };
        let fixed = match z {
            None if std::mem::replace(&mut ideal[at], true) => {
                return Err(ModelError::Invalid(format!(
                    "external grid \"{id}\": another one holds the voltage of its node"
                )));
            }
            None => at,
            Some(z) => {
                let virtual_bus = buses.len();
                buses.push(bus(virtual_bus, topology.kv[at]));
                grid_branch[k] = Some(lines.len());
                lines.push(Line {
                    from: virtual_bus,
                    to: at,
                    r: z.re,
                    x: z.im,
                    b_shunt: 0.0,
                    g_shunt: 0.0,
                });
                virtual_bus
            }
        };
        buses[fixed].bus_type = BusType::Slack;
        buses[fixed].voltage_mag = grid.voltage / topology.kv[at];
        buses[fixed].voltage_ang = grid.angle.to_radians();
    }
    Ok(grid_branch)
}

/// The transformers as the solvers take them, one per winding of a three-winding one, and the
/// switches that stay branches after them.
struct Windings {
    transformers: Vec<Transformer>,
    /// By place in [`Model::transformers`].
    transformer_ends: Vec<[Option<(usize, Terminal)>; 2]>,
    /// By place in [`Model::transformers3`].
    transformer3_ends: Vec<[Option<(usize, Terminal)>; 3]>,
    /// By place in `transformers`.
    changers: Vec<Option<TapChanger>>,
    /// By winding.
    leg_of: Vec<LegOf>,
}

impl Windings {
    /// `first` is the flat branch index of the first, after the lines.
    fn new(model: &Model, legs: Vec<Leg>, first: usize) -> Self {
        let mut windings = Self {
            transformers: Vec::with_capacity(legs.len()),
            transformer_ends: vec![[None; 2]; model.transformers.len()],
            transformer3_ends: vec![[None; 3]; model.transformers3.len()],
            changers: Vec::with_capacity(legs.len()),
            leg_of: Vec::with_capacity(legs.len()),
        };
        for leg in legs {
            windings.leg_of.push(leg.of);
            windings.changers.push(leg.changer);
            let flat = first + windings.transformers.len();
            match leg.of {
                LegOf::Two(k) => {
                    windings.transformer_ends[k] = [
                        leg.ends[0].then_some((flat, Terminal::From)),
                        leg.ends[1].then_some((flat, Terminal::To)),
                    ]
                }
                LegOf::Three(k, w) => {
                    windings.transformer3_ends[k][w] = leg.ends[1].then_some((flat, Terminal::To))
                }
            }
            windings.transformers.push(Transformer {
                from: leg.from,
                to: leg.to,
                from_status: leg.ends[0] as u8,
                to_status: leg.ends[1] as u8,
                y_series: leg.y_series,
                y_shunt: leg.y_shunt,
                tap: leg.tap,
            });
        }
        windings
    }
}

/// Adds the retained switches between two buses as branches after the transformers, and returns the
/// flat branch index of each by place in [`Model::switches`]. `first` is that of the first
/// transformer.
fn add_switch_branches(
    model: &Model,
    topology: &Topology,
    retained: &HashSet<&str>,
    first: usize,
    windings: &mut Windings,
) -> Result<Vec<Option<usize>>, ModelError> {
    let mut switch_branch = vec![None; model.switches.len()];
    for (k, (id, switch)) in model.switches.iter().enumerate() {
        if !retained.contains(id) {
            continue;
        }
        let from = topology.bus(model, "switch", id, &switch.from)?;
        let to = topology.bus(model, "switch", id, &switch.to)?;
        let (Some(from), Some(to)) = (from, to) else {
            continue;
        };
        if from == to {
            continue;
        }
        switch_branch[k] = Some(first + windings.transformers.len());
        windings.changers.push(None);
        windings.transformers.push(Transformer {
            from,
            to,
            from_status: !switch.open as u8,
            to_status: !switch.open as u8,
            y_series: switch_admittance(),
            y_shunt: Complex::new(0.0, 0.0),
            tap: Complex::new(1.0, 0.0),
        });
    }
    Ok(switch_branch)
}

/// What the tap changers that are enabled are to hold.
fn regulation(
    model: &Model,
    topology: &Topology,
    windings: &Windings,
    line_ends: &[[Option<(usize, Terminal)>; 2]],
    notes: &mut Vec<Note>,
) -> Result<Vec<TapRegulation>, ModelError> {
    let base = model.base_mva;
    let mut regulation = Vec::new();
    let changers = windings.leg_of.iter().zip(&windings.changers);
    for (transformer, (of, changer)) in changers.enumerate() {
        let (id, tap) = of.changer(model);
        let control = tap.and_then(|t| t.control.as_ref());
        let (Some(_), Some(control)) = (changer, control.filter(|c| c.enabled())) else {
            continue;
        };
        let (controlled_bus, mode, target, deadband) = match control {
            TapControl::Voltage {
                node,
                target,
                deadband,
                ..
            } => {
                let Some(bus) = topology.bus(model, "transformer", id, node)? else {
                    notes.push(Note::new(
                        Kind::TapStays,
                        vec![id.to_string(), node.to_string()],
                        format!(
                            "transformer \"{id}\" holds the voltage of node \"{node}\", which is \
                             out of service: its tap changer stays at its position"
                        ),
                    ));
                    continue;
                };
                let kv = topology.kv[bus];
                (bus, RegulationMode::Voltage, target / kv, deadband / kv)
            }
            TapControl::ActivePower {
                branch,
                end,
                target,
                deadband,
                ..
            } => {
                let ends = if let Some(k) = model.lines.position(branch) {
                    line_ends[k].as_slice()
                } else if let Some(k) = model.transformers.position(branch) {
                    windings.transformer_ends[k].as_slice()
                } else if let Some(k) = model.transformers3.position(branch) {
                    windings.transformer3_ends[k].as_slice()
                } else {
                    return Err(ModelError::Invalid(format!(
                        "transformer \"{id}\": there is no line or transformer \"{branch}\", \
                         whose power its tap changer holds"
                    )));
                };
                let Some(end) = ends.get(*end) else {
                    return Err(ModelError::Invalid(format!(
                        "transformer \"{id}\": \"{branch}\", whose power its tap changer \
                         holds, has no end {end}, counted from 0"
                    )));
                };
                let Some((branch, terminal)) = *end else {
                    notes.push(Note::new(
                        Kind::TapStays,
                        vec![id.to_string(), branch.to_string()],
                        format!(
                            "transformer \"{id}\" holds the power into \"{branch}\", which is \
                             open there: its tap changer stays at its position"
                        ),
                    ));
                    continue;
                };
                let mode = RegulationMode::ActivePower { branch, terminal };
                (0, mode, target / base, deadband / base)
            }
        };
        let possible = match mode {
            RegulationMode::Voltage => target > 0.0 && target.is_finite(),
            RegulationMode::ActivePower { .. } => target.is_finite(),
        };
        if !(possible && deadband >= 0.0 && deadband.is_finite()) {
            return Err(ModelError::Invalid(format!(
                "transformer \"{id}\": the target or the deadband of its tap changer is not a \
                 value it can hold"
            )));
        }
        regulation.push(TapRegulation {
            transformer,
            controlled_bus,
            mode,
            target,
            deadband,
            enabled: true,
            id: id.to_string(),
        });
    }
    Ok(regulation)
}

/// The shunts in service, in per unit.
fn shunts(model: &Model, topology: &Topology) -> Result<Vec<ShuntAdm>, ModelError> {
    let mut shunts = Vec::with_capacity(model.shunts.len());
    for (id, shunt) in model.shunts.iter() {
        let at = topology.bus(model, "shunt", id, &shunt.node)?;
        if let Some(at) = at.filter(|_| shunt.in_service) {
            let kv = topology.kv[at];
            let y = Complex::new(shunt.g, shunt.b) * (kv * kv / model.base_mva);
            check_power("shunt", id, y)?;
            shunts.push(ShuntAdm { at, y });
        }
    }
    Ok(shunts)
}

/// The area of each of `n_buses` buses, and what each area's converters draw for DC links to
/// elsewhere, per unit.
#[allow(clippy::too_many_arguments)]
fn areas(
    model: &Model,
    topology: &Topology,
    dc: &DcGrid,
    n_buses: usize,
    windings: &Windings,
    lines: &[Line],
    grid_branch: &[Option<usize>],
    notes: &mut Vec<Note>,
) -> Result<(Vec<Option<usize>>, Vec<f64>), ModelError> {
    let mut area_of_bus = vec![None; n_buses];
    for ((id, node), at) in model.nodes.iter().zip(&topology.bus_of_node) {
        let Some(name) = &node.area else { continue };
        let Some(area) = model.areas.position(name) else {
            return Err(ModelError::Invalid(format!(
                "node \"{id}\": there is no area \"{name}\""
            )));
        };
        let &Some(at) = at else { continue };
        let here: &mut Option<usize> = &mut area_of_bus[at];
        if here.is_some_and(|other| other != area) {
            notes.push(Note::on(
                Kind::AreaJoined,
                id.to_string(),
                format!(
                    "node \"{id}\" is joined to one of another area, and counts as of that one"
                ),
            ));
        }
        here.get_or_insert(area);
    }
    // A star point is where its first winding is, and what is behind an external grid's
    // impedance where the grid is: neither is a way out of an area.
    for (t, leg) in windings.transformers.iter().zip(&windings.leg_of) {
        if matches!(leg, LegOf::Three(..)) && area_of_bus[t.from].is_none() {
            area_of_bus[t.from] = area_of_bus[t.to];
        }
    }
    for &branch in grid_branch.iter().flatten() {
        let line = &lines[branch];
        area_of_bus[line.from] = area_of_bus[line.to];
    }
    let mut dc_export = vec![0.0; model.areas.len()];
    if !model.areas.is_empty() {
        let mut ends = Vec::new();
        for (k, (id, c)) in model.converters.iter().enumerate() {
            if let (Some(at), Some(point)) = (
                topology.bus(model, "converter", id, &c.node)?,
                &dc.converters[k],
            ) {
                ends.push((dc.links[k], area_of_bus[at], point.p / model.base_mva));
            }
        }
        for &(link, area, p) in &ends {
            let leaves = ends.iter().any(|e| e.0 == link && e.1 != area);
            if let Some(area) = area.filter(|_| leaves) {
                dc_export[area] += p;
            }
        }
    }
    Ok((area_of_bus, dc_export))
}
