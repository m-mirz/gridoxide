//! Solving the network, and reading the results by the model's ids.

use num_complex::Complex;

use super::super::{
    ConverterFlow, Flow, Island, Kind, Model, ModelError, Note, PowerFlow, RemoteVoltage, Table,
    TapResult, Voltage,
};
use super::{BalancedNetwork, Solved, capability, dispatched, ends_of};
use crate::network::branch_flow::{Terminal, branch_params, bus_voltages, terminal_flow};
use crate::network::{
    Bus, BusType, Transformer, YBusSparse, admittance_matrix, effective_injection,
    power_injections, without_supply,
};
use crate::powerflow::outerloop::AreaInterchange;
use crate::powerflow::solver::{IslandStatus, PersistentSolver};
use crate::powerflow::{
    OuterLoopOutcome, PowerFlowMethod, PowerFlowOptions, PowerFlowReport, initialize_newton,
    newton_with_loops, run_power_flow,
};

impl BalancedNetwork {
    /// [`solve`](Self::solve) with the network's admittance matrix and a solver that may have
    /// solved it before, or one with the same pattern.
    pub(in crate::model) fn solve_on(
        &self,
        model: &Model,
        ybus: &YBusSparse,
        solver: &mut PersistentSolver,
        options: PowerFlowOptions,
    ) -> Result<Solved, ModelError> {
        let report = self.run(ybus, solver, options);
        Ok(Solved {
            flow: self.read(model, ybus, &report)?,
            transformers: (left_by_changers(&report).unwrap_or(&self.transformers)).to_vec(),
            buses: report.buses,
        })
    }

    /// What a [`run`](Self::run) of the network with this admittance matrix found, by the ids of the
    /// model.
    pub(in crate::model) fn read(
        &self,
        model: &Model,
        ybus: &YBusSparse,
        report: &PowerFlowReport,
    ) -> Result<PowerFlow<f64>, ModelError> {
        let buses = &report.buses;
        let supplied = supplied(report);
        let voltages = self.voltages(model, report);

        let outer = report.outer.as_ref();
        // Where tap changers moved, the flows are those of the network as they left it.
        let moved = left_by_changers(report);
        let transformers = moved.unwrap_or(&self.transformers);
        let restamped = moved.map(|transformers| {
            admittance_matrix(self.buses.len(), &self.lines, transformers, &self.shunts)
        });
        let ybus = restamped.as_ref().unwrap_or(ybus);
        let taps = self.tap_results(model, outer);
        let remote = self.remote_results(model, outer);

        let base = model.base_mva;
        let params = branch_params(&self.lines, transformers);
        let v = bus_voltages(buses);
        let flow = |end: Option<(usize, Terminal)>| {
            let (p, q) = end.map_or((0.0, 0.0), |(k, t)| terminal_flow(&params[k], t, &v));
            Flow {
                p: p * base,
                q: q * base,
            }
        };

        let (rest, extra) = self.balancing(model, buses, ybus, outer)?;
        let (external_grids, by_grid) = self.external_grid_flows(model, &rest, flow)?;
        let mut notes = self.notes.clone();
        let (generators, converters) =
            self.outputs(model, buses, &supplied, &by_grid, &rest, &extra, &mut notes)?;
        note_generators_past_limits(model, &generators, &extra, &mut notes);
        let areas = self.area_exports(model, buses, transformers, outer, &mut notes);
        if let Some(loops) = outer.and_then(|o| o.report.as_ref())
            && loops.budget_exhausted
        {
            notes.push(Note::about(
                Kind::ControlsNotSettled,
                format!(
                    "the controls were not settled after {} more solves: reactive limits, tap \
                     positions and the sharing of the imbalance may not hold",
                    loops.total_iterations
                ),
            ));
        }
        for (id, _) in converters.iter().filter(|(_, c)| c.p != 0.0) {
            if !voltages.contains(&model.converters.get(id).expect("its id").node) {
                notes.push(Note::on(
                    Kind::ConverterUnsupplied,
                    id.to_string(),
                    format!(
                        "converter \"{id}\" is at a node without supply, and its DC side is \
                         solved as if it had one"
                    ),
                ));
            }
        }

        let shift = (outer.and_then(|o| o.slack.as_ref()))
            .map(|s| &s.shift[..])
            .filter(|s| s.len() == buses.len());
        let behind =
            (self.grid_branch.iter().flatten()).map(|&b| (self.lines[b].from, self.lines[b].to));
        let islands = Island::read(model, &self.topology, &report.islands, base, shift, behind);
        let q_limited = self.q_limited(model, outer);

        Ok(PowerFlow {
            converged: report.converged(),
            iterations: report.iterations(),
            voltages,
            lines: ends_of(&model.lines, &self.line_ends, flow),
            transformers: ends_of(&model.transformers, &self.transformer_ends, flow),
            transformers3: ends_of(&model.transformers3, &self.transformer3_ends, flow),
            generators,
            external_grids,
            converters,
            dc_voltages: self.dc.voltages(model),
            dc_lines: self.dc.currents(model),
            areas,
            taps,
            remote,
            islands,
            q_limited,
            notes,
        })
    }

    /// Runs the power flow from the network's buses, with those without supply left out.
    pub(in crate::model) fn run(
        &self,
        ybus: &YBusSparse,
        solver: &mut PersistentSolver,
        mut options: PowerFlowOptions,
    ) -> PowerFlowReport {
        options.control_remote_voltage |= self.machines.iter().any(|m| m.at_bus != m.controls_bus);
        let mut start = self.buses.clone();
        without_supply(&mut start, ybus);
        let network = self.view();
        if options.method != PowerFlowMethod::NewtonRaphson {
            return run_power_flow(start, network, options);
        }
        initialize_newton(&mut start, network, ybus, options.init, options.dc);
        let run = |solver: &mut PersistentSolver, start| {
            newton_with_loops(solver, start, network, ybus, options.clone())
        };
        let reused = solver.is_analyzed();
        let mut report = run(solver, start.clone());
        // A kept factorization has the pivots of other values. Whether there is a solution must
        // not depend on them.
        if reused && !report.settled() {
            solver.reset();
            report = run(solver, start);
        }
        if options.control_taps {
            // The solver has the admittances of the positions found.
            solver.invalidate_admittances();
        }
        report
    }

    /// The voltage of each node at a bus with supply.
    pub(in crate::model) fn voltages(
        &self,
        model: &Model,
        report: &PowerFlowReport,
    ) -> Table<Voltage<f64>> {
        let (buses, supplied) = (&report.buses, supplied(report));
        Table::per(&model.nodes, |(node_at, node)| {
            let at = self.topology.bus_of_node[node_at].filter(|&at| supplied[at])?;
            Some(Voltage {
                pu: buses[at].voltage_mag * (self.topology.kv[at] / node.kv),
                kv: buses[at].voltage_mag * self.topology.kv[at],
                angle: buses[at].voltage_ang.to_degrees(),
            })
        })
    }

    /// Where the tap changers that the outer loops moved went, by transformer.
    fn tap_results(&self, model: &Model, outer: Option<&OuterLoopOutcome>) -> Vec<TapResult> {
        let mut controllers: Vec<_> = outer.into_iter().flat_map(|o| &o.taps).collect();
        controllers.sort_by_key(|c| c.transformer);
        (controllers.into_iter())
            .map(|c| {
                let (id, tap) = self.leg_of[c.transformer].changer(model);
                TapResult {
                    transformer: id.to_string(),
                    winding: tap.map_or(0, |t| t.winding),
                    before: c.initial_position,
                    position: c.final_position,
                    outcome: c.outcome,
                }
            })
            .collect()
    }

    /// The nodes of the buses that the outer loop switched from holding their voltage to holding a
    /// reactive limit, in the order it did, each once.
    fn q_limited(&self, model: &Model, outer: Option<&OuterLoopOutcome>) -> Vec<String> {
        let mut seen = vec![false; self.buses.len()];
        let mut nodes = Vec::new();
        for &bus in outer.into_iter().flat_map(|o| &o.q_limit_switches) {
            if std::mem::replace(&mut seen[bus], true) {
                continue;
            }
            let at = model.nodes.ids().iter().zip(&self.topology.bus_of_node);
            nodes.extend((at.filter(|(_, at)| **at == Some(bus))).map(|(id, _)| id.clone()));
        }
        nodes
    }

    /// What the machines that hold the voltage of another node reached, by id.
    fn remote_results(
        &self,
        model: &Model,
        outer: Option<&OuterLoopOutcome>,
    ) -> Vec<RemoteVoltage> {
        let kv = &self.topology.kv;
        (outer.into_iter().flat_map(|o| &o.remote))
            .map(|r| {
                let held = (model.generators.get(&r.machine))
                    .map(|g| g.voltage_node.as_ref().unwrap_or(&g.node))
                    .or_else(|| {
                        (model.converters.get(&r.machine))
                            .map(|c| c.voltage_node.as_ref().unwrap_or(&c.node))
                    });
                RemoteVoltage {
                    machine: r.machine.clone(),
                    node: held.cloned().unwrap_or_default(),
                    target: r.target * kv[r.controlled_bus],
                    reached: r.reached * kv[r.controlled_bus],
                    setpoint: r.setpoint * kv[r.controller_bus],
                    moves: r.moves,
                    outcome: r.outcome,
                }
            })
            .collect()
    }

    /// What the solve found the buses to feed in beyond what the model says they do, in MVA: the
    /// output of whatever balances the bus. With it, what each generator feeds in beyond its
    /// set-point where an outer loop shared out the balance, per unit.
    fn balancing(
        &self,
        model: &Model,
        buses: &[Bus],
        ybus: &YBusSparse,
        outer: Option<&OuterLoopOutcome>,
    ) -> Result<(Vec<Complex<f64>>, Vec<f64>), ModelError> {
        let (p, q) = power_injections(buses, ybus);
        let outer_shift = outer.and_then(|o| match (&o.area, &o.slack) {
            (Some(area), _) => Some(&area.shift),
            (_, slack) => slack.as_ref().map(|s| &s.shift),
        });
        let moved_by = outer_shift.filter(|s| s.len() == buses.len());
        let mut left = moved_by.cloned().unwrap_or(vec![0.0; buses.len()]);
        let by_area = outer.is_some_and(|o| o.area.is_some());
        let extra = self.shared(model, &mut left, |g| match by_area {
            true if dispatched(g) => g.p.total(),
            true => 0.0,
            false => capability(g),
        })?;
        let rest = (self.buses.iter().enumerate())
            .map(|(i, stated)| {
                let stated = Bus {
                    voltage_mag: buses[i].voltage_mag,
                    ..stated.clone()
                };
                let (p_stated, q_stated) = effective_injection(&stated);
                let shared = moved_by.map_or(0.0, |s| s[i]) - left[i];
                Complex::new(p[i] - p_stated - shared, q[i] - q_stated) * model.base_mva
            })
            .collect();
        Ok((rest, extra))
    }

    /// What each external grid in service feeds in, and by bus whether one without an impedance
    /// holds it.
    fn external_grid_flows(
        &self,
        model: &Model,
        rest: &[Complex<f64>],
        flow: impl Fn(Option<(usize, Terminal)>) -> Flow<f64>,
    ) -> Result<(Table<Flow<f64>>, Vec<bool>), ModelError> {
        let mut external_grids = Table::default();
        let mut by_grid = vec![false; rest.len()];
        for (k, (id, grid)) in model.external_grids.iter().enumerate() {
            let at = self.topology.bus(model, "external grid", id, &grid.node)?;
            let Some(at) = at.filter(|_| grid.in_service) else {
                continue;
            };
            let feeds = match self.grid_branch[k] {
                Some(branch) => {
                    let into = flow(Some((branch, Terminal::To)));
                    Flow {
                        p: -into.p,
                        q: -into.q,
                    }
                }
                None => {
                    by_grid[at] = true;
                    Flow {
                        p: rest[at].re,
                        q: rest[at].im,
                    }
                }
            };
            external_grids.insert(id, feeds);
        }
        Ok((external_grids, by_grid))
    }

    /// What each area exports, in MW, with notes on those that the outer loop could not hold.
    fn area_exports(
        &self,
        model: &Model,
        buses: &[Bus],
        transformers: &[Transformer],
        outer: Option<&OuterLoopOutcome>,
        notes: &mut Vec<Note>,
    ) -> Table<f64> {
        let base = model.base_mva;
        let mut areas = Table::default();
        let ac_export = AreaInterchange::measure(
            buses,
            &self.lines,
            transformers,
            &self.area_of_bus,
            model.areas.len(),
        );
        for ((id, ac), dc) in model.areas.ids().iter().zip(ac_export).zip(&self.dc_export) {
            areas.insert(id, (ac + dc) * base);
        }
        let Some(report) = outer.and_then(|o| o.area.as_ref()) else {
            return areas;
        };
        for &(area, _) in &report.unbalanced {
            notes.push(match model.areas.ids().get(area) {
                Some(id) => Note::on(
                    Kind::ExportNotHeld,
                    id.clone(),
                    format!(
                        "area \"{id}\" does not hold its export: no generator in it has an output \
                         to change"
                    ),
                ),
                None => Note::about(
                    Kind::ReferenceInNoArea,
                    "the angle reference is in no area, and takes up what the areas leave",
                ),
            });
        }
        if !report.converged {
            notes.push(Note::about(
                Kind::ExportNotHeld,
                format!(
                    "the areas do not reach their exports in {} passes",
                    report.outer_iterations
                ),
            ));
        }
        for &k in &report.dependent {
            let id = &model.areas.ids()[k];
            let area = model.areas.get(id).expect("its id");
            let Some(scheduled) = area.export else {
                continue;
            };
            notes.push(Note::on(
                Kind::AreaFollows,
                id.clone(),
                format!(
                    "area \"{id}\" has the angle reference, so its export follows from the \
                     others' and the losses: {:.1} MW, where {scheduled} MW are scheduled",
                    areas.get(id).expect("just inserted")
                ),
            ));
        }
        areas
    }

    /// What each generator in service feeds in, and each converter draws. Those that hold a voltage
    /// share their bus's reactive power by their ranges, and the first generator at the reference
    /// takes up the active power that balances the grid: MATPOWER's rules. A note names each
    /// generator that this leaves past a reactive limit.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn outputs(
        &self,
        model: &Model,
        buses: &[Bus],
        supplied: &[bool],
        by_grid: &[bool],
        rest: &[Complex<f64>],
        extra: &[f64],
        notes: &mut Vec<Note>,
    ) -> Result<(Table<Flow<f64>>, Table<ConverterFlow<f64>>), ModelError> {
        let base = model.base_mva;
        let mut output = Table::default();
        let mut converters = self.dc.flows(model, |p| p);
        // Generators come first, so one is the first of a group if the group has any.
        struct Holding {
            id: String,
            converter: bool,
            q: f64,
            low: f64,
            high: f64,
        }
        let mut holding: Vec<Vec<Holding>> = (0..buses.len()).map(|_| Vec::new()).collect();
        for ((id, g), extra) in model.generators.iter().zip(extra) {
            let at = self.topology.bus(model, "generator", id, &g.node)?;
            let Some(at) = at.filter(|&at| g.in_service && supplied[at]) else {
                continue;
            };
            let follows = g.kind.follows(buses[at].voltage_mag);
            let own = Flow {
                p: g.p.total() * follows + extra * base,
                q: g.q.total() * follows,
            };
            if g.voltage.is_some() && !by_grid[at] {
                let (low, high) = (
                    g.q_min.unwrap_or(f64::NEG_INFINITY),
                    g.q_max.unwrap_or(f64::INFINITY),
                );
                holding[at].push(Holding {
                    id: id.to_string(),
                    converter: false,
                    q: own.q,
                    low,
                    high,
                });
            }
            output.insert(id, own);
        }
        for ((id, c), point) in model.converters.iter().zip(&self.dc.converters) {
            let at = self.topology.bus(model, "converter", id, &c.node)?;
            let (Some(at), Some(point)) = (at.filter(|&at| supplied[at]), point) else {
                continue;
            };
            if c.voltage.is_some() && point.runs && !by_grid[at] {
                holding[at].push(Holding {
                    id: id.to_string(),
                    converter: true,
                    q: -point.q,
                    low: c.q_max.map_or(f64::NEG_INFINITY, |q| -q),
                    high: c.q_min.map_or(f64::INFINITY, |q| -q),
                });
            }
        }
        for (at, group) in holding.iter().enumerate() {
            let Some(first) = group.first() else {
                continue;
            };
            if self.buses[at].bus_type == BusType::Slack && !first.converter {
                output.get_mut(&first.id).expect("just inserted").p += rest[at].re;
            }
            let total = group.iter().map(|g| g.q).sum::<f64>() + rest[at].im;
            let lowest: f64 = group.iter().map(|g| g.low).sum();
            let range: f64 = group.iter().map(|g| g.high - g.low).sum();
            let by_range = range.is_finite() && range > 1e-9 * base;
            // By range, each machine is as far into its own range as the bus is into theirs
            // together, so one is past a limit only where all are.
            for g in group {
                let q = if by_range {
                    g.low + (total - lowest) * (g.high - g.low) / range
                } else {
                    total / group.len() as f64
                };
                // Beyond by more than the tolerance it was found to.
                let past = [(g.high, q - g.high), (g.low, g.low - q)]
                    .into_iter()
                    .find(|(_, by)| *by > 1e-3);
                if let (Some((limit, _)), false) = (past, g.converter) {
                    notes.push(Note::on(
                        Kind::PastReactiveLimit,
                        g.id.clone(),
                        format!(
                            "generator \"{}\" feeds in {q:.1} MVAr to hold its voltage, past its \
                             limit of {limit} MVAr",
                            g.id
                        ),
                    ));
                }
                if g.converter {
                    converters.get_mut(&g.id).expect("it is in service").q = -q;
                } else {
                    output.get_mut(&g.id).expect("just inserted").q = q;
                }
            }
        }
        Ok((output, converters))
    }
}

/// The transformers where tap changers moved.
fn left_by_changers(report: &PowerFlowReport) -> Option<&Vec<Transformer>> {
    (report.outer.as_ref())
        .map(|o| &o.transformers)
        .filter(|t| !t.is_empty())
}

/// By bus, whether it is in an island with supply.
fn supplied(report: &PowerFlowReport) -> Vec<bool> {
    let mut supplied = vec![true; report.buses.len()];
    for island in &report.islands {
        if island.status == IslandStatus::NoReferenceBus {
            for &i in &island.bus_indices {
                supplied[i] = false;
            }
        }
    }
    supplied
}

/// Notes the generators that feed in past a limit of their active power to balance the grid.
fn note_generators_past_limits(
    model: &Model,
    generators: &Table<Flow<f64>>,
    extra: &[f64],
    notes: &mut Vec<Note>,
) {
    for ((id, g), extra) in model.generators.iter().zip(extra) {
        let Some(p) = generators.get(id).map(|f| f.p).filter(|_| *extra != 0.0) else {
            continue;
        };
        // Beyond by more than the tolerance it was found to.
        let beyond =
            |limit: Option<f64>, sign: f64| limit.filter(|limit| sign * (p - limit) > 1e-3);
        if let Some(limit) = beyond(g.p_max, 1.0).or(beyond(g.p_min, -1.0)) {
            notes.push(Note::on(
                Kind::PastActiveLimit,
                id.to_string(),
                format!(
                    "generator \"{id}\" feeds in {p:.1} MW to balance the grid, past its limit of \
                     {limit} MW"
                ),
            ));
        }
    }
}
