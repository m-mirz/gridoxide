//! The DC side of a model: its nodes, lines and converters as one circuit.
//!
//! What every converter does on the DC side follows from what it is set to hold, none of which
//! depends on the AC voltages. So the DC grids are solved first, and each converter is then a known
//! power at its AC node.
//!
//! The unknowns are the voltage of each node and the current of each line and converter, with one
//! equation each: the currents at a node add up to zero, a line's voltage is its resistance times
//! its current, and a converter holds what it is set to. The lines' currents are unknowns of their
//! own so that one without resistance, a closed switch, needs no exception.
//!
//! A converter has a node at each of its DC sides, so the return path is part of the circuit: a
//! metallic return that carries the current of two poles drops the voltage of both.

use gridoxide_sparse::sparse::solve_dense;

use super::{Converter, ConverterControl, ConverterFlow, Kind, Model, ModelError, Note, Table};
use crate::network::topology::UnionFind;

/// A converter's state.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DcPoint {
    /// What it draws from its AC node, MW.
    pub p: f64,
    /// Likewise, MVAr, unless it holds an AC voltage.
    pub q: f64,
    /// The voltage between its DC nodes, kV.
    pub kv: f64,
    /// A, positive where it feeds the DC side.
    pub current: f64,
    /// MW.
    pub loss: f64,
    /// Whether it works at all: not where no converter holds the voltage on its DC side.
    pub runs: bool,
}

/// The solved DC side, each by the place in the model's table.
#[derive(Clone, Debug, Default)]
pub struct DcGrid {
    /// The voltage to earth, kV; `None` where nothing holds it.
    pub nodes: Vec<Option<f64>>,
    /// The current from `from` to `to`, A.
    pub lines: Vec<f64>,
    /// `None` for one out of service.
    pub converters: Vec<Option<DcPoint>>,
    /// Which converters the DC lines join: the same number for those of one DC grid.
    pub links: Vec<usize>,
    pub notes: Vec<Note>,
}

/// A converter in service, with its DC nodes by place, the current in kA.
struct Unit<'a> {
    place: usize,
    id: &'a str,
    of: &'a Converter,
    nodes: [usize; 2],
}

impl Unit<'_> {
    fn holds_voltage(&self) -> bool {
        matches!(self.of.control, ConverterControl::DcVoltage { .. })
    }

    fn loss(&self, ka: f64) -> f64 {
        self.of.loss_idle + self.of.loss_linear * ka.abs() + self.of.loss_quadratic * ka * ka
    }
}

struct Circuit<'a> {
    /// By node, in siemens; infinite where it is earth itself.
    earth: Vec<f64>,
    lines: Vec<([usize; 2], f64)>,
    units: Vec<Unit<'a>>,
}

/// Node voltages in kV to the earth, then the currents of the lines and the converters, kA.
type State = Vec<f64>;

impl Circuit<'_> {
    /// The pieces of the circuit, through earth too, which is the last element. Converters that
    /// hold no voltage do not count: without one that does, none of them can run.
    fn pieces(&self) -> UnionFind {
        let n = self.earth.len();
        let mut pieces = UnionFind::new(n + 1);
        for (node, &g) in self.earth.iter().enumerate() {
            if g > 0.0 {
                pieces.union(node, n);
            }
        }
        let held = self.units.iter().filter(|u| u.holds_voltage());
        for [a, b] in (self.lines.iter().map(|(ends, _)| *ends)).chain(held.map(|u| u.nodes)) {
            pieces.union(a, b);
        }
        pieces
    }

    /// One Newton step's equations at `x`: the Jacobian and the residual. A converter that is not
    /// in `running` has no current.
    fn equations(&self, x: &State, running: &[bool], datum: &[bool]) -> (Vec<Vec<f64>>, Vec<f64>) {
        let (n, m) = (self.earth.len(), self.lines.len());
        let size = x.len();
        let (mut jacobian, mut residual) = (vec![vec![0.0; size]; size], vec![0.0; size]);
        for (node, &g) in self.earth.iter().enumerate() {
            if g.is_finite() {
                jacobian[node][node] = g;
                residual[node] = g * x[node];
            }
        }
        for (k, &([a, b], r)) in self.lines.iter().enumerate() {
            let k = n + k;
            for (node, sign) in [(a, 1.0), (b, -1.0)] {
                jacobian[node][k] += sign;
                residual[node] += sign * x[k];
                jacobian[k][node] += sign;
            }
            jacobian[k][k] = -r;
            residual[k] = x[a] - x[b] - r * x[k];
        }
        for (k, (unit, &runs)) in self.units.iter().zip(running).enumerate() {
            let k = n + m + k;
            let [plus, minus] = unit.nodes;
            let (ka, kv) = (x[k], x[plus] - x[minus]);
            for (node, sign) in [(plus, -1.0), (minus, 1.0)] {
                jacobian[node][k] += sign;
                residual[node] += sign * ka;
            }
            let (by_kv, by_ka, rest) = match unit.of.control {
                _ if !runs => (0.0, 1.0, ka),
                ConverterControl::DcVoltage { target } => (1.0, 0.0, kv - target),
                ConverterControl::DcCurrent { target } => (0.0, 1.0, ka - target / 1e3),
                ConverterControl::Power { target } => (
                    ka,
                    kv + unit.of.loss_linear * ka.signum() + 2.0 * unit.of.loss_quadratic * ka,
                    kv * ka + unit.loss(ka) - target,
                ),
            };
            jacobian[k][plus] += by_kv;
            jacobian[k][minus] -= by_kv;
            jacobian[k][k] += by_ka;
            residual[k] = rest;
        }
        // Where the voltage of a node is given, its current balance says nothing: earth takes what
        // is left, and in a piece without earth the balances of the other nodes imply it.
        for (node, &given) in datum.iter().enumerate() {
            if given {
                jacobian[node].fill(0.0);
                jacobian[node][node] = 1.0;
                residual[node] = x[node];
            }
        }
        (jacobian, residual)
    }

    fn solve(&self, mut x: State, running: &[bool], datum: &[bool]) -> Option<State> {
        /// kV, kA and MW alike: a watt in a megawatt.
        const TOLERANCE: f64 = 1e-9;
        for _ in 0..50 {
            let (jacobian, residual) = self.equations(&x, running, datum);
            let step = solve_dense(jacobian, residual)?;
            let largest = step.iter().fold(0.0, |a: f64, s| a.max(s.abs()));
            for (x, step) in x.iter_mut().zip(step) {
                *x -= step;
            }
            if !largest.is_finite() {
                return None;
            }
            if largest < TOLERANCE {
                return Some(x);
            }
        }
        None
    }
}

impl DcGrid {
    pub fn new(model: &Model) -> Result<Self, ModelError> {
        let n = model.dc_nodes.len();
        if n == 0 && model.converters.is_empty() && model.dc_lines.is_empty() {
            return Ok(Self::default());
        }
        let invalid = |kind: &str, id: &str, what: String| {
            ModelError::Invalid(format!("{kind} \"{id}\": {what}"))
        };
        let at = |kind: &str, id: &str, node: &str| {
            model
                .dc_nodes
                .position(node)
                .ok_or_else(|| invalid(kind, id, format!("there is no DC node \"{node}\"")))
        };

        let mut circuit = Circuit {
            earth: Vec::with_capacity(n),
            lines: Vec::new(),
            units: Vec::new(),
        };
        for (id, node) in model.dc_nodes.iter() {
            circuit.earth.push(match node.ground {
                None => 0.0,
                Some(r) if r >= 0.0 => 1.0 / r,
                Some(r) => {
                    return Err(invalid(
                        "DC node",
                        id,
                        format!("it is earthed through {r} ohm"),
                    ));
                }
            });
        }
        let mut line_places = Vec::new();
        let mut switched = UnionFind::new(n);
        for (place, (id, line)) in model.dc_lines.iter().enumerate() {
            let ends = [at("DC line", id, &line.from)?, at("DC line", id, &line.to)?];
            if !(line.r >= 0.0 && line.r.is_finite()) {
                return Err(invalid(
                    "DC line",
                    id,
                    format!("its resistance is {} ohm", line.r),
                ));
            }
            if !line.in_service {
                continue;
            }
            if line.r == 0.0 {
                // How a current divides over two ways without resistance is open: the first has it.
                if switched.find(ends[0]) == switched.find(ends[1]) {
                    continue;
                }
                switched.union(ends[0], ends[1]);
            }
            line_places.push(place);
            circuit.lines.push((ends, line.r));
        }
        for (place, (id, of)) in model.converters.iter().enumerate() {
            let Some(node) = model.nodes.get(&of.node) else {
                return Err(invalid(
                    "converter",
                    id,
                    format!("there is no node \"{}\"", of.node),
                ));
            };
            let nodes = [
                at("converter", id, &of.dc_nodes[0])?,
                at("converter", id, &of.dc_nodes[1])?,
            ];
            if nodes[0] == nodes[1] {
                return Err(invalid(
                    "converter",
                    id,
                    "both its DC nodes are the same".into(),
                ));
            }
            let (target, possible) = match of.control {
                ConverterControl::DcVoltage { target } => (target, target > 0.0),
                ConverterControl::DcCurrent { target } | ConverterControl::Power { target } => {
                    (target, true)
                }
            };
            if !(possible && target.is_finite()) {
                return Err(invalid("converter", id, format!("it cannot hold {target}")));
            }
            let losses = [of.loss_idle, of.loss_linear, of.loss_quadratic];
            if losses.iter().any(|l| !(*l >= 0.0 && l.is_finite())) {
                return Err(invalid(
                    "converter",
                    id,
                    "its losses are not values from 0 up".into(),
                ));
            }
            if of.in_service && node.in_service {
                circuit.units.push(Unit {
                    place,
                    id,
                    of,
                    nodes,
                });
            }
        }

        // Not through a node that is earth: links that share it exchange nothing there.
        let mut joined = UnionFind::new(n);
        let between = (circuit.lines.iter().map(|(ends, _)| *ends))
            .chain(circuit.units.iter().map(|unit| unit.nodes));
        for [a, b] in between {
            if circuit.earth[a].is_finite() && circuit.earth[b].is_finite() {
                joined.union(a, b);
            }
        }
        let mut links = Vec::with_capacity(model.converters.len());
        for (id, converter) in model.converters.iter() {
            let [a, b] = &converter.dc_nodes;
            let (a, b) = (at("converter", id, a)?, at("converter", id, b)?);
            let pole = if circuit.earth[a].is_finite() { a } else { b };
            links.push(joined.find(pole));
        }

        let mut pieces = circuit.pieces();
        let earth = pieces.find(n);
        let mut has_datum = vec![false; n + 1];
        let mut datum = vec![false; n];
        for node in 0..n {
            let piece = pieces.find(node);
            datum[node] = circuit.earth[node].is_infinite()
                || (piece != earth && !std::mem::replace(&mut has_datum[piece], true));
        }

        let unsolved = || {
            ModelError::Invalid(
                "the DC grid has no solution: its converters hold voltages against each other, or \
                 more power than its lines can carry"
                    .into(),
            )
        };
        // First with no current but what the converters that hold a voltage drive through earth
        // and each other. This gives the others the voltage they start from, and tells which of
        // them have any.
        let size = n + circuit.lines.len() + circuit.units.len();
        let mut running: Vec<bool> = circuit.units.iter().map(Unit::holds_voltage).collect();
        let mut x = (circuit.solve(vec![0.0; size], &running, &datum)).ok_or_else(unsolved)?;
        let first_unit = size - circuit.units.len();
        let mut notes = Vec::new();
        for (k, unit) in circuit.units.iter().enumerate() {
            if running[k] {
                continue;
            }
            let [plus, minus] = unit.nodes;
            let kv = x[plus] - x[minus];
            if pieces.find(plus) != pieces.find(minus) || kv.abs() < 1e-6 {
                notes.push(Note::on(
                    Kind::ConverterIdle,
                    unit.id.to_string(),
                    format!(
                        "converter \"{}\" does not run: none holds the voltage on its DC side",
                        unit.id
                    ),
                ));
                continue;
            }
            running[k] = true;
            if let ConverterControl::Power { target } = unit.of.control {
                // Not from zero: which way its current goes decides the sign of its linear loss.
                x[first_unit + k] = (target - unit.of.loss_idle) / kv;
            }
        }
        let x = circuit.solve(x, &running, &datum).ok_or_else(unsolved)?;

        // A piece without earth was solved from one of its nodes. Only differences mean anything
        // in it, so its poles go to either side of earth alike.
        let mut range = vec![(f64::INFINITY, f64::NEG_INFINITY); n + 1];
        let mut held = vec![false; n + 1];
        for node in 0..n {
            let (low, high) = &mut range[pieces.find(node)];
            (*low, *high) = (low.min(x[node]), high.max(x[node]));
        }
        for unit in circuit.units.iter().filter(|u| u.holds_voltage()) {
            held[pieces.find(unit.nodes[0])] = true;
        }
        let nodes = (0..n)
            .map(|node| {
                let piece = pieces.find(node);
                let middle = if piece == earth {
                    0.0
                } else {
                    (range[piece].0 + range[piece].1) / 2.0
                };
                (held[piece] || piece == earth).then(|| x[node] - middle)
            })
            .collect();
        let mut lines = vec![0.0; model.dc_lines.len()];
        for (k, place) in line_places.into_iter().enumerate() {
            lines[place] = x[n + k] * 1e3;
        }
        let mut converters = vec![None; model.converters.len()];
        for (k, unit) in circuit.units.iter().enumerate() {
            converters[unit.place] = Some(if running[k] {
                let ka = x[first_unit + k];
                let kv = x[unit.nodes[0]] - x[unit.nodes[1]];
                let loss = unit.loss(ka);
                let idle = unit.of.line_commutated && ka.abs() < 1e-9;
                DcPoint {
                    p: kv * ka + loss,
                    q: if idle { 0.0 } else { unit.of.q },
                    kv,
                    current: ka * 1e3,
                    loss,
                    runs: true,
                }
            } else {
                DcPoint::default()
            });
        }
        Ok(Self {
            nodes,
            lines,
            converters,
            links,
            notes,
        })
    }

    pub(super) fn voltages(&self, model: &Model) -> Table<f64> {
        let mut table = Table::default();
        for (id, kv) in model.dc_nodes.ids().iter().zip(&self.nodes) {
            if let Some(kv) = kv {
                table.insert(id, *kv);
            }
        }
        table
    }

    pub(super) fn currents(&self, model: &Model) -> Table<f64> {
        let mut table = Table::default();
        for (id, current) in model.dc_lines.ids().iter().zip(&self.lines) {
            table.insert(id, *current);
        }
        table
    }

    /// What each converter in service does, its AC power as `by_phase` divides the total.
    pub(super) fn flows<T: Clone>(
        &self,
        model: &Model,
        by_phase: impl Fn(f64) -> T,
    ) -> Table<ConverterFlow<T>> {
        let mut table = Table::default();
        for (id, point) in model.converters.ids().iter().zip(&self.converters) {
            if let Some(point) = point {
                table.insert(
                    id,
                    ConverterFlow {
                        p: by_phase(point.p),
                        q: by_phase(point.q),
                        dc_kv: point.kv,
                        dc_current: point.current,
                        loss: point.loss,
                    },
                );
            }
        }
        table
    }
}
