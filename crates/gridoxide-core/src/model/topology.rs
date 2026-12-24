//! Which nodes are one bus, and the branches between buses in per unit: what the balanced and the
//! three-phase network have in common.

use std::collections::HashSet;

use num_complex::Complex;

use super::{Ends, Kind, Model, ModelError, Node, Note, Table, TapChanger, Winding};
use crate::network;
use crate::network::topology::{
    UnionFind, ZERO_IMPEDANCE_THRESHOLD, clamp_branch_impedance, merge_groups,
};

/// The buses of a model: its nodes in service, joined by its closed switches.
#[derive(Clone, Debug)]
pub struct Topology {
    /// The bus of each node, in the order of [`Model::nodes`]. `None` for a node out of service.
    pub bus_of_node: Vec<Option<usize>>,
    /// The base of each bus's per-unit voltage, kV: its nominal one, or that of the buses lines
    /// join it to.
    pub kv: Vec<f64>,
    /// Where nodes joined by lines have different nominal voltages.
    pub notes: Vec<Note>,
}

pub(super) fn invalid(kind: &str, id: &str, what: impl std::fmt::Display) -> ModelError {
    ModelError::Invalid(format!("{kind} \"{id}\": {what}"))
}

fn node_at(nodes: &Table<Node>, kind: &str, id: &str, node: &str) -> Result<usize, ModelError> {
    nodes
        .position(node)
        .ok_or_else(|| invalid(kind, id, format_args!("there is no node \"{node}\"")))
}

impl Topology {
    pub fn new(model: &Model) -> Result<Self, ModelError> {
        Self::retaining(model, &HashSet::new())
    }

    /// As [`new`](Self::new), but the switches with these ids join nothing, open or closed.
    pub fn retaining(model: &Model, retained: &HashSet<&str>) -> Result<Self, ModelError> {
        for (id, node) in model.nodes.iter() {
            if !(node.kv > 0.0 && node.kv.is_finite()) {
                return Err(invalid(
                    "node",
                    id,
                    format_args!("its nominal voltage is {} kV", node.kv),
                ));
            }
        }
        let nodes: Vec<&Node> = model.nodes.iter().map(|(_, n)| n).collect();
        let mut joined = UnionFind::new(nodes.len());
        for (id, switch) in model.switches.iter() {
            let from = node_at(&model.nodes, "switch", id, &switch.from)?;
            let to = node_at(&model.nodes, "switch", id, &switch.to)?;
            if switch.open || !nodes[from].in_service || !nodes[to].in_service {
                continue;
            }
            // Neighbours name one voltage level differently, as 380 and 400 kV. More than that is
            // a mistake.
            const SAME_LEVEL: f64 = 1.25;
            let (a, b) = (nodes[from].kv, nodes[to].kv);
            if a.max(b) > SAME_LEVEL * a.min(b) {
                return Err(invalid(
                    "switch",
                    id,
                    format_args!("it joins nodes of {a} kV and {b} kV"),
                ));
            }
            if !retained.contains(id) {
                joined.union(from, to);
            }
        }
        let (groups, _) = merge_groups(nodes.len(), &mut joined);
        // Numbered over the nodes in service only.
        let mut bus_of_group = vec![None; nodes.len()];
        let mut kv = Vec::new();
        let bus_of_node = nodes
            .iter()
            .zip(groups)
            .map(|(node, group)| {
                node.in_service.then(|| {
                    *bus_of_group[group].get_or_insert_with(|| {
                        kv.push(node.kv);
                        kv.len() - 1
                    })
                })
            })
            .collect();
        let mut topology = Self {
            bus_of_node,
            kv,
            notes: Vec::new(),
        };
        topology.share_bases(model, retained)?;
        Ok(topology)
    }

    /// Gives buses joined by lines, or by a retained switch, one nominal voltage: the one most of them have, of equals the
    /// higher.
    ///
    /// A line has no ratio, so a voltage of 1.0 per unit has to be the same kV at both its ends.
    /// Nodes do not promise that: one level is 380 kV in one country and 400 kV in the next, and a
    /// line between them would start with a step of 5% that is not there. A base is a choice, so
    /// moving it leaves the kV as they are, and a transformer's ratio follows its buses' bases.
    ///
    /// Lines out of service count too: whether one is open must not decide what per unit means.
    fn share_bases(&mut self, model: &Model, retained: &HashSet<&str>) -> Result<(), ModelError> {
        let mut joined = UnionFind::new(self.kv.len());
        for (id, line) in model.lines.iter() {
            if let (Some(from), Some(to)) = (
                self.bus(model, "line", id, &line.from)?,
                self.bus(model, "line", id, &line.to)?,
            ) {
                joined.union(from, to);
            }
        }
        for (id, switch) in model
            .switches
            .iter()
            .filter(|(id, _)| retained.contains(id))
        {
            if let (Some(from), Some(to)) = (
                self.bus(model, "switch", id, &switch.from)?,
                self.bus(model, "switch", id, &switch.to)?,
            ) {
                joined.union(from, to);
            }
        }
        let (groups, count) = merge_groups(self.kv.len(), &mut joined);
        let mut tally: Vec<Vec<(f64, usize)>> = vec![Vec::new(); count];
        for (&group, &kv) in groups.iter().zip(&self.kv) {
            match tally[group].iter_mut().find(|(of, _)| *of == kv) {
                Some((_, buses)) => *buses += 1,
                None => tally[group].push((kv, 1)),
            }
        }
        for of in &mut tally {
            of.sort_by(|a, b| b.1.cmp(&a.1).then(b.0.total_cmp(&a.0)));
            if let [(kept, _), others @ ..] = of.as_slice()
                && !others.is_empty()
            {
                for (kv, buses) in others {
                    self.notes.push(Note::about(
                        Kind::VoltageBases,
                        format!(
                            "lines join {buses} bus(es) of {kv} kV to ones of {kept} kV, which is \
                             the base of their per-unit values"
                        ),
                    ));
                }
            }
        }
        for (kv, &group) in self.kv.iter_mut().zip(&groups) {
            *kv = tally[group][0].0;
        }
        Ok(())
    }

    /// The bus an element is at; `None` if its node is out of service.
    pub(super) fn bus(
        &self,
        model: &Model,
        kind: &str,
        id: &str,
        node: &str,
    ) -> Result<Option<usize>, ModelError> {
        Ok(self.bus_of_node[node_at(&model.nodes, kind, id, node)?])
    }
}

/// A line between two buses, its values in per unit. `zero` is `(series impedance, shunt)`.
pub(super) struct PuLine {
    /// Its place in [`Model::lines`].
    pub line: usize,
    pub from: usize,
    pub to: usize,
    pub ends: [bool; 2],
    pub z: Complex<f64>,
    pub y: Complex<f64>,
    pub zero: Option<(Complex<f64>, Complex<f64>)>,
}

/// Which transformer a leg is of, by its place in its table, and which of the windings it has.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum LegOf {
    Two(usize),
    Three(usize, usize),
}

impl LegOf {
    /// The transformer's id, and the leg's tap changer.
    pub fn changer<'a>(&self, model: &'a Model) -> (&'a str, Option<&'a TapChanger>) {
        match *self {
            LegOf::Two(k) => {
                let (id, t) = model
                    .transformers
                    .iter()
                    .nth(k)
                    .expect("a leg's transformer");
                (id, t.tap.as_ref())
            }
            LegOf::Three(k, w) => {
                let (id, t) = model
                    .transformers3
                    .iter()
                    .nth(k)
                    .expect("a leg's transformer");
                (id, t.taps.iter().find(|tap| tap.winding == w))
            }
        }
    }
}

/// A two-winding transformer, or one winding of three with the star point at `from`, in per unit.
///
/// The star point is at `from` so that the winding's impedance is at `to`, beyond the ideal
/// transformer: a tap changer then moves the ratio alone.
pub(super) struct Leg {
    pub of: LegOf,
    pub from: usize,
    pub to: usize,
    pub ends: [bool; 2],
    pub y_series: Complex<f64>,
    pub y_shunt: Complex<f64>,
    pub tap: Complex<f64>,
    pub windings: Option<[Winding; 2]>,
    /// The vector group's hour, 0 to 11, where the shift is a whole one.
    pub clock: i32,
    /// What `tap` lacks of the angle, for the phases: the hours the shift leaves out.
    pub turn: Complex<f64>,
    /// The series impedance in the zero sequence, where it has one of its own.
    pub z0: Option<Complex<f64>>,
    /// Between each end's neutral and earth, on the base of that end.
    pub neutral: [Complex<f64>; 2],
    /// What each position of the tap changer does to the leg, where that is asked for.
    pub changer: Option<network::TapChanger>,
}

pub(super) struct Branches {
    pub lines: Vec<PuLine>,
    pub legs: Vec<Leg>,
    /// The nominal voltage of each star point, kV. They are numbered after the buses.
    pub stars: Vec<f64>,
}

/// `[resistance, reactance]` as one number.
pub(super) fn complex([r, x]: [f64; 2]) -> Complex<f64> {
    Complex::new(r, x)
}

fn pu(r: f64, x: f64, base: f64) -> Complex<f64> {
    let (r, x) = clamp_branch_impedance(r / base, x / base);
    Complex::new(r, x)
}

fn finite(kind: &str, id: &str, values: &[f64]) -> Result<(), ModelError> {
    match values.iter().find(|v| !v.is_finite()) {
        Some(v) => Err(invalid(kind, id, format_args!("{v} is not a value"))),
        None => Ok(()),
    }
}

fn clock(shift: f64, left_out: i32) -> i32 {
    ((shift / 30.0).round() as i32 + left_out).rem_euclid(12)
}

fn turn(hours: i32) -> Complex<f64> {
    Complex::from_polar(1.0, f64::from(hours) * std::f64::consts::FRAC_PI_6)
}

impl Branches {
    /// Every branch with a connected end. One at a node out of service is left out as a whole.
    ///
    /// The positions of a tap changer are worked out if it is to hold something, or of `all_taps`.
    pub fn new(model: &Model, topology: &Topology, all_taps: bool) -> Result<Self, ModelError> {
        let moves = |changer: &&TapChanger| {
            all_taps || changer.control.as_ref().is_some_and(|c| c.enabled())
        };
        if !(model.base_mva > 0.0 && model.base_mva.is_finite()) {
            return Err(ModelError::Invalid(format!(
                "the model's base is {} MVA",
                model.base_mva
            )));
        }
        let base_ohm = |kv: f64| kv * kv / model.base_mva;
        let one = Complex::new(1.0, 0.0);

        let mut lines = Vec::with_capacity(model.lines.len());
        for (k, (id, line)) in model.lines.iter().enumerate() {
            let from = topology.bus(model, "line", id, &line.from)?;
            let to = topology.bus(model, "line", id, &line.to)?;
            finite("line", id, &[line.r, line.x, line.g, line.b])?;
            let (Some(from), Some(to), Ends([a, b])) = (from, to, line.in_service) else {
                continue;
            };
            if !a && !b {
                continue;
            }
            let base = base_ohm(topology.kv[from]);
            lines.push(PuLine {
                line: k,
                from,
                to,
                ends: [a, b],
                z: pu(line.r, line.x, base),
                y: Complex::new(line.g, line.b) * base,
                zero: line
                    .zero
                    .map(|z| (pu(z.r, z.x, base), Complex::new(z.g, z.b) * base)),
            });
        }

        let mut legs = Vec::with_capacity(model.transformers.len());
        for (k, (id, t)) in model.transformers.iter().enumerate() {
            let from = topology.bus(model, "transformer", id, &t.from)?;
            let to = topology.bus(model, "transformer", id, &t.to)?;
            finite("transformer", id, &[t.r, t.x, t.g, t.b, t.shift])?;
            finite("transformer", id, &t.neutral.concat())?;
            let tapped = tapped("transformer", id, t.rated_kv, t.tap.as_slice())?;
            let (Some(from), Some(to), Ends([a, b])) = (from, to, t.in_service) else {
                continue;
            };
            if !a && !b {
                continue;
            }
            let (kv_from, kv_to) = (topology.kv[from], topology.kv[to]);
            let base = base_ohm(kv_to);
            let at = |w: [Tapped; 2]| {
                let (r, x) = (w[0].r.or(w[1].r), w[0].x.or(w[1].x));
                let y_series = one / pu(r.unwrap_or(t.r), x.unwrap_or(t.x), base);
                let tap = Complex::from_polar(
                    (w[0].kv * kv_to) / (w[1].kv * kv_from),
                    (t.shift + w[0].angle - w[1].angle).to_radians(),
                );
                (y_series, tap)
            };
            let (y_series, tap) = at(tapped);
            let changer = t.tap.as_ref().filter(moves).map(|changer| {
                positions(
                    "transformer",
                    id,
                    changer,
                    t.rated_kv[changer.winding],
                    |step| {
                        let mut windings = tapped;
                        windings[changer.winding] = step;
                        at(windings)
                    },
                )
            });
            legs.push(Leg {
                of: LegOf::Two(k),
                from,
                to,
                ends: [a, b],
                y_series,
                y_shunt: Complex::new(t.g, t.b) * base,
                tap,
                windings: t.windings,
                clock: clock(t.shift, t.clock),
                turn: turn(t.clock),
                z0: t.zero.map(|[r, x]| pu(r, x, base)),
                neutral: [
                    complex(t.neutral[0]) / base_ohm(kv_from),
                    complex(t.neutral[1]) / base,
                ],
                changer: changer.transpose()?,
            });
        }

        let mut stars = Vec::new();
        for (k, (id, t)) in model.transformers3.iter().enumerate() {
            let kind = "three-winding transformer";
            let mut at = [None; 3];
            for (bus, node) in at.iter_mut().zip(&t.nodes) {
                *bus = topology.bus(model, kind, id, node)?;
            }
            finite(kind, id, &[t.r, t.x, t.g, t.b].concat())?;
            finite(kind, id, &t.shift)?;
            finite(kind, id, &t.neutral.concat())?;
            let tapped = tapped(kind, id, t.rated_kv, &t.taps)?;
            // A winding out of service leaves the other two coupled through the star point, so it
            // is left out alone. One in service at a node out of service takes the rest with it.
            if (0..3).any(|w| t.in_service.0[w] && at[w].is_none()) {
                continue;
            }
            let Some(first) = (0..3).find(|&w| t.in_service.0[w]) else {
                continue;
            };
            let kv_star = topology.kv[at[first].expect("checked above")];
            let star = topology.kv.len() + stars.len();
            stars.push(kv_star);
            for w in 0..3 {
                let Some(bus) = at[w] else { continue };
                // The star point turns with the first winding, so that leg has no shift or vector
                // group of its own.
                let (shift, hours) = match w {
                    0 => (0.0, 0),
                    _ => (t.shift[w - 1], t.clock[w - 1]),
                };
                let base = base_ohm(topology.kv[bus]);
                let at = |winding: Tapped| {
                    let (r, x) = (winding.r.unwrap_or(t.r[w]), winding.x.unwrap_or(t.x[w]));
                    let y_series = one / pu(r, x, base);
                    let tap = Complex::from_polar(
                        (t.rated_kv[first] * topology.kv[bus]) / (winding.kv * kv_star),
                        (shift - winding.angle).to_radians(),
                    );
                    (y_series, tap)
                };
                let (y_series, tap) = at(tapped[w]);
                let changer = (t
                    .taps
                    .iter()
                    .filter(moves)
                    .find(|changer| changer.winding == w))
                .map(|changer| positions(kind, id, changer, t.rated_kv[w], at));
                // The connections decide the zero sequence of the legs after the first, which is
                // always a path from its winding to the star point.
                let windings = t.windings.map(|of| match w {
                    0 => [Winding::WyeGrounded; 2],
                    _ => [of[0], of[w]],
                });
                legs.push(Leg {
                    of: LegOf::Three(k, w),
                    from: star,
                    to: bus,
                    ends: [true, t.in_service.0[w]],
                    y_series,
                    y_shunt: Complex::new(t.g[w], t.b[w]) * base,
                    tap,
                    windings,
                    clock: clock(shift, hours),
                    turn: turn(hours),
                    z0: t.zero.map(|of| pu(of[w][0], of[w][1], base)),
                    neutral: [Complex::default(), complex(t.neutral[w]) / base],
                    changer: changer.transpose()?,
                });
            }
        }
        Ok(Self { lines, legs, stars })
    }
}

/// A winding at its tap changer's position.
#[derive(Clone, Copy)]
struct Tapped {
    kv: f64,
    angle: f64,
    r: Option<f64>,
    x: Option<f64>,
}

fn tapped<'a, const N: usize>(
    kind: &str,
    id: &str,
    rated_kv: [f64; N],
    changers: impl IntoIterator<Item = &'a TapChanger>,
) -> Result<[Tapped; N], ModelError> {
    if let Some(kv) = rated_kv.iter().find(|kv| !(**kv > 0.0 && kv.is_finite())) {
        return Err(invalid(
            kind,
            id,
            format_args!("a winding is rated {kv} kV"),
        ));
    }
    let mut windings = rated_kv.map(|kv| Tapped {
        kv,
        angle: 0.0,
        r: None,
        x: None,
    });
    let mut has = [false; N];
    for changer in changers {
        let w = changer.winding;
        if w >= N {
            let what = format_args!(
                "a tap changer is on winding {w}, counted from 0 to {}",
                N - 1
            );
            return Err(invalid(kind, id, what));
        }
        if std::mem::replace(&mut has[w], true) {
            let what = format_args!("winding {w} has two tap changers");
            return Err(invalid(kind, id, what));
        }
        windings[w] = winding_at(kind, id, changer, changer.position, rated_kv[w])?;
    }
    Ok(windings)
}

fn winding_at(
    kind: &str,
    id: &str,
    changer: &TapChanger,
    position: i32,
    rated_kv: f64,
) -> Result<Tapped, ModelError> {
    let Some(step) = changer.step(position, rated_kv) else {
        let what = "the tap changer's table does not have one step per position";
        return Err(invalid(kind, id, what));
    };
    finite(
        kind,
        id,
        &[step.angle, step.r.unwrap_or(0.0), step.x.unwrap_or(0.0)],
    )?;
    let kv = rated_kv * step.ratio;
    if !(kv > 0.0 && kv.is_finite()) {
        return Err(invalid(kind, id, format_args!("a winding is at {kv} kV")));
    }
    Ok(Tapped {
        kv,
        angle: step.angle,
        r: step.r,
        x: step.x,
    })
}

/// The leg's series admittance and ratio at each position of a tap changer.
fn positions(
    kind: &str,
    id: &str,
    changer: &TapChanger,
    rated_kv: f64,
    at: impl Fn(Tapped) -> (Complex<f64>, Complex<f64>),
) -> Result<network::TapChanger, ModelError> {
    let (low, high) = changer.range();
    let (series, steps) = (low..=high)
        .map(|position| Ok(at(winding_at(kind, id, changer, position, rated_kv)?)))
        .collect::<Result<(Vec<_>, Vec<_>), ModelError>>()?;
    Ok(network::TapChanger {
        low,
        position: changer.position.clamp(low, high),
        neutral: changer.neutral,
        steps,
        series: Some(series),
    })
}

/// The impedance behind which an external grid's voltage is, in per unit; `None` for an ideal one.
pub(super) fn grid_impedance(
    id: &str,
    grid: &super::ExternalGrid,
    base_mva: f64,
) -> Result<Option<Complex<f64>>, ModelError> {
    finite(
        "external grid",
        id,
        &[grid.angle, grid.r_over_x, grid.z0_over_z1],
    )?;
    if !(grid.voltage > 0.0 && grid.voltage.is_finite()) {
        return Err(invalid(
            "external grid",
            id,
            format_args!("it holds {} kV", grid.voltage),
        ));
    }
    match grid.short_circuit_mva {
        None => Ok(None),
        Some(s) if s > 0.0 && s.is_finite() => {
            // power-grid-model writes an ideal grid as one of an enormous short-circuit power. Its
            // admittance would round off more than any tolerance, and a larger impedance instead
            // would drop a visible voltage, so the voltage is held at the node.
            let (r, x) = crate::network::source_impedance_pu(s, grid.r_over_x, base_mva);
            let z = Complex::new(r, x);
            Ok((z.norm() >= ZERO_IMPEDANCE_THRESHOLD).then_some(z))
        }
        Some(s) => Err(invalid(
            "external grid",
            id,
            format_args!("its short-circuit power is {s} MVA"),
        )),
    }
}
