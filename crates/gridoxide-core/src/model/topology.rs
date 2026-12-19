//! Which nodes are one bus, and the branches between buses in per unit: what the balanced and the
//! three-phase network have in common.

use num_complex::Complex;

use super::{Ends, Model, ModelError, Node, Table, Transformer, Winding};
use crate::topology::{UnionFind, ZERO_IMPEDANCE_THRESHOLD, clamp_branch_impedance, merge_groups};

/// The buses of a model: its nodes in service, joined by its closed switches.
#[derive(Clone, Debug)]
pub struct Topology {
    /// The bus of each node, in the order of [`Model::nodes`]. `None` for a node out of service.
    pub bus_of_node: Vec<Option<usize>>,
    /// Each bus's nominal voltage, kV.
    pub kv: Vec<f64>,
}

fn invalid(kind: &str, id: &str, what: impl std::fmt::Display) -> ModelError {
    ModelError::Invalid(format!("{kind} \"{id}\": {what}"))
}

fn node_at(nodes: &Table<Node>, kind: &str, id: &str, node: &str) -> Result<usize, ModelError> {
    nodes
        .position(node)
        .ok_or_else(|| invalid(kind, id, format_args!("there is no node \"{node}\"")))
}

impl Topology {
    pub fn new(model: &Model) -> Result<Self, ModelError> {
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
            if nodes[from].kv != nodes[to].kv {
                return Err(invalid(
                    "switch",
                    id,
                    format_args!(
                        "it joins nodes of {} kV and {} kV",
                        nodes[from].kv, nodes[to].kv
                    ),
                ));
            }
            joined.union(from, to);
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
        Ok(Self { bus_of_node, kv })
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

/// A two-winding transformer, or one winding of three with the star point at `to`, in per unit.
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
}

pub(super) struct Branches {
    pub lines: Vec<PuLine>,
    pub legs: Vec<Leg>,
    /// The nominal voltage of each star point, kV. They are numbered after the buses.
    pub stars: Vec<f64>,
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

fn clock(shift: f64) -> i32 {
    ((shift / 30.0).round() as i32).rem_euclid(12)
}

impl Branches {
    /// Every branch with a connected end. One at a node out of service is left out as a whole.
    pub fn new(model: &Model, topology: &Topology) -> Result<Self, ModelError> {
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
            let [u_from, u_to] = checked_kv(id, t)?;
            let (Some(from), Some(to), Ends([a, b])) = (from, to, t.in_service) else {
                continue;
            };
            if !a && !b {
                continue;
            }
            let (kv_from, kv_to) = (topology.kv[from], topology.kv[to]);
            let base = base_ohm(kv_to);
            legs.push(Leg {
                of: LegOf::Two(k),
                from,
                to,
                ends: [a, b],
                y_series: one / pu(t.r, t.x, base),
                y_shunt: Complex::new(t.g, t.b) * base,
                tap: Complex::from_polar((u_from * kv_to) / (u_to * kv_from), t.shift.to_radians()),
                windings: t.windings,
                clock: clock(t.shift),
            });
        }

        let mut stars = Vec::new();
        for (k, (id, t)) in model.transformers3.iter().enumerate() {
            let kind = "three-winding transformer";
            let mut at = [None; 3];
            for (bus, node) in at.iter_mut().zip(&t.nodes) {
                *bus = topology.bus(model, kind, id, node)?;
            }
            finite(kind, id, &[t.r, t.x, t.rated_kv].concat())?;
            finite(kind, id, &[t.g, t.b, t.shift[0], t.shift[1]])?;
            if let Some(kv) = t.rated_kv.iter().find(|kv| **kv <= 0.0) {
                return Err(invalid(
                    kind,
                    id,
                    format_args!("a winding is rated {kv} kV"),
                ));
            }
            let [Some(first), Some(_), Some(_)] = at else {
                continue;
            };
            if t.in_service == Ends::from(false) {
                continue;
            }
            let kv_star = topology.kv[first];
            let base = base_ohm(kv_star);
            let star = topology.kv.len() + stars.len();
            stars.push(kv_star);
            for w in 0..3 {
                let bus = at[w].expect("all three are in service");
                // The star point has the first winding's voltage, so that leg has no ratio, shift
                // or vector group of its own.
                let (tap, shift) = if w == 0 {
                    (1.0, 0.0)
                } else {
                    (
                        (t.rated_kv[w] * kv_star) / (t.rated_kv[0] * topology.kv[bus]),
                        -t.shift[w - 1],
                    )
                };
                // The connections decide the zero sequence of the legs after the first, which is
                // always a path from its winding to the star point.
                let windings = t.windings.map(|of| match w {
                    0 => [Winding::WyeGrounded; 2],
                    _ => [of[w], of[0]],
                });
                legs.push(Leg {
                    of: LegOf::Three(k, w),
                    from: bus,
                    to: star,
                    ends: [t.in_service.0[w], true],
                    y_series: one / pu(t.r[w], t.x[w], base),
                    y_shunt: if w == 0 {
                        Complex::new(t.g, t.b) * base
                    } else {
                        Complex::new(0.0, 0.0)
                    },
                    tap: Complex::from_polar(tap, shift.to_radians()),
                    windings,
                    clock: clock(shift),
                });
            }
        }
        Ok(Self { lines, legs, stars })
    }
}

fn checked_kv(id: &str, t: &Transformer) -> Result<[f64; 2], ModelError> {
    if let Some(tap) = t.tap
        && tap.winding > 1
    {
        return Err(invalid(
            "transformer",
            id,
            format_args!("its tap changer is on winding {}, not 0 or 1", tap.winding),
        ));
    }
    let kv = t.winding_kv();
    match kv.iter().find(|kv| !(**kv > 0.0 && kv.is_finite())) {
        Some(kv) => Err(invalid(
            "transformer",
            id,
            format_args!("a winding is at {kv} kV"),
        )),
        None => Ok(kv),
    }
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
