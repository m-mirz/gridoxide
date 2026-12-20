//! A power-grid-model input document as a [`Model`].
//!
//! - **Ids** are the document's numbers, as text.
//! - **Capacitances** become susceptances at the frequency given; the document has none.
//! - **Links** are closed switches, so their two nodes are one bus, and the power through one is not
//!   a result. A link with an open end is an open switch.
//! - **Voltage regulators** are the voltage their generator holds.
//! - **Three-winding transformers** are taken at their present tap position.
//! - **Zero sequence** values that the document leaves out are left out of the model.
//! - **Faults** are what an analysis is asked, not equipment: see [`faults`].
//! - **Sensors** are not read.

use num_complex::Complex;

use super::{PgmInput, PgmThreeWindingTransformer};
use crate::model::{
    Ends, ExternalGrid, Fault, Generator, Line, Load, Model, ModelError, Node, Power, Shunt,
    Switch, TapChanger, Transformer, Transformer3, Winding, ZeroSequence,
};
use crate::network::{three_winding_star_params, transformer_admittances_ex};
use crate::shortcircuit::{FaultPhase, FaultType};
use crate::types::ZipKind;

fn winding(code: u8) -> Option<Winding> {
    use crate::network::{DELTA, WYE, WYE_N, ZIGZAG, ZIGZAG_N};
    match code {
        WYE => Some(Winding::Wye),
        WYE_N => Some(Winding::WyeGrounded),
        DELTA => Some(Winding::Delta),
        ZIGZAG => Some(Winding::Zigzag),
        ZIGZAG_N => Some(Winding::ZigzagGrounded),
        _ => None,
    }
}

fn kind(load_type: u8) -> ZipKind {
    match load_type {
        1 => ZipKind::ConstImpedance,
        2 => ZipKind::ConstCurrent,
        _ => ZipKind::ConstPower,
    }
}

/// W as MW. A power left out, as an input for state estimation has it, is zero.
fn mega(value: f64) -> f64 {
    if value.is_finite() { value / 1e6 } else { 0.0 }
}

fn balanced(value: f64) -> Power {
    Power::Balanced(mega(value))
}

fn phases(value: [f64; 3]) -> Power {
    Power::Phases(value.map(mega))
}

fn limit(value: f64) -> Option<f64> {
    value.is_finite().then(|| value / 1e6)
}

/// A transformer's series impedance in ohm and shunt admittance in siemens at the voltage `u`, from
/// its nameplate.
fn ohmic(u: f64, sn: f64, uk: f64, pk: f64, i0: f64, p0: f64) -> (Complex<f64>, Complex<f64>) {
    // On a base of u² the base impedance is one ohm.
    let (series, shunt) = transformer_admittances_ex(u, u, sn, uk, pk, i0, p0, u * u);
    (1.0 / series, shunt)
}

/// Reads a document into a model, its capacitances at `frequency` Hz.
pub fn to_model(input: &PgmInput, frequency: f64) -> Result<Model, ModelError> {
    let data = &input.data;
    let omega = 2.0 * std::f64::consts::PI * frequency;
    // power-grid-model's own base.
    let mut model = Model::new(1.0);
    for n in &data.node {
        model
            .nodes
            .insert(n.id.to_string(), Node::new(n.u_rated / 1e3));
    }
    let kv = |node: u64| {
        let of = model.nodes.get(&node.to_string());
        of.map(|n| n.kv)
            .ok_or_else(|| ModelError::Invalid(format!("there is no node {node}")))
    };

    for link in &data.link {
        model.switches.insert(
            link.id.to_string(),
            Switch {
                name: None,
                from: link.from_node.to_string(),
                to: link.to_node.to_string(),
                open: link.from_status == 0 || link.to_status == 0,
            },
        );
    }
    for l in &data.line {
        let zero = [l.r0, l.x0, l.c0].iter().all(|v| v.is_finite());
        model.lines.insert(
            l.id.to_string(),
            Line {
                in_service: Ends([l.from_status != 0, l.to_status != 0]),
                g: omega * l.c1 * l.tan1,
                b: omega * l.c1,
                zero: zero.then_some(ZeroSequence {
                    r: l.r0,
                    x: l.x0,
                    g: omega * l.c0 * l.tan0,
                    b: omega * l.c0,
                }),
                ..Line::new(l.from_node.to_string(), l.to_node.to_string(), l.r1, l.x1)
            },
        );
    }
    for t in &data.transformer {
        let (z, y) = ohmic(t.u2, t.sn, t.uk, t.pk, t.i0, t.p0);
        model.transformers.insert(
            t.id.to_string(),
            Transformer {
                name: None,
                from: t.from_node.to_string(),
                to: t.to_node.to_string(),
                in_service: Ends([t.from_status != 0, t.to_status != 0]),
                rated_kv: [t.u1 / 1e3, t.u2 / 1e3],
                r: z.re,
                x: z.im,
                g: y.re,
                b: y.im,
                shift: 30.0 * t.clock as f64,
                clock: 0,
                tap: Some(TapChanger {
                    winding: usize::from(t.tap_side != 0),
                    position: t.tap_pos,
                    low: t.tap_min.min(t.tap_max),
                    high: t.tap_min.max(t.tap_max),
                    neutral: t.tap_nom,
                    step_kv: t.tap_size / 1e3,
                    table: None,
                    control: None,
                    on_load: false,
                }),
                windings: winding(t.winding_from)
                    .zip(winding(t.winding_to))
                    .map(|(from, to)| [from, to]),
                zero: None,
                neutral: Default::default(),
                rated_mva: Some(t.sn / 1e6),
                generator_unit: false,
                rating_mva: None,
                rating_a: [None; 2],
                angle_min: None,
                angle_max: None,
            },
        );
    }
    for t in &data.three_winding_transformer {
        model
            .transformers3
            .insert(t.id.to_string(), three_winding(t));
    }

    for l in &data.sym_load {
        model.loads.insert(
            l.id.to_string(),
            Load {
                in_service: l.status != 0,
                kind: kind(l.load_type),
                ..Load::new(
                    l.node.to_string(),
                    balanced(l.p_specified),
                    balanced(l.q_specified),
                )
            },
        );
    }
    for l in &data.asym_load {
        model.loads.insert(
            l.id.to_string(),
            Load {
                in_service: l.status != 0,
                kind: kind(l.load_type),
                ..Load::new(
                    l.node.to_string(),
                    phases(l.p_specified),
                    phases(l.q_specified),
                )
            },
        );
    }
    for g in &data.sym_gen {
        let node = g.node.to_string();
        let regulator = data
            .voltage_regulator
            .iter()
            .find(|r| r.regulated_object == g.id && r.status != 0);
        model.generators.insert(
            g.id.to_string(),
            Generator {
                in_service: g.status != 0,
                voltage: regulator
                    .map(|r| Ok::<_, ModelError>(r.u_ref * kv(g.node)?))
                    .transpose()?,
                q_min: regulator.and_then(|r| limit(r.q_min)),
                q_max: regulator.and_then(|r| limit(r.q_max)),
                kind: kind(g.load_type),
                ..Generator::new(node, balanced(g.p_specified), balanced(g.q_specified))
            },
        );
    }
    for g in &data.asym_gen {
        model.generators.insert(
            g.id.to_string(),
            Generator {
                in_service: g.status != 0,
                kind: kind(g.load_type),
                ..Generator::new(
                    g.node.to_string(),
                    phases(g.p_specified),
                    phases(g.q_specified),
                )
            },
        );
    }
    for s in &data.source {
        model.external_grids.insert(
            s.id.to_string(),
            ExternalGrid {
                in_service: s.status != 0,
                angle: s.u_ref_angle.to_degrees(),
                short_circuit_mva: Some(s.sk / 1e6),
                r_over_x: s.rx_ratio,
                z0_over_z1: s.z01_ratio,
                ..ExternalGrid::ideal(s.node.to_string(), s.u_ref * kv(s.node)?)
            },
        );
    }
    for s in &data.shunt {
        model.shunts.insert(
            s.id.to_string(),
            Shunt {
                name: None,
                node: s.node.to_string(),
                in_service: s.status != 0,
                g: s.g1,
                b: s.b1,
                zero: (s.g0.is_finite() && s.b0.is_finite()).then_some([s.g0, s.b0]),
            },
        );
    }
    Ok(model)
}

/// The short circuits in service that a document asks for.
///
/// One without `r_f` and `x_f` has no impedance of its own: a dead short, not one that draws nothing.
pub fn faults(input: &PgmInput) -> Result<Vec<Fault>, ModelError> {
    let in_service = input.data.fault.iter().filter(|f| f.status != 0);
    in_service
        .map(|f| {
            let unknown = |what: &str, code: i8| {
                ModelError::Invalid(format!("fault {}: {what} {code} is not known", f.id))
            };
            Ok(Fault {
                node: f.fault_object.to_string(),
                kind: match f.fault_type {
                    0 => FaultType::ThreePhase,
                    1 => FaultType::SinglePhaseToGround,
                    2 => FaultType::TwoPhase,
                    3 => FaultType::TwoPhaseToGround,
                    code => return Err(unknown("fault_type", code)),
                },
                phase: match f.fault_phase {
                    // power-grid-model's value for one that is not given.
                    -1 => None,
                    0 => Some(FaultPhase::Abc),
                    1 => Some(FaultPhase::A),
                    2 => Some(FaultPhase::B),
                    3 => Some(FaultPhase::C),
                    4 => Some(FaultPhase::Ab),
                    5 => Some(FaultPhase::Ac),
                    6 => Some(FaultPhase::Bc),
                    code => return Err(unknown("fault_phase", code)),
                },
                r: f.r_f,
                x: f.x_f,
            })
        })
        .collect()
}

fn three_winding(t: &PgmThreeWindingTransformer) -> Transformer3 {
    let direction = if t.tap_max > t.tap_min { 1.0 } else { -1.0 };
    let mut u = [t.u1, t.u2, t.u3];
    u[usize::from(t.tap_side).min(2)] += direction * (t.tap_pos - t.tap_nom) as f64 * t.tap_size;
    let (uk, pk) = three_winding_star_params(
        t.sn_1, t.sn_2, t.sn_3, t.uk_12, t.uk_13, t.uk_23, t.pk_12, t.pk_13, t.pk_23,
    );
    let (z1, y) = ohmic(u[0], t.sn_1, uk.0, pk.0, t.i0, t.p0);
    let (z2, _) = ohmic(u[0], t.sn_2, uk.1, pk.1, 0.0, 0.0);
    let (z3, _) = ohmic(u[0], t.sn_3, uk.2, pk.2, 0.0, 0.0);
    // The impedances come out seen from the first winding.
    let own = u.map(|u_own| (u_own / u[0]).powi(2));
    Transformer3 {
        name: None,
        nodes: [t.node_1, t.node_2, t.node_3].map(|n| n.to_string()),
        in_service: Ends([t.status_1, t.status_2, t.status_3].map(|s| s != 0)),
        rated_kv: u.map(|u| u / 1e3),
        r: [z1.re, z2.re * own[1], z3.re * own[2]],
        x: [z1.im, z2.im * own[1], z3.im * own[2]],
        g: [y.re, 0.0, 0.0],
        b: [y.im, 0.0, 0.0],
        taps: Vec::new(),
        shift: [30.0 * t.clock_12 as f64, 30.0 * t.clock_13 as f64],
        clock: [0; 2],
        zero: None,
        neutral: Default::default(),
        rated_mva: [t.sn_1, t.sn_2, t.sn_3].map(|sn| Some(sn / 1e6)),
        windings: match [t.winding_1, t.winding_2, t.winding_3].map(winding) {
            [Some(a), Some(b), Some(c)] => Some([a, b, c]),
            _ => None,
        },
        rating_a: [None; 3],
    }
}
