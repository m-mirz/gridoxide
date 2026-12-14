//! A CGMES model as the network an IEC 60909 short-circuit calculation solves
//! ([`crate::shortcircuit::iec`]), from the short-circuit data CGMES carries in
//! its EQ: zero-sequence impedances of lines and transformers, winding
//! connections and earthing, subtransient reactances of machines, locked-rotor
//! currents of motors and the short-circuit power of external networks.
//!
//! The buses are the power flow's ([`super::cgmes_to_network_with`]): same
//! topology, same indices, a three-winding transformer's star point appended
//! after them. Nothing of the operating point is read but which equipment is
//! connected: no loads, no line charging, no shunts, transformers at their
//! rated ratio whatever their tap position. That is what IEC 60909 asks.
//!
//! The standard's correction factors are applied here, since they belong to
//! the elements: `K_T` to network transformers (per winding pair for three
//! windings), `K_G` to generators connected directly, and `K_S` or `K_SO`
//! (with or without on-load tap changer) to a generator and its unit
//! transformer together. They are always computed with `c_max`, as the
//! standard has it, and are listed in [`ScImportReport::corrections`].
//!
//! For the minimum current this also uses the external networks' minimum
//! short-circuit currents, leaves motors out and takes line resistances at
//! their `shortCircuitEndTemperature`.
//!
//! Where a model leaves out data this can stand in for, it says what it
//! assumed ([`ScImportReport::assumed`]); where it cannot, it leaves the
//! element out and says so ([`ScImportReport::left_out`]).

use std::collections::HashMap;

use num_complex::Complex;

use crate::topology::model::NodeIdx;

use super::{
    CgmesError, CgmesTopologyMode, CimDataset, Element, TerminalIndex, build_ac_bus_skeleton,
    build_node_breaker_skeleton, by_type, harmonize_voltage_bases, own, sorted_mrids,
};
use crate::shortcircuit::{
    DecayingSource, EQUIVALENT_FREQUENCY_RATIO, SeqBranch, SeqNetwork, SeqShunt, VoltageScaling,
    c_factor,
};

type C = Complex<f64>;
const ZERO: C = Complex::new(0.0, 0.0);
/// `c_max` for the correction factors, which the standard always computes
/// with it.
const C_MAX: f64 = 1.1;

/// How to read the model.
#[derive(Clone, Copy, Debug)]
pub struct CgmesScOptions {
    /// Maximum or minimum short-circuit current. Changes which data are read,
    /// not only the voltage factor.
    pub scaling: VoltageScaling,
    pub topology: CgmesTopologyMode,
    pub s_base_va: f64,
    /// Build the network at the equivalent frequency of IEC 60909-0's method
    /// C for the peak current: every reactance scaled by
    /// [`EQUIVALENT_FREQUENCY_RATIO`], and generators with their fictitious
    /// resistance `R_Gf` whatever resistance the model gives. Its Thevenin
    /// impedances are for [`peak_current`](crate::shortcircuit::peak_current)
    /// only.
    pub equivalent_frequency: bool,
}

impl Default for CgmesScOptions {
    fn default() -> Self {
        Self {
            scaling: VoltageScaling::Maximum,
            topology: CgmesTopologyMode::default(),
            s_base_va: 100e6,
            equivalent_frequency: false,
        }
    }
}

/// A correction factor applied to one element.
#[derive(Clone, Debug, PartialEq)]
pub struct Correction {
    /// The equipment's mRID: the `PowerTransformer` or the `SynchronousMachine`.
    pub mrid: String,
    /// `K_T`, `K_T,12` (a winding pair of a three-winding transformer, by end
    /// number), `K_G`, `K_S` or `K_SO`.
    pub factor: String,
    pub value: f64,
}

/// Something about one element the import had to decide.
#[derive(Clone, Debug, PartialEq)]
pub struct ScNote {
    pub mrid: String,
    pub class: &'static str,
    pub note: String,
}

/// What the import did beyond reading the data.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScImportReport {
    pub corrections: Vec<Correction>,
    /// Data the model did not give, and what was used instead.
    pub assumed: Vec<ScNote>,
    /// Elements that contribute to a short circuit but are not in the network.
    pub left_out: Vec<ScNote>,
}

/// A CGMES model ready for [`IecShortCircuit`](crate::shortcircuit::IecShortCircuit).
#[derive(Clone, Debug)]
pub struct CgmesScNetwork {
    pub network: SeqNetwork,
    /// Per node, the `TopologicalNode` mRID it came from (the smallest, where
    /// several were merged; in node-breaker mode without a TP, the smallest
    /// `ConnectivityNode` mRID), or `{PowerTransformer mRID}_star` for a star
    /// point. Empty for a bus the model names no node for.
    pub bus_ids: Vec<String>,
    /// Every `TopologicalNode` mRID and its node; in node-breaker mode every
    /// `ConnectivityNode` mRID too.
    pub node_bus: HashMap<String, usize>,
    /// Per branch, the equipment it came from: the `ACLineSegment`,
    /// `SeriesCompensator` or `PowerTransformer`; the `PowerTransformerEnd` for
    /// a leg of a three-winding transformer.
    pub branch_ids: Vec<String>,
    /// Per shunt, the equipment it came from: a machine, an external or
    /// equivalent injection, or the transformer (end) whose earthed or delta
    /// winding it is.
    pub shunt_ids: Vec<String>,
    /// The machines whose contributions decay, for
    /// [`breaking_current`](crate::shortcircuit::breaking_current).
    pub decaying: Vec<DecayingSource>,
    pub report: ScImportReport,
}

/// Builds the network IEC 60909 solves from `ds`.
pub fn cgmes_to_sc_network(
    ds: &CimDataset,
    opts: &CgmesScOptions,
) -> Result<CgmesScNetwork, CgmesError> {
    // In node-breaker mode, each `ConnectivityNode` and its bus too: without a
    // TP there is no `TopologicalNode` to find a bus by.
    let mut connectivity: Vec<(String, usize)> = Vec::new();
    let (mut buses, mut idx_of, terms) = match opts.topology.resolve(ds) {
        CgmesTopologyMode::NodeBreakerFromEq => {
            let (buses, idx_of, terms, nb, view) =
                build_node_breaker_skeleton(ds, &crate::topology::RetentionPolicy::MergeAll)?;
            connectivity = nb
                .node_mrids
                .iter()
                .enumerate()
                .map(|(i, cn)| (cn.clone(), view.bus_of(NodeIdx(i)).0))
                .collect();
            (buses, idx_of, terms)
        }
        _ => build_ac_bus_skeleton(ds)?,
    };
    harmonize_voltage_bases(ds, &terms, &mut buses);

    // A bus by its smallest topological node, else its smallest connectivity
    // node.
    let smallest = |names: &mut dyn Iterator<Item = (&String, usize)>| {
        let mut ids = vec![String::new(); buses.len()];
        for (mrid, bus) in names {
            if ids[bus].is_empty() || *mrid < ids[bus] {
                ids[bus] = mrid.clone();
            }
        }
        ids
    };
    let by_tn = smallest(&mut idx_of.iter().map(|(m, b)| (m, *b)));
    let by_cn = smallest(&mut connectivity.iter().map(|(m, b)| (m, *b)));
    let bus_ids = by_tn
        .into_iter()
        .zip(by_cn)
        .map(|(tn, cn)| if tn.is_empty() { cn } else { tn })
        .collect();
    idx_of.extend(connectivity);

    let mut b = Builder {
        ds,
        terms: &terms,
        opts,
        net: SeqNetwork {
            u_nom: buses.iter().map(|b| b.u_rated).collect(),
            s_base_va: opts.s_base_va,
            branches: Vec::new(),
            shunts: Vec::new(),
        },
        bus_ids,
        branch_ids: Vec::new(),
        shunt_ids: Vec::new(),
        decaying: Vec::new(),
        report: ScImportReport::default(),
    };

    b.lines("ACLineSegment")?;
    b.lines("SeriesCompensator")?;
    let unit_k = b.transformers()?;
    b.synchronous_machines(&unit_k)?;
    if opts.scaling == VoltageScaling::Maximum {
        b.asynchronous_machines()?;
    }
    b.external_networks()?;
    b.equivalent_injections()?;
    b.power_electronics()?;

    Ok(CgmesScNetwork {
        network: b.net,
        bus_ids: b.bus_ids,
        node_bus: idx_of,
        branch_ids: b.branch_ids,
        shunt_ids: b.shunt_ids,
        decaying: b.decaying,
        report: b.report,
    })
}

struct Builder<'a> {
    ds: &'a CimDataset,
    terms: &'a TerminalIndex,
    opts: &'a CgmesScOptions,
    net: SeqNetwork,
    bus_ids: Vec<String>,
    branch_ids: Vec<String>,
    shunt_ids: Vec<String>,
    decaying: Vec<DecayingSource>,
    report: ScImportReport,
}

/// A series admittance as a branch matrix `[ff, ft, tf, tt]`, with an ideal
/// transformer of complex ratio `n` on the `from` side: `V_from = n·V'`, the
/// admittance between `V'` and `V_to`.
fn series(z: C, n: C) -> [C; 4] {
    if z == ZERO {
        return [ZERO; 4];
    }
    let y = z.inv();
    [y / n.norm_sqr(), -y / n.conj(), -y / n, y]
}

fn finite(v: C) -> bool {
    v.re.is_finite() && v.im.is_finite()
}

/// A model's value for an optional quantity, where `0` means it was not given.
/// CGMES exports routinely write zeros for short-circuit data they do not
/// have, and a zero reactance or ratio is never meant.
fn given(el: &Element, attr: &str) -> Option<f64> {
    el.get_f64(attr).filter(|v| *v != 0.0 && v.is_finite())
}

fn kind(end: &Element) -> &str {
    end.get_ref("PowerTransformerEnd.connectionKind")
        .and_then(|u| u.rsplit('.').next())
        .unwrap_or("")
}

/// Whether a winding is connected to earth: a star or zigzag with its neutral
/// brought out and grounded, solidly or through `rground`/`xground`.
fn earthed(end: &Element) -> bool {
    matches!(kind(end), "Yn" | "Zn") && end.get_bool("TransformerEnd.grounded").unwrap_or(true)
}

fn neutral_z(end: &Element) -> C {
    Complex::new(
        end.get_f64("TransformerEnd.rground").unwrap_or(0.0),
        end.get_f64("TransformerEnd.xground").unwrap_or(0.0),
    )
}

/// One end of a transformer, its data in kV, MVA and ohms.
struct End<'e> {
    el: &'e Element,
    bus: Option<usize>,
    u: f64,
    s: Option<f64>,
    z: C,
    z0: C,
    clock: f64,
}

/// The phase shift of a clock number, in radians.
fn shift(clock: f64) -> C {
    Complex::from_polar(1.0, clock * std::f64::consts::PI / 6.0)
}

fn k_t(x_t: f64) -> f64 {
    0.95 * C_MAX / (1.0 + 0.6 * x_t)
}

impl Builder<'_> {
    fn zb(&self, node: usize) -> f64 {
        self.net.base_impedance(node)
    }

    fn assume(&mut self, mrid: &str, class: &'static str, note: impl Into<String>) {
        self.report.assumed.push(ScNote {
            mrid: mrid.to_string(),
            class,
            note: note.into(),
        });
    }

    fn leave_out(&mut self, mrid: &str, class: &'static str, note: impl Into<String>) {
        self.report.left_out.push(ScNote {
            mrid: mrid.to_string(),
            class,
            note: note.into(),
        });
    }

    fn correct(&mut self, mrid: &str, factor: impl Into<String>, value: f64) {
        self.report.corrections.push(Correction {
            mrid: mrid.to_string(),
            factor: factor.into(),
            value,
        });
    }

    /// An admittance as it is at the equivalent frequency, if that is the
    /// network being built: its impedance's reactance scaled.
    fn at_frequency(&self, y: C) -> C {
        if !self.opts.equivalent_frequency || y == ZERO {
            return y;
        }
        let z = y.inv();
        Complex::new(z.re, z.im * EQUIVALENT_FREQUENCY_RATIO).inv()
    }

    fn branch(&mut self, id: &str, from: usize, to: usize, mut y: [[C; 4]; 3]) {
        // Every branch is a series admittance behind an ideal ratio, the
        // admittance itself at `tt` and the ratio in the others.
        for y in &mut y {
            if y[3] != ZERO {
                let f = self.at_frequency(y[3]) / y[3];
                y.iter_mut().for_each(|v| *v *= f);
            }
        }
        if !y.iter().flatten().all(|v| finite(*v)) {
            self.leave_out(id, "branch", "an impedance of zero");
            return;
        }
        self.net.branches.push(SeqBranch { from, to, y });
        self.branch_ids.push(id.to_string());
    }

    /// Adds a shunt, and returns its index, unless it conducts nothing.
    fn shunt(&mut self, id: &str, node: usize, y: [C; 3]) -> Option<usize> {
        let y = y.map(|y| self.at_frequency(y));
        if y.iter().all(|y| *y == ZERO) {
            return None;
        }
        if !y.iter().all(|v| finite(*v)) {
            self.leave_out(id, "source", "an impedance of zero");
            return None;
        }
        self.net.shunts.push(SeqShunt { node, y });
        self.shunt_ids.push(id.to_string());
        Some(self.net.shunts.len() - 1)
    }

    /// The bus of a one-terminal element, if it is connected and in service.
    fn bus1(&self, mrid: &str) -> Option<usize> {
        self.terms
            .bus(mrid, 0)
            .filter(|_| self.terms.connected(mrid, 0))
    }

    /// `ACLineSegment` and `SeriesCompensator`, which share the attributes
    /// this reads.
    fn lines(&mut self, class: &'static str) -> Result<(), CgmesError> {
        let hot = self.opts.scaling == VoltageScaling::Minimum;
        for mrid in sorted_mrids(self.ds, class) {
            let el = own(self.ds, &mrid, class)?;
            let ends = [0, 1].map(|i| {
                self.terms
                    .bus(&mrid, i)
                    .filter(|_| self.terms.connected(&mrid, i))
            });
            let [Some(a), Some(b)] = ends else {
                continue;
            };
            let get = |a: &str| el.get_f64(&format!("{class}.{a}"));
            let mut z1 = Complex::new(get("r").unwrap_or(0.0), get("x").unwrap_or(0.0));
            let mut z0 = match given(el, &format!("{class}.x0")) {
                Some(x0) => Complex::new(get("r0").unwrap_or(0.0), x0),
                _ => {
                    self.assume(&mrid, class, "no x0: zero sequence 3·(r + jx)");
                    3.0 * z1
                }
            };
            if hot && let Some(t) = el.get_f64("ACLineSegment.shortCircuitEndTemperature") {
                let f = 1.0 + 0.004 * (t - 20.0);
                z1.re *= f;
                z0.re *= f;
            }
            let zb = self.zb(a);
            if z1 == ZERO {
                self.assume(&mrid, class, "zero impedance: 1e-6 pu");
                z1 = Complex::new(0.0, 1e-6 * zb);
                z0 = z1;
            }
            let one = Complex::new(1.0, 0.0);
            let y1 = series(z1 / zb, one);
            self.branch(&mrid, a, b, [series(z0 / zb, one), y1, y1]);
        }
        Ok(())
    }

    /// Every transformer, and the correction factors of power station units,
    /// by `SynchronousMachine` mRID, for [`Self::synchronous_machines`].
    fn transformers(&mut self) -> Result<HashMap<String, f64>, CgmesError> {
        let ds = self.ds;
        let mut ends_by_pt: HashMap<&str, Vec<&Element>> = HashMap::new();
        for mrid in by_type(ds, "PowerTransformerEnd") {
            let end = own(ds, mrid, "PowerTransformerEnd")?;
            if let Some(pt) = end.get_ref("PowerTransformerEnd.PowerTransformer") {
                ends_by_pt.entry(pt).or_default().push(end);
            }
        }
        let on_load: std::collections::HashSet<&str> = by_type(ds, "RatioTapChanger")
            .iter()
            .filter_map(|m| ds.entries.get(m))
            .filter(|tc| tc.get_bool("TapChanger.ltcFlag") == Some(true))
            .filter_map(|tc| tc.get_ref("RatioTapChanger.TransformerEnd"))
            .collect();
        let mut machines_at: HashMap<usize, Vec<&str>> = HashMap::new();
        for mrid in by_type(ds, "SynchronousMachine") {
            if let Some(bus) = self.bus1(mrid) {
                machines_at.entry(bus).or_default().push(mrid);
            }
        }

        let mut unit_k = HashMap::new();
        let mut pts: Vec<_> = ends_by_pt.into_iter().collect();
        pts.sort_by(|a, b| a.0.cmp(b.0));
        for (pt_mrid, mut els) in pts {
            let pt_mrid = pt_mrid.to_string();
            els.sort_by_key(|e| {
                e.get_str("TransformerEnd.endNumber")
                    .and_then(|n| n.parse::<i64>().ok())
            });
            let mut ends = Vec::new();
            for el in els {
                let Some(u) = el
                    .get_f64("PowerTransformerEnd.ratedU")
                    .filter(|u| *u > 0.0)
                else {
                    self.leave_out(&pt_mrid, "PowerTransformer", "an end has no ratedU");
                    ends.clear();
                    break;
                };
                let terminal = el.get_ref("TransformerEnd.Terminal");
                let bus = terminal.and_then(|t| {
                    self.terms
                        .bus_via_terminal_mrid(t)
                        .filter(|_| self.terms.connected_via_terminal_mrid(t))
                });
                let f = |a: &str| el.get_f64(a).unwrap_or(0.0);
                ends.push(End {
                    el,
                    bus,
                    u,
                    s: el
                        .get_f64("PowerTransformerEnd.ratedS")
                        .filter(|s| *s > 0.0),
                    z: Complex::new(f("PowerTransformerEnd.r"), f("PowerTransformerEnd.x")),
                    z0: Complex::new(f("PowerTransformerEnd.r0"), f("PowerTransformerEnd.x0")),
                    clock: f("PowerTransformerEnd.phaseAngleClock"),
                });
            }
            if !ends.is_empty() && ends.iter().all(|e| e.z.im == 0.0) {
                self.leave_out(&pt_mrid, "PowerTransformer", "no reactance");
                continue;
            }
            if !ends.is_empty() && ends.iter().all(|e| e.z0 == ZERO) {
                self.assume(
                    &pt_mrid,
                    "PowerTransformer",
                    "no r0/x0: the positive sequence",
                );
                for e in &mut ends {
                    e.z0 = e.z;
                }
            }
            match ends.len() {
                0 => {}
                2 => {
                    let unit = ds
                        .entries
                        .get(&pt_mrid)
                        .and_then(|pt| pt.get_bool("PowerTransformer.isPartOfGeneratorUnit"))
                        == Some(true);
                    let ltc = ends.iter().any(|e| on_load.contains(e.el.mrid()));
                    self.two_winding(&pt_mrid, &ends, unit, ltc, &machines_at, &mut unit_k)?;
                }
                3 => self.three_winding(&pt_mrid, &mut ends),
                n => self.leave_out(&pt_mrid, "PowerTransformer", format!("{n} windings")),
            }
        }
        Ok(unit_k)
    }

    fn two_winding(
        &mut self,
        pt: &str,
        ends: &[End],
        unit: bool,
        ltc: bool,
        machines_at: &HashMap<usize, Vec<&str>>,
        unit_k: &mut HashMap<String, f64>,
    ) -> Result<(), CgmesError> {
        let (e1, e2) = (&ends[0], &ends[1]);
        let (Some(a), Some(b)) = (e1.bus, e2.bus) else {
            return Ok(());
        };
        // Both impedances in ohms on end 2's side.
        let on2 = |e: &End, z: C| z * (e2.u / e.u).powi(2);
        let z = on2(e1, e1.z) + on2(e2, e2.z);
        let z0 = on2(e1, e1.z0) + on2(e2, e2.z0);
        let s_r = e1.s.or(e2.s);

        let mut k = 1.0;
        let mut unit_done = false;
        if unit {
            let (hv, lv) = if e1.u >= e2.u { (e1, e2) } else { (e2, e1) };
            let machine = lv.bus.and_then(|bus| machines_at.get(&bus)).and_then(|ms| {
                ms.iter()
                    .filter_map(|m| self.ds.entries.get(*m).map(|el| (*m, el)))
                    .max_by(|x, y| {
                        let s = |el: &Element| el.get_f64("RotatingMachine.ratedS").unwrap_or(0.0);
                        s(x.1).total_cmp(&s(y.1)).then(y.0.cmp(x.0))
                    })
            });
            let xd = machine.and_then(|(_, g)| given(g, "SynchronousMachine.satDirectSubtransX"));
            match (machine, xd, s_r) {
                (Some((g_mrid, g)), Some(xd), Some(s_r)) => {
                    let un_q = self.net.u_nom[hv.bus.unwrap_or(a)] / 1e3;
                    let u_rg = given(g, "RotatingMachine.ratedU")
                        .unwrap_or(self.net.u_nom[lv.bus.unwrap_or(b)] / 1e3);
                    let sin = self.sin_phi(g_mrid, g);
                    let x_t = (z * (hv.u / e2.u).powi(2)).im / (hv.u * hv.u / s_r);
                    let (name, value) = if ltc {
                        let v =
                            (un_q * un_q / (u_rg * u_rg)) * (lv.u * lv.u / (hv.u * hv.u)) * C_MAX
                                / (1.0 + (xd - x_t).abs() * sin);
                        ("K_S", v)
                    } else {
                        let p_g = g
                            .get_f64("SynchronousMachine.voltageRegulationRange")
                            .unwrap_or(0.0)
                            / 100.0;
                        let v =
                            un_q / (u_rg * (1.0 + p_g)) * (lv.u / hv.u) * C_MAX / (1.0 + xd * sin);
                        ("K_SO", v)
                    };
                    k = value;
                    unit_k.insert(g_mrid.to_string(), value);
                    self.correct(pt, name, value);
                    self.correct(g_mrid, name, value);
                    unit_done = true;
                }
                _ => self.assume(
                    pt,
                    "PowerTransformer",
                    "part of a generator unit, but no machine with ratedS and satDirectSubtransX \
                     on its low-voltage side: corrected as a network transformer",
                ),
            }
        }
        if !unit_done {
            match s_r {
                Some(s_r) => {
                    k = k_t(z.im / (e2.u * e2.u / s_r));
                    self.correct(pt, "K_T", k);
                }
                None => self.assume(pt, "PowerTransformer", "no ratedS: no K_T"),
            }
        }

        let ratio = (e1.u / self.net.u_nom[a] * 1e3) / (e2.u / self.net.u_nom[b] * 1e3);
        let theta = e2.clock - e1.clock;
        let zb = self.zb(b);
        let y1 = series(k * z / zb, ratio * shift(theta));
        let y2 = series(k * z / zb, ratio * shift(-theta));

        // The zero sequence passes only between two earthed windings; an
        // earthed winding opposite a delta has a path to earth through it.
        let (g1, g2) = (earthed(e1.el), earthed(e2.el));
        let (zn1, zn2) = (neutral_z(e1.el), neutral_z(e2.el));
        let mut y0 = [ZERO; 4];
        if g1 && g2 {
            let z = k * z0 + 3.0 * zn2 + 3.0 * zn1 * (e2.u / e1.u).powi(2);
            y0 = series(z / zb, Complex::new(ratio, 0.0));
        } else if g1 && kind(e2.el) == "D" {
            let z = k * z0 * (e1.u / e2.u).powi(2) + 3.0 * zn1;
            self.shunt(pt, a, [self.zb(a) / z, ZERO, ZERO]);
        } else if g2 && kind(e1.el) == "D" {
            let z = k * z0 + 3.0 * zn2;
            self.shunt(pt, b, [zb / z, ZERO, ZERO]);
        }
        self.branch(pt, a, b, [y0, y1, y2]);
        Ok(())
    }

    /// Three windings: a star of three legs. The correction factors are per
    /// winding pair (IEC 60909-0, 6.3.3), so the legs are turned into pair
    /// impedances, corrected, and turned back.
    fn three_winding(&mut self, pt: &str, ends: &mut [End]) {
        if ends.iter().filter(|e| e.bus.is_some()).count() < 2 {
            return;
        }
        let u1 = ends[0].u;
        let on1 = |e: &End, z: C| z * (u1 / e.u).powi(2);
        let z: [C; 3] = [0, 1, 2].map(|i| on1(&ends[i], ends[i].z));
        let z0: [C; 3] = [0, 1, 2].map(|i| on1(&ends[i], ends[i].z0));

        let pairs = [(0, 1), (0, 2), (1, 2)];
        let mut k = [1.0; 3];
        for (p, &(i, j)) in pairs.iter().enumerate() {
            let s = match (ends[i].s, ends[j].s) {
                (Some(a), Some(b)) => a.min(b),
                (a, b) => match a.or(b) {
                    Some(s) => s,
                    None => {
                        self.assume(pt, "PowerTransformer", "no ratedS: no K_T");
                        continue;
                    }
                },
            };
            k[p] = k_t((z[i] + z[j]).im / (u1 * u1 / s));
            self.correct(pt, format!("K_T,{}{}", i + 1, j + 1), k[p]);
        }
        let corrected = |z: [C; 3]| {
            let p = [0, 1, 2].map(|q| {
                let (i, j) = pairs[q];
                k[q] * (z[i] + z[j])
            });
            [
                (p[0] + p[1] - p[2]) / 2.0,
                (p[0] + p[2] - p[1]) / 2.0,
                (p[1] + p[2] - p[0]) / 2.0,
            ]
        };
        let (z, z0) = (corrected(z), corrected(z0));

        let star = self.net.u_nom.len();
        self.net.u_nom.push(u1 * 1e3);
        self.bus_ids.push(format!("{pt}_star"));
        let zb = self.zb(star);
        for (i, e) in ends.iter().enumerate() {
            let id = e.el.mrid();
            let mut y0 = [ZERO; 4];
            if kind(e.el) == "D" {
                self.shunt(id, star, [zb / z0[i], ZERO, ZERO]);
            }
            let Some(bus) = e.bus else {
                continue;
            };
            let ratio = e.u * 1e3 / self.net.u_nom[bus];
            if earthed(e.el) {
                let zn = neutral_z(e.el) * (u1 / e.u).powi(2);
                y0 = series((z0[i] + 3.0 * zn) / zb, Complex::new(ratio, 0.0));
            }
            let y1 = series(z[i] / zb, ratio * shift(e.clock));
            let y2 = series(z[i] / zb, ratio * shift(-e.clock));
            self.branch(id, bus, star, [y0, y1, y2]);
        }
    }

    fn sin_phi(&mut self, mrid: &str, m: &Element) -> f64 {
        let cos = given(m, "RotatingMachine.ratedPowerFactor").unwrap_or_else(|| {
            self.assume(mrid, "SynchronousMachine", "no ratedPowerFactor: 0.85");
            0.85
        });
        (1.0 - cos * cos).max(0.0).sqrt()
    }

    fn synchronous_machines(&mut self, unit_k: &HashMap<String, f64>) -> Result<(), CgmesError> {
        const CLASS: &str = "SynchronousMachine";
        for mrid in sorted_mrids(self.ds, CLASS) {
            let g = own(self.ds, &mrid, CLASS)?;
            let Some(bus) = self.bus1(&mrid) else {
                continue;
            };
            let (Some(s_rg), Some(xd)) = (
                given(g, "RotatingMachine.ratedS").filter(|s| *s > 0.0),
                given(g, "SynchronousMachine.satDirectSubtransX").filter(|x| *x > 0.0),
            ) else {
                self.leave_out(&mrid, CLASS, "no ratedS or satDirectSubtransX");
                continue;
            };
            let un = self.net.u_nom[bus] / 1e3;
            let u_rg = given(g, "RotatingMachine.ratedU").unwrap_or(un);
            let z_base = u_rg * u_rg / s_rg;
            let x = xd * z_base;
            // The fictitious resistances of IEC 60909-0, 6.6.1: for the peak
            // current always, otherwise only for want of the real one.
            let r_gf = if u_rg <= 1.0 {
                0.15
            } else if s_rg >= 100.0 {
                0.05
            } else {
                0.07
            };
            let r = match given(g, "SynchronousMachine.r") {
                _ if self.opts.equivalent_frequency => r_gf * x,
                Some(r) => r,
                None => {
                    self.assume(&mrid, CLASS, format!("no r: R_Gf = {r_gf}·X''d"));
                    r_gf * x
                }
            };
            let k = match unit_k.get(&mrid) {
                Some(k) => *k,
                None => {
                    let k = un / u_rg * C_MAX / (1.0 + xd * self.sin_phi(&mrid, g));
                    self.correct(&mrid, "K_G", k);
                    k
                }
            };
            let z1 = k * Complex::new(r, x);
            let z2 = match given(g, "SynchronousMachine.x2") {
                Some(x2) => {
                    k * Complex::new(g.get_f64("SynchronousMachine.r2").unwrap_or(0.0), x2) * z_base
                }
                None => z1,
            };
            let y0 = if g.get_bool("SynchronousMachine.earthing") == Some(true) {
                let f = |a: &str| g.get_f64(a).unwrap_or(0.0);
                let zg0 = k
                    * Complex::new(f("SynchronousMachine.r0"), f("SynchronousMachine.x0"))
                    * z_base;
                let zn = Complex::new(
                    f("SynchronousMachine.earthingStarPointR"),
                    f("SynchronousMachine.earthingStarPointX"),
                );
                let z0 = zg0 + 3.0 * zn;
                if z0 == ZERO { ZERO } else { self.zb(bus) / z0 }
            } else {
                ZERO
            };
            let zb = self.zb(bus);
            if let Some(shunt) = self.shunt(&mrid, bus, [y0, zb / z1, zb / z2]) {
                self.decaying.push(DecayingSource {
                    shunt,
                    rated_current: s_rg * 1e6 / (3f64.sqrt() * u_rg * 1e3),
                    reactance: k * x,
                    motor_mw_per_pole_pair: None,
                });
            }
        }
        Ok(())
    }

    fn asynchronous_machines(&mut self) -> Result<(), CgmesError> {
        const CLASS: &str = "AsynchronousMachine";
        for mrid in sorted_mrids(self.ds, CLASS) {
            let m = own(self.ds, &mrid, CLASS)?;
            let Some(bus) = self.bus1(&mrid) else {
                continue;
            };
            if m.get_bool("AsynchronousMachine.converterFedDrive") == Some(true)
                && m.get_bool("AsynchronousMachine.reversible") != Some(true)
            {
                // IEC 60909-0, 6.8.2: only reversible static converter drives
                // feed a short circuit.
                continue;
            }
            let un = self.net.u_nom[bus] / 1e3;
            let u_r = m.get_f64("RotatingMachine.ratedU").unwrap_or(un);
            let p = m.get_f64("AsynchronousMachine.ratedMechanicalPower");
            // IEC 60909-0 defines `S_rM = P_rM / (η_r·cos φ_r)`; `ratedS` is
            // that value as the model rounded it, so it is the fallback.
            let derived = || {
                let eta = m.get_f64("AsynchronousMachine.efficiency")? / 100.0;
                let cos = m.get_f64("RotatingMachine.ratedPowerFactor")?;
                Some(p? / (eta * cos)).filter(|s| s.is_finite() && *s > 0.0)
            };
            let s_r =
                derived().or_else(|| m.get_f64("RotatingMachine.ratedS").filter(|s| *s > 0.0));
            let Some(s_r) = s_r else {
                self.leave_out(&mrid, CLASS, "no ratedS, nor the data to derive it");
                continue;
            };
            let ia_ir = match m
                .get_f64("AsynchronousMachine.iaIrRatio")
                .filter(|r| *r > 0.0)
            {
                Some(r) => r,
                None => {
                    self.assume(&mrid, CLASS, "no iaIrRatio: 5");
                    5.0
                }
            };
            let rx = match m.get_f64("AsynchronousMachine.rxLockedRotorRatio") {
                Some(rx) => rx,
                None => {
                    // IEC 60909-0, 6.8.1.
                    let pairs = m
                        .get_f64("AsynchronousMachine.polePairNumber")
                        .unwrap_or(1.0);
                    let rx = if u_r <= 1.0 {
                        0.42
                    } else if p.unwrap_or(s_r) / pairs.max(1.0) >= 1.0 {
                        0.10
                    } else {
                        0.15
                    };
                    self.assume(&mrid, CLASS, format!("no rxLockedRotorRatio: {rx}"));
                    rx
                }
            };
            let z = u_r * u_r / (ia_ir * s_r);
            let x = z / (1.0 + rx * rx).sqrt();
            let y = self.zb(bus) / Complex::new(rx * x, x);
            if let Some(shunt) = self.shunt(&mrid, bus, [ZERO, y, y]) {
                let pairs = m
                    .get_f64("AsynchronousMachine.polePairNumber")
                    .filter(|p| *p > 0.0);
                self.decaying.push(DecayingSource {
                    shunt,
                    rated_current: s_r * 1e6 / (3f64.sqrt() * u_r * 1e3),
                    reactance: x,
                    motor_mw_per_pole_pair: Some(match (p, pairs) {
                        (Some(p), Some(pairs)) => p / pairs,
                        // q = 1: no decay beyond μ's.
                        _ => f64::INFINITY,
                    }),
                });
            }
        }
        Ok(())
    }

    fn external_networks(&mut self) -> Result<(), CgmesError> {
        const CLASS: &str = "ExternalNetworkInjection";
        let min = self.opts.scaling == VoltageScaling::Minimum;
        for mrid in sorted_mrids(self.ds, CLASS) {
            let e = own(self.ds, &mrid, CLASS)?;
            let Some(bus) = self.bus1(&mrid) else {
                continue;
            };
            let get = |a: &str| {
                e.get_f64(&format!("ExternalNetworkInjection.{a}"))
                    .filter(|v| *v > 0.0)
            };
            let i_max = get("maxInitialSymShCCurrent");
            let i_min = get("minInitialSymShCCurrent");
            let use_min = min && i_min.is_some();
            let Some(ik) = (if use_min { i_min } else { i_max }) else {
                self.leave_out(&mrid, CLASS, "no maxInitialSymShCCurrent");
                continue;
            };
            if min && !use_min {
                self.assume(&mrid, CLASS, "no minInitialSymShCCurrent: the maximum");
            }
            let pick = |name: &str| {
                let lo = get(&format!("min{name}"));
                let hi = get(&format!("max{name}"));
                if use_min { lo.or(hi) } else { hi }
            };
            let un = self.net.u_nom[bus];
            let c = if use_min {
                c_factor(un, VoltageScaling::Minimum)
            } else {
                get("voltageFactor").unwrap_or(C_MAX)
            };
            let zq = c * un / (3f64.sqrt() * ik);
            let rx = match pick("R1ToX1Ratio") {
                Some(rx) => rx,
                None => {
                    self.assume(&mrid, CLASS, "no R1ToX1Ratio: 0.1");
                    0.1
                }
            };
            let x1 = zq / (1.0 + rx * rx).sqrt();
            let z1 = Complex::new(rx * x1, x1);
            let zb = self.zb(bus);
            let y0 = match pick("Z0ToZ1Ratio") {
                Some(ratio) => {
                    let r0x0 = pick("R0ToX0Ratio").unwrap_or(0.0);
                    let x0 = ratio * zq / (1.0 + r0x0 * r0x0).sqrt();
                    zb / Complex::new(r0x0 * x0, x0)
                }
                None => {
                    self.assume(&mrid, CLASS, "no Z0ToZ1Ratio: no zero-sequence path");
                    ZERO
                }
            };
            self.shunt(&mrid, bus, [y0, zb / z1, zb / z1]);
        }
        Ok(())
    }

    /// An `EquivalentInjection` with an impedance is a source behind it.
    fn equivalent_injections(&mut self) -> Result<(), CgmesError> {
        const CLASS: &str = "EquivalentInjection";
        for mrid in sorted_mrids(self.ds, CLASS) {
            let e = own(self.ds, &mrid, CLASS)?;
            let Some(bus) = self.bus1(&mrid) else {
                continue;
            };
            let get = |a: &str| e.get_f64(&format!("EquivalentInjection.{a}"));
            let z1 = Complex::new(get("r").unwrap_or(0.0), get("x").unwrap_or(0.0));
            if z1 == ZERO {
                continue;
            }
            let z2 = match given(e, "EquivalentInjection.x2") {
                Some(x2) => Complex::new(get("r2").unwrap_or(0.0), x2),
                None => z1,
            };
            let zb = self.zb(bus);
            let y0 = match given(e, "EquivalentInjection.x0") {
                Some(x0) => zb / Complex::new(get("r0").unwrap_or(0.0), x0),
                None => ZERO,
            };
            self.shunt(&mrid, bus, [y0, zb / z1, zb / z2]);
        }
        Ok(())
    }

    /// Converter-connected generation feeds a short circuit as a current
    /// source, which the equivalent voltage source method has no place for.
    fn power_electronics(&mut self) -> Result<(), CgmesError> {
        const CLASS: &str = "PowerElectronicsConnection";
        for mrid in sorted_mrids(self.ds, CLASS) {
            if self.bus1(&mrid).is_some() {
                self.leave_out(
                    &mrid,
                    CLASS,
                    "converter-connected: a current source, not modelled",
                );
            }
        }
        Ok(())
    }
}
