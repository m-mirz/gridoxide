//! CGMES (Common Grid Model Exchange Standard) dataset loading and
//! conversion, built on cimoxide's `cimoxide-model` crate (`cimmodel`) — see
//! `docs/src/reference/provenance.md`.
//!
//! A decoded object is an [`Element`]: its class, its mRID and its fields as
//! written, read by key (`el.get_f64("ACLineSegment.r")`). A key names the
//! class that *declares* the attribute, so a breaker's `open` is
//! `Switch.open` and a terminal's `connected` is `ACDCTerminal.connected`.
//! Nothing checks a key at compile time: a misspelt one reads as absent.
//!
//! Requires the TP profile: `TopologicalNode` is used directly as gridoxide's
//! `Bus`, so ConnectivityNode/switch-state topology processing is assumed
//! already resolved upstream (the standard EQ+SSH+TP+SV "solved case" profile
//! bundle).

use std::collections::HashMap;
use std::path::Path;

use num_complex::Complex;

pub use cimmodel::CimDataset;
use cimmodel::Element;

use crate::dc::{DcBus, DcBusRole, DcLine, DcSolveStatus, injected_currents, solve_dc_network};
use crate::network::ShuntAdm;
use crate::types::{Bus, BusType, Line, RegulatingMachine, Transformer};

pub mod analogs;
#[cfg(feature = "dynamics")]
pub mod dynamics;
pub mod gridox;
pub mod model;
#[cfg(feature = "opf")]
pub mod opf;
pub mod sc;
pub mod se;

/// Loads and merges a set of CGMES profile files (e.g. EQ, SSH, TP, SV) into
/// one `CimDataset`, keyed by MRID across all of them.
pub fn load_profiles(paths: &[&Path]) -> Result<CimDataset, Box<dyn std::error::Error>> {
    CimDataset::decode_files(paths)
}

#[derive(Debug)]
pub enum CgmesError {
    /// A reference (e.g. `Terminal.TopologicalNode`) didn't resolve to any
    /// decoded element of the expected type — either a genuinely dangling
    /// reference, or (more likely) a required profile file wasn't loaded.
    UnresolvedReference {
        from_type: &'static str,
        from_mrid: String,
        field: &'static str,
    },
    /// A field that's required for conversion (though CGMES's own schema
    /// makes it optional) was absent.
    MissingField {
        type_name: &'static str,
        mrid: String,
        field: &'static str,
    },
    /// No `TopologicalNode` entries at all — the TP profile wasn't loaded.
    NoTopologicalNodes,
    /// No `TopologicalIsland.AngleRefTopologicalNode` found, and no
    /// in-service machine with a `referencePriority` above 0 to stand in: the
    /// dataset names no angle reference.
    NoAngleReference,
    /// A `PowerTransformer` with a winding count this converter doesn't
    /// handle (only 2- and 3-winding are supported), or another shape this
    /// v1 converter doesn't attempt to guess at (e.g. tap changers on both
    /// ends of the same 2-winding transformer).
    UnsupportedTransformer { mrid: String, reason: String },
    /// A `VsConverter`/`CsConverter` whose `pPccControl` mode isn't one of
    /// the ones `cgmes_resolve_dc_converters` handles (`udc`/`dcVoltage`,
    /// `pPcc`/`activePower`, `dcCurrent`) — e.g. a droop or phase-control
    /// mode. An honest, explicit limitation rather than a silently wrong
    /// power flow, mirroring `UnsupportedTransformer` above.
    UnsupportedConverterControl { mrid: String, mode: String },
    /// `dc::solve_dc_network` didn't converge while resolving a converter's
    /// `pPcc`/`activePower` target through its loss curve.
    DcNetworkDidNotConverge,
    /// A meter state estimation was given does not fit the network: an mRID it does not
    /// have, a bus that is not energized, a branch end that carries no flow.
    Measurement(String),
    /// An OPF cannot be set up on the model: no costs, or nothing to dispatch.
    Opf(String),
    /// A dynamic system cannot be built on the model: machines without dynamic data, or an
    /// operating point that is not one.
    Dynamics(String),
    /// The documents give a model that cannot be.
    Model(crate::model::ModelError),
}

impl From<crate::model::ModelError> for CgmesError {
    fn from(e: crate::model::ModelError) -> Self {
        CgmesError::Model(e)
    }
}

impl std::fmt::Display for CgmesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CgmesError::UnresolvedReference {
                from_type,
                from_mrid,
                field,
            } => {
                write!(
                    f,
                    "{from_type} {from_mrid}: {field} does not resolve to a decoded element"
                )
            }
            CgmesError::MissingField {
                type_name,
                mrid,
                field,
            } => {
                write!(f, "{type_name} {mrid}: required field {field} is missing")
            }
            CgmesError::NoTopologicalNodes => {
                write!(
                    f,
                    "dataset has no TopologicalNode entries (is the TP profile loaded?)"
                )
            }
            CgmesError::NoAngleReference => {
                write!(
                    f,
                    "no TopologicalIsland.AngleRefTopologicalNode, and no machine with a \
                     referencePriority above 0, to take the angle reference from"
                )
            }
            CgmesError::UnsupportedTransformer { mrid, reason } => {
                write!(f, "PowerTransformer {mrid}: {reason}")
            }
            CgmesError::UnsupportedConverterControl { mrid, mode } => {
                write!(
                    f,
                    "ACDCConverter {mrid}: unsupported pPccControl mode {mode:?}"
                )
            }
            CgmesError::DcNetworkDidNotConverge => {
                write!(f, "DC network solve did not converge")
            }
            CgmesError::Measurement(what) | CgmesError::Opf(what) | CgmesError::Dynamics(what) => {
                f.write_str(what)
            }
            CgmesError::Model(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for CgmesError {}

/// The element `mrid` names, if it is a `class`.
///
/// The class must match exactly: a CGMES dataset names every object by its
/// concrete class, and `by_type` is keyed the same way.
fn get<'a>(ds: &'a CimDataset, mrid: &str, class: &str) -> Option<&'a Element> {
    ds.entries.get(mrid).filter(|e| e.type_name() == class)
}

/// [`get`], with a reference that does not resolve as an error naming the
/// element and field it came from.
fn require<'a>(
    ds: &'a CimDataset,
    mrid: &str,
    class: &str,
    from_type: &'static str,
    from_mrid: &str,
    field: &'static str,
) -> Result<&'a Element, CgmesError> {
    get(ds, mrid, class).ok_or_else(|| CgmesError::UnresolvedReference {
        from_type,
        from_mrid: from_mrid.to_string(),
        field,
    })
}

/// The element a `by_type(ds, class)` loop is visiting.
fn own<'a>(ds: &'a CimDataset, mrid: &str, class: &'static str) -> Result<&'a Element, CgmesError> {
    require(ds, mrid, class, class, mrid, "(self)")
}

/// Integer attributes, which `Element` reads only as text.
trait GetI64 {
    fn get_i64(&self, attr: &str) -> Option<i64>;
}

impl GetI64 for Element {
    fn get_i64(&self, attr: &str) -> Option<i64> {
        self.get_str(attr)?.parse().ok()
    }
}

fn missing(type_name: &'static str, mrid: &str, field: &'static str) -> CgmesError {
    CgmesError::MissingField {
        type_name,
        mrid: mrid.to_string(),
        field,
    }
}

fn by_type<'a>(ds: &'a CimDataset, type_name: &str) -> &'a [String] {
    ds.by_type
        .get(type_name)
        .map(|v| v.as_slice())
        .unwrap_or(&[])
}

/// [`by_type`], in mRID order.
///
/// `CimDataset::merge` iterates a hash map of entries, so `by_type` lists
/// elements first seen in a merged profile in hash order, not file order — and
/// a CGMES import is almost always several profiles merged. cimoxide 0.3 seeded
/// that map per instance, so the order changed between two imports of the same
/// files; 0.6 uses a fixed hasher, so it no longer does, but it is still an
/// order no document states and a cimoxide release may change. Any loop whose
/// *position* in the output matters therefore imposes its own, or the flat
/// branch index it produces is not the model's.
fn sorted_mrids(ds: &CimDataset, type_name: &str) -> Vec<String> {
    let mut v = by_type(ds, type_name).to_vec();
    v.sort();
    v
}

/// `target_value_unit_multiplier`'s URI suffix -> multiplier factor.
fn unit_multiplier(uri: Option<&str>) -> f64 {
    match uri.and_then(|u| u.rsplit('.').next()) {
        Some("Y") => 1e24,
        Some("Z") => 1e21,
        Some("E") => 1e18,
        Some("P") => 1e15,
        Some("T") => 1e12,
        Some("G") => 1e9,
        Some("M") => 1e6,
        Some("k") => 1e3,
        Some("h") => 1e2,
        Some("da") => 1e1,
        Some("d") => 1e-1,
        Some("c") => 1e-2,
        Some("m") => 1e-3,
        Some("micro") => 1e-6,
        Some("n") => 1e-9,
        Some("p") => 1e-12,
        _ => 1.0,
    }
}

/// A resolved 1-per-equipment or N-per-equipment terminal->bus mapping.
/// CGMES has no direct `from_node`/`to_node` field the way PGM does —
/// everything routes through `Terminal`.
struct TerminalIndex {
    /// Equipment mrid -> its own Terminal mrids, sorted by `sequenceNumber`.
    by_equipment: HashMap<String, Vec<String>>,
    /// Terminal mrid -> resolved bus index (only present when the Terminal's
    /// `TopologicalNode` reference resolves to a known bus).
    bus_of: HashMap<String, usize>,
    /// Terminal mrid -> `ACDCTerminal.connected` (default `true` if absent —
    /// the field is only reliably populated in the SSH profile's current
    /// operating snapshot, not always in EQ).
    connected_of: HashMap<String, bool>,
}

impl TerminalIndex {
    /// `buses` is mutable: a genuine boundary `ConnectivityNode` (one with
    /// equipment attached but no `TopologicalNode` anywhere in the loaded
    /// profile set — confirmed real, not a decode gap: this fixture's own
    /// tie-line + `EquivalentInjection` share exactly such a `ConnectivityNode`,
    /// since resolving it to a real `TopologicalNode` would need the *other*
    /// area's or the merged model's own TP data, which a standalone-area
    /// "Model As Supplied" file doesn't carry) gets a synthesized bus here,
    /// the same spirit as the 3-winding star-bus synthesis.
    fn build(
        ds: &CimDataset,
        idx_of: &HashMap<String, usize>,
        buses: &mut Vec<Bus>,
    ) -> Result<Self, CgmesError> {
        // Terminal.TopologicalNode is documented as "an alternative to the
        // ConnectivityNode path to TopologicalNode" — i.e. a Terminal may
        // carry only a ConnectivityNode reference and no direct
        // TopologicalNode at all (confirmed: every EquivalentInjection's own
        // Terminal in this fixture is exactly this case), so
        // ConnectivityNode.TopologicalNode is a required fallback, not an
        // optional nicety.
        let mut cn_to_tn: HashMap<String, String> = HashMap::new();
        for cn_mrid in by_type(ds, "ConnectivityNode") {
            let cn = own(ds, cn_mrid, "ConnectivityNode")?;
            if let Some(tn) = cn.get_ref("ConnectivityNode.TopologicalNode") {
                cn_to_tn.insert(cn_mrid.clone(), tn.to_string());
            }
        }

        let mut raw: HashMap<String, Vec<(i64, String)>> = HashMap::new();
        let mut bus_of = HashMap::new();
        let mut connected_of = HashMap::new();
        let mut orphans: Vec<(String, String, Option<String>)> = Vec::new(); // (terminal, connectivity_node, conducting_equipment)
        for t_mrid in by_type(ds, "Terminal") {
            let t = own(ds, t_mrid, "Terminal")?;
            // Equipment out of service conducts nothing, whatever its terminals
            // say: Espheim's tripped line `8-9` keeps `connected` true on both,
            // and the SV has no flow on it.
            let in_service = t
                .get_ref("Terminal.ConductingEquipment")
                .and_then(|ce| ds.entries.get(ce))
                .is_none_or(|ce| {
                    equipment_in_service(
                        ce.get_bool("Equipment.inService"),
                        ce.get_bool("Equipment.normallyInService"),
                    )
                });
            connected_of.insert(
                t_mrid.clone(),
                in_service && t.get_bool("ACDCTerminal.connected").unwrap_or(true),
            );
            if let Some(ce) = t.get_ref("Terminal.ConductingEquipment") {
                let seq = t.get_i64("ACDCTerminal.sequenceNumber").unwrap_or(1);
                raw.entry(ce.to_string())
                    .or_default()
                    .push((seq, t_mrid.clone()));
            }
            let tn_mrid = t
                .get_ref("Terminal.TopologicalNode")
                .map(str::to_string)
                .or_else(|| {
                    t.get_ref("Terminal.ConnectivityNode")
                        .and_then(|cn| cn_to_tn.get(cn).cloned())
                });
            match (tn_mrid, t.get_ref("Terminal.ConnectivityNode")) {
                (Some(tn_mrid), _) => {
                    if let Some(&idx) = idx_of.get(&tn_mrid) {
                        bus_of.insert(t_mrid.clone(), idx);
                    }
                }
                (None, Some(cn)) => {
                    orphans.push((
                        t_mrid.clone(),
                        cn.to_string(),
                        t.get_ref("Terminal.ConductingEquipment")
                            .map(str::to_string),
                    ));
                }
                (None, None) => {}
            }
        }

        // Group first, then search *every* orphan terminal sharing a given
        // ConnectivityNode for one whose equipment is an EquivalentInjection
        // with a usable BaseVoltage — not just whichever terminal happens to
        // be first (e.g. a tie-line's far-end ACLineSegment terminal, which
        // has no BaseVoltage of its own and would otherwise silently fall
        // through to a nonsense placeholder). Ordered by mRID, because each
        // group becomes a bus and its position is the bus index.
        let mut orphans_by_cn: std::collections::BTreeMap<String, Vec<(String, Option<String>)>> =
            std::collections::BTreeMap::new();
        for (t_mrid, cn_mrid, ce_mrid) in orphans {
            orphans_by_cn
                .entry(cn_mrid)
                .or_default()
                .push((t_mrid, ce_mrid));
        }
        for terms_here in orphans_by_cn.values() {
            // Without an EquivalentInjection this is no boundary but a node the
            // topology leaves out: part of a substation out of the case (Espheim's
            // 10.5 kV busbar in ReliCapGrid). It stays off the network, like a
            // terminal with no node at all: its terminals get no bus, and equipment
            // reaching for one is skipped. A bus of its own would be wrong, not
            // just unneeded: closed switches would merge it with what it touches,
            // joining islands the topology keeps apart.
            let Some(u_rated) = terms_here.iter().find_map(|(_, ce_mrid)| {
                let ei = get(ds, ce_mrid.as_deref()?, "EquivalentInjection")?;
                let bv_ref = ei.get_ref("ConductingEquipment.BaseVoltage")?;
                get(ds, bv_ref, "BaseVoltage")?.get_f64("BaseVoltage.nominalVoltage")
            }) else {
                continue;
            };
            let u_rated = u_rated * 1e3;
            let idx = buses.len();
            buses.push(Bus {
                idx,
                bus_type: BusType::PQ,
                voltage_mag: 1.0,
                voltage_ang: 0.0,
                p_spec: 0.0,
                q_spec: 0.0,
                q_min: -f64::INFINITY,
                q_max: f64::INFINITY,
                u_rated,
                zip_terms: Vec::new(),
            });
            for (t_mrid, _) in terms_here {
                bus_of.insert(t_mrid.clone(), idx);
            }
        }

        let by_equipment = raw
            .into_iter()
            .map(|(eq, mut v)| {
                v.sort_by_key(|(seq, _)| *seq);
                (eq, v.into_iter().map(|(_, m)| m).collect())
            })
            .collect();
        Ok(TerminalIndex {
            by_equipment,
            bus_of,
            connected_of,
        })
    }

    /// `which` is 0-indexed after sorting by sequence number (0 = seq 1, the
    /// branch's "starting point" per CGMES's own `ACDCTerminal.sequenceNumber`
    /// doc comment).
    fn bus(&self, equipment_mrid: &str, which: usize) -> Option<usize> {
        self.by_equipment
            .get(equipment_mrid)?
            .get(which)
            .and_then(|t| self.bus_of.get(t))
            .copied()
    }

    fn bus_via_terminal_mrid(&self, terminal_mrid: &str) -> Option<usize> {
        self.bus_of.get(terminal_mrid).copied()
    }

    /// `ACDCTerminal.connected` for the `which`-th (0-indexed, by
    /// `sequenceNumber`) terminal of `equipment_mrid` — `true` if the
    /// terminal can't be found at all (matches the same "assume connected"
    /// default as a missing field).
    fn connected(&self, equipment_mrid: &str, which: usize) -> bool {
        self.by_equipment
            .get(equipment_mrid)
            .and_then(|ts| ts.get(which))
            .and_then(|t| self.connected_of.get(t))
            .copied()
            .unwrap_or(true)
    }

    fn connected_via_terminal_mrid(&self, terminal_mrid: &str) -> bool {
        self.connected_of
            .get(terminal_mrid)
            .copied()
            .unwrap_or(true)
    }
}

/// Every CGMES class that puts power into or takes power out of a bus.
///
/// This is deliberately *wider* than the set [`convert_equipment`] actually
/// converts, and the asymmetry is the safe direction: the list is used to decide
/// which buses inject **nothing**, and a class named here that gridoxide ignores
/// merely leaves a bus unconstrained. A class *missing* here would do the
/// opposite — assert as exact fact that a real appliance's bus injects zero.
const INJECTING_CLASSES: &[&str] = &[
    "EnergyConsumer",
    "ConformLoad",
    "NonConformLoad",
    "StationSupply",
    "EnergySource",
    "SynchronousMachine",
    "AsynchronousMachine",
    "RotatingMachine",
    "EquivalentInjection",
    "ExternalNetworkInjection",
    "PowerElectronicsConnection",
    "StaticVarCompensator",
    "LinearShuntCompensator",
    "NonlinearShuntCompensator",
    "ShuntCompensator",
    "GroundingImpedance",
    "PetersenCoil",
    "EarthFaultCompensator",
    "Ground",
    "VsConverter",
    "CsConverter",
    "ACDCConverter",
];

/// Per bus, whether *no* injecting equipment terminates on it.
///
/// This is the network property state estimation turns into a hard equality
/// constraint (`P = Q = 0` exactly, no sensor and no noise — see
/// [`se::constraints`](crate::se::constraints)), so it has to be read from the
/// model's structure rather than from the snapshot's numbers. A load whose SSH
/// `p`/`q` happen to be zero this hour is not a bus that injects nothing, and
/// constraining it would bias every estimate around it.
///
/// It matters most in the node-breaker view, and that is the point of computing
/// it at all: the internal nodes of a bay carry switches and nothing else, so
/// almost every bus the finer topology adds is exactly this case. A bus-branch
/// model hides them by merging them away.
fn zero_injection_flags(ds: &CimDataset, terms: &TerminalIndex, n_buses: usize) -> Vec<bool> {
    let mut zero = vec![true; n_buses];
    for class in INJECTING_CLASSES {
        for mrid in by_type(ds, class) {
            let Some(terminals) = terms.by_equipment.get(mrid) else {
                continue;
            };
            for t in terminals {
                // A *disconnected* terminal injects nothing, and CGMES says so
                // in SSH — but this deliberately ignores that. `connected` is a
                // snapshot flag like `p` and `q`; the estimator's constraint
                // asserts a property of the network, and "there is a generator
                // here, currently open" is not the same claim as "nothing can
                // inject here".
                if let Some(&bus) = terms.bus_of.get(t) {
                    if bus < n_buses {
                        zero[bus] = false;
                    }
                }
            }
        }
    }
    zero
}

/// Merges buses tied together by a *closed*, in-service switch (`Breaker`,
/// `Switch`, `Disconnector`, `LoadBreakSwitch`, `DisconnectingCircuitBreaker`,
/// `GroundDisconnector`, `Jumper`, `Cut`, `Fuse`) into one bus each, before
/// any equipment loop below ever calls `terms.bus(...)` — approach #1 from
/// `docs/src/powerflow/zero_impedance_branches.md` ("topological
/// reduction... the most direct fix"), not approach #2 (an
/// extreme-admittance branch): this file's
/// own top doc comment already commits to `TopologicalNode` *being* the
/// fully-resolved bus everywhere downstream, so stamping switches as
/// near-zero-impedance `Line`s instead would fight that assumption — and,
/// confirmed empirically on FullGrid, is numerically unstable (the AC
/// Newton-Raphson solve diverged with 20+ such branches active at once,
/// exactly the conditioning cost `zero_impedance_branches.md` warns
/// large-admittance regularization carries). Nothing downstream needs the
/// two original terminals to stay numerically distinct (no per-side flow
/// reporting), so the merge has no real downside here.
///
/// This converter's original assumption — that CGMES's TP profile always
/// pre-merges a closed switch's two ends into one `TopologicalNode`, making
/// switches topologically invisible — held for MiniGrid/MicroGrid-BE/
/// RealGrid, but is FALSE for FullGrid specifically: its own plain `Switch`
/// instance is `open=false` in SSH yet resolves to two distinct
/// `TopologicalNode`s in TP. Real exporters don't universally do this
/// reduction, so gridoxide does it itself when needed.
/// Returns the merged buses plus the pre-merge -> post-merge index remap
/// (so callers can fix up any *other* pre-merge-indexed mapping they hold —
/// `cgmes_to_buses_and_branches`'s own `idx_of` in particular).
fn merge_closed_switches(
    ds: &CimDataset,
    buses: Vec<Bus>,
    terms: &mut TerminalIndex,
) -> Result<(Vec<Bus>, Vec<usize>), CgmesError> {
    let topo = switch_topology(ds, buses.len(), terms)?;
    let view = crate::topology::bus_view(&topo, &crate::topology::RetentionPolicy::MergeAll);

    let remap: Vec<usize> = view.bus_of_slice().iter().map(|b| b.0).collect();
    let mut merged: Vec<Bus> = Vec::with_capacity(view.n_buses());
    for bus in 0..view.n_buses() {
        // Clone the group's representative — the union-find root, not the
        // lowest member. The two coincide in most groups and the fields that
        // matter (`u_rated`, `bus_type`) agree across a group anyway, since a
        // closed switch ties nodes at one nominal voltage — but keeping the
        // original choice makes this extraction provably behaviour-preserving
        // rather than merely equivalent-looking. See
        // `topology::BusView::representative`.
        let mut b = buses[view.representative(crate::topology::model::BusIdx(bus)).0].clone();
        b.idx = bus;
        merged.push(b);
    }

    for v in terms.bus_of.values_mut() {
        *v = remap[*v];
    }
    Ok((merged, remap))
}

/// Reads every switching device into a [`NodeBreakerTopology`], with each
/// `TopologicalNode` as a node.
///
/// **The order of `topo.switches` is load-bearing**, not incidental. Union-find
/// picks a group's root by union order, `merge_closed_switches` clones that
/// root's bus record, and the CGMES fixtures compare exact values — so this
/// preserves the class-by-class order the function used before it was extracted
/// (`Switch`, `Breaker`, `LoadBreakSwitch`, `DisconnectingCircuitBreaker`,
/// `Disconnector`, `GroundDisconnector`, `Jumper`, `Cut`, `Fuse`, `Junction`),
/// and within each class whatever order `by_type` yields.
///
/// A switch whose two terminals do not both resolve to a bus is skipped
/// entirely rather than recorded with a placeholder, which is what the
/// pre-extraction code did by falling through its `if let`. Recording it would
/// mean inventing a node for it.
///
/// Nodes here are topological nodes, so this is not yet the *connectivity*-node
/// graph a full node-breaker view needs — `TopologicalNode` is already a
/// partial merge performed by the exporter. Reading `ConnectivityNode` from EQ
/// instead is a separate piece of work; this function is what lets the rest of
/// the pipeline stop caring which one it got.
fn switch_topology(
    ds: &CimDataset,
    n_nodes: usize,
    terms: &TerminalIndex,
) -> Result<crate::topology::NodeBreakerTopology, CgmesError> {
    use crate::topology::model::{NodeIdx, Switch as TopoSwitch, SwitchKind};

    let mut topo = crate::topology::NodeBreakerTopology::new(n_nodes);

    let add = |topo: &mut crate::topology::NodeBreakerTopology,
               mrid: &str,
               kind: SwitchKind,
               in_service: bool,
               open: bool| {
        if let (Some(a), Some(b)) = (terms.bus(mrid, 0), terms.bus(mrid, 1)) {
            topo.add_switch(TopoSwitch {
                kind,
                nodes: [NodeIdx(a), NodeIdx(b)],
                open,
                in_service,
            });
        }
    };

    for mrid in by_type(ds, "Switch") {
        let sw = own(ds, mrid, "Switch")?;
        add(
            &mut topo,
            mrid,
            SwitchKind::Generic,
            equipment_in_service(
                sw.get_bool("Equipment.inService"),
                sw.get_bool("Equipment.normallyInService"),
            ),
            sw.get_bool("Switch.open").unwrap_or(false),
        );
    }
    for mrid in by_type(ds, "Breaker") {
        let br = own(ds, mrid, "Breaker")?;
        add(
            &mut topo,
            mrid,
            SwitchKind::Breaker,
            equipment_in_service(
                br.get_bool("Equipment.inService"),
                br.get_bool("Equipment.normallyInService"),
            ),
            br.get_bool("Switch.open").unwrap_or(false),
        );
    }
    for mrid in by_type(ds, "LoadBreakSwitch") {
        let lbs = own(ds, mrid, "LoadBreakSwitch")?;
        add(
            &mut topo,
            mrid,
            SwitchKind::LoadBreakSwitch,
            equipment_in_service(
                lbs.get_bool("Equipment.inService"),
                lbs.get_bool("Equipment.normallyInService"),
            ),
            lbs.get_bool("Switch.open").unwrap_or(false),
        );
    }
    for mrid in by_type(ds, "DisconnectingCircuitBreaker") {
        let dcb = own(ds, mrid, "DisconnectingCircuitBreaker")?;
        add(
            &mut topo,
            mrid,
            SwitchKind::DisconnectingCircuitBreaker,
            equipment_in_service(
                dcb.get_bool("Equipment.inService"),
                dcb.get_bool("Equipment.normallyInService"),
            ),
            dcb.get_bool("Switch.open").unwrap_or(false),
        );
    }
    for mrid in by_type(ds, "Disconnector") {
        let d = own(ds, mrid, "Disconnector")?;
        add(
            &mut topo,
            mrid,
            SwitchKind::Disconnector,
            equipment_in_service(
                d.get_bool("Equipment.inService"),
                d.get_bool("Equipment.normallyInService"),
            ),
            d.get_bool("Switch.open").unwrap_or(false),
        );
    }
    for mrid in by_type(ds, "GroundDisconnector") {
        let g = own(ds, mrid, "GroundDisconnector")?;
        add(
            &mut topo,
            mrid,
            SwitchKind::GroundDisconnector,
            equipment_in_service(
                g.get_bool("Equipment.inService"),
                g.get_bool("Equipment.normallyInService"),
            ),
            g.get_bool("Switch.open").unwrap_or(false),
        );
    }
    for mrid in by_type(ds, "Jumper") {
        let j = own(ds, mrid, "Jumper")?;
        add(
            &mut topo,
            mrid,
            SwitchKind::Jumper,
            equipment_in_service(
                j.get_bool("Equipment.inService"),
                j.get_bool("Equipment.normallyInService"),
            ),
            j.get_bool("Switch.open").unwrap_or(false),
        );
    }
    for mrid in by_type(ds, "Cut") {
        let c = own(ds, mrid, "Cut")?;
        add(
            &mut topo,
            mrid,
            SwitchKind::Cut,
            equipment_in_service(
                c.get_bool("Equipment.inService"),
                c.get_bool("Equipment.normallyInService"),
            ),
            c.get_bool("Switch.open").unwrap_or(false),
        );
    }
    for mrid in by_type(ds, "Fuse") {
        let f = own(ds, mrid, "Fuse")?;
        add(
            &mut topo,
            mrid,
            SwitchKind::Fuse,
            equipment_in_service(
                f.get_bool("Equipment.inService"),
                f.get_bool("Equipment.normallyInService"),
            ),
            f.get_bool("Switch.open").unwrap_or(false),
        );
    }
    // Junction: CIM's own doc text calls it "a point where one or more
    // conducting equipment are connected with zero impedance" — always a
    // permanent zero-impedance tie, no `open`/switchable state at all
    // (unlike every other class in this function), so it's merged
    // unconditionally whenever in-service. `SwitchKind::Junction` carries
    // that: `is_operable` is false for it, so no retention policy can keep it.
    for mrid in by_type(ds, "Junction") {
        let j = own(ds, mrid, "Junction")?;
        add(
            &mut topo,
            mrid,
            SwitchKind::Junction,
            equipment_in_service(
                j.get_bool("Equipment.inService"),
                j.get_bool("Equipment.normallyInService"),
            ),
            false,
        );
    }

    Ok(topo)
}

/// The result of resolving whichever tap changer (if any) is attached to a
/// `PowerTransformerEnd`: the complex ratio it contributes at its own end,
/// and — for phase tap changers only — the reactance at the current step
/// (which supersedes `PowerTransformerEnd.x`, since CGMES documents the
/// reactance as tap-position-dependent for phase-shifting transformers).
struct TapEffect {
    tap: Complex<f64>,
    x_override: Option<f64>,
}

/// A ratio and a phase tap changer on one end act together: CGMES allows both,
/// and a UCTE transformer regulating ratio and angle is converted to exactly
/// that. Their ratios multiply; a reactance the phase changer sets wins.
fn combine(ratio: Option<TapEffect>, phase: Option<TapEffect>) -> Option<TapEffect> {
    match (ratio, phase) {
        (Some(r), Some(p)) => Some(TapEffect {
            tap: r.tap * p.tap,
            x_override: p.x_override.or(r.x_override),
        }),
        (r, p) => r.or(p),
    }
}

/// Every position of one tap changer, before the owning transformer folds in
/// its structural ratio and its side convention.
///
/// Raw because a CGMES tap changer's own ratio is not what
/// [`crate::types::TapChanger::steps`] holds: the builder divides by the
/// nameplate-vs-bus structural ratio and, when the changer sits on the side
/// that ends up as `to`, inverts. Composing here would need the bus voltages,
/// which this index does not have.
struct RawTapTable {
    low: i32,
    position: i32,
    neutral: i32,
    /// One per position, from `low` upwards.
    effects: Vec<TapEffect>,
}

impl RawTapTable {
    /// Folds this table into the [`crate::types::TapChanger`] the owning
    /// transformer needs: `compose` applies the side convention and the
    /// structural ratio, `series` turns a per-step reactance override into the
    /// per-step series admittance.
    fn compose(
        &self,
        compose: impl Fn(Complex<f64>) -> Complex<f64>,
        series: impl Fn(Option<f64>) -> Complex<f64>,
    ) -> crate::types::TapChanger {
        let admittances: Vec<Complex<f64>> =
            self.effects.iter().map(|e| series(e.x_override)).collect();
        // Only carried when it actually varies: a constant vector would make
        // every `set_position` write a value the branch already has, and would
        // hide the distinction the field exists to record.
        let varies = admittances.windows(2).any(|w| w[0] != w[1]);
        crate::types::TapChanger {
            low: self.low,
            position: self.position,
            neutral: self.neutral,
            steps: self.effects.iter().map(|e| compose(e.tap)).collect(),
            series: varies.then_some(admittances),
        }
    }
}

/// `end_mrid -> tap-changer mrid`, one map per tap changer subtype, built
/// once up front rather than scanned per transformer end.
struct TapChangerIndex {
    ratio: HashMap<String, String>,
    phase_asym: HashMap<String, String>,
    phase_sym: HashMap<String, String>,
    phase_linear: HashMap<String, String>,
    /// end mrid -> (tabular tap changer mrid, its own PhaseTapChangerTable mrid)
    phase_tabular: HashMap<String, (String, String)>,
}

impl TapChangerIndex {
    fn build(ds: &CimDataset) -> Self {
        let mut ratio = HashMap::new();
        for mrid in by_type(ds, "RatioTapChanger") {
            if let Some(rtc) = get(ds, mrid, "RatioTapChanger") {
                if let Some(end) = rtc.get_ref("RatioTapChanger.TransformerEnd") {
                    ratio.insert(end.to_string(), mrid.clone());
                }
            }
        }
        let mut phase_asym = HashMap::new();
        for mrid in by_type(ds, "PhaseTapChangerAsymmetrical") {
            if let Some(ptc) = get(ds, mrid, "PhaseTapChangerAsymmetrical") {
                if let Some(end) = ptc.get_ref("PhaseTapChanger.TransformerEnd") {
                    phase_asym.insert(end.to_string(), mrid.clone());
                }
            }
        }
        let mut phase_sym = HashMap::new();
        for mrid in by_type(ds, "PhaseTapChangerSymmetrical") {
            if let Some(ptc) = get(ds, mrid, "PhaseTapChangerSymmetrical") {
                if let Some(end) = ptc.get_ref("PhaseTapChanger.TransformerEnd") {
                    phase_sym.insert(end.to_string(), mrid.clone());
                }
            }
        }
        let mut phase_linear = HashMap::new();
        for mrid in by_type(ds, "PhaseTapChangerLinear") {
            if let Some(ptc) = get(ds, mrid, "PhaseTapChangerLinear") {
                if let Some(end) = ptc.get_ref("PhaseTapChanger.TransformerEnd") {
                    phase_linear.insert(end.to_string(), mrid.clone());
                }
            }
        }
        let mut phase_tabular = HashMap::new();
        for mrid in by_type(ds, "PhaseTapChangerTabular") {
            if let Some(ptc) = get(ds, mrid, "PhaseTapChangerTabular") {
                if let (Some(end), Some(table)) = (
                    ptc.get_ref("PhaseTapChanger.TransformerEnd"),
                    ptc.get_ref("PhaseTapChangerTabular.PhaseTapChangerTable"),
                ) {
                    phase_tabular.insert(end.to_string(), (mrid.clone(), table.to_string()));
                }
            }
        }
        TapChangerIndex {
            ratio,
            phase_asym,
            phase_sym,
            phase_linear,
            phase_tabular,
        }
    }

    /// `xtx` is the owning `PowerTransformerEnd`'s own static `x` — needed as
    /// the fallback base reactance when `xMin` is absent/non-positive,
    /// mirroring `CgmesPhaseTapChangerBuilder.getXMin()`.
    fn effect_for_end(
        &self,
        ds: &CimDataset,
        end_mrid: &str,
        xtx: f64,
    ) -> Result<Option<TapEffect>, CgmesError> {
        let ratio = self.ratio_effect(ds, end_mrid, xtx)?;
        let phase = self.phase_effect(ds, end_mrid, xtx)?;
        Ok(combine(ratio, phase))
    }

    /// The `RatioTapChanger` on this end at its step, if there is one.
    fn ratio_effect(
        &self,
        ds: &CimDataset,
        end_mrid: &str,
        xtx: f64,
    ) -> Result<Option<TapEffect>, CgmesError> {
        if let Some(mrid) = self.ratio.get(end_mrid) {
            let rtc = own(ds, mrid, "RatioTapChanger")?;
            let step = rtc
                .get_f64("TapChanger.step")
                .ok_or_else(|| missing("RatioTapChanger", mrid, "step"))?;
            if let Some(table_ref) = rtc.get_ref("RatioTapChanger.RatioTapChangerTable") {
                if let Some(effect) = ratio_tap_table(ds, table_ref, step.round() as i64, xtx) {
                    return Ok(Some(effect));
                }
            }
            let neutral = rtc.get_i64("TapChanger.neutralStep").unwrap_or(0) as f64;
            let inc = rtc
                .get_f64("RatioTapChanger.stepVoltageIncrement")
                .unwrap_or(0.0);
            let ratio = 1.0 + (step - neutral) * inc / 100.0;
            return Ok(Some(TapEffect {
                tap: Complex::new(ratio, 0.0),
                x_override: None,
            }));
        }
        Ok(None)
    }

    /// The phase tap changer on this end at its step, whichever subtype, if
    /// there is one.
    fn phase_effect(
        &self,
        ds: &CimDataset,
        end_mrid: &str,
        xtx: f64,
    ) -> Result<Option<TapEffect>, CgmesError> {
        if let Some(mrid) = self.phase_asym.get(end_mrid) {
            let ptc = own(ds, mrid, "PhaseTapChangerAsymmetrical")?;
            let theta_deg = ptc
                .get_f64("PhaseTapChangerAsymmetrical.windingConnectionAngle")
                .ok_or_else(|| {
                    missing(
                        "PhaseTapChangerAsymmetrical",
                        mrid,
                        "windingConnectionAngle",
                    )
                })?;
            return Ok(Some(phase_tap_asymmetrical(
                ptc, mrid, theta_deg, xtx, None,
            )?));
        }
        if let Some(mrid) = self.phase_sym.get(end_mrid) {
            let ptc = own(ds, mrid, "PhaseTapChangerSymmetrical")?;
            return Ok(Some(phase_tap_symmetrical(ptc, mrid, xtx, None)?));
        }
        if let Some(mrid) = self.phase_linear.get(end_mrid) {
            let ptc = own(ds, mrid, "PhaseTapChangerLinear")?;
            return Ok(Some(phase_tap_linear(ptc, mrid, xtx, None)?));
        }
        if let Some((ptc_mrid, table_mrid)) = self.phase_tabular.get(end_mrid) {
            let ptc = own(ds, ptc_mrid, "PhaseTapChangerTabular")?;
            let step = ptc
                .get_f64("TapChanger.step")
                .ok_or_else(|| missing("PhaseTapChangerTabular", ptc_mrid, "step"))?;
            return Ok(Some(phase_tap_tabular(
                ds,
                ptc_mrid,
                table_mrid,
                step.round() as i64,
                xtx,
            )?));
        }
        Ok(None)
    }

    /// Whether any tap-changer subtype sits on this end.
    fn has_changer(&self, end_mrid: &str) -> bool {
        self.ratio.contains_key(end_mrid)
            || self.phase_asym.contains_key(end_mrid)
            || self.phase_sym.contains_key(end_mrid)
            || self.phase_linear.contains_key(end_mrid)
            || self.phase_tabular.contains_key(end_mrid)
    }

    /// The `TapChanger` base of whichever subtype sits on this end — where
    /// `TapChangerControl` and `controlEnabled` live, regardless of subtype.
    fn control_of(&self, ds: &CimDataset, end_mrid: &str) -> Option<(Option<String>, bool)> {
        let read = |tc: &Element| {
            (
                tc.get_ref("TapChanger.TapChangerControl")
                    .map(str::to_string),
                tc.get_bool("TapChanger.controlEnabled") == Some(true),
            )
        };
        if let Some(m) = self.ratio.get(end_mrid) {
            return get(ds, m, "RatioTapChanger").map(|t| read(t));
        }
        if let Some(m) = self.phase_asym.get(end_mrid) {
            return get(ds, m, "PhaseTapChangerAsymmetrical").map(|t| read(t));
        }
        if let Some(m) = self.phase_sym.get(end_mrid) {
            return get(ds, m, "PhaseTapChangerSymmetrical").map(|t| read(t));
        }
        if let Some(m) = self.phase_linear.get(end_mrid) {
            return get(ds, m, "PhaseTapChangerLinear").map(|t| read(t));
        }
        if let Some((m, _)) = self.phase_tabular.get(end_mrid) {
            return get(ds, m, "PhaseTapChangerTabular").map(|t| read(t));
        }
        None
    }

    /// Every position of the tap changer on `end_mrid`, not just the one the
    /// SSH profile currently names.
    ///
    /// [`effect_for_end`](Self::effect_for_end) evaluates one step and throws
    /// the rest away, which is all a fixed-tap power flow ever wanted. Anything
    /// that *moves* a tap needs the discarded half back: the map from position
    /// to ratio and angle is nonlinear, and for a table-driven changer it is
    /// not even regular, so it cannot be reconstructed from the current value
    /// plus a step size. The other two importers (`src/ucte.rs`, `src/iidm/mod.rs`)
    /// already retain it; this closes the asymmetry.
    ///
    /// Shares every formula with `effect_for_end` rather than reimplementing
    /// them — the helpers take the step to evaluate at, and this loops
    /// `lowStep..=highStep`. The current step therefore reads back from the
    /// table bit-for-bit identical to what the single-step path returns, which
    /// is the property `tests/cgmes_tap_table_test.rs` asserts.
    ///
    /// A `PhaseTapChangerTabular` or table-driven `RatioTapChanger` whose table
    /// has no row for some position in range yields no changer at all rather
    /// than a table with holes: a position that cannot be evaluated is one a
    /// control must never select.
    fn steps_for_end(
        &self,
        ds: &CimDataset,
        end_mrid: &str,
        xtx: f64,
    ) -> Result<Option<RawTapTable>, CgmesError> {
        // `(low, high, neutral, current)` plus a per-step evaluator, chosen by
        // whichever subtype owns this end.
        let build =
            |tc: &Element, eval: &dyn Fn(f64) -> Option<TapEffect>| -> Option<RawTapTable> {
                let low = tc.get_i64("TapChanger.lowStep")? as i32;
                let high = tc.get_i64("TapChanger.highStep")? as i32;
                let neutral = tc.get_i64("TapChanger.neutralStep").unwrap_or(0) as i32;
                let position = tc
                    .get_f64("TapChanger.step")
                    .map(|s| s.round() as i32)
                    .unwrap_or(neutral);
                if high < low {
                    return None;
                }
                let mut effects = Vec::with_capacity((high - low + 1) as usize);
                for s in low..=high {
                    effects.push(eval(s as f64)?);
                }
                Some(RawTapTable {
                    low,
                    position,
                    neutral,
                    effects,
                })
            };

        // A phase changer owns the table where an end has both, the ratio
        // held at its own step: the table is one-dimensional, and moving the
        // angle is what a phase shifter's remedial action does. gridoxide's
        // UCTE reader and PowSyBl build it the same way.
        let phase = (|| -> Result<Option<RawTapTable>, CgmesError> {
            if let Some(mrid) = self.phase_asym.get(end_mrid) {
                let ptc = own(ds, mrid, "PhaseTapChangerAsymmetrical")?;
                let Some(theta_deg) =
                    ptc.get_f64("PhaseTapChangerAsymmetrical.windingConnectionAngle")
                else {
                    return Ok(None);
                };
                let eval = |s: f64| phase_tap_asymmetrical(ptc, mrid, theta_deg, xtx, Some(s)).ok();
                return Ok(build(ptc, &eval));
            }
            if let Some(mrid) = self.phase_sym.get(end_mrid) {
                let ptc = own(ds, mrid, "PhaseTapChangerSymmetrical")?;
                let eval = |s: f64| phase_tap_symmetrical(ptc, mrid, xtx, Some(s)).ok();
                return Ok(build(ptc, &eval));
            }
            if let Some(mrid) = self.phase_linear.get(end_mrid) {
                let ptc = own(ds, mrid, "PhaseTapChangerLinear")?;
                let eval = |s: f64| phase_tap_linear(ptc, mrid, xtx, Some(s)).ok();
                return Ok(build(ptc, &eval));
            }
            if let Some((ptc_mrid, table_mrid)) = self.phase_tabular.get(end_mrid) {
                let ptc = own(ds, ptc_mrid, "PhaseTapChangerTabular")?;
                let eval = |s: f64| {
                    phase_tap_tabular(ds, ptc_mrid, table_mrid, s.round() as i64, xtx).ok()
                };
                return Ok(build(ptc, &eval));
            }
            Ok(None)
        })()?;
        if let Some(mut table) = phase {
            if let Some(held) = self.ratio_effect(ds, end_mrid, xtx)? {
                for effect in &mut table.effects {
                    effect.tap *= held.tap;
                    effect.x_override = effect.x_override.or(held.x_override);
                }
            }
            return Ok(Some(table));
        }
        if let Some(mrid) = self.ratio.get(end_mrid) {
            let rtc = own(ds, mrid, "RatioTapChanger")?;
            let table = rtc
                .get_ref("RatioTapChanger.RatioTapChangerTable")
                .map(str::to_string);
            let neutral = rtc.get_i64("TapChanger.neutralStep").unwrap_or(0) as f64;
            let inc = rtc
                .get_f64("RatioTapChanger.stepVoltageIncrement")
                .unwrap_or(0.0);
            let eval = |s: f64| -> Option<TapEffect> {
                if let Some(t) = table.as_deref() {
                    if let Some(effect) = ratio_tap_table(ds, t, s.round() as i64, xtx) {
                        return Some(effect);
                    }
                }
                Some(TapEffect {
                    tap: Complex::new(1.0 + (s - neutral) * inc / 100.0, 0.0),
                    x_override: None,
                })
            };
            return Ok(build(rtc, &eval));
        }
        Ok(None)
    }
}

/// `PhaseTapChangerTabular`: the current step's ratio/angle/impedance-
/// deviation come directly from a matching `PhaseTapChangerTablePoint` row —
/// no formula, just a lookup. `TapChangerTablePoint.ratio` is documented as
/// "the voltage at the tap step divided by rated voltage" (i.e. already the
/// direct complex-magnitude tap ratio), while `.r`/`.x`/`.g`/`.b` are
/// documented as *percentage deviations* from the transformer end's own
/// nominal values (e.g. "calculated reactance = x(nominal) * (1 +
/// x(from this class)/100)") — matches `references/powsybl-core`'s own
/// `x *= 1 + step.getX() / 100` treatment for tabular tap changers.
fn phase_tap_tabular(
    ds: &CimDataset,
    ptc_mrid: &str,
    table_mrid: &str,
    step: i64,
    xtx: f64,
) -> Result<TapEffect, CgmesError> {
    for pt_mrid in by_type(ds, "PhaseTapChangerTablePoint") {
        let pt = own(ds, pt_mrid, "PhaseTapChangerTablePoint")?;
        let Some(owner) = pt.get_ref("PhaseTapChangerTablePoint.PhaseTapChangerTable") else {
            continue;
        };
        if owner != table_mrid || pt.get_i64("TapChangerTablePoint.step") != Some(step) {
            continue;
        }
        let ratio = pt.get_f64("TapChangerTablePoint.ratio").unwrap_or(1.0);
        let angle_rad = pt
            .get_f64("PhaseTapChangerTablePoint.angle")
            .unwrap_or(0.0)
            .to_radians();
        let tap = Complex::from_polar(ratio, angle_rad);
        let x_pct = pt.get_f64("TapChangerTablePoint.x").unwrap_or(0.0);
        return Ok(TapEffect {
            tap,
            x_override: Some(xtx * (1.0 + x_pct / 100.0)),
        });
    }
    Err(CgmesError::UnresolvedReference {
        from_type: "PhaseTapChangerTabular",
        from_mrid: ptc_mrid.to_string(),
        field: "(no PhaseTapChangerTablePoint matching the current step)",
    })
}

/// `RatioTapChanger.RatioTapChangerTable`: unlike `PhaseTapChangerTabular`
/// (a distinct CGMES class with no fallback formula of its own),
/// `RatioTapChangerTable` is just an *optional* reference a plain
/// `RatioTapChanger` may or may not carry alongside its own
/// `stepVoltageIncrement` — so this returns `None` (rather than erroring)
/// when the table or a matching point isn't found, letting the caller fall
/// back to the linear formula, mirroring
/// `CgmesRatioTapChangerBuilder.addSteps`'s own
/// `tablePoints.isEmpty()`/`isTableValid` fallback (simplified to a
/// per-step lookup, since gridoxide only ever needs the *current* step's
/// effect, not a full exported step table). Same caveat as
/// `phase_tap_tabular`: only `ratio` and `x` are read — `r`/`g`/`b`
/// deviations have no representation in `TapEffect`.
fn ratio_tap_table(ds: &CimDataset, table_mrid: &str, step: i64, xtx: f64) -> Option<TapEffect> {
    for pt_mrid in by_type(ds, "RatioTapChangerTablePoint") {
        let pt = get(ds, pt_mrid, "RatioTapChangerTablePoint")?;
        let Some(owner) = pt.get_ref("RatioTapChangerTablePoint.RatioTapChangerTable") else {
            continue;
        };
        if owner != table_mrid || pt.get_i64("TapChangerTablePoint.step") != Some(step) {
            continue;
        }
        let ratio = pt.get_f64("TapChangerTablePoint.ratio").unwrap_or(1.0);
        let x_pct = pt.get_f64("TapChangerTablePoint.x").unwrap_or(0.0);
        return Some(TapEffect {
            tap: Complex::new(ratio, 0.0),
            x_override: Some(xtx * (1.0 + x_pct / 100.0)),
        });
    }
    None
}

/// `xMin` (falling back to the transformer end's own static `x`, "xtx", if
/// absent or non-positive — CGMES 3 deprecates `xMin`/`xMax` and documents
/// "PowerTransformerEnd.x shall be consistent with ...xMin... In case of
/// inconsistency, PowerTransformerEnd.x shall be used") and `xMax`, or `None`
/// if either is missing/non-finite — mirrors
/// `CgmesPhaseTapChangerBuilder.getXMin()`/`getXMax()` exactly. Takes the raw
/// `xMin`/`xMax` fields directly (rather than a `PhaseTapChangerNonLinear`)
/// so `PhaseTapChangerLinear` — a distinct CGMES class with its own
/// same-named fields, not a `PhaseTapChangerNonLinear` subtype — can share it.
fn x_min_max(x_min: Option<f64>, x_max: Option<f64>, xtx: f64) -> Option<(f64, f64)> {
    let x_min_raw = x_min.unwrap_or(0.0);
    let x_min = if x_min_raw <= 0.0 { xtx } else { x_min_raw };
    let x_max = x_max?;
    if !(x_min.is_finite() && x_max.is_finite()) || x_min < 0.0 || x_max <= 0.0 || x_min > x_max {
        return None;
    }
    Some((x_min, x_max))
}

/// `PhaseTapChangerAsymmetrical`: cross-checked directly against
/// `references/powsybl-core`'s own
/// `cgmes-conversion/.../transformers/CgmesPhaseTapChangerBuilder.java`
/// (`addStepsAsymmetrical`/`getStepXforAsymmetrical`), not independently
/// derived — that reference wasn't available during this converter's initial
/// draft (which used a materially different, unverified formula), and was
/// checked in specifically to replace it.
///
/// The tapped winding's voltage phasor is the nominal (1∠0°) plus an added
/// vector of magnitude `du = (step−neutralStep)·voltageStepIncrement/100` at
/// the fixed `windingConnectionAngle`, giving both the ratio (`hypot`) and
/// angle (`atan2`) deviation as one complex number. Reactance follows a
/// separate trig curve keyed on `alphaMax`, the *largest angle actually
/// reached* over the tap's full `[lowStep, highStep]` range (not simply the
/// value at either endpoint, since angle isn't necessarily monotonic in step
/// once `windingConnectionAngle` is taken into account).
fn phase_tap_asymmetrical(
    ptc: &Element,
    mrid: &str,
    winding_connection_angle_deg: f64,
    xtx: f64,
    at: Option<f64>,
) -> Result<TapEffect, CgmesError> {
    let step = match at {
        Some(s) => s,
        None => ptc
            .get_f64("TapChanger.step")
            .ok_or_else(|| missing("PhaseTapChanger", mrid, "step"))?,
    };
    let neutral = ptc.get_i64("TapChanger.neutralStep").unwrap_or(0) as f64;
    let low = ptc.get_i64("TapChanger.lowStep").unwrap_or(0);
    let high = ptc.get_i64("TapChanger.highStep").unwrap_or(0);
    let inc = ptc
        .get_f64("PhaseTapChangerNonLinear.voltageStepIncrement")
        .unwrap_or(0.0);
    let theta = winding_connection_angle_deg.to_radians();

    let angle_rad_at = |s: f64| -> f64 {
        let d = (s - neutral) * inc / 100.0;
        let dx = 1.0 + d * theta.cos();
        let dy = d * theta.sin();
        dy.atan2(dx)
    };
    let ratio_at = |s: f64| -> f64 {
        let d = (s - neutral) * inc / 100.0;
        let dx = 1.0 + d * theta.cos();
        let dy = d * theta.sin();
        dx.hypot(dy)
    };

    let alpha = angle_rad_at(step);
    let tap = Complex::from_polar(ratio_at(step), alpha);

    let alpha_max = (low..=high)
        .map(|s| angle_rad_at(s as f64))
        .fold(f64::MIN, f64::max);
    let x_override = match (
        x_min_max(
            ptc.get_f64("PhaseTapChangerNonLinear.xMin"),
            ptc.get_f64("PhaseTapChangerNonLinear.xMax"),
            xtx,
        ),
        alpha_max != 0.0,
    ) {
        (Some((x_min, x_max)), true) => {
            let numer = theta.sin() - alpha_max.tan() * theta.cos();
            let denom = theta.sin() - alpha.tan() * theta.cos();
            let t = alpha.tan() / alpha_max.tan() * numer / denom;
            Some(x_min + (x_max - x_min) * t * t)
        }
        (Some(_), false) => Some(0.0),
        (None, _) => None,
    };

    Ok(TapEffect { tap, x_override })
}

/// `PhaseTapChangerSymmetrical`: cross-checked against powsybl-core's
/// `addStepsSymmetrical`/`getStepXforLinearAndSymmetrical` (see
/// `phase_tap_asymmetrical`'s doc comment for the full provenance note).
/// Ratio is always exactly 1.0 (magnitude never changes) — only the angle
/// varies, via `2·atan(du/2)` where `du = (step−neutralStep)·
/// voltageStepIncrement/100` (CGMES also allows a `stepPhaseShiftIncrement`-
/// based linear angle formula here, but that field only exists on
/// `PhaseTapChangerLinear`, a different, unrelated CGMES class — confirmed
/// absent from `PhaseTapChangerNonLinear`/`Symmetrical`'s own attributes in
/// the CGMES schema, so it's not handled here).
fn phase_tap_symmetrical(
    ptc: &Element,
    mrid: &str,
    xtx: f64,
    at: Option<f64>,
) -> Result<TapEffect, CgmesError> {
    let step = match at {
        Some(s) => s,
        None => ptc
            .get_f64("TapChanger.step")
            .ok_or_else(|| missing("PhaseTapChanger", mrid, "step"))?,
    };
    let neutral = ptc.get_i64("TapChanger.neutralStep").unwrap_or(0) as f64;
    let low = ptc.get_i64("TapChanger.lowStep").unwrap_or(0);
    let high = ptc.get_i64("TapChanger.highStep").unwrap_or(0);
    let inc = ptc
        .get_f64("PhaseTapChangerNonLinear.voltageStepIncrement")
        .unwrap_or(0.0);

    let angle_rad_at = |s: f64| -> f64 {
        let du = (s - neutral) * inc / 100.0;
        2.0 * (du / 2.0).atan()
    };

    let alpha = angle_rad_at(step);
    let tap = Complex::from_polar(1.0, alpha);

    let alpha_max = (low..=high)
        .map(|s| angle_rad_at(s as f64))
        .fold(f64::MIN, f64::max);
    let x_override = match (
        x_min_max(
            ptc.get_f64("PhaseTapChangerNonLinear.xMin"),
            ptc.get_f64("PhaseTapChangerNonLinear.xMax"),
            xtx,
        ),
        alpha_max != 0.0,
    ) {
        (Some((x_min, x_max)), true) => {
            let ratio = (alpha / 2.0).sin() / (alpha_max / 2.0).sin();
            Some(x_min + (x_max - x_min) * ratio * ratio)
        }
        (Some(_), false) => Some(0.0),
        (None, _) => None,
    };

    Ok(TapEffect { tap, x_override })
}

/// `PhaseTapChangerLinear`: cross-checked against powsybl-core's
/// `addStepsLinear` (see `phase_tap_asymmetrical`'s doc comment for the
/// shared provenance note). A distinct CGMES class from
/// `PhaseTapChangerNonLinear`'s Symmetrical/Asymmetrical/Tabular subtypes,
/// not a sibling of them — its own `base` is `PhaseTapChanger` directly, one
/// level shallower. Ratio is always exactly 1.0 (a pure phase shifter, no
/// magnitude change); angle is *linear* in step
/// (`(step−neutralStep)·stepPhaseShiftIncrement`, in degrees) rather than
/// Symmetrical's `2·atan(du/2)` curve. Reactance follows the identical
/// `sin(alpha/2)²` interpolation Symmetrical uses — the Java reference
/// shares one `getStepXforLinearAndSymmetrical` helper between both types.
fn phase_tap_linear(
    ptc: &Element,
    mrid: &str,
    xtx: f64,
    at: Option<f64>,
) -> Result<TapEffect, CgmesError> {
    let step = match at {
        Some(s) => s,
        None => ptc
            .get_f64("TapChanger.step")
            .ok_or_else(|| missing("PhaseTapChangerLinear", mrid, "step"))?,
    };
    let neutral = ptc.get_i64("TapChanger.neutralStep").unwrap_or(0) as f64;
    let low = ptc.get_i64("TapChanger.lowStep").unwrap_or(0);
    let high = ptc.get_i64("TapChanger.highStep").unwrap_or(0);
    let inc_deg = ptc
        .get_f64("PhaseTapChangerLinear.stepPhaseShiftIncrement")
        .unwrap_or(0.0);

    let angle_rad_at = |s: f64| -> f64 { ((s - neutral) * inc_deg).to_radians() };

    let alpha = angle_rad_at(step);
    let tap = Complex::from_polar(1.0, alpha);

    let alpha_max = (low..=high)
        .map(|s| angle_rad_at(s as f64))
        .fold(f64::MIN, f64::max);
    let x_override = match (
        x_min_max(
            ptc.get_f64("PhaseTapChangerLinear.xMin"),
            ptc.get_f64("PhaseTapChangerLinear.xMax"),
            xtx,
        ),
        alpha_max != 0.0,
    ) {
        (Some((x_min, x_max)), true) => {
            let ratio = (alpha / 2.0).sin() / (alpha_max / 2.0).sin();
            Some(x_min + (x_max - x_min) * ratio * ratio)
        }
        (Some(_), false) => Some(0.0),
        (None, _) => None,
    };

    Ok(TapEffect { tap, x_override })
}

/// Converts a decoded CGMES dataset (an EQ+SSH+TP+SV profile bundle) into
/// gridoxide's own network model.
///
/// `Result`-returning (unlike `pgm::pgm_to_buses_and_branches`'s bare tuple):
/// CGMES's pervasive field optionality and cross-reference resolution are
/// much likelier to hit genuinely malformed/incomplete input than PGM-JSON's
/// already-schema-validated shape.
/// Steps 1+2+2.5: bus skeleton from `TopologicalNode`, the shared
/// `Terminal`-based resolver, and the closed-switch topological merge —
/// shared by `cgmes_to_buses_and_branches` itself, `cgmes_resolve_dc_converters`
/// (to resolve a converter's AC `pcc_terminal`/own terminal to a bus index),
/// and `cgmes_topological_node_bus_index` (the public mrid -> bus-index
/// lookup other callers, including test code, need — bus indices are *not*
/// 1:1 with `by_type(ds, "TopologicalNode")`'s own order once Step 2.5
/// merges anything, confirmed a real, live bug on SmallGrid: naively
/// resolving `tn_mrids.iter().position(...)` against the *returned* `buses`
/// silently indexes the wrong bus, or panics outright once enough merging
/// shrinks `buses.len()` below the stale position).
///
/// Returns the post-merge `buses` plus `idx_of`, already remapped from
/// pre-merge to post-merge indices (unlike `merge_closed_switches`'s own
/// return value, which is a raw remap table, not a finished mrid map).
fn build_ac_bus_skeleton(
    ds: &CimDataset,
) -> Result<(Vec<Bus>, HashMap<String, usize>, TerminalIndex), CgmesError> {
    // --- Step 1: buses from TopologicalNode ---
    let tn_mrids = sorted_mrids(ds, "TopologicalNode");
    if tn_mrids.is_empty() {
        return Err(CgmesError::NoTopologicalNodes);
    }
    let mut idx_of: HashMap<String, usize> = HashMap::new();
    let mut buses: Vec<Bus> = Vec::with_capacity(tn_mrids.len());
    for (i, mrid) in tn_mrids.iter().enumerate() {
        idx_of.insert(mrid.clone(), i);
        let tn = own(ds, mrid, "TopologicalNode")?;
        let u_rated = match tn.get_ref("TopologicalNode.BaseVoltage") {
            Some(bv_ref) => {
                let bv = require(
                    ds,
                    bv_ref,
                    "BaseVoltage",
                    "TopologicalNode",
                    mrid,
                    "BaseVoltage",
                )?;
                // CGMES gives nominalVoltage in kV; `Bus::u_rated` is documented in V.
                bv.get_f64("BaseVoltage.nominalVoltage")
                    .ok_or_else(|| missing("BaseVoltage", bv_ref, "nominalVoltage"))?
                    * 1e3
            }
            None => return Err(missing("TopologicalNode", mrid, "BaseVoltage")),
        };
        buses.push(Bus {
            idx: i,
            bus_type: BusType::PQ,
            voltage_mag: 1.0,
            voltage_ang: 0.0,
            p_spec: 0.0,
            q_spec: 0.0,
            q_min: -f64::INFINITY,
            q_max: f64::INFINITY,
            u_rated,
            zip_terms: Vec::new(),
        });
    }

    // --- Step 2: shared Terminal-based resolver ---
    let mut terms = TerminalIndex::build(ds, &idx_of, &mut buses)?;

    // --- Step 2.5: merge buses tied together by a closed switch ---
    let (buses, switch_merge_remap) = merge_closed_switches(ds, buses, &mut terms)?;
    // `idx_of` is keyed by TopologicalNode mrid -> pre-merge index; every
    // later use of it needs the same post-merge index `terms`/`buses` now use.
    for v in idx_of.values_mut() {
        *v = switch_merge_remap[*v];
    }

    Ok((buses, idx_of, terms))
}

/// The final (post-Step-2.5-merge) bus index for every `TopologicalNode` in
/// `ds`, keyed by its own mrid. Needed by any caller that wants to look up a
/// specific bus by mrid against `cgmes_to_buses_and_branches`'s own returned
/// `buses` — see `build_ac_bus_skeleton`'s doc comment for why naively using
/// `by_type(ds, "TopologicalNode")`'s own list position is unsafe once any
/// closed-switch merging happens.
pub fn cgmes_topological_node_bus_index(
    ds: &CimDataset,
) -> Result<HashMap<String, usize>, CgmesError> {
    let (_, idx_of, _) = build_ac_bus_skeleton(ds)?;
    Ok(idx_of)
}

pub fn cgmes_to_buses_and_branches(
    ds: &CimDataset,
    s_base_va: f64,
) -> Result<(Vec<Bus>, Vec<Line>, Vec<Transformer>, Vec<ShuntAdm>), CgmesError> {
    let net = cgmes_to_network(ds, s_base_va)?;
    Ok((net.buses, net.lines, net.transformers, net.shunts))
}

/// A converted CGMES network, tap tables included.
///
/// [`cgmes_to_buses_and_branches`] is this minus
/// [`tap_changers`](Self::tap_changers) — the four things a fixed-tap power
/// flow needs, and the shape most of this crate's tests want. Anything that
/// *moves* a tap wants the fifth, and a five-element tuple is past the point
/// where positional returns help anyone.
#[derive(Clone, Debug)]
pub struct CgmesNetwork {
    pub buses: Vec<Bus>,
    pub lines: Vec<Line>,
    pub transformers: Vec<Transformer>,
    pub shunts: Vec<ShuntAdm>,
    /// Per-bus active generation, per-unit and **positive** — the participation
    /// weights a distributed slack shares an imbalance out by.
    ///
    /// Summed over the connected `SynchronousMachine`s at each bus, then
    /// clamped at zero, exactly as `ucte.rs` does it. It matters more than it
    /// looks: it has been measured what happens when a slack is
    /// weighted by *net injection* instead — on one fixture it pushes an entire
    /// 1000 MW make-up back through the country that just lost it and over the
    /// line being measured, 1165 A against a true 1000. An importer that leaves
    /// this empty gets that weighting.
    pub generation: Vec<f64>,
    /// Parallel to [`transformers`](Self::transformers): every position of the
    /// tap changer on that transformer, or `None` where it has none.
    ///
    /// Composed exactly as the current position was, so reading
    /// [`TapChanger::position`](crate::types::TapChanger::position) back out
    /// reproduces [`Transformer::tap`](crate::types::Transformer::tap) bit for
    /// bit — the property `tests/cgmes_tap_table_test.rs` asserts, and the one
    /// that makes the table trustworthy as a *replacement* for the single-step
    /// path rather than a second opinion about it.
    pub tap_changers: Vec<Option<crate::types::TapChanger>>,
    /// Parallel to [`buses`](Self::buses): the `TopologicalNode` mRID each bus
    /// came from.
    ///
    /// A three-winding transformer's **star point** is not a node any document
    /// names, so it gets `{PowerTransformer mRID}_star` — synthesized, and the
    /// only entry here that is not read straight off the model.
    pub bus_ids: Vec<String>,
    /// Every `TopologicalNode` mRID and the bus it belongs to, sorted by mRID.
    ///
    /// [`bus_ids`](Self::bus_ids) has to pick **one** name per bus, because a
    /// network has one node where the documents may have several: the skeleton
    /// merges galvanically-joined nodes, so the mRID → bus map is not injective
    /// and inverting it has to choose. This is the map uninverted, and it is
    /// what lets a CRAC naming one of the *other* merged nodes resolve anyway —
    /// which document named the node is the CRAC author's business, not the
    /// importer's.
    ///
    /// Includes the mRID that won, so this is the whole relation rather than a
    /// correction to it; [`Resolution`](crate::rao::Resolution) lets a canonical
    /// name win over an alias, so the overlap is harmless and the invariant is
    /// easier to state.
    ///
    /// A three-winding transformer's synthesized star point is **not** here: no
    /// document names it, so nothing can name it in a CRAC.
    pub bus_aliases: Vec<(String, usize)>,
    /// The identifier of each branch, in the crate-wide flat order: every line
    /// first, then every transformer.
    ///
    /// The mRID of the `ConductingEquipment` the branch came from —
    /// `ACLineSegment`, `SeriesCompensator`, `EquivalentBranch` or
    /// `PowerTransformer` — which is what powsybl gives an IIDM element
    /// converted from CGMES, and therefore what a CRAC written against such a
    /// network names.
    ///
    /// **A three-winding transformer is the exception**, because it becomes
    /// three branches and one mRID cannot name three things. Each leg carries
    /// its own `PowerTransformerEnd` mRID instead, so a CRAC naming the
    /// *transformer* resolves to nothing and says so through
    /// [`Resolution::unresolved`](crate::rao::Resolution) — which beats
    /// silently resolving to whichever leg happened to be built first.
    pub branch_ids: Vec<String>,
    /// The regulating controls acting on those changers, resolved onto
    /// gridoxide's own bus and branch indices. Only enabled, modelled controls
    /// appear; [`tap_report`](Self::tap_report) accounts for the rest.
    pub regulation: Vec<crate::outerloop::TapRegulation>,
    /// What the regulation import could not use.
    pub tap_report: TapRegulationReport,
    /// What generator-side voltage control did: how many buses are held, how
    /// many by more than one machine, and any target two controllers disagreed
    /// on.
    pub voltage_control: VoltageControlReport,
    /// What giving each galvanically-connected group one voltage base changed.
    /// Empty for a document whose nominals already agree, which is most of them.
    pub base_harmonization: BaseHarmonizationReport,
    /// `Terminal` mRID → the flat branch index it became and which side of it,
    /// for every two-terminal branch this conversion produced.
    ///
    /// Flat means lines first, then transformers — the crate-wide convention
    /// `branch_flow::branch_params` defines. Only the conversion knows which
    /// branches survived and in what order, which is why this is returned
    /// rather than reconstructed; [`cgmes_control_areas`] turns a `TieFlow`'s
    /// terminal into a boundary branch through it.
    pub terminal_branch: HashMap<String, (usize, crate::branch_flow::Terminal)>,
    /// Each `Terminal`'s bus, by its mRID: how equipment finds its bus whichever the topology,
    /// a `TopologicalNode` split by an open switch included.
    pub terminal_bus: HashMap<String, usize>,
    /// Each `TopologicalNode`'s bus, by its mRID. From the switches
    /// ([`CgmesTopologyMode::NodeBreakerFromEq`]) a node split by an open switch names one of
    /// its buses.
    pub node_bus: HashMap<String, usize>,
    /// Per bus, whether no injecting equipment terminates on it: no load, machine, source,
    /// shunt or compensator, connected or not. What state estimation holds at exactly zero
    /// injection; read from the model's structure, never from a snapshot's zero `p` and `q`.
    pub zero_injection: Vec<bool>,
}

/// [`cgmes_to_buses_and_branches`], keeping the tap tables.
pub fn cgmes_to_network(ds: &CimDataset, s_base_va: f64) -> Result<CgmesNetwork, CgmesError> {
    let skeleton = build_ac_bus_skeleton(ds)?;
    convert_equipment(ds, s_base_va, skeleton)
}

/// [`cgmes_to_network`], its buses from the TP's `TopologicalNode`s or from the switches as the
/// SSH sets them, every closed one merged ([`CgmesTopologyMode`]). From the switches it is the
/// same network with the same tap changers, regulation and terminals, so whatever runs on one
/// runs on the other; a model whose TP agrees with its switches gives the same answer either way.
pub fn cgmes_to_network_with(
    ds: &CimDataset,
    s_base_va: f64,
    mode: CgmesTopologyMode,
) -> Result<CgmesNetwork, CgmesError> {
    match mode.resolve(ds) {
        CgmesTopologyMode::NodeBreakerFromEq => {
            let (buses, idx_of, terms, _, _) =
                build_node_breaker_skeleton(ds, &crate::topology::RetentionPolicy::MergeAll)?;
            convert_equipment(ds, s_base_va, (buses, idx_of, terms))
        }
        _ => cgmes_to_network(ds, s_base_va),
    }
}

/// Converts a CGMES dataset's equipment onto an already-built bus skeleton.
///
/// Split out from [`cgmes_to_buses_and_branches`] so the node-breaker path
/// ([`cgmes_node_breaker_to_buses_and_branches`]) can reuse every equipment
/// loop unchanged. Nothing below this point cares how a bus came to exist —
/// it all resolves through `terms.bus(...)` — which is exactly why the two
/// skeletons are interchangeable.
/// What harmonizing the voltage bases changed, reported rather than done
/// silently — a bus's `u_rated` is the per-unit base every voltage it reports
/// is expressed in, so moving one is worth being able to see.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BaseHarmonizationReport {
    /// Galvanically-connected groups whose members declared more than one
    /// nominal voltage.
    pub groups: usize,
    /// Buses whose base was moved onto their group's.
    pub buses: usize,
    /// The nominals that were merged, in kV, as `(kept, replaced, buses)`.
    pub merged: Vec<(f64, f64, usize)>,
}

/// Gives every galvanically-connected group of buses one voltage base.
///
/// # Why this is necessary
///
/// An `ACLineSegment` has no ratio: its two ends are the same conductor and
/// therefore the same physical voltage level. Per-unit is only coherent if
/// `|V| = 1.0` means the same volts at both ends of it — that is what a
/// per-unit *base* is for.
///
/// CGMES does not guarantee that. The same physical level is declared 380 kV in
/// Belgium and 400 kV in the Netherlands, 220 kV and 225 kV either side of
/// another border, and a tie line between them is one wire with two different
/// `BaseVoltage.nominalVoltage` values on its ends. Per-unitizing that line on
/// one end's base — which is all a single base can do — leaves the two ends in
/// different per-unit systems, so a flat `1.0` profile already contains a 5%
/// step across a wire with nothing in it to make one. The solver then pushes
/// reactive power to sustain the step and the whole area comes out high.
///
/// Measured before this existed: on MicroGrid-Type1, **5 of 13 lines** span two
/// bases, and its solved voltages sat 4.4% above its own published solution
/// with a 0.96% median. Harmonizing takes that to 1.3% worst and 0.06% median.
/// FullGrid has the same 5 of 13. SmallGrid, MiniGrid, RealGrid and Svedala
/// have none and are untouched, bit for bit.
///
/// # Why it is safe to move a base
///
/// A per-unit base is a choice, not a measurement. Moving one changes the
/// per-unit numbers and leaves the volts alone, because everything that
/// converts between them reads `u_rated`:
///
/// - reported voltages are `|V| · u_rated`, so the product is invariant;
/// - a voltage setpoint is imported as `target / u_rated`, so it follows;
/// - **transformers self-correct.** [`transformer_tap`](crate::network::transformer_tap)
///   already takes the node ratings and computes `k = (u1/u2) / (u1_rated/u2_rated)`,
///   so a moved node base is absorbed by the off-nominal ratio. That is why
///   this runs *before* any branch is converted.
///
/// # The one thing it is not invariant to
///
/// That holds wherever `u_rated` is a *base*. It fails in the one place this
/// importer uses it as a stand-in for the **actual operating voltage**: the
/// `StaticVarCompensator` rating below, which turns an ohmic reactance into a
/// reactive limit through `Q ≈ V²/x` evaluated at `|V| = 1.0`. Move the base and
/// `1.0` p.u. denotes different volts, so the limit moves with it — by
/// `(400/380)² = 10.8%`, or `(225/220)² = 4.6%`.
///
/// The shunt compensators converted a few lines away look identical and are
/// **not** affected: they convert siemens to per-unit, and
/// `Q_pu = |V|_pu² · B_pu` recovers the same physical MVAr on any base. Only
/// pinning `|V| = 1` makes a base stand for a voltage.
///
/// No vendored fixture exercises it — MicroGrid-Type1's single SVC sits at
/// 225 kV, the base that is *kept*, so its rating is ±0.1 p.u. either way. An
/// SVC on the other side of such a boundary would see its rating shift, and
/// nothing would flag it.
///
/// # It adjudicates
///
/// Choosing which of two declarations to keep is a judgement about the
/// document, not arithmetic, and it rests on an inference: an `ACLineSegment`
/// has no ratio, therefore its two ends are one level, therefore a differing
/// declaration is a naming convention rather than a fact.
///
/// For 380/400 and 220/225 that is right. Where it would be wrong is a document
/// that is *itself* wrong — a line written where a transformer belongs. Then
/// this forces the two ends onto one base and the level difference disappears
/// into a model that looks entirely reasonable, where the branch-side treatment
/// below would carry both declarations through and let the discrepancy reach
/// the answer. Neither is correct, because the input is not; the difference is
/// whether to trust the declaration or the topology.
///
/// So it reports rather than choosing silently:
/// [`BaseHarmonizationReport`] names every nominal merged and how many buses
/// moved, and `examples/base_mismatch_probe.rs` prints it. Weaker than not
/// having to choose — it needs someone to look — but it is what makes a
/// mis-declared nominal noticeable rather than absorbed.
///
/// # The choice of base
///
/// The nominal the most buses in the group declare, ties going to the larger.
/// Any choice is valid; this one moves the fewest buses.
///
/// # What powsybl does
///
/// The same problem, solved in the branch instead of the bus, and it is enough
/// of a real modelling question there that it is a configuration option:
/// `LinePerUnitMode` is either `IMPEDANCE` — per-unitize on the geometric mean
/// `nV1·nV2/S_B` and fold correction terms into the two end shunts — or
/// `RATIO`, an ideal transformer of `nV1/nV2` on an otherwise ordinary line
/// (`LfBranchImpl.createLine`). Both need a branch model with per-terminal
/// shunts or a ratio, which `types::Line` deliberately has neither of. Doing it
/// in the bus base reaches the same coherent per-unit system without giving
/// every line in the crate a field that ten lines in two fixtures would ever
/// use.
fn harmonize_voltage_bases(
    ds: &CimDataset,
    terms: &TerminalIndex,
    buses: &mut [Bus],
) -> BaseHarmonizationReport {
    let n = buses.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut Vec<usize>, mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }

    // Every plain conductor, whatever its terminals' connection status: an open
    // tie is still one wire, and its two ends are still one voltage level.
    for kind in ["ACLineSegment", "SeriesCompensator"] {
        for mrid in by_type(ds, kind) {
            let (Some(a), Some(b)) = (terms.bus(mrid, 0), terms.bus(mrid, 1)) else {
                continue;
            };
            if a >= n || b >= n {
                continue;
            }
            let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
            if ra != rb {
                parent[ra] = rb;
            }
        }
    }

    let mut members: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..n {
        let root = find(&mut parent, i);
        members.entry(root).or_default().push(i);
    }

    let mut report = BaseHarmonizationReport::default();
    let mut merged: HashMap<(u64, u64), usize> = HashMap::new();
    for group in members.values() {
        // Counted in millivolts so the key is exact; nominal voltages are whole
        // numbers of volts in every document seen.
        let mut tally: HashMap<u64, usize> = HashMap::new();
        for &i in group {
            if buses[i].u_rated > 0.0 {
                *tally
                    .entry((buses[i].u_rated * 1e3).round() as u64)
                    .or_default() += 1;
            }
        }
        if tally.len() < 2 {
            continue;
        }
        let &keep_key = tally
            .iter()
            .max_by(|a, b| a.1.cmp(b.1).then(a.0.cmp(b.0)))
            .map(|(k, _)| k)
            .expect("a group with two nominals has at least one");
        let keep = keep_key as f64 / 1e3;

        report.groups += 1;
        for &i in group {
            if buses[i].u_rated > 0.0 && (buses[i].u_rated - keep).abs() > 1e-9 {
                *merged
                    .entry((
                        (keep / 1e3).round() as u64,
                        (buses[i].u_rated / 1e3).round() as u64,
                    ))
                    .or_default() += 1;
                buses[i].u_rated = keep;
                report.buses += 1;
            }
        }
    }
    report.merged = merged
        .into_iter()
        .map(|((k, r), c)| (k as f64, r as f64, c))
        .collect();
    report
        .merged
        .sort_by(|a, b| b.2.cmp(&a.2).then(b.0.total_cmp(&a.0)));
    report
}

fn convert_equipment(
    ds: &CimDataset,
    s_base_va: f64,
    skeleton: (Vec<Bus>, HashMap<String, usize>, TerminalIndex),
) -> Result<CgmesNetwork, CgmesError> {
    let (mut buses, idx_of, terms) = skeleton;
    let terminal_bus = terms.bus_of.clone();
    let node_bus = idx_of.clone();
    let mut zero_injection = zero_injection_flags(ds, &terms, buses.len());

    // Before anything reads a base. Every conversion below — line impedance,
    // transformer ratio, voltage setpoint, SVC rating — is expressed in one, and
    // a line whose two ends disagree about theirs is not a per-unit system at
    // all. See `harmonize_voltage_bases`.
    let base_harmonization = harmonize_voltage_bases(ds, &terms, &mut buses);

    // Shared by all four regulating-machine loops below, which run in two
    // separate steps: `PowerElectronicsConnection` in step 3, then
    // `SynchronousMachine`, `StaticVarCompensator` and
    // `ExternalNetworkInjection` in step 8. A bus can be held by machines of
    // different kinds, so the accumulation has to span them.
    let mut voltage_control = VoltageControl::new(buses.len());

    // --- Step 3: loads/injections (EnergyConsumer + subtypes + EquivalentInjection) ---
    // Both P and Q use CGMES's uniform SSH "load sign convention" (positive =
    // flow OUT of the node INTO the equipment, i.e. absorption) — the
    // opposite of gridoxide's own net-injection convention, hence the
    // negation of both. Every injection class follows it, machines included:
    // `RotatingMachine.q`, `StaticVarCompensator.q` and the rest are negated
    // the same way (Step 8). The fixtures agree — at every machine that holds
    // no voltage, SSH's `q` equals `SvPowerFlow.q` at its own terminal, which
    // is load sign by definition: 48 in the IGMs, 42 in RealGrid, and every
    // MicroGrid and MiniGrid one, none of them flipped.
    for mrid in by_type(ds, "EnergyConsumer") {
        let ec = own(ds, mrid, "EnergyConsumer")?;
        let Some(bus) = terms.bus(mrid, 0) else {
            continue;
        };
        if !terms.connected(mrid, 0) {
            continue;
        }
        buses[bus].p_spec += -ec.get_f64("EnergyConsumer.p").unwrap_or(0.0) * 1e6 / s_base_va;
        buses[bus].q_spec += -ec.get_f64("EnergyConsumer.q").unwrap_or(0.0) * 1e6 / s_base_va;
    }
    // ConformLoad/NonConformLoad are EnergyConsumer subtypes (real-world
    // CGMES exports overwhelmingly use these, not bare EnergyConsumer — e.g.
    // RealGrid's own EQ file has zero raw EnergyConsumer entries, only
    // ConformLoad) — `by_type` is keyed by each element's own concrete RDF
    // type, not its inheritance chain, so these need their own loop.
    for mrid in by_type(ds, "ConformLoad") {
        let cl = own(ds, mrid, "ConformLoad")?;
        let Some(bus) = terms.bus(mrid, 0) else {
            continue;
        };
        if !terms.connected(mrid, 0) {
            continue;
        }
        buses[bus].p_spec += -cl.get_f64("EnergyConsumer.p").unwrap_or(0.0) * 1e6 / s_base_va;
        buses[bus].q_spec += -cl.get_f64("EnergyConsumer.q").unwrap_or(0.0) * 1e6 / s_base_va;
    }
    for mrid in by_type(ds, "NonConformLoad") {
        let ncl = own(ds, mrid, "NonConformLoad")?;
        let Some(bus) = terms.bus(mrid, 0) else {
            continue;
        };
        if !terms.connected(mrid, 0) {
            continue;
        }
        buses[bus].p_spec += -ncl.get_f64("EnergyConsumer.p").unwrap_or(0.0) * 1e6 / s_base_va;
        buses[bus].q_spec += -ncl.get_f64("EnergyConsumer.q").unwrap_or(0.0) * 1e6 / s_base_va;
    }
    // AsynchronousMachine (an induction motor/generator): grouped here with
    // the loads, not with SynchronousMachine down in Step 8, despite sharing
    // the same RotatingMachine base — cross-checked against
    // references/powsybl-core's own AsynchronousMachineConversion, which
    // converts it to a plain IIDM Load ("we make no difference based on the
    // type (motor/generator)") with *no* sign flip at all on P0/Q0, because
    // IIDM's own Load.p0/q0 already share CGMES's load-sign convention. That
    // makes this the load-style *both-negated* case, like every other
    // injection.
    for mrid in by_type(ds, "AsynchronousMachine") {
        let am = own(ds, mrid, "AsynchronousMachine")?;
        let Some(bus) = terms.bus(mrid, 0) else {
            continue;
        };
        if !terms.connected(mrid, 0) {
            continue;
        }
        buses[bus].p_spec += -am.get_f64("RotatingMachine.p").unwrap_or(0.0) * 1e6 / s_base_va;
        buses[bus].q_spec += -am.get_f64("RotatingMachine.q").unwrap_or(0.0) * 1e6 / s_base_va;
    }
    for mrid in by_type(ds, "EquivalentInjection") {
        let ei = own(ds, mrid, "EquivalentInjection")?;
        let Some(bus) = terms.bus(mrid, 0) else {
            continue;
        };
        if !terms.connected(mrid, 0) {
            continue;
        }
        buses[bus].p_spec += -ei.get_f64("EquivalentInjection.p").unwrap_or(0.0) * 1e6 / s_base_va;
        buses[bus].q_spec += -ei.get_f64("EquivalentInjection.q").unwrap_or(0.0) * 1e6 / s_base_va;
    }
    // PowerElectronicsConnection: a renewable/inverter-based generation
    // source (wind/solar/battery via power electronics rather than a
    // rotating machine). Its `p`/`q` doc text is character-for-character
    // EquivalentInjection's ("Load sign convention... positive sign means
    // flow out from a node") — so both get negated, like every other
    // injection.
    for mrid in by_type(ds, "PowerElectronicsConnection") {
        let pec = own(ds, mrid, "PowerElectronicsConnection")?;
        let pec_connected = terms.connected(mrid, 0);
        if let Some(bus) = terms.bus(mrid, 0) {
            if pec_connected {
                buses[bus].p_spec +=
                    -pec.get_f64("PowerElectronicsConnection.p").unwrap_or(0.0) * 1e6 / s_base_va;
                buses[bus].q_spec +=
                    -pec.get_f64("PowerElectronicsConnection.q").unwrap_or(0.0) * 1e6 / s_base_va;
            }
        }

        let Some(rc_ref) = pec.get_ref("RegulatingCondEq.RegulatingControl") else {
            continue;
        };
        if !pec_connected || pec.get_bool("RegulatingCondEq.controlEnabled") != Some(true) {
            continue;
        }
        let rc = require(
            ds,
            rc_ref,
            "RegulatingControl",
            "PowerElectronicsConnection",
            mrid,
            "RegulatingControl",
        )?;
        if rc.get_bool("RegulatingControl.enabled") != Some(true) {
            continue;
        }
        let is_voltage_mode = rc
            .get_ref("RegulatingControl.mode")
            .is_some_and(|m| m.ends_with(".voltage"));
        if !is_voltage_mode {
            continue;
        }
        let Some(term_ref) = rc.get_ref("RegulatingControl.Terminal") else {
            continue;
        };
        let Some(controlled_bus) = terms.bus_via_terminal_mrid(term_ref) else {
            continue;
        };
        let target = rc
            .get_f64("RegulatingControl.targetValue")
            .ok_or_else(|| missing("RegulatingControl", rc_ref, "targetValue"))?;
        let mult = unit_multiplier(
            rc.get_ref("RegulatingControl.targetValueUnitMultiplier")
                .map(|u| u),
        );

        let q_min = pec
            .get_f64("PowerElectronicsConnection.minQ")
            .unwrap_or(-f64::INFINITY);
        let q_max = pec
            .get_f64("PowerElectronicsConnection.maxQ")
            .unwrap_or(f64::INFINITY);
        let target_pu = target * mult / buses[controlled_bus].u_rated;
        voltage_control.regulate(
            &mut buses,
            Regulation {
                controlled_bus,
                target_pu,
                q_min: if q_min.is_finite() {
                    q_min * 1e6 / s_base_va
                } else {
                    q_min
                },
                q_max: if q_max.is_finite() {
                    q_max * 1e6 / s_base_va
                } else {
                    q_max
                },
                id: mrid,
                at_bus: terms.bus(mrid, 0),
                // Negated, matching the injection written above.
                q_scheduled: -pec.get_f64("PowerElectronicsConnection.q").unwrap_or(0.0) * 1e6
                    / s_base_va,
            },
        );
    }

    // --- Step 4: lines from ACLineSegment ---
    // `r`/`x`/`bch`/`gch` are documented directly on ACLineSegment as "of the
    // entire line section" (i.e. already segment totals, not per-length
    // values) — no `Conductor.length` multiplication needed. `gch` is 0 (or
    // absent) on most real lines, but not universally: MicroGrid-BE-MAS's
    // own BE-Line_6/BE-Line_2 carry non-negligible values (several MW of
    // real power each at nominal voltage) that were silently dropped before
    // `Line` gained a `g_shunt` field — confirmed via
    // `scripts/bench/cross_validate_cgmes_microgrid_be.py`'s pypowsybl
    // cross-check, where the missing MW surfaced as slack-relative-angle
    // error at the electrically-downstream StaticVarCompensator bus (a
    // voltage-magnitude-pinned bus has no equivalent slack for an active-
    // power mismatch, only a reactive one).
    //
    // `types::Line` has no status field (unlike `types::Transformer`), so a
    // half-open line (one end disconnected) is folded into a self-loop
    // shunt-only Line at the connected end, and a fully-open one is skipped
    // — mirroring pgm.rs's own from_status/to_status handling for `Line`,
    // needed here because RealGrid genuinely has `Terminal.connected=false`
    // entries (a real de-energized/switched-out snapshot, not a decode gap).
    /// `(index, carries through flow)` for the line pushed, or `None` when both
    /// ends are disconnected and nothing was pushed.
    ///
    /// The two halves are separate because a half-open line **is** pushed — as
    /// a shunt-only self-loop — and so needs an identifier like any other
    /// branch, but carries no through flow and can therefore never be an area
    /// boundary, so it is deliberately not mapped from a `Terminal`. Returning
    /// one `Option` for both conflated "nothing was pushed" with "nothing to
    /// map", and left every half-open line nameless.
    fn push_status_aware_line(
        lines: &mut Vec<Line>,
        from: usize,
        to: usize,
        from_conn: bool,
        to_conn: bool,
        r: f64,
        x: f64,
        b_shunt: f64,
        g_shunt: f64,
    ) -> Option<(usize, bool)> {
        match (from_conn, to_conn) {
            (true, true) => {
                // A jumper exported as a very short `ACLineSegment` would put an
                // unbounded admittance into the Y-bus; see
                // `topology::ZERO_IMPEDANCE_THRESHOLD`. Measured across every committed
                // CGMES fixture the smallest branch is 2.92e-6 p.u., some 30x
                // above the threshold, so this changes nothing modelled today
                // and exists for exports that are less well behaved.
                let (r, x) = crate::topology::clamp_branch_impedance(r, x);
                lines.push(Line {
                    from,
                    to,
                    r,
                    x,
                    b_shunt,
                    g_shunt,
                });
                Some((lines.len() - 1, true))
            }
            // A half-open line becomes a shunt-only self-loop at the connected
            // end. It carries no through flow, so it can never be an area
            // boundary and is deliberately not mapped — but it is a branch, and
            // it is named.
            (true, false) => {
                lines.push(Line {
                    from,
                    to: from,
                    r: 0.0,
                    x: 0.0,
                    b_shunt,
                    g_shunt,
                });
                Some((lines.len() - 1, false))
            }
            (false, true) => {
                lines.push(Line {
                    from: to,
                    to,
                    r: 0.0,
                    x: 0.0,
                    b_shunt,
                    g_shunt,
                });
                Some((lines.len() - 1, false))
            }
            (false, false) => None,
        }
    }

    let mut lines: Vec<Line> = Vec::new();
    // Parallel to `lines`: the equipment mRID each came from. Recorded beside
    // the push rather than re-derived, because `push_status_aware_line` decides
    // whether a branch survives at all.
    let mut line_ids: Vec<String> = Vec::new();
    // Terminal mRID -> (branch index within `lines`, which side it became).
    // Built here because only the conversion knows which branches survived and
    // in what order; `cgmes_control_areas` needs it to turn a `TieFlow`'s
    // terminal into a boundary branch.
    let mut line_terminal: HashMap<String, (usize, crate::branch_flow::Terminal)> = HashMap::new();
    let record_line =
        |terms: &TerminalIndex,
         line_terminal: &mut HashMap<String, (usize, crate::branch_flow::Terminal)>,
         line_ids: &mut Vec<String>,
         mrid: &str,
         pushed: Option<(usize, bool)>| {
            let Some((idx, through)) = pushed else { return };
            if line_ids.len() <= idx {
                line_ids.resize(idx + 1, String::new());
            }
            line_ids[idx] = mrid.to_string();
            if !through {
                return;
            }
            let Some(ts) = terms.by_equipment.get(mrid) else {
                return;
            };
            for (which, side) in [
                (0, crate::branch_flow::Terminal::From),
                (1, crate::branch_flow::Terminal::To),
            ] {
                if let Some(t) = ts.get(which) {
                    line_terminal.insert(t.clone(), (idx, side));
                }
            }
        };

    // Sorted by mRID before conversion, for the reason the transformer loop
    // below states and by the same remedy: `CimDataset::merge` iterates a
    // hash map of entries, so `by_type` accumulates in hash order for every
    // element first seen in a merged profile — and a CGMES import is almost
    // always several files merged. Left alone under cimoxide 0.3, whose maps
    // were seeded per instance, the line list, every flat branch index derived
    // from it, and every identifier those indices are looked up by came out in
    // a different order on each run of the same program against the same
    // files (see [`sorted_mrids`]). Nothing asserted on a line index, so it
    // never surfaced; it surfaces the moment a branch has a name.
    for mrid in sorted_mrids(ds, "ACLineSegment") {
        let mrid = mrid.as_str();
        let ln = own(ds, mrid, "ACLineSegment")?;
        let (Some(from), Some(to)) = (terms.bus(mrid, 0), terms.bus(mrid, 1)) else {
            continue;
        };
        let u_rated = buses[from].u_rated;
        let z_base = u_rated * u_rated / s_base_va;
        let y_base = 1.0 / z_base;
        let pushed = push_status_aware_line(
            &mut lines,
            from,
            to,
            terms.connected(mrid, 0),
            terms.connected(mrid, 1),
            ln.get_f64("ACLineSegment.r").unwrap_or(0.0) / z_base,
            ln.get_f64("ACLineSegment.x").unwrap_or(0.0) / z_base,
            ln.get_f64("ACLineSegment.bch").unwrap_or(0.0) / y_base,
            ln.get_f64("ACLineSegment.gch").unwrap_or(0.0) / y_base,
        );
        record_line(&terms, &mut line_terminal, &mut line_ids, mrid, pushed);
    }
    // SeriesCompensator: a distinct 2-terminal CIM class from ACLineSegment
    // ("a series capacitor or reactor... without charging susceptance" per
    // its own doc comment) — same conversion, minus the shunt terms (it has
    // no bch/gch fields at all, unlike ACLineSegment).
    for mrid in sorted_mrids(ds, "SeriesCompensator") {
        let mrid = mrid.as_str();
        let sc = own(ds, mrid, "SeriesCompensator")?;
        let (Some(from), Some(to)) = (terms.bus(mrid, 0), terms.bus(mrid, 1)) else {
            continue;
        };
        let u_rated = buses[from].u_rated;
        let z_base = u_rated * u_rated / s_base_va;
        let pushed = push_status_aware_line(
            &mut lines,
            from,
            to,
            terms.connected(mrid, 0),
            terms.connected(mrid, 1),
            sc.get_f64("SeriesCompensator.r").unwrap_or(0.0) / z_base,
            sc.get_f64("SeriesCompensator.x").unwrap_or(0.0) / z_base,
            0.0,
            0.0,
        );
        record_line(&terms, &mut line_terminal, &mut line_ids, mrid, pushed);
    }
    // EquivalentBranch: a simplified series-impedance stand-in for a
    // reduced/boundary part of the network (an `EquivalentNetwork`
    // container) — same shape as ACLineSegment, using the primary `r`/`x`
    // (not the `r21`/`x21`/`negative*`/`zero*` directional variants, which
    // FullGrid's own instance leaves equal to `r`/`x` anyway).
    for mrid in sorted_mrids(ds, "EquivalentBranch") {
        let mrid = mrid.as_str();
        let eb = own(ds, mrid, "EquivalentBranch")?;
        let (Some(from), Some(to)) = (terms.bus(mrid, 0), terms.bus(mrid, 1)) else {
            continue;
        };
        let u_rated = buses[from].u_rated;
        let z_base = u_rated * u_rated / s_base_va;
        let pushed = push_status_aware_line(
            &mut lines,
            from,
            to,
            terms.connected(mrid, 0),
            terms.connected(mrid, 1),
            eb.get_f64("EquivalentBranch.r").unwrap_or(0.0) / z_base,
            eb.get_f64("EquivalentBranch.x").unwrap_or(0.0) / z_base,
            0.0,
            0.0,
        );
        record_line(&terms, &mut line_terminal, &mut line_ids, mrid, pushed);
    }

    // --- Steps 5+6: transformers (2- and 3-winding) ---
    let tap_index = TapChangerIndex::build(ds);
    let mut ends_by_pt: HashMap<String, Vec<&Element>> = HashMap::new();
    for mrid in by_type(ds, "PowerTransformerEnd") {
        let end = own(ds, mrid, "PowerTransformerEnd")?;
        let Some(pt) = end.get_ref("PowerTransformerEnd.PowerTransformer") else {
            return Err(missing("PowerTransformerEnd", mrid, "PowerTransformer"));
        };
        ends_by_pt.entry(pt.to_string()).or_default().push(end);
    }

    // Star points, which are synthesized rather than read: `(bus index, id)`.
    let mut star_bus_ids: Vec<(usize, String)> = Vec::new();
    let mut transformers: Vec<Transformer> = Vec::new();
    // Parallel to `transformers`: the mRID each is named by. The
    // `PowerTransformer` for a two-winding one; the `PowerTransformerEnd` for
    // each leg of a three-winding one, since one mRID cannot name three
    // branches. See [`CgmesNetwork::branch_ids`].
    let mut transformer_ids: Vec<String> = Vec::new();
    let mut tap_changers: Vec<Option<crate::types::TapChanger>> = Vec::new();
    // Parallel to `transformers`: the `PowerTransformerEnd` whose tap changer
    // produced the table, and each end's terminal with the side it became.
    // Both are needed to resolve a `TapChangerControl` — one to find the
    // transformer, the other to find the branch flow an `activePower` control
    // regulates — and both are known here rather than inside the builders.
    let mut changer_end: Vec<Option<String>> = Vec::new();
    let mut terminal_sides: Vec<Vec<(String, crate::branch_flow::Terminal)>> = Vec::new();
    // Sorted by mRID before conversion. `HashMap` iteration order is
    // randomized per process, so without this the transformer list — and every
    // flat branch index derived from it — comes out in a different order on
    // every run of the same program against the same file. Nothing asserted on
    // a transformer index, so it never surfaced as a failure; it would have
    // surfaced as an irreproducible `TapRegulation.branch`, and as a RAO
    // decision that names a different element each run.
    let mut ends_by_pt: Vec<(String, Vec<&Element>)> = ends_by_pt.into_iter().collect();
    ends_by_pt.sort_by(|a, b| a.0.cmp(&b.0));
    for (pt_mrid, mut ends) in ends_by_pt {
        ends.sort_by_key(|e| e.get_i64("TransformerEnd.endNumber").unwrap_or(0));
        // An end whose terminal has no bus is off the network (see
        // `TerminalIndex::build`), so its tap changer is not read: the SSH has
        // no reason to carry one for a transformer out of the case.
        let off_network = |end: &&Element| {
            end.get_ref("TransformerEnd.Terminal")
                .is_some_and(|t| terms.bus_via_terminal_mrid(t).is_none())
        };
        match ends.len() {
            // Conducts nothing without both ends, as a line does.
            2 if ends.iter().any(|e| off_network(e)) => {}
            // The windings left still couple through the star point.
            3 if ends.iter().filter(|e| !off_network(e)).count() < 2 => {}
            2 => {
                let (t, c) = build_two_winding(
                    ds, &tap_index, &terms, &buses, &pt_mrid, ends[0], ends[1], s_base_va,
                )?;
                transformers.push(t);
                transformer_ids.push(pt_mrid.clone());
                tap_changers.push(c);
                changer_end.push(
                    [ends[0], ends[1]]
                        .iter()
                        .find(|e| tap_index.has_changer(e.mrid()))
                        .map(|e| e.mrid().to_string()),
                );
                // `build_two_winding` fixes `to` to end 1's bus and `from` to
                // end 2's, whichever end the changer is physically on.
                terminal_sides.push(
                    [
                        (ends[0], crate::branch_flow::Terminal::To),
                        (ends[1], crate::branch_flow::Terminal::From),
                    ]
                    .iter()
                    .filter_map(|(e, side)| {
                        e.get_ref("TransformerEnd.Terminal")
                            .map(|t| (t.to_string(), *side))
                    })
                    .collect(),
                );
            }
            3 => {
                // `buses.len()` alone is the next free index — it already
                // reflects every star bus pushed by a *previous* iteration
                // of this same loop, so adding a separate running counter
                // on top (as this used to) double-counts them: the second
                // 3-winding transformer in a model with more than one would
                // get a star bus index one past the actual end of `buses`,
                // corrupting the Y-bus with an out-of-range reference
                // (confirmed via MiniGrid's own conformance fixture, the
                // first real multi-3-winding-transformer case this
                // converter was tried against).
                let star_idx = buses.len();
                star_bus_ids.push((star_idx, format!("{pt_mrid}_star")));
                buses.push(Bus {
                    idx: star_idx,
                    bus_type: BusType::PQ,
                    voltage_mag: 1.0,
                    voltage_ang: 0.0,
                    p_spec: 0.0,
                    q_spec: 0.0,
                    q_min: -f64::INFINITY,
                    q_max: f64::INFINITY,
                    u_rated: ends[0]
                        .get_f64("PowerTransformerEnd.ratedU")
                        .unwrap_or(1e-3)
                        * 1e3,
                    zip_terms: Vec::new(),
                });
                for end in ends.iter().filter(|e| !off_network(e)) {
                    let (t, c) =
                        build_star_leg(ds, &tap_index, &terms, &buses, end, star_idx, s_base_va)?;
                    transformers.push(t);
                    transformer_ids.push(end.mrid().to_string());
                    tap_changers.push(c);
                    changer_end.push(
                        tap_index
                            .has_changer(end.mrid())
                            .then(|| end.mrid().to_string()),
                    );
                    // A star leg's `to` is this end's own bus; `from` is the
                    // synthesized star point, which no terminal names.
                    terminal_sides.push(
                        end.get_ref("TransformerEnd.Terminal")
                            .map(|t| vec![(t.to_string(), crate::branch_flow::Terminal::To)])
                            .unwrap_or_default(),
                    );
                }
            }
            n => {
                return Err(CgmesError::UnsupportedTransformer {
                    mrid: pt_mrid,
                    reason: format!("{n} PowerTransformerEnds (only 2 or 3 supported)"),
                });
            }
        }
    }

    // --- Step 7: shunts (LinearShuntCompensator + NonlinearShuntCompensator) ---
    let mut shunts: Vec<ShuntAdm> = Vec::new();
    for mrid in by_type(ds, "LinearShuntCompensator") {
        let sc = own(ds, mrid, "LinearShuntCompensator")?;
        let Some(at) = terms.bus(mrid, 0) else {
            continue;
        };
        if !terms.connected(mrid, 0) {
            continue;
        }
        let sections = sc.get_f64("ShuntCompensator.sections").unwrap_or(0.0);
        let g = sc
            .get_f64("LinearShuntCompensator.gPerSection")
            .unwrap_or(0.0)
            * sections;
        let b = sc
            .get_f64("LinearShuntCompensator.bPerSection")
            .unwrap_or(0.0)
            * sections;
        let z_base = buses[at].u_rated * buses[at].u_rated / s_base_va;
        shunts.push(ShuntAdm {
            at,
            y: Complex::new(g, b) * z_base,
        });
    }
    for mrid in by_type(ds, "NonlinearShuntCompensator") {
        let sc = own(ds, mrid, "NonlinearShuntCompensator")?;
        let Some(at) = terms.bus(mrid, 0) else {
            continue;
        };
        if !terms.connected(mrid, 0) {
            continue;
        }
        let target_section = sc
            .get_f64("ShuntCompensator.sections")
            .unwrap_or(0.0)
            .round() as i64;
        let mut y = Complex::new(0.0, 0.0);
        for pt_mrid in by_type(ds, "NonlinearShuntCompensatorPoint") {
            let pt = own(ds, pt_mrid, "NonlinearShuntCompensatorPoint")?;
            let Some(owner) =
                pt.get_ref("NonlinearShuntCompensatorPoint.NonlinearShuntCompensator")
            else {
                continue;
            };
            if owner != *mrid {
                continue;
            }
            if pt
                .get_i64("NonlinearShuntCompensatorPoint.sectionNumber")
                .unwrap_or(-1)
                == target_section
            {
                y = Complex::new(
                    pt.get_f64("NonlinearShuntCompensatorPoint.g")
                        .unwrap_or(0.0),
                    pt.get_f64("NonlinearShuntCompensatorPoint.b")
                        .unwrap_or(0.0),
                );
                break;
            }
        }
        let z_base = buses[at].u_rated * buses[at].u_rated / s_base_va;
        shunts.push(ShuntAdm { at, y: y * z_base });
    }

    // De-energized buses: CGMES's own TopologicalIsland doc comment says
    // "only energised TopologicalNode-s shall be part of the topological
    // island" — so any TopologicalNode *not* listed in some
    // TopologicalIsland.TopologicalNodes is, by that same construction,
    // de-energized, with no need to trace connectivity ourselves. Confirmed
    // real on RealGrid, not theoretical: its own TopologicalIsland lists
    // 6051 of 6252 TopologicalNodes, leaving 201 de-energized (e.g. a
    // `ConformLoad` with `Terminal.connected=false` and nothing else
    // attached, which would otherwise leave an all-zero row in the
    // Jacobian) — mirrors pgm.rs's own `energized_node_ids` treatment
    // ("Nodes with no path to any active source... reported at zero voltage
    // and excluded from the NR solve by modelling them as a fixed
    // (Slack-like) bus at V=0").
    // A dataset without an SV has no islands at all: nothing says a node is
    // dead, so every one is energized, and the solve finds what isn't.
    let islands = !by_type(ds, "TopologicalIsland").is_empty();
    let mut energized = vec![!islands; buses.len()];
    for mrid in by_type(ds, "TopologicalIsland") {
        let ti = own(ds, mrid, "TopologicalIsland")?;
        for tn in ti.get_refs("TopologicalIsland.TopologicalNodes") {
            if let Some(&idx) = idx_of.get(tn) {
                energized[idx] = true;
            }
        }
    }
    // Synthesized buses (3-winding star points, boundary ConnectivityNodes)
    // have no TopologicalNode/TopologicalIsland membership of their own —
    // treat them as energized by default (their own physical leg/injection
    // determines whether they end up isolated, not island membership).
    // Identified by NOT being any `idx_of` value (i.e. no real
    // `TopologicalNode` maps to that bus index) rather than by position
    // (`buses.len()..tn_mrids.len()` used to be exactly the synthesized
    // range, back when every real `TopologicalNode` bus kept its own
    // distinct index — no longer true once Step 2.5 merges some of them
    // together, which can leave a synthesized bus's index anywhere).
    let tn_backed_indices: std::collections::HashSet<usize> = idx_of.values().copied().collect();
    for (i, energized) in energized.iter_mut().enumerate() {
        if !tn_backed_indices.contains(&i) {
            *energized = true;
        }
    }
    for (i, bus) in buses.iter_mut().enumerate() {
        if !energized[i] {
            bus.bus_type = BusType::Slack;
            bus.voltage_mag = 0.0;
            bus.p_spec = 0.0;
            bus.q_spec = 0.0;
        }
    }

    // --- Step 8: slack/PV assignment ---
    // PV upgrade: a SynchronousMachine with an active (mode=voltage, enabled
    // on both the control and the machine) RegulatingControl pins the
    // *controlled* bus's voltage (RegulatingControl.Terminal, which can
    // differ from the machine's own terminal for remote voltage control) —
    // mirrors pgm.rs's `voltage_regulator` handling, reading CGMES's own
    // fields instead.
    // Per-bus machine production, accumulated beside the injection it comes
    // from. Signed here and clamped at the end, which is the same order
    // `src/ucte.rs:862` does it in: a bus whose machines net out to consumption
    // has no share of an upward imbalance, but one machine pumping does not
    // cancel another's participation before the totals are in.
    let mut generation: Vec<f64> = vec![0.0; buses.len()];
    for mrid in by_type(ds, "SynchronousMachine") {
        let sm = own(ds, mrid, "SynchronousMachine")?;
        // `Equipment.inService` is independent of terminal connectivity, and a
        // machine can be out of service while its terminals stay connected and
        // its `RegulatingCondEq.controlEnabled` stays `true` — Svedala's
        // `_f4cde1f4` is exactly that (`inService=false`, `controlEnabled=true`,
        // `p=q=0`, a 21 kV target still recorded on its RegulatingControl).
        // A machine that isn't in service can't hold a voltage setpoint, so
        // honoring `controlEnabled` alone pinned that bus to 21.000 kV against
        // the fixture's own published 20.134 kV — Svedala's single worst bus.
        // The same applies to its P/Q injection, hence gating both.
        let machine_in_service = equipment_in_service(
            sm.get_bool("Equipment.inService"),
            sm.get_bool("Equipment.normallyInService"),
        );
        let machine_connected = terms.connected(mrid, 0) && machine_in_service;
        if let Some(bus) = terms.bus(mrid, 0) {
            if machine_connected {
                let p = sm.get_f64("RotatingMachine.p").unwrap_or(0.0);
                let q = sm.get_f64("RotatingMachine.q").unwrap_or(0.0);
                buses[bus].p_spec += -p * 1e6 / s_base_va;
                buses[bus].q_spec += -q * 1e6 / s_base_va;
                if let Some(g) = generation.get_mut(bus) {
                    *g += -p * 1e6 / s_base_va;
                }
            }
        }

        let Some(rc_ref) = sm.get_ref("RegulatingCondEq.RegulatingControl") else {
            continue;
        };
        if !machine_connected || sm.get_bool("RegulatingCondEq.controlEnabled") != Some(true) {
            continue;
        }
        let rc = require(
            ds,
            rc_ref,
            "RegulatingControl",
            "SynchronousMachine",
            mrid,
            "RegulatingControl",
        )?;
        if rc.get_bool("RegulatingControl.enabled") != Some(true) {
            continue;
        }
        let is_voltage_mode = rc
            .get_ref("RegulatingControl.mode")
            .is_some_and(|m| m.ends_with(".voltage"));
        if !is_voltage_mode {
            continue;
        }
        let Some(term_ref) = rc.get_ref("RegulatingControl.Terminal") else {
            continue;
        };
        let Some(controlled_bus) = terms.bus_via_terminal_mrid(term_ref) else {
            continue;
        };
        let target = rc
            .get_f64("RegulatingControl.targetValue")
            .ok_or_else(|| missing("RegulatingControl", rc_ref, "targetValue"))?;
        let mult = unit_multiplier(
            rc.get_ref("RegulatingControl.targetValueUnitMultiplier")
                .map(|u| u),
        );

        let q_min = sm
            .get_f64("SynchronousMachine.minQ")
            .unwrap_or(-f64::INFINITY);
        let q_max = sm
            .get_f64("SynchronousMachine.maxQ")
            .unwrap_or(f64::INFINITY);
        let target_pu = target * mult / buses[controlled_bus].u_rated;
        voltage_control.regulate(
            &mut buses,
            Regulation {
                controlled_bus,
                target_pu,
                q_min: if q_min.is_finite() {
                    q_min * 1e6 / s_base_va
                } else {
                    q_min
                },
                q_max: if q_max.is_finite() {
                    q_max * 1e6 / s_base_va
                } else {
                    q_max
                },
                id: mrid,
                at_bus: terms.bus(mrid, 0),
                q_scheduled: -sm.get_f64("RotatingMachine.q").unwrap_or(0.0) * 1e6 / s_base_va,
            },
        );
    }

    // StaticVarCompensator: same RegulatingCondEq/RegulatingControl pattern as
    // SynchronousMachine above (a voltage-mode, enabled RegulatingControl
    // pins the *controlled* bus's voltage), minus any active-power term — an
    // SVC is a pure reactive-power device. Falls back to a fixed Q injection,
    // load sign like every other one (see Step 3), when the SVC isn't
    // actively voltage-regulating.
    for mrid in by_type(ds, "StaticVarCompensator") {
        let sc = own(ds, mrid, "StaticVarCompensator")?;
        let svc_connected = terms.connected(mrid, 0);
        let own_bus = terms.bus(mrid, 0);
        if let Some(bus) = own_bus {
            if svc_connected {
                buses[bus].q_spec +=
                    -sc.get_f64("StaticVarCompensator.q").unwrap_or(0.0) * 1e6 / s_base_va;
            }
        }

        let Some(rc_ref) = sc.get_ref("RegulatingCondEq.RegulatingControl") else {
            continue;
        };
        if !svc_connected || sc.get_bool("RegulatingCondEq.controlEnabled") != Some(true) {
            continue;
        }
        let rc = require(
            ds,
            rc_ref,
            "RegulatingControl",
            "StaticVarCompensator",
            mrid,
            "RegulatingControl",
        )?;
        if rc.get_bool("RegulatingControl.enabled") != Some(true) {
            continue;
        }
        let is_voltage_mode = rc
            .get_ref("RegulatingControl.mode")
            .is_some_and(|m| m.ends_with(".voltage"));
        if !is_voltage_mode {
            continue;
        }
        let Some(term_ref) = rc.get_ref("RegulatingControl.Terminal") else {
            continue;
        };
        let Some(controlled_bus) = terms.bus_via_terminal_mrid(term_ref) else {
            continue;
        };
        let target = rc
            .get_f64("RegulatingControl.targetValue")
            .ok_or_else(|| missing("RegulatingControl", rc_ref, "targetValue"))?;
        let mult = unit_multiplier(
            rc.get_ref("RegulatingControl.targetValueUnitMultiplier")
                .map(|u| u),
        );

        // capacitiveRating/inductiveRating are REACTANCE ratings in ohms,
        // not MVAr — despite the doc text reading "at maximum ... reactive
        // power", cross-checked directly against references/powsybl-core's
        // own StaticVarCompensatorConversion.getB(), which computes
        // susceptance as `1 / rating` before ever reaching a power
        // quantity (confirmed empirically too: treating a real BE-MAS
        // fixture's 5062.5 as already-MVAr gives an absurd ~5 GVAr rating
        // for a single substation SVC; treating it as ohms gives a
        // physically sensible ~10 MVAr). Converted to a per-unit Q rating
        // via Q ≈ V²·B ≈ B_pu at V≈1pu (the same flat-voltage
        // approximation SynchronousMachine's own min_q/max_q already make
        // above), using z_base anchored to the SVC's *own* physical bus —
        // not necessarily `controlled_bus`, if regulation is remote.
        let z_base = own_bus.map(|b| buses[b].u_rated * buses[b].u_rated / s_base_va);
        // Already per-unit (z_base/x is a dimensionless ohm/ohm ratio) —
        // unlike SynchronousMachine's/StaticVarCompensator's own P/Q
        // injection above, no further `* 1e6 / s_base_va` MVAr-to-pu
        // conversion applies here.
        let q_min = match (sc.get_f64("StaticVarCompensator.inductiveRating"), z_base) {
            (Some(x), Some(zb)) if x != 0.0 => zb / x,
            _ => -f64::INFINITY,
        };
        let q_max = match (sc.get_f64("StaticVarCompensator.capacitiveRating"), z_base) {
            (Some(x), Some(zb)) if x != 0.0 => zb / x,
            _ => f64::INFINITY,
        };
        let target_pu = target * mult / buses[controlled_bus].u_rated;
        if sc
            .get_f64("StaticVarCompensator.slope")
            .is_some_and(|slope| slope != 0.0)
        {
            voltage_control.droop[controlled_bus] = true;
        }
        voltage_control.regulate(
            &mut buses,
            Regulation {
                controlled_bus,
                target_pu,
                // Already per-unit — see the rating conversion above.
                q_min,
                q_max,
                id: mrid,
                at_bus: own_bus,
                q_scheduled: -sc.get_f64("StaticVarCompensator.q").unwrap_or(0.0) * 1e6 / s_base_va,
            },
        );
    }

    // ExternalNetworkInjection: CIM describes it as "used for IEC 60909
    // [short-circuit] calculations", but it also carries load-flow P/Q and
    // an optional RegulatingControl — cross-checked against
    // `references/powsybl-core`'s own `ExternalNetworkInjectionConversion`,
    // which negates *both* P and Q (`targetP = -p, targetQ = -q`). That's
    // the load sign every injection has (Step 3 above).
    for mrid in by_type(ds, "ExternalNetworkInjection") {
        let eni = own(ds, mrid, "ExternalNetworkInjection")?;
        let eni_connected = terms.connected(mrid, 0);
        if let Some(bus) = terms.bus(mrid, 0) {
            if eni_connected {
                buses[bus].p_spec +=
                    -eni.get_f64("ExternalNetworkInjection.p").unwrap_or(0.0) * 1e6 / s_base_va;
                buses[bus].q_spec +=
                    -eni.get_f64("ExternalNetworkInjection.q").unwrap_or(0.0) * 1e6 / s_base_va;
            }
        }

        let Some(rc_ref) = eni.get_ref("RegulatingCondEq.RegulatingControl") else {
            continue;
        };
        if !eni_connected || eni.get_bool("RegulatingCondEq.controlEnabled") != Some(true) {
            continue;
        }
        let rc = require(
            ds,
            rc_ref,
            "RegulatingControl",
            "ExternalNetworkInjection",
            mrid,
            "RegulatingControl",
        )?;
        if rc.get_bool("RegulatingControl.enabled") != Some(true) {
            continue;
        }
        let is_voltage_mode = rc
            .get_ref("RegulatingControl.mode")
            .is_some_and(|m| m.ends_with(".voltage"));
        if !is_voltage_mode {
            continue;
        }
        let Some(term_ref) = rc.get_ref("RegulatingControl.Terminal") else {
            continue;
        };
        let Some(controlled_bus) = terms.bus_via_terminal_mrid(term_ref) else {
            continue;
        };
        let target = rc
            .get_f64("RegulatingControl.targetValue")
            .ok_or_else(|| missing("RegulatingControl", rc_ref, "targetValue"))?;
        let mult = unit_multiplier(
            rc.get_ref("RegulatingControl.targetValueUnitMultiplier")
                .map(|u| u),
        );

        let q_min = eni
            .get_f64("ExternalNetworkInjection.minQ")
            .unwrap_or(-f64::INFINITY);
        let q_max = eni
            .get_f64("ExternalNetworkInjection.maxQ")
            .unwrap_or(f64::INFINITY);
        let target_pu = target * mult / buses[controlled_bus].u_rated;
        voltage_control.regulate(
            &mut buses,
            Regulation {
                controlled_bus,
                target_pu,
                q_min: if q_min.is_finite() {
                    q_min * 1e6 / s_base_va
                } else {
                    q_min
                },
                q_max: if q_max.is_finite() {
                    q_max * 1e6 / s_base_va
                } else {
                    q_max
                },
                id: mrid,
                at_bus: terms.bus(mrid, 0),
                // Negated, matching the injection written above.
                q_scheduled: -eni.get_f64("ExternalNetworkInjection.q").unwrap_or(0.0) * 1e6
                    / s_base_va,
            },
        );
    }

    // Slack: each TopologicalIsland's own angle reference, applied last so it
    // wins over any PV upgrade that happened to land on the same bus. CGMES
    // explicitly supports more than one TopologicalIsland in a single
    // submitted model (e.g. genuinely separate synchronous areas), each with
    // its own AngleRefTopologicalNode — so every one is marked here, not
    // just the first found. (Previously this `break`d after the first
    // resolvable reference, silently discarding any other island's own
    // reference bus — a real bug, though one that happened to not affect any
    // fixture validated so far, since none of them declare more than one
    // island. Any island that ends up with no Slack bus at all — malformed
    // data, not this fixture set — falls through to
    // `network::mark_unreferenced_islands`'s generic handling downstream.)
    let mut slack_indices: Vec<usize> = Vec::new();
    // Paired with each slack bus's own *original* AngleRefTopologicalNode
    // mrid (not re-derived from `tn_mrids[idx]` below — `idx` is a
    // post-Step-2.5 (post-switch-merge) index, and `tn_mrids` is still the
    // pre-merge list in its original order, so indexing it with a post-merge
    // idx picks out an unrelated TopologicalNode whenever any merging
    // happened at all. A real bug, caught on FullGrid: it fed some other
    // bus's `SvVoltage.v` into the slack's `voltage_mag`, producing a
    // nonsensical ~10-20x-scale starting voltage — and since which
    // TopologicalNode landed at that numeric index depended on de-
    // duplicated `HashMap`-iteration-order effects elsewhere, WHICH bus
    // ended up corrupted varied from run to run.)
    let mut slack_angle_ref_mrid: Vec<String> = Vec::new();
    // What each reference bus was before it became one, and the size of the
    // largest island naming it, for `assemble_merged_references`.
    let mut before_reference: HashMap<usize, ReferenceBus> = HashMap::new();
    for mrid in sorted_mrids(ds, "TopologicalIsland") {
        let ti = own(ds, &mrid, "TopologicalIsland")?;
        if let Some(tn_ref) = ti.get_ref("TopologicalIsland.AngleRefTopologicalNode") {
            if let Some(&idx) = idx_of.get(tn_ref) {
                let island_size = ti.get_refs("TopologicalIsland.TopologicalNodes").len();
                before_reference
                    .entry(idx)
                    .and_modify(|r| r.island_size = r.island_size.max(island_size))
                    .or_insert(ReferenceBus {
                        bus_type: buses[idx].bus_type,
                        voltage_mag: buses[idx].voltage_mag,
                        voltage_ang: buses[idx].voltage_ang,
                        island_size,
                    });
                buses[idx].bus_type = BusType::Slack;
                slack_indices.push(idx);
                slack_angle_ref_mrid.push(tn_ref.to_string());
            }
        }
    }
    // Without an SV, no island names a reference: SSH's own choice stands in,
    // the in-service machine of the highest `referencePriority` (1 the
    // highest, 0 "don't care"). A model straight from a planning tool or a
    // converter has no SV yet, and is no less solvable for it. Islands other
    // than this machine's get no reference here, as islands an SV leaves out
    // don't.
    if slack_indices.is_empty()
        && let Some(idx) = reference_by_priority(ds, &terms)
    {
        before_reference.insert(
            idx,
            ReferenceBus {
                bus_type: buses[idx].bus_type,
                voltage_mag: buses[idx].voltage_mag,
                voltage_ang: buses[idx].voltage_ang,
                island_size: by_type(ds, "TopologicalNode").len(),
            },
        );
        buses[idx].bus_type = BusType::Slack;
        slack_indices.push(idx);
        // No SV to take the angle from: the loop below finds nothing for it.
        slack_angle_ref_mrid.push(String::new());
    }
    if slack_indices.is_empty() {
        return Err(CgmesError::NoAngleReference);
    }

    // Each slack bus's angle is an arbitrary global rotational reference in
    // AC power flow — only relative angles between buses are physically
    // meaningful. A solved SV profile pins that choice to a specific value
    // (not necessarily 0°: this fixture's own reference bus is published at
    // 340.9585°, presumably to stay angle-consistent with the larger merged
    // model this area submission is part of), so matching it here for every
    // slack bus — rather than defaulting to 0° — is what actually reproduces
    // the same solution, not a fixture-specific hack.
    //
    // The magnitude is different: a machine holding the reference bus states
    // it in SSH, as its `RegulatingControl.targetValue`, which
    // `VoltageControl::regulate` has already written. SSH is the input and SV
    // the result, and an SV that isn't a solution of this SSH (a case saved
    // before it was solved, or one solved with other settings) would move
    // the reference off the setpoint the document gives it. So `SvVoltage.v`
    // only fills in a reference bus nothing holds at its target. A static var
    // compensator with a slope doesn't: it droops below its target as it
    // produces, and the solve doesn't model the slope, so the SV is the better
    // value there (MicroGrid-Type1's Belgian reference: a 229.5 kV target, a
    // 222.7 kV solution).
    for (&slack_idx, slack_mrid) in slack_indices.iter().zip(slack_angle_ref_mrid.iter()) {
        let regulated = voltage_control
            .target
            .get(slack_idx)
            .is_some_and(Option::is_some)
            && !voltage_control
                .droop
                .get(slack_idx)
                .copied()
                .unwrap_or(false);
        for mrid in by_type(ds, "SvVoltage") {
            let sv = own(ds, mrid, "SvVoltage")?;
            if sv
                .get_ref("SvVoltage.TopologicalNode")
                .is_some_and(|tn| tn == slack_mrid)
            {
                if let Some(angle_deg) = sv.get_f64("SvVoltage.angle") {
                    buses[slack_idx].voltage_ang = angle_deg.to_radians();
                }
                if let Some(v) = sv.get_f64("SvVoltage.v").filter(|_| !regulated) {
                    // SvVoltage.v is also in kV, same conversion as nominalVoltage/ratedU.
                    buses[slack_idx].voltage_mag = (v * 1e3) / buses[slack_idx].u_rated;
                }
                break;
            }
        }
    }

    assemble_merged_references(
        ds,
        &terms,
        &mut buses,
        &lines,
        &transformers,
        &before_reference,
        &generation,
        s_base_va,
    )?;

    // Built before the struct takes ownership of `lines`.
    let terminal_branch = {
        // Transformer terminals are offset onto the flat index; line ones
        // already are, being first.
        let mut map = line_terminal;
        for (i, sides) in terminal_sides.iter().enumerate() {
            for (terminal, side) in sides {
                map.insert(terminal.clone(), (lines.len() + i, *side));
            }
        }
        map
    };

    let (regulation, tap_report) = read_tap_regulation(
        ds,
        &tap_index,
        &terms,
        &buses,
        &lines,
        &tap_changers,
        &changer_end,
        &terminal_sides,
        s_base_va,
    );

    // A bus whose machines net out to consumption participates in no upward
    // imbalance, and a negative weight is not a weight.
    generation.resize(buses.len(), 0.0);
    for g in &mut generation {
        *g = g.max(0.0);
    }

    let voltage_control = voltage_control.finish(&mut buses);
    // `idx_of` maps a `TopologicalNode` mRID to a bus index, and it is **not**
    // injective: the skeleton merges galvanically-joined nodes, so several
    // mRIDs can name one bus. Inverting it therefore has to choose, and the
    // choice has to be the same on every import — taking whichever the hash
    // map happened to yield last made two imports of one model disagree about
    // the name of a merged bus while agreeing about everything else.
    //
    // The lowest-sorting of the merged mRIDs wins, and the rest are kept in
    // [`bus_aliases`](CgmesNetwork::bus_aliases) so a CRAC naming any of them
    // still resolves — one name per bus is what the *network* needs, not what
    // the documents are entitled to say.
    let mut named: Vec<(&String, usize)> = idx_of.iter().map(|(m, i)| (m, *i)).collect();
    named.sort();
    let bus_aliases: Vec<(String, usize)> = named.iter().map(|(m, i)| ((*m).clone(), *i)).collect();
    let mut bus_ids: Vec<String> = vec![String::new(); buses.len()];
    for (mrid, i) in named {
        if let Some(slot) = bus_ids.get_mut(i)
            && slot.is_empty()
        {
            *slot = mrid.clone();
        }
    }
    for (i, id) in star_bus_ids {
        if let Some(slot) = bus_ids.get_mut(i) {
            *slot = id;
        }
    }
    // Lines first, then transformers — the flat order `branch_flow::branch_params`
    // defines and every index in this crate follows.
    line_ids.resize(lines.len(), String::new());
    let branch_ids: Vec<String> = line_ids.into_iter().chain(transformer_ids).collect();
    // Conversion appends buses of its own: a three-winding transformer's star point. Nothing
    // terminates on those by construction, which is what `true` says: they are the textbook
    // zero-injection bus.
    zero_injection.resize(buses.len(), true);
    Ok(CgmesNetwork {
        zero_injection,
        bus_ids,
        bus_aliases,
        branch_ids,
        generation,
        base_harmonization,
        buses,
        lines,
        transformers,
        shunts,
        tap_changers,
        regulation,
        tap_report,
        voltage_control,
        terminal_branch,
        terminal_bus,
        node_bus,
    })
}

/// A CGMES `ControlArea` set, resolved onto gridoxide's own indices.
#[derive(Clone, Debug)]
pub struct ControlAreaImport {
    /// Area index per bus, indexed by [`Bus::idx`]; `None` for a bus no area
    /// claims. Feeds [`AreaDefinition::of_bus`](crate::outerloop::AreaDefinition::of_bus).
    pub of_bus: Vec<Option<usize>>,
    /// Scheduled net **export** per area, per-unit.
    ///
    /// CGMES states `ControlArea.netInterchange` as an *import* — "positive
    /// sign means flow in to the area" — and
    /// [`AreaDefinition::targets`](crate::outerloop::AreaDefinition::targets)
    /// is an export, so this is its negation. Getting that backwards would
    /// dispatch every area exactly the wrong way while converging perfectly
    /// happily, which is why it is stated here rather than left to a reader.
    pub targets: Vec<f64>,
    /// `pTolerance`, per-unit, per area. `None` where the file gave none.
    pub tolerances: Vec<Option<f64>>,
    /// `(mRID, name)` per area, in the order the indices above use.
    pub ids: Vec<(String, String)>,
    pub report: ControlAreaReport,
}

/// What a `ControlArea` import could not use, counted rather than dropped.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ControlAreaReport {
    /// Areas converted.
    pub areas: usize,
    /// `TieFlow` objects read.
    pub tie_flows: usize,
    /// Tie flows whose terminal named no branch this conversion produced —
    /// an open line, or equipment the converter skipped.
    pub unresolved_tie_flows: usize,
    /// Areas with no usable tie flow, so no measurable boundary. Their
    /// position cannot be measured *or* controlled.
    pub without_boundary: Vec<usize>,
    /// Areas whose SSH stated no `netInterchange`; their target is left at
    /// zero, which is a guess rather than a schedule.
    pub without_target: Vec<usize>,
    /// Buses reached from more than one area's seeds once the tie branches are
    /// cut. A contradiction in the file's own boundary; first area wins.
    pub contested_buses: usize,
    /// Buses no area claims.
    pub unassigned_buses: usize,
}

/// Reads every `ControlArea` in the dataset onto gridoxide's own bus indices.
///
/// # How membership is derived, since CGMES does not state it
///
/// CGMES defines an area by its **boundary**, not its contents: a `TieFlow`
/// names one `Terminal` per boundary point, and `ControlArea` has no list of
/// the buses inside. [`AreaInterchange`](crate::outerloop::AreaInterchange)
/// needs both — the boundary to measure the position, and the membership to
/// know whose generators to dispatch.
///
/// So membership is derived, exactly rather than heuristically: take the
/// branches the tie flows name, **cut them**, and compute the connected
/// components of what remains. Each tie flow's own terminal sits on a bus
/// inside its area, so the component holding that bus *is* that area. A
/// component reached from two areas' seeds is a contradiction in the file's own
/// boundary and is reported through
/// [`contested_buses`](ControlAreaReport::contested_buses) rather than
/// arbitrated silently.
///
/// The alternative — flooding outward from the seeds and letting areas claim
/// buses by proximity — was rejected: it happens to work on a network whose
/// areas are far apart and fails quietly on one where they are not, which is
/// the worst combination.
pub fn cgmes_control_areas(
    ds: &CimDataset,
    net: &CgmesNetwork,
    s_base_va: f64,
) -> Result<ControlAreaImport, CgmesError> {
    let n = net.buses.len();
    let mut report = ControlAreaReport::default();

    // Areas, in mRID order so the indices are stable across runs — the same
    // reason the transformer list is sorted.
    let mut area_mrids: Vec<String> = by_type(ds, "ControlArea").to_vec();
    area_mrids.sort();
    let mut ids = Vec::new();
    let mut targets = Vec::new();
    let mut tolerances = Vec::new();
    for mrid in &area_mrids {
        let ca = own(ds, mrid, "ControlArea")?;
        ids.push((
            mrid.clone(),
            ca.get_str("IdentifiedObject.name")
                .unwrap_or("")
                .to_string(),
        ));
        match ca.get_f64("ControlArea.netInterchange") {
            // Negated: CGMES states an import, `AreaDefinition` wants an export.
            Some(mw) => targets.push(-mw * 1e6 / s_base_va),
            None => {
                report.without_target.push(targets.len());
                targets.push(0.0);
            }
        }
        tolerances.push(
            ca.get_f64("ControlArea.pTolerance")
                .map(|mw| mw * 1e6 / s_base_va),
        );
    }
    report.areas = ids.len();
    let index_of = |mrid: &str| area_mrids.iter().position(|m| m == mrid);

    // Tie flows: the boundary branches, and the seed buses inside each area.
    let params = crate::branch_flow::branch_params(&net.lines, &net.transformers);
    let mut cut = vec![false; params.len()];
    let mut seeds: Vec<Vec<usize>> = vec![Vec::new(); ids.len()];
    for mrid in by_type(ds, "TieFlow") {
        let tf = own(ds, mrid, "TieFlow")?;
        report.tie_flows += 1;
        let (Some(area_ref), Some(term_ref)) = (
            tf.get_ref("TieFlow.ControlArea"),
            tf.get_ref("TieFlow.Terminal"),
        ) else {
            report.unresolved_tie_flows += 1;
            continue;
        };
        let Some(a) = index_of(area_ref) else {
            report.unresolved_tie_flows += 1;
            continue;
        };
        let Some(&(branch, side)) = net.terminal_branch.get(term_ref) else {
            report.unresolved_tie_flows += 1;
            continue;
        };
        cut[branch] = true;
        // **The far end, not this one.** A `TieFlow` names the terminal at the
        // *boundary*, which in a merged model is the X-node the two areas'
        // lines meet at — `TN_Border_AL11` carries both `NL-Line_1`'s and
        // `BE-Line_3`'s tie flow. What belongs to the area is the *equipment*;
        // the node is shared. Seeding from the named end put every area's seed
        // on the same border node, which showed up as five contested buses and
        // one area owning nothing at all.
        seeds[a].push(match side {
            crate::branch_flow::Terminal::From => params[branch].to,
            crate::branch_flow::Terminal::To => params[branch].from,
        });
    }

    // Components of the network with the tie branches removed.
    let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, bp) in params.iter().enumerate() {
        if cut[i] || bp.from == bp.to {
            continue;
        }
        adjacency[bp.from].push(bp.to);
        adjacency[bp.to].push(bp.from);
    }
    let mut component = vec![usize::MAX; n];
    let mut n_components = 0;
    for start in 0..n {
        if component[start] != usize::MAX {
            continue;
        }
        let mut stack = vec![start];
        component[start] = n_components;
        while let Some(b) = stack.pop() {
            for &next in &adjacency[b] {
                if component[next] == usize::MAX {
                    component[next] = n_components;
                    stack.push(next);
                }
            }
        }
        n_components += 1;
    }

    // Each component takes the area of whichever seed it holds.
    let mut area_of_component: Vec<Option<usize>> = vec![None; n_components];
    for (a, buses) in seeds.iter().enumerate() {
        if buses.is_empty() {
            report.without_boundary.push(a);
            continue;
        }
        for &b in buses {
            let c = component[b];
            match area_of_component[c] {
                None => area_of_component[c] = Some(a),
                Some(existing) if existing != a => report.contested_buses += 1,
                Some(_) => {}
            }
        }
    }
    let of_bus: Vec<Option<usize>> = (0..n).map(|b| area_of_component[component[b]]).collect();
    report.unassigned_buses = of_bus.iter().filter(|a| a.is_none()).count();

    Ok(ControlAreaImport {
        of_bus,
        targets,
        tolerances,
        ids,
        report,
    })
}

/// Two regulating machines asked one bus to hold different voltages.
#[derive(Clone, Debug, PartialEq)]
pub struct TargetConflict {
    pub bus: usize,
    /// The target already written at that bus, per-unit.
    pub existing: f64,
    /// What this controller asked for, per-unit.
    pub proposed: f64,
    /// The mRID of the controller that disagreed.
    pub id: String,
}

/// What generator-side voltage control did to the bus list.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VoltageControlReport {
    /// Buses held by at least one regulating machine.
    pub regulated_buses: usize,
    /// Of those, how many are held by more than one — the case whose reactive
    /// capability has to be summed rather than overwritten.
    pub shared_buses: usize,
    /// Every regulating machine the document declared, with its own bus, its
    /// own reactive capability and the bus it holds — the half the importer
    /// used to discard. Consumed by [`dispatch`](crate::dispatch).
    pub machines: Vec<RegulatingMachine>,
    /// Per bus, the reactive injection that is *not* a regulating machine's:
    /// loads, shunts written as injections, and machines holding no voltage.
    pub nonregulating_q: Vec<f64>,
    /// Controllers whose target disagreed with one already written at the same
    /// bus. Empty on every vendored fixture; reported rather than resolved,
    /// because neither answer is right — see
    /// `VoltageControl::regulate` (private).
    pub target_conflicts: Vec<TargetConflict>,
}

/// Accumulates what the regulating machines at each bus jointly hold.
///
/// # Why this exists
///
/// `SynchronousMachine`, `StaticVarCompensator`, `PowerElectronicsConnection`
/// and `ExternalNetworkInjection` each carry a `RegulatingControl`, and each
/// used to write the controlled bus's reactive limits with `=` while writing
/// its injections with `+=` — the same loop body, opposite conventions. Two
/// machines on one bus therefore contributed both their reactive power to the
/// injection but only the **last one's capability** to the limits, so the bus
/// ran with understated headroom and
/// [`ReactiveLimits`](crate::outerloop::ReactiveLimits) clamped it early.
///
/// Not rare: 62 of RealGrid's 417 voltage-regulated nodes are held by more
/// than one machine, 2 of FullGrid's 3, and 1 of MicroGrid-Type1's 5. It went
/// unnoticed because Q-limit enforcement was opt-in and library-only until the
/// outer-loop layer exposed it.
/// One machine's claim on a bus's voltage, as the importer resolved it.
///
/// A bundle rather than eight positional arguments, following `TapData` and
/// `SolveContext`: the last two fields were added when per-machine dispatch
/// needed the half the importer used to discard, and adding them positionally
/// to four call sites is how they get swapped.
struct Regulation<'a> {
    /// The bus whose voltage is held.
    controlled_bus: usize,
    target_pu: f64,
    /// This machine's own capability, per-unit.
    q_min: f64,
    q_max: f64,
    id: &'a str,
    /// Where the machine injects — `None` when its terminal resolves to no bus,
    /// which happens for a machine on a de-energized island.
    at_bus: Option<usize>,
    /// The reactive output the document scheduled for it, per-unit.
    q_scheduled: f64,
}

struct VoltageControl {
    /// Whether a bus has had any contribution yet. The first assigns (the
    /// bus starts at ±∞, which is "no limit" rather than "zero capability"),
    /// every later one adds.
    seen: Vec<bool>,
    /// The target already written at each bus, and by whom.
    target: Vec<Option<(f64, String)>>,
    controllers: Vec<usize>,
    conflicts: Vec<TargetConflict>,
    /// Every regulating machine, in the order the document yielded them.
    machines: Vec<RegulatingMachine>,
    /// Per bus, the reactive injection the regulating machines *scheduled*
    /// there. Subtracting it from the bus's total specified injection leaves
    /// the part nothing is dispatching — loads, and machines that hold no
    /// voltage — which is what the allocation has to exclude.
    scheduled_q: Vec<f64>,
    /// Buses held by a `StaticVarCompensator` with a `slope`. Its voltage
    /// droops with its reactive output, so the bus settles off the target,
    /// and the solve doesn't model the slope.
    droop: Vec<bool>,
}

impl VoltageControl {
    fn new(n: usize) -> Self {
        Self {
            seen: vec![false; n],
            target: vec![None; n],
            controllers: vec![0; n],
            conflicts: Vec::new(),
            machines: Vec::new(),
            scheduled_q: vec![0.0; n],
            droop: vec![false; n],
        }
    }

    /// One machine holding `bus` at `target_pu` with reactive capability
    /// `(q_min, q_max)`, already in per-unit.
    ///
    /// Limits **sum** across machines. Infinity propagates, which is the right
    /// reading: one machine with no stated limit makes the bus's joint
    /// capability unlimited.
    ///
    /// The target does **not** sum, and the last writer still wins. That is
    /// deliberately unchanged: no vendored fixture has two controllers
    /// disagreeing about a target — checked across MicroGrid, SmallGrid,
    /// Svedala, FullGrid and RealGrid — so any resolution rule would be
    /// untested, and picking one here would make this a behaviour change
    /// rather than the limits-only fix it is. A disagreement is recorded in
    /// [`VoltageControlReport::target_conflicts`] instead. Doing it properly
    /// means reactive dispatch inside the Newton system, which is a different
    /// job.
    fn regulate(&mut self, buses: &mut [Bus], reg: Regulation<'_>) {
        let Regulation {
            controlled_bus: bus,
            target_pu,
            q_min,
            q_max,
            id,
            at_bus,
            q_scheduled,
        } = reg;
        if buses[bus].bus_type == BusType::PQ {
            buses[bus].bus_type = BusType::PV;
        }
        if let Some((existing, _)) = &self.target[bus] {
            if (*existing - target_pu).abs() > 1e-9 {
                self.conflicts.push(TargetConflict {
                    bus,
                    existing: *existing,
                    proposed: target_pu,
                    id: id.to_string(),
                });
            }
        }
        self.target[bus] = Some((target_pu, id.to_string()));
        buses[bus].voltage_mag = target_pu;

        if self.seen[bus] {
            buses[bus].q_min += q_min;
            buses[bus].q_max += q_max;
        } else {
            buses[bus].q_min = q_min;
            buses[bus].q_max = q_max;
            self.seen[bus] = true;
        }
        self.controllers[bus] += 1;

        // The half that used to be dropped. `at_bus` is where the reactive
        // power is actually produced; for every case in the vendored corpus it
        // equals `bus`, but the two are different questions and the type says
        // so.
        if let Some(at) = at_bus {
            self.scheduled_q[at] += q_scheduled;
            self.machines.push(RegulatingMachine {
                id: id.to_string(),
                at_bus: at,
                controls_bus: bus,
                target_pu,
                q_min,
                q_max,
                q_scheduled,
                // CGMES has no per-machine reactive split key: `RegulatingControl`
                // states a target and `SynchronousMachine` a capability, and
                // nothing in the profile apportions between machines sharing a
                // target. Left `None` so `dispatch::reactive_keys` falls back to
                // capability rather than inventing a field no document has.
                key: None,
            });
        }
    }

    /// Closes the import once every injection is on its bus: the machines'
    /// summed capability becomes a bound on each held bus's net injection,
    /// shifted by what else injects there (see [`Bus::limit_net_of`]), and the
    /// report is written.
    fn finish(self, buses: &mut [Bus]) -> VoltageControlReport {
        let other = |b: &Bus| b.q_spec - self.scheduled_q.get(b.idx).copied().unwrap_or(0.0);
        for (i, seen) in self.seen.iter().enumerate() {
            if *seen {
                let o = other(&buses[i]);
                buses[i].limit_net_of(o);
            }
        }
        VoltageControlReport {
            regulated_buses: self.controllers.iter().filter(|c| **c > 0).count(),
            shared_buses: self.controllers.iter().filter(|c| **c > 1).count(),
            target_conflicts: self.conflicts,
            // What the regulating machines are *not* responsible for. The
            // solved injection at a voltage-controlled bus is its machines plus
            // whatever else sits there, and only the machines are being
            // dispatched — so the rest has to be subtracted before the split.
            // Captured here, at import, because `ReactiveLimits` overwrites
            // `q_spec` when it clamps a bus and the difference would then be
            // meaningless.
            //
            // Indexed defensively because `buses` grows *after* this
            // accumulator is sized: a three-winding transformer's star point is
            // pushed during branch conversion (see `star_idx`), so the final
            // bus list is longer than the one that existed at `new`. Those buses
            // are internal and carry no machine, hence no scheduled reactive
            // power to subtract.
            nonregulating_q: buses.iter().map(other).collect(),
            machines: self.machines,
        }
    }
}

/// What a tap-regulation import could not use, counted rather than dropped.
///
/// Follows [`LimitImportReport`]'s precedent, and for the same reason: a
/// silently dropped control is how an importer produces a plausible wrong
/// answer. A network solved with a control gridoxide never read looks exactly
/// like one solved correctly, only at the wrong voltage.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TapRegulationReport {
    /// Controls converted.
    pub converted: usize,
    /// Present but switched off, on the control or on the tap changer. Data,
    /// not an error — `PowerFlow`'s single control is one.
    pub disabled: usize,
    /// `RegulatingControl.Terminal` named no bus this dataset defines, or the
    /// changer sat on an end no converted transformer owns.
    pub unattached: usize,
    /// No `targetValue`, so there is nothing to regulate towards.
    pub without_target: usize,
    /// A mode gridoxide does not model — `reactivePower`, `currentFlow`,
    /// `admittance`, `temperature`, `powerFactor`. Recognised and counted, in
    /// the same spirit as [`LimitImportReport::skipped`].
    pub unsupported_mode: usize,
    /// An `activePower` control whose regulated terminal resolves to no branch
    /// this converter produced. Distinguished from `unattached` because the
    /// control itself is well-formed; it is the flow that cannot be located.
    pub unresolved_flow: usize,
}

/// Reads every `TapChangerControl` in the dataset onto gridoxide's own indices.
///
/// A separate pass over the dataset returning a side table plus a report, which
/// is [`cgmes_operational_limits`]'s shape and for the same reasons: the
/// conversion tuple is already at its limit, and what could not be resolved
/// deserves counting.
///
/// # Units
///
/// [`TapRegulation`](crate::outerloop::TapRegulation) is per-unit throughout,
/// so the conversion happens here where the bases are known: a `voltage`
/// target divides by the controlled bus's own `u_rated`, an `activePower`
/// target by `s_base_va`. `targetDeadband` follows its target's unit, and CGMES
/// states it as a **full width** — the controller is satisfied within half of
/// it either side, which is what the outer loop assumes.
#[allow(clippy::too_many_arguments)]
fn read_tap_regulation(
    ds: &CimDataset,
    tap_index: &TapChangerIndex,
    terms: &TerminalIndex,
    buses: &[Bus],
    lines: &[Line],
    tap_changers: &[Option<crate::types::TapChanger>],
    changer_end: &[Option<String>],
    terminal_sides: &[Vec<(String, crate::branch_flow::Terminal)>],
    s_base_va: f64,
) -> (Vec<crate::outerloop::TapRegulation>, TapRegulationReport) {
    use crate::outerloop::{RegulationMode, TapRegulation};

    let mut out = Vec::new();
    let mut report = TapRegulationReport::default();

    // Terminal mRID -> (flat branch index, side), for the `activePower` case.
    // Lines first, then transformers, matching `branch_flow::branch_params`.
    let mut flow_of: HashMap<&str, (usize, crate::branch_flow::Terminal)> = HashMap::new();
    for (i, sides) in terminal_sides.iter().enumerate() {
        for (terminal, side) in sides {
            flow_of.insert(terminal.as_str(), (lines.len() + i, *side));
        }
    }

    for (i, changer) in tap_changers.iter().enumerate() {
        if changer.is_none() {
            continue;
        }
        let Some(end_mrid) = changer_end[i].as_deref() else {
            continue;
        };
        let Some((control_mrid, control_enabled)) = tap_index.control_of(ds, end_mrid) else {
            continue;
        };
        // A changer with no `TapChangerControl` at all has a fixed position by
        // construction. FullGrid's `BE_TR2_HVDC2` is one, and it is why the
        // published SV moves a tap this importer must not.
        let Some(control_mrid) = control_mrid else {
            continue;
        };
        let Some(rc) = get(ds, &control_mrid, "TapChangerControl") else {
            report.unattached += 1;
            continue;
        };

        // Both switches must be on: the control itself, and the changer's own
        // `controlEnabled`. Either off means the position is an input.
        let enabled = control_enabled && rc.get_bool("RegulatingControl.enabled") == Some(true);
        if !enabled {
            report.disabled += 1;
            continue;
        }

        let Some(term_ref) = rc.get_ref("RegulatingControl.Terminal") else {
            report.unattached += 1;
            continue;
        };
        let Some(controlled_bus) = terms.bus_via_terminal_mrid(term_ref) else {
            report.unattached += 1;
            continue;
        };
        let Some(target) = rc.get_f64("RegulatingControl.targetValue") else {
            report.without_target += 1;
            continue;
        };
        let mult = unit_multiplier(rc.get_ref("RegulatingControl.targetValueUnitMultiplier"));
        let deadband = rc
            .get_f64("RegulatingControl.targetDeadband")
            .unwrap_or(0.0);

        let uri = rc.get_ref("RegulatingControl.mode").unwrap_or("");
        let (mode, target, deadband) = if uri.ends_with(".voltage") {
            let base = buses[controlled_bus].u_rated;
            (
                RegulationMode::Voltage,
                target * mult / base,
                deadband * mult / base,
            )
        } else if uri.ends_with(".activePower") {
            let Some(&(branch, terminal)) = flow_of.get(term_ref) else {
                report.unresolved_flow += 1;
                continue;
            };
            // `mult` already carries MW → W, exactly as it carries kV → V for
            // a voltage target: powsybl's own SSH export writes "M" here and
            // "k" there, one multiplier covering both `targetValue` and
            // `targetDeadband`. Multiplying by 1e6 again on top — which an
            // earlier draft did — put FullGrid's -65 MW target at -650000 pu.
            (
                RegulationMode::ActivePower { branch, terminal },
                target * mult / s_base_va,
                deadband * mult / s_base_va,
            )
        } else {
            report.unsupported_mode += 1;
            continue;
        };

        report.converted += 1;
        out.push(TapRegulation {
            transformer: i,
            controlled_bus,
            mode,
            target,
            deadband,
            enabled: true,
            id: control_mrid,
        });
    }

    (out, report)
}

/// Builds a 2-winding `Transformer`. Per CGMES convention (confirmed against
/// real fixture data, not assumed): for a 2-winding `PowerTransformer`, end 1
/// carries all series (r/x) and magnetizing (g/b) impedance, with end 2's
/// left at zero — so `to` is fixed to end 1's bus (the side series/shunt
/// admittance is naturally referenced to, mirroring `pgm.rs`'s own
/// "referenced to the to-side" convention) and `from` is fixed to end 2's
/// bus, regardless of which end an active tap changer is physically on.
/// When the tap changer is on end 1 (the `to` side), the complex ratio is
/// inverted before use — mirroring `network::transformer_tap`'s own
/// `tap_side`-dependent reciprocal treatment, needed because
/// `network::branch_calc_param` always scales the `from` side by `1/tap²`.
fn build_two_winding(
    ds: &CimDataset,
    tap_index: &TapChangerIndex,
    terms: &TerminalIndex,
    buses: &[Bus],
    pt_mrid: &str,
    end1: &Element,
    end2: &Element,
    s_base_va: f64,
) -> Result<(Transformer, Option<crate::types::TapChanger>), CgmesError> {
    let term1 = end1
        .get_ref("TransformerEnd.Terminal")
        .ok_or_else(|| missing("PowerTransformerEnd", end1.mrid(), "Terminal"))?;
    let term2 = end2
        .get_ref("TransformerEnd.Terminal")
        .ok_or_else(|| missing("PowerTransformerEnd", end2.mrid(), "Terminal"))?;
    let bus1 =
        terms
            .bus_via_terminal_mrid(term1)
            .ok_or_else(|| CgmesError::UnresolvedReference {
                from_type: "PowerTransformerEnd",
                from_mrid: end1.mrid().to_string(),
                field: "Terminal.TopologicalNode",
            })?;
    let bus2 =
        terms
            .bus_via_terminal_mrid(term2)
            .ok_or_else(|| CgmesError::UnresolvedReference {
                from_type: "PowerTransformerEnd",
                from_mrid: end2.mrid().to_string(),
                field: "Terminal.TopologicalNode",
            })?;

    let tap1 = tap_index.effect_for_end(
        ds,
        end1.mrid(),
        end1.get_f64("PowerTransformerEnd.x").unwrap_or(0.0),
    )?;
    let tap2 = tap_index.effect_for_end(
        ds,
        end2.mrid(),
        end2.get_f64("PowerTransformerEnd.x").unwrap_or(0.0),
    )?;
    // Which end holds the changer decides how a position composes into
    // `Transformer::tap`, so it is recorded here alongside the current step's
    // effect rather than re-derived below.
    let on_end1 = tap1.is_some();
    let (tap, x_override) = match (tap1, tap2) {
        (Some(_), Some(_)) => {
            return Err(CgmesError::UnsupportedTransformer {
                mrid: pt_mrid.to_string(),
                reason: "tap changers on both ends of a 2-winding transformer aren't supported"
                    .into(),
            });
        }
        (Some(t1), None) => (Complex::new(1.0, 0.0) / t1.tap, t1.x_override),
        (None, Some(t2)) => (t2.tap, None),
        (None, None) => (Complex::new(1.0, 0.0), None),
    };

    // End 1's r, x, g and b are ohms and siemens of its winding, which sits
    // on bus 1: the per-unit base is bus 1's, not end 1's `ratedU`. Where the
    // nameplate differs from the bus's system voltage (a 400 kV winding on a
    // 380 kV bus, a 220 kV one on 225), that is an off-nominal turns ratio,
    // which `structural` below folds into `tap`, and it doesn't rescale the
    // impedance. Basing the impedance on `ratedU` instead scaled it by
    // `(base1 / ratedU1)²`: 10% on a 400 kV winding at 380, against the UCTE
    // reader and PowSyBl alike (cimoxide's UCTE converter's cross-check).
    let r1 = end1.get_f64("PowerTransformerEnd.r").unwrap_or(0.0);
    let x1 = x_override.unwrap_or_else(|| end1.get_f64("PowerTransformerEnd.x").unwrap_or(0.0));
    if r1 == 0.0 && x1 == 0.0 {
        return Err(CgmesError::UnsupportedTransformer {
            mrid: pt_mrid.to_string(),
            reason: "end 1 has zero series impedance (expected all series impedance on end 1)"
                .into(),
        });
    }
    let g1 = end1.get_f64("PowerTransformerEnd.g").unwrap_or(0.0);
    let b1 = end1.get_f64("PowerTransformerEnd.b").unwrap_or(0.0);
    let u1 = end1
        .get_f64("PowerTransformerEnd.ratedU")
        .ok_or_else(|| missing("PowerTransformerEnd", end1.mrid(), "ratedU"))?
        * 1e3;
    let z_base = buses[bus1].u_rated * buses[bus1].u_rated / s_base_va;
    // Structural ratio: each end's own nameplate `ratedU` against the system
    // base voltage of the bus it actually sits on. Both ends contribute, and
    // for the same reason — a nameplate that differs from its bus's system
    // nominal *is* an off-nominal ideal-transformer ratio, independent of any
    // tap changer.
    //
    // Deriving it, with `from` = bus2 and `to` = bus1: at no load the physical
    // ratio across the device is `V_from / V_to = u2 / u1`, and `tap` is that
    // ratio expressed per-unit, so
    //
    //   tap = (V_from / base2) / (V_to / base1) = (u2 / base2) / (u1 / base1)
    //
    // i.e. exactly the reciprocal of `structural` below. Only the `u1 / base1`
    // half used to be applied here, which silently dropped end2's own
    // contribution whenever its nameplate differed from its bus's base — no
    // effect on a fixture where every `ratedU` equals its bus's `nominalVoltage`
    // (all of this project's hand-authored ones), but pervasive on real data:
    // 666 of RealGrid's 1,509 two-winding transformers and 4 of Svedala's 53,
    // by up to 7.2%, which showed up directly as a ~7% solved-voltage error on
    // the affected buses.
    let structural_1 = u1 / buses[bus1].u_rated;
    // A missing end2 `ratedU` means "no nameplate of its own to disagree with",
    // i.e. a unity contribution — not an error, since end2 carries no impedance.
    let structural_2 = end2
        .get_f64("PowerTransformerEnd.ratedU")
        .map_or(1.0, |u2| (u2 * 1e3) / buses[bus2].u_rated);
    let structural = structural_1 / structural_2;
    let tap = tap / structural;

    // The whole table, composed exactly as the current step above was, so that
    // reading position `step` back out of it reproduces `tap` bit for bit.
    let end_mrid = if on_end1 { end1.mrid() } else { end2.mrid() };
    let xtx = if on_end1 {
        end1.get_f64("PowerTransformerEnd.x").unwrap_or(0.0)
    } else {
        end2.get_f64("PowerTransformerEnd.x").unwrap_or(0.0)
    };
    let changer = tap_index.steps_for_end(ds, end_mrid, xtx)?.map(|raw| {
        raw.compose(
            |t| {
                if on_end1 {
                    Complex::new(1.0, 0.0) / t / structural
                } else {
                    t / structural
                }
            },
            |x| {
                // An override on end 2 is dropped by the match above, which is
                // this branch's own convention: only end 1 carries series
                // impedance, so only a changer there can move it.
                let x = if on_end1 {
                    x.unwrap_or_else(|| end1.get_f64("PowerTransformerEnd.x").unwrap_or(0.0))
                } else {
                    x1
                };
                Complex::new(z_base, 0.0) / Complex::new(r1, x)
            },
        )
    });

    Ok((
        Transformer {
            from: bus2,
            to: bus1,
            from_status: terms.connected_via_terminal_mrid(term2) as u8,
            to_status: terms.connected_via_terminal_mrid(term1) as u8,
            y_series: Complex::new(z_base, 0.0) / Complex::new(r1, x1),
            y_shunt: Complex::new(g1, b1) * z_base,
            tap,
        },
        changer,
    ))
}

/// Builds one leg of a 3-winding transformer's star equivalent: `to` = this
/// end's own physical bus (impedance naturally referenced to its own
/// `ratedU`, per CGMES's doc: "for a three Terminal PowerTransformer the
/// three ends represent a star equivalent with each leg... represented by
/// r/r0/x/x0" — i.e. each end already stands alone, unlike PGM's percentage
/// nameplate style which needs `three_winding_star_params`'s common-base
/// conversion), `from` = the synthesized star bus.
fn build_star_leg(
    ds: &CimDataset,
    tap_index: &TapChangerIndex,
    terms: &TerminalIndex,
    buses: &[Bus],
    end: &Element,
    star_idx: usize,
    s_base_va: f64,
) -> Result<(Transformer, Option<crate::types::TapChanger>), CgmesError> {
    let term = end
        .get_ref("TransformerEnd.Terminal")
        .ok_or_else(|| missing("PowerTransformerEnd", end.mrid(), "Terminal"))?;
    let bus = terms
        .bus_via_terminal_mrid(term)
        .ok_or_else(|| CgmesError::UnresolvedReference {
            from_type: "PowerTransformerEnd",
            from_mrid: end.mrid().to_string(),
            field: "Terminal.TopologicalNode",
        })?;

    let effect = tap_index.effect_for_end(
        ds,
        end.mrid(),
        end.get_f64("PowerTransformerEnd.x").unwrap_or(0.0),
    )?;
    let (tap, x_override) = match effect {
        Some(t) => (Complex::new(1.0, 0.0) / t.tap, t.x_override),
        None => (Complex::new(1.0, 0.0), None),
    };

    // The leg's ohms are its winding's, on its own bus: per unit on that bus's
    // system voltage, with a nameplate that differs folded into `tap` as a
    // structural ratio — same reasoning as `build_two_winding`.
    let r = end.get_f64("PowerTransformerEnd.r").unwrap_or(0.0);
    let x = x_override.unwrap_or_else(|| end.get_f64("PowerTransformerEnd.x").unwrap_or(0.0));
    let g = end.get_f64("PowerTransformerEnd.g").unwrap_or(0.0);
    let b = end.get_f64("PowerTransformerEnd.b").unwrap_or(0.0);
    let u = end
        .get_f64("PowerTransformerEnd.ratedU")
        .ok_or_else(|| missing("PowerTransformerEnd", end.mrid(), "ratedU"))?
        * 1e3;
    let z_base = buses[bus].u_rated * buses[bus].u_rated / s_base_va;
    let structural = u / buses[bus].u_rated;
    let tap = tap / structural;

    let changer = tap_index
        .steps_for_end(
            ds,
            end.mrid(),
            end.get_f64("PowerTransformerEnd.x").unwrap_or(0.0),
        )?
        .map(|raw| {
            raw.compose(
                |t| Complex::new(1.0, 0.0) / t / structural,
                |xo| {
                    let x =
                        xo.unwrap_or_else(|| end.get_f64("PowerTransformerEnd.x").unwrap_or(0.0));
                    Complex::new(z_base, 0.0) / Complex::new(r, x)
                },
            )
        });

    Ok((
        Transformer {
            from: star_idx,
            to: bus,
            from_status: 1, // the synthesized star bus itself is never "disconnected"
            to_status: terms.connected_via_terminal_mrid(term) as u8,
            y_series: Complex::new(z_base, 0.0) / Complex::new(r, x),
            y_shunt: Complex::new(g, b) * z_base,
            tap,
        },
        changer,
    ))
}

// ============================================================================
// HVDC (VsConverter/CsConverter + DC network) support
// ============================================================================
//
// Unlike every other Step above, DC resolution isn't folded into
// `cgmes_to_buses_and_branches` itself — it runs as a separate pass,
// `cgmes_resolve_dc_converters`, called after it, mutating the AC `buses` it
// returned in place. This is deliberate, not a layering shortcut: every
// converter control mode FullGrid actually uses (`udc`/`dcVoltage` DC-voltage
// slack, `dcCurrent` fixed DC current, `pPcc`/`activePower` fixed AC-side
// power) has its DC-side target either fully static (straight from the SSH
// profile) or a direct result of solving the DC network — none of them make
// a converter's DC-side behavior depend on the AC network's own solved
// state. So the whole DC network can be solved once, standalone, before the
// AC Newton-Raphson solve ever runs, rather than needing a generic outer
// AC<->DC coupling loop that repeatedly re-solves both sides. (A control mode
// that genuinely coupled the two — e.g. `pPccAndUdcDroop` — would need one;
// FullGrid doesn't use any, so `UnsupportedConverterControl` covers that gap
// honestly instead of silently guessing.)
//
// Once the DC network is solved, every converter's final AC-side power is
// recovered by one identity, valid for every role (slack or follower) and
// every direction (rectifying or inverting) via simple energy conservation:
//
//   Pac_absorbed = P_dc_injected + loss(Idc)
//
// where `Pac_absorbed` is in CIM's own "load sign convention" (positive =
// power flowing OUT of the AC node INTO the converter), `P_dc_injected` is
// the power the converter pushes out of its own DC terminal into the DC
// network (`V_dc * Idc`, `dc::injected_currents`' own sign convention), and
// `loss` is always >= 0 regardless of direction (it depends on `|Idc|`/
// `Idc^2`). No rectifier/inverter branch is needed anywhere in this code.

/// Ideal-switch resistance stamped for closed DC switches/breakers/
/// disconnectors, which carry no resistance field in CIM at all — small
/// relative to FullGrid's real `DCLineSegment` resistance (2.5 Ω) so it's
/// numerically negligible without ill-conditioning the small (<20-bus) dense
/// Newton solve in `dc::solve_dc_network`. Mirrors the same "ideal switch as
/// a tiny resistance" approach
/// `docs/src/powerflow/zero_impedance_branches.md` documents for AC.
const DC_SWITCH_R: f64 = 1e-4;

/// Absolute mismatch tolerance for `dc::solve_dc_network` calls below (MW/kA
/// scale, not `newton_raphson`'s p.u.-scale `1e-6`/`1e-9`). Looser than the
/// dc.rs unit tests' own `1e-9`, deliberately: those synthetic networks have
/// no `DC_SWITCH_R`-scale branches, so they're well-conditioned enough for
/// `1e-9` to be reachable in double precision. A real CGMES DC network mixes
/// `DC_SWITCH_R` (1e-4 Ω, G≈10,000) with real line resistances (2.5 Ω here,
/// G≈0.4) — a ~25,000:1 conductance ratio that amplifies rounding error
/// enough through Gaussian elimination that `1e-9` is empirically
/// unreachable on FullGrid (confirmed: it ran to `max_iter` without
/// technically converging, even though the solved voltages were already
/// correct to 6 decimal places by iteration 3 at this looser tolerance).
const DC_SOLVE_TOL: f64 = 1e-6;

/// Each equipment's terminals in `sequenceNumber` order.
#[cfg(any(feature = "opf", feature = "dynamics"))]
fn equipment_terminals(ds: &CimDataset) -> HashMap<&str, Vec<&str>> {
    let mut by_equipment: HashMap<&str, Vec<(i64, &str)>> = HashMap::new();
    for mrid in by_type(ds, "Terminal") {
        if let Some(t) = get(ds, mrid, "Terminal")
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

/// Whether the SSH has `element` hold a voltage.
#[cfg(any(feature = "opf", feature = "dynamics"))]
fn regulates_voltage(ds: &CimDataset, element: &Element) -> bool {
    element.get_bool("RegulatingCondEq.controlEnabled") == Some(true)
        && element
            .get_ref("RegulatingCondEq.RegulatingControl")
            .and_then(|rc| get(ds, rc, "RegulatingControl"))
            .is_some_and(|rc| {
                rc.get_bool("RegulatingControl.enabled") == Some(true)
                    && rc
                        .get_ref("RegulatingControl.mode")
                        .is_some_and(|m| m.ends_with(".voltage"))
            })
}

fn equipment_in_service(in_service: Option<bool>, normally_in_service: Option<bool>) -> bool {
    in_service.or(normally_in_service).unwrap_or(true)
}

/// `pole_loss_p = idleLoss + switchingLoss*|Idc_pu| + resistiveLoss*Idc_pu^2`,
/// per `ACDCConverter.poleLossP`'s own doc text. `Idc_pu` normalizes `idc_amps`
/// by a base current `I_base = baseS*1000/ratedUdc` (MVA*1000/kV = A) —
/// cross-validated against FullGrid's own data, not assumed: the Inverter
/// CsConverter's `baseS=334.6`/`ratedUdc=167.3` gives `I_base≈2000.0`,
/// matching its own explicit `CsConverter.ratedIdc=2000` almost exactly.
/// Treating `idc_amps` as already-per-unit (skipping this normalization)
/// gives an absurd ~50,000 MW "loss" at FullGrid's real Idc values (hundreds
/// of amps) — confirming the coefficients are meant to be applied to a
/// per-unit, not raw-Amp, current.
fn converter_loss_mw(
    idle: f64,
    switching: f64,
    resistive: f64,
    base_s: f64,
    rated_udc: f64,
    idc_amps: f64,
) -> f64 {
    let i_base = base_s * 1000.0 / rated_udc;
    let idc_pu = if i_base > 0.0 { idc_amps / i_base } else { 0.0 };
    idle + switching * idc_pu.abs() + resistive * idc_pu * idc_pu
}

/// What a converter's `pPccControl` mode fixes, before it's translated into
/// a `dc::DcBusRole` (which needs unit conversion — kV/kA vs. CIM's kV/A —
/// and, for `FixedAc`, the loss-curve self-consistency loop below).
#[derive(Clone, Copy)]
enum ConverterRole {
    /// `udc`/`dcVoltage`: DC voltage fixed, in kV (`ACDCConverter.targetUdc`).
    UdcSlack(f64),
    /// `dcCurrent`: DC current fixed, in A, already signed by
    /// `CsConverter.operatingMode` (positive = injecting into the DC
    /// network, i.e. rectifying).
    FixedIdc(f64),
    /// `pPcc`/`activePower`: AC-side power fixed, in MW, CIM load-sign
    /// convention (`ACDCConverter.targetPpcc`).
    FixedAc(f64),
}

fn classify_vs_converter(vc: &Element, mrid: &str) -> Result<ConverterRole, CgmesError> {
    let suffix = vc
        .get_ref("VsConverter.pPccControl")
        .and_then(|u| u.rsplit('.').next());
    match suffix {
        Some("udc") => Ok(ConverterRole::UdcSlack(
            vc.get_f64("ACDCConverter.targetUdc")
                .ok_or_else(|| missing("VsConverter", mrid, "targetUdc"))?,
        )),
        Some("pPcc") => Ok(ConverterRole::FixedAc(
            vc.get_f64("ACDCConverter.targetPpcc")
                .ok_or_else(|| missing("VsConverter", mrid, "targetPpcc"))?,
        )),
        other => Err(CgmesError::UnsupportedConverterControl {
            mrid: mrid.to_string(),
            mode: other.unwrap_or("(none)").to_string(),
        }),
    }
}

fn classify_cs_converter(cc: &Element, mrid: &str) -> Result<ConverterRole, CgmesError> {
    let suffix = cc
        .get_ref("CsConverter.pPccControl")
        .and_then(|u| u.rsplit('.').next());
    match suffix {
        Some("dcVoltage") => Ok(ConverterRole::UdcSlack(
            cc.get_f64("ACDCConverter.targetUdc")
                .ok_or_else(|| missing("CsConverter", mrid, "targetUdc"))?,
        )),
        Some("dcCurrent") => {
            let idc = cc
                .get_f64("CsConverter.targetIdc")
                .ok_or_else(|| missing("CsConverter", mrid, "targetIdc"))?;
            let is_rectifier = cc
                .get_ref("CsConverter.operatingMode")
                .is_some_and(|m| m.ends_with(".rectifier"));
            Ok(ConverterRole::FixedIdc(if is_rectifier {
                idc
            } else {
                -idc
            }))
        }
        Some("activePower") => Ok(ConverterRole::FixedAc(
            cc.get_f64("ACDCConverter.targetPpcc")
                .ok_or_else(|| missing("CsConverter", mrid, "targetPpcc"))?,
        )),
        other => Err(CgmesError::UnsupportedConverterControl {
            mrid: mrid.to_string(),
            mode: other.unwrap_or("(none)").to_string(),
        }),
    }
}

struct ConverterInfo {
    /// Where its power enters the AC network: its own terminal.
    ac_bus: usize,
    /// Where its controls measure: `ACDCConverter.PccTerminal`.
    pcc_bus: usize,
    dc_bus: usize,
    role: ConverterRole,
    idle_loss: f64,
    switching_loss: f64,
    resistive_loss: f64,
    base_s: f64,
    rated_udc: f64,
    q_mw: f64,
    /// The AC voltage it holds at its PCC, in kV (`qPccControl` `voltagePcc`).
    holds_upcc_kv: Option<f64>,
    /// A `CsConverter`, whose reactive demand comes of carrying DC current.
    current_source: bool,
}

/// Equipment mrid -> its own (sorted-by-sequence) plain `DCTerminal` mrids,
/// each resolved to a `dc::DcBus` index — the DC-side analogue of
/// `TerminalIndex`, scoped to plain `DCTerminal` (lines/switches/ground/
/// shunt) only. Converters use `ACDCConverterDCTerminal` instead, resolved
/// separately below since they additionally need `polarity`.
struct DcTerminalIndex {
    by_equipment: HashMap<String, Vec<String>>,
    bus_of: HashMap<String, usize>,
}

impl DcTerminalIndex {
    fn build(ds: &CimDataset, dc_idx_of: &HashMap<String, usize>) -> Self {
        let mut raw: HashMap<String, Vec<(i64, String)>> = HashMap::new();
        let mut bus_of = HashMap::new();
        for t_mrid in by_type(ds, "DCTerminal") {
            let Some(t) = get(ds, t_mrid, "DCTerminal") else {
                continue;
            };
            if let Some(ce) = t.get_ref("DCTerminal.DCConductingEquipment") {
                let seq = t.get_i64("ACDCTerminal.sequenceNumber").unwrap_or(1);
                raw.entry(ce.to_string())
                    .or_default()
                    .push((seq, t_mrid.clone()));
            }
            // Direct `DCTopologicalNode` reference, merged in from the TP
            // profile onto the same terminal mrid — confirmed present on
            // every DCTerminal instance in FullGrid's TP file, but a
            // `DCNode`-mediated fallback isn't added here since it's never
            // exercised; keeping this as direct-only mirrors what's actually
            // used rather than speculatively guessing at an untested path.
            if let Some(tn) = t.get_ref("DCBaseTerminal.DCTopologicalNode") {
                if let Some(&idx) = dc_idx_of.get(tn) {
                    bus_of.insert(t_mrid.clone(), idx);
                }
            }
        }
        let by_equipment = raw
            .into_iter()
            .map(|(eq, mut v)| {
                v.sort_by_key(|(seq, _)| *seq);
                (eq, v.into_iter().map(|(_, m)| m).collect())
            })
            .collect();
        DcTerminalIndex {
            by_equipment,
            bus_of,
        }
    }

    /// The two DC buses a two-terminal piece of DC equipment connects, in
    /// terminal-sequence order (order doesn't matter for a plain resistor).
    fn line(&self, equipment_mrid: &str) -> Option<(usize, usize)> {
        let ts = self.by_equipment.get(equipment_mrid)?;
        if ts.len() < 2 {
            return None;
        }
        Some((*self.bus_of.get(&ts[0])?, *self.bus_of.get(&ts[1])?))
    }

    /// The single DC bus a one-terminal piece of DC equipment (DCGround,
    /// DCShunt) connects to.
    fn single_bus(&self, equipment_mrid: &str) -> Option<usize> {
        let ts = self.by_equipment.get(equipment_mrid)?;
        self.bus_of.get(ts.first()?).copied()
    }
}

/// The outcome of resolving a dataset's HVDC equipment: every
/// `DCTopologicalNode`'s solved voltage (kV) and the underlying DC network
/// solve status. `dc_bus_mrids[i]`/`voltages_kv[i]` are index-aligned.
///
/// The whole dataset's DC equipment is solved as one combined graph rather
/// than split per-link: `dc::solve_dc_network`'s own connected-components
/// handling already solves every electrically independent HVDC link (and
/// isolates a dead/disconnected subgraph, like FullGrid's spare switchyard
/// branch) correctly in a single call — exactly as AC's own multi-island
/// support solves every component in one shared Newton-Raphson call. So
/// there's one `DcResolution` for the whole dataset, not one per link.
pub struct DcResolution {
    pub dc_bus_mrids: Vec<String>,
    pub voltages_kv: Vec<f64>,
    pub status: DcSolveStatus,
}

/// Resolves every `VsConverter`/`CsConverter` in `ds` into fixed `p_spec`/
/// `q_spec` contributions on `buses` (the AC buses `cgmes_to_buses_and_branches`
/// already returned — this is meant to run immediately after it, over that
/// same `buses`, before it's passed to the AC power-flow solve). Returns
/// `None` if the dataset has no `DCTopologicalNode`s at all (no HVDC
/// equipment, or the TP profile hasn't been loaded for it).
///
/// `q_spec` is taken from each converter's static SSH `q` (CIM's own "starting
/// value for a steady state solution in the case a simplified power flow model
/// is used" language), except that a `VsConverter` with `qPccControl`
/// `voltagePcc` holds its `targetUpcc`: a `PQ` bus at its PCC becomes `PV`.
/// A bus a machine or reference already holds keeps its setpoint. Droop, reactive
/// capability and a `powerFactorPcc` target are not modelled.
pub fn cgmes_resolve_dc_converters(
    ds: &CimDataset,
    buses: &mut [Bus],
    s_base_va: f64,
) -> Result<Option<DcResolution>, CgmesError> {
    cgmes_resolve_dc_converters_with(ds, buses, s_base_va, CgmesTopologyMode::BusBranchFromTp)
}

/// [`cgmes_resolve_dc_converters`] on the buses [`cgmes_to_network_with`] gave in `mode`: a
/// converter's AC terminal resolved on the same topology.
pub fn cgmes_resolve_dc_converters_with(
    ds: &CimDataset,
    buses: &mut [Bus],
    s_base_va: f64,
    mode: CgmesTopologyMode,
) -> Result<Option<DcResolution>, CgmesError> {
    let dctn_mrids = by_type(ds, "DCTopologicalNode");
    if dctn_mrids.is_empty() {
        return Ok(None);
    }

    // Rebuilds exactly the same skeleton the network was converted on (the
    // TP's, or the switches' in `mode`) via the shared skeleton helpers, so a
    // converter's
    // `PccTerminal`/own terminal resolves to the same AC bus index that call
    // already produced — deterministic given the same `ds`, since every step
    // involved (`by_type` ordering, `TerminalIndex::build`, the union-find
    // merge) depends only on `ds`'s own contents, not on anything from that
    // other call's own local state. Only `ac_terms` (for
    // `bus_via_terminal_mrid`/`bus`) is kept; the rebuilt bus skeleton and
    // `idx_of` are discarded — this function only ever writes into the
    // caller's own already-merged `buses`.
    let ac_terms = match mode.resolve(ds) {
        CgmesTopologyMode::NodeBreakerFromEq => {
            build_node_breaker_skeleton(ds, &crate::topology::RetentionPolicy::MergeAll)?.2
        }
        _ => build_ac_bus_skeleton(ds)?.2,
    };

    let dc_idx_of: HashMap<String, usize> = dctn_mrids
        .iter()
        .enumerate()
        .map(|(i, mrid)| (mrid.clone(), i))
        .collect();
    let mut dc_buses: Vec<DcBus> = (0..dctn_mrids.len())
        .map(|idx| DcBus {
            idx,
            role: DcBusRole::Passive,
            udc_fixed: 0.0,
            voltage: 0.0,
            shunt_g: 0.0,
        })
        .collect();

    let terms = DcTerminalIndex::build(ds, &dc_idx_of);

    // --- DC branches ---
    let mut dc_lines: Vec<DcLine> = Vec::new();
    for mrid in by_type(ds, "DCLineSegment") {
        let seg = own(ds, mrid, "DCLineSegment")?;
        if !equipment_in_service(
            seg.get_bool("Equipment.inService"),
            seg.get_bool("Equipment.normallyInService"),
        ) {
            continue;
        }
        let Some((a, b)) = terms.line(mrid) else {
            continue;
        };
        let r = seg
            .get_f64("DCLineSegment.resistance")
            .ok_or_else(|| missing("DCLineSegment", mrid, "resistance"))?;
        dc_lines.push(DcLine { from: a, to: b, r });
    }
    for mrid in by_type(ds, "DCSeriesDevice") {
        let dev = own(ds, mrid, "DCSeriesDevice")?;
        if !equipment_in_service(
            dev.get_bool("Equipment.inService"),
            dev.get_bool("Equipment.normallyInService"),
        ) {
            continue;
        }
        let Some((a, b)) = terms.line(mrid) else {
            continue;
        };
        let r = dev
            .get_f64("DCSeriesDevice.resistance")
            .ok_or_else(|| missing("DCSeriesDevice", mrid, "resistance"))?;
        dc_lines.push(DcLine { from: a, to: b, r });
    }
    for mrid in by_type(ds, "DCBreaker") {
        let br = own(ds, mrid, "DCBreaker")?;
        if !equipment_in_service(
            br.get_bool("Equipment.inService"),
            br.get_bool("Equipment.normallyInService"),
        ) {
            continue;
        }
        let Some((a, b)) = terms.line(mrid) else {
            continue;
        };
        dc_lines.push(DcLine {
            from: a,
            to: b,
            r: DC_SWITCH_R,
        });
    }
    for mrid in by_type(ds, "DCDisconnector") {
        let dc = own(ds, mrid, "DCDisconnector")?;
        if !equipment_in_service(
            dc.get_bool("Equipment.inService"),
            dc.get_bool("Equipment.normallyInService"),
        ) {
            continue;
        }
        let Some((a, b)) = terms.line(mrid) else {
            continue;
        };
        dc_lines.push(DcLine {
            from: a,
            to: b,
            r: DC_SWITCH_R,
        });
    }
    for mrid in by_type(ds, "DCSwitch") {
        let sw = own(ds, mrid, "DCSwitch")?;
        if !equipment_in_service(
            sw.get_bool("Equipment.inService"),
            sw.get_bool("Equipment.normallyInService"),
        ) {
            continue;
        }
        let Some((a, b)) = terms.line(mrid) else {
            continue;
        };
        dc_lines.push(DcLine {
            from: a,
            to: b,
            r: DC_SWITCH_R,
        });
    }

    // --- DCGround (fixes its bus at 0 kV) / DCShunt (adds shunt conductance) ---
    // `DCBusbar`/`DCChopper` get no code at all: a busbar is `Passive` by
    // default (the role every DcBus starts with), and CIM defines no
    // steady-state resistance for a chopper (a transient overvoltage-
    // protection device) — both documented limitations, harmless for
    // FullGrid since the branch feeding its own spare busbar/chopper is
    // already out of service and gets isolated by dead-subgraph detection.
    for mrid in by_type(ds, "DCGround") {
        let g = own(ds, mrid, "DCGround")?;
        if !equipment_in_service(
            g.get_bool("Equipment.inService"),
            g.get_bool("Equipment.normallyInService"),
        ) {
            continue;
        }
        let Some(bus) = terms.single_bus(mrid) else {
            continue;
        };
        // `DCGround.r` (a real grounding resistance) is 0 in every FullGrid
        // instance; a nonzero value isn't modeled as a resistor-to-earth
        // here (there's no separate "earth" bus in this graph) — a known
        // simplification, not silently wrong for this fixture specifically.
        dc_buses[bus].role = DcBusRole::Ground;
        dc_buses[bus].udc_fixed = 0.0;
    }
    for mrid in by_type(ds, "DCShunt") {
        let sh = own(ds, mrid, "DCShunt")?;
        if !equipment_in_service(
            sh.get_bool("Equipment.inService"),
            sh.get_bool("Equipment.normallyInService"),
        ) {
            continue;
        }
        let Some(bus) = terms.single_bus(mrid) else {
            continue;
        };
        if let Some(r) = sh.get_f64("DCShunt.resistance") {
            if r != 0.0 {
                dc_buses[bus].shunt_g += 1.0 / r;
            }
        }
    }

    // --- Converters: resolve each to its own positive-pole DC bus ---
    let mut positive_pole_of: HashMap<String, usize> = HashMap::new();
    for t_mrid in by_type(ds, "ACDCConverterDCTerminal") {
        let Some(t) = get(ds, t_mrid, "ACDCConverterDCTerminal") else {
            continue;
        };
        let is_positive = t
            .get_ref("ACDCConverterDCTerminal.polarity")
            .is_some_and(|p| p.ends_with(".positive"));
        if !is_positive {
            continue;
        }
        let (Some(ce), Some(tn)) = (
            t.get_ref("ACDCConverterDCTerminal.DCConductingEquipment"),
            t.get_ref("DCBaseTerminal.DCTopologicalNode"),
        ) else {
            continue;
        };
        if let Some(&bus) = dc_idx_of.get(tn) {
            positive_pole_of.insert(ce.to_string(), bus);
        }
    }

    // `ACDCConverter.PccTerminal` is optional in CIM and, confirmed on
    // MicroGrid-Type2-HVDC-MAS, genuinely absent from some real exports —
    // the point of common coupling then defaults to the converter's own
    // regular (AC-side) `Terminal`, sequence 1, exactly like every other
    // `ConductingEquipment` in this file resolves its own connection point.
    let mut converters: Vec<ConverterInfo> = Vec::new();
    for mrid in by_type(ds, "VsConverter") {
        let vc = own(ds, mrid, "VsConverter")?;
        let Some(&dc_bus) = positive_pole_of.get(mrid) else {
            continue;
        };
        if !equipment_in_service(
            vc.get_bool("Equipment.inService"),
            vc.get_bool("Equipment.normallyInService"),
        ) {
            continue;
        }
        let pcc_bus = vc
            .get_ref("ACDCConverter.PccTerminal")
            .and_then(|r| ac_terms.bus_via_terminal_mrid(r));
        // The converter is connected at its own terminal. `PccTerminal` is where
        // it measures, and may be a terminal of other equipment: Britheim's is on
        // an ACLineSegment, whose other end is the angle reference, where an
        // injection would vanish.
        let Some(ac_bus) = ac_terms.bus(mrid, 0).or(pcc_bus) else {
            continue;
        };
        converters.push(ConverterInfo {
            ac_bus,
            pcc_bus: pcc_bus.unwrap_or(ac_bus),
            dc_bus,
            role: classify_vs_converter(vc, mrid)?,
            idle_loss: vc.get_f64("ACDCConverter.idleLoss").unwrap_or(0.0),
            switching_loss: vc.get_f64("ACDCConverter.switchingLoss").unwrap_or(0.0),
            resistive_loss: vc.get_f64("ACDCConverter.resistiveLoss").unwrap_or(0.0),
            base_s: vc
                .get_f64("ACDCConverter.baseS")
                .ok_or_else(|| missing("VsConverter", mrid, "baseS"))?,
            rated_udc: vc
                .get_f64("ACDCConverter.ratedUdc")
                .ok_or_else(|| missing("VsConverter", mrid, "ratedUdc"))?,
            q_mw: vc.get_f64("ACDCConverter.q").unwrap_or(0.0),
            holds_upcc_kv: vc
                .get_ref("VsConverter.qPccControl")
                .filter(|mode| mode.ends_with("voltagePcc"))
                .and_then(|_| vc.get_f64("VsConverter.targetUpcc"))
                .filter(|&kv| kv > 0.0),
            current_source: false,
        });
    }
    for mrid in by_type(ds, "CsConverter") {
        let cc = own(ds, mrid, "CsConverter")?;
        let Some(&dc_bus) = positive_pole_of.get(mrid) else {
            continue;
        };
        if !equipment_in_service(
            cc.get_bool("Equipment.inService"),
            cc.get_bool("Equipment.normallyInService"),
        ) {
            continue;
        }
        let pcc_bus = cc
            .get_ref("ACDCConverter.PccTerminal")
            .and_then(|r| ac_terms.bus_via_terminal_mrid(r));
        let Some(ac_bus) = ac_terms.bus(mrid, 0).or(pcc_bus) else {
            continue;
        };
        converters.push(ConverterInfo {
            ac_bus,
            pcc_bus: pcc_bus.unwrap_or(ac_bus),
            dc_bus,
            role: classify_cs_converter(cc, mrid)?,
            idle_loss: cc.get_f64("ACDCConverter.idleLoss").unwrap_or(0.0),
            switching_loss: cc.get_f64("ACDCConverter.switchingLoss").unwrap_or(0.0),
            resistive_loss: cc.get_f64("ACDCConverter.resistiveLoss").unwrap_or(0.0),
            base_s: cc
                .get_f64("ACDCConverter.baseS")
                .ok_or_else(|| missing("CsConverter", mrid, "baseS"))?,
            rated_udc: cc
                .get_f64("ACDCConverter.ratedUdc")
                .ok_or_else(|| missing("CsConverter", mrid, "ratedUdc"))?,
            q_mw: cc.get_f64("ACDCConverter.q").unwrap_or(0.0),
            holds_upcc_kv: None,
            current_source: true,
        });
    }

    // --- Apply UdcSlack/FixedIdc roles directly: both are already DC-native
    // targets straight from SSH, no translation needed. ---
    for c in &converters {
        match c.role {
            ConverterRole::UdcSlack(udc_kv) => {
                dc_buses[c.dc_bus].role = DcBusRole::UdcSlack;
                dc_buses[c.dc_bus].udc_fixed = udc_kv;
            }
            // A/1000 -> kA, matching dc::solve_dc_network's implied units
            // (kV buses, Ω lines => kA currents, MW powers).
            ConverterRole::FixedIdc(idc_amps) => {
                dc_buses[c.dc_bus].role = DcBusRole::FixedIdc {
                    idc_spec: idc_amps / 1000.0,
                };
            }
            ConverterRole::FixedAc(_) => {} // resolved below
        }
    }

    // --- FixedAc (AC-side-target) followers: self-consistently translate
    // the static AC target into a DC-side power via the loss curve. This
    // loop is entirely self-contained (only ever calls solve_dc_network,
    // never touches the AC solver) because the AC target is already a known
    // static SSH value, not something derived from AC network state — the
    // only unknown is the converter's own Idc, needed for the loss term,
    // which the DC solve itself produces. ---
    for c in &converters {
        let ConverterRole::FixedAc(pac_absorbed_target) = c.role else {
            continue;
        };
        let mut idc_amps = 0.0;
        for _ in 0..20 {
            let loss = converter_loss_mw(
                c.idle_loss,
                c.switching_loss,
                c.resistive_loss,
                c.base_s,
                c.rated_udc,
                idc_amps,
            );
            dc_buses[c.dc_bus].role = DcBusRole::FixedP {
                p_spec: pac_absorbed_target - loss,
            };
            let status = solve_dc_network(&mut dc_buses, &dc_lines, DC_SOLVE_TOL, 100);
            if !status.converged {
                return Err(CgmesError::DcNetworkDidNotConverge);
            }
            let currents = injected_currents(&dc_buses, &dc_lines);
            let idc_new = currents[c.dc_bus].abs() * 1000.0; // kA -> A
            let converged = (idc_new - idc_amps).abs() < 1e-6;
            idc_amps = idc_new;
            if converged {
                break;
            }
        }
    }

    // --- Final solve (also the only solve needed if there were no FixedAc
    // followers at all) and universal AC-side power recovery. ---
    let status = solve_dc_network(&mut dc_buses, &dc_lines, DC_SOLVE_TOL, 100);
    let currents = injected_currents(&dc_buses, &dc_lines);
    for c in &converters {
        // Nothing holds the DC side's voltage any more (its partner or the line
        // to it is out, as in a contingency): the converter transfers nothing.
        if status.isolated_buses.contains(&c.dc_bus) {
            continue;
        }
        let p_dc_injected = dc_buses[c.dc_bus].voltage * currents[c.dc_bus];
        let idc_amps = currents[c.dc_bus].abs() * 1000.0;
        let loss = converter_loss_mw(
            c.idle_loss,
            c.switching_loss,
            c.resistive_loss,
            c.base_s,
            c.rated_udc,
            idc_amps,
        );
        let pac_absorbed = p_dc_injected + loss;
        buses[c.ac_bus].p_spec += -pac_absorbed * 1e6 / s_base_va;
        // Its partner or the line to it is out: no current, no reactive demand.
        if !(c.current_source && idc_amps < 1e-6) {
            buses[c.ac_bus].q_spec += -c.q_mw * 1e6 / s_base_va;
        }
        if let Some(kv) = c.holds_upcc_kv {
            let bus = &mut buses[c.pcc_bus];
            if bus.bus_type == BusType::PQ {
                bus.bus_type = BusType::PV;
                bus.voltage_mag = kv * 1e3 / bus.u_rated;
            }
        }
    }

    Ok(Some(DcResolution {
        dc_bus_mrids: dctn_mrids.to_vec(),
        voltages_kv: dc_buses.iter().map(|b| b.voltage).collect(),
        status,
    }))
}

/// `element` with `Equipment.inService` false, which takes it out of a conversion
/// whatever its class: how a contingency's `outOfService` equipment is applied.
pub fn out_of_service(element: &Element) -> Element {
    let mut fields = element.fields().clone();
    fields.insert(
        "Equipment.inService",
        cimmodel::base::FieldValue::Text("false".to_string()),
    );
    Element::with_fields(element.class(), element.mrid().to_string(), fields)
}

/// The bus of the in-service machine whose `referencePriority` is the highest
/// (the smallest above 0), ties to the first by mRID: a `SynchronousMachine`
/// or an `ExternalNetworkInjection`, which both carry one.
fn reference_by_priority(ds: &CimDataset, terms: &TerminalIndex) -> Option<usize> {
    let machine = machine_by_priority(ds, |mrid| terms.bus(mrid, 0).is_some())?;
    terms.bus(&machine, 0)
}

/// [`reference_by_priority`]'s machine, of those `on_network` says are on it.
fn machine_by_priority(ds: &CimDataset, on_network: impl Fn(&str) -> bool) -> Option<String> {
    ["SynchronousMachine", "ExternalNetworkInjection"]
        .iter()
        .flat_map(|class| {
            sorted_mrids(ds, class).into_iter().filter_map(move |mrid| {
                let e = ds.entries.get(&mrid)?;
                let priority = e.get_i64(&format!("{class}.referencePriority"))?;
                let in_service = e.get_str("Equipment.inService") != Some("false");
                (priority > 0 && in_service).then_some((priority, mrid))
            })
        })
        .filter(|(_, mrid)| on_network(mrid))
        .min()
        .map(|(_, mrid)| mrid)
}

/// A reference bus as it was before it became one.
struct ReferenceBus {
    bus_type: BusType,
    voltage_mag: f64,
    voltage_ang: f64,
    /// `TopologicalNode`s in the largest island naming it.
    island_size: usize,
}

/// Turns IGMs merged by their shared boundary `TopologicalNode`s into one
/// network, where a component holds several angle references: the mark of such
/// a merge, since a `TopologicalIsland` names one and an assembled CGM's
/// topology has one per component already. Each IGM's references were its own;
/// holding them all over-determines the component
/// (`IslandStatus::AmbiguousReferenceBus`).
///
/// - The largest island's reference stays (of equals, the lowest bus). The others
///   give up the angle, with their scheduled injection now counting. One with
///   generation keeps holding the voltage the SV gave it: an IGM's reference is
///   usually a machine its exporter never scheduled a Q for, so as `PQ` it
///   would drift (Belgovia's, 16% in ReliCapGrid). One without goes back to `PQ`,
///   or to the setpoint it had.
/// - `EquivalentInjection`s stand in for the network beyond a boundary. On a bus
///   holding several, IGMs meet and the real ties are there, so they all go. One
///   alone still faces an IGM not loaded and stays. What the pair did not cancel
///   is the boundary mismatch, and lands on the reference.
///
/// A component with one reference is left alone: in an assembled CGM's SSH the
/// injections on a tie are already exact opposites.
fn assemble_merged_references(
    ds: &CimDataset,
    terms: &TerminalIndex,
    buses: &mut [Bus],
    lines: &[Line],
    transformers: &[Transformer],
    before_reference: &HashMap<usize, ReferenceBus>,
    generation: &[f64],
    s_base_va: f64,
) -> Result<(), CgmesError> {
    if before_reference.len() < 2 {
        return Ok(());
    }
    let ybus = crate::network::build_ybus(buses.len(), lines, transformers).finish();
    let mut merged = vec![false; buses.len()];
    for component in crate::network::connected_components(&ybus) {
        let mut references: Vec<usize> = component
            .iter()
            .copied()
            .filter(|bus| before_reference.contains_key(bus))
            .collect();
        if references.len() < 2 {
            continue;
        }
        references.sort_by_key(|bus| (std::cmp::Reverse(before_reference[bus].island_size), *bus));
        for bus in &references[1..] {
            let before = &before_reference[bus];
            buses[*bus].voltage_ang = before.voltage_ang;
            if before.bus_type == BusType::PQ && generation.get(*bus).is_some_and(|&g| g > 0.0) {
                buses[*bus].bus_type = BusType::PV;
            } else {
                buses[*bus].bus_type = before.bus_type;
                buses[*bus].voltage_mag = before.voltage_mag;
            }
        }
        for bus in component {
            merged[bus] = true;
        }
    }

    let mut on_bus: HashMap<usize, Vec<(f64, f64)>> = HashMap::new();
    for mrid in by_type(ds, "EquivalentInjection") {
        let Some(bus) = terms.bus(mrid, 0).filter(|&bus| merged[bus]) else {
            continue;
        };
        if terms.connected(mrid, 0) {
            let ei = own(ds, mrid, "EquivalentInjection")?;
            on_bus.entry(bus).or_default().push((
                ei.get_f64("EquivalentInjection.p").unwrap_or(0.0),
                ei.get_f64("EquivalentInjection.q").unwrap_or(0.0),
            ));
        }
    }
    for (bus, injections) in on_bus.into_iter().filter(|(_, i)| i.len() > 1) {
        for (p, q) in injections {
            // What Step 3 added.
            buses[bus].p_spec += p * 1e6 / s_base_va;
            buses[bus].q_spec += q * 1e6 / s_base_va;
        }
    }
    Ok(())
}

/// Where a bus view's node set comes from.
///
/// CGMES carries connectivity at two levels, and which one is available
/// depends on how the model was exported rather than on anything intrinsic.
/// `ConnectivityNode` (EQ) is the substation-level truth — every point where
/// terminals meet. `TopologicalNode` (TP) is a *partial reduction of it* that
/// the exporter already performed, usually but not always collapsing closed
/// switches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CgmesTopologyMode {
    /// Node-breaker when EQ carries `ConnectivityNode`s, otherwise the TP path.
    Auto,
    /// `TopologicalNode` *is* the bus. gridoxide's historical path, and still
    /// what every importer entry point uses.
    #[default]
    BusBranchFromTp,
    /// `ConnectivityNode`s are the nodes and switches are edges between them.
    /// [`cgmes_to_network_with`] merges every closed switch: the buses follow
    /// the switches as the SSH sets them, not the TP's `TopologicalNode`s, so
    /// opening one splits a bus.
    NodeBreakerFromEq,
}

impl CgmesTopologyMode {
    /// [`Auto`](Self::Auto) decided for `ds`.
    pub fn resolve(self, ds: &CimDataset) -> Self {
        match self {
            Self::Auto
                if ds
                    .by_type
                    .get("ConnectivityNode")
                    .is_some_and(|n| !n.is_empty()) =>
            {
                Self::NodeBreakerFromEq
            }
            Self::Auto => Self::BusBranchFromTp,
            other => other,
        }
    }
}

/// The node-breaker graph read out of EQ+SSH, with the identity needed to map
/// back to the source model.
///
/// Both mrid vectors are indexed by the corresponding newtype's `.0`, so
/// `node_mrids[node.0]` is the `ConnectivityNode` a [`NodeIdx`] came from and
/// `switch_mrids[switch.0]` is the switching device a [`SwitchIdx`] came from.
///
/// [`NodeIdx`]: crate::topology::NodeIdx
/// [`SwitchIdx`]: crate::topology::SwitchIdx
#[derive(Clone, Debug)]
pub struct CgmesNodeBreaker {
    pub topology: crate::topology::NodeBreakerTopology,
    pub node_mrids: Vec<String>,
    pub switch_mrids: Vec<String>,
    /// `ConnectivityNode` mrid -> the `TopologicalNode` mrid the exporter
    /// assigned it, where it assigned one.
    ///
    /// This is the exporter's own answer to the same question
    /// [`bus_view`](fn@crate::topology::bus_view) computes, which makes it free
    /// ground truth — see `tests/cgmes_node_breaker_test.rs`. Boundary nodes
    /// legitimately have none.
    pub tn_of_node: Vec<Option<String>>,
}

/// Reads the node-breaker graph: `ConnectivityNode`s as nodes, the nine CIM
/// switch classes plus `Junction` as edges, `BusbarSection`s as busbars.
///
/// Independent of `build_ac_bus_skeleton`'s `TopologicalNode` path, and
/// deliberately so — the point of this function is to derive connectivity
/// *without* relying on the reduction an exporter may or may not have
/// performed. It needs EQ (for `ConnectivityNode` and equipment) and SSH (for
/// switch positions); it does not need TP at all.
///
/// Switch order matches `switch_topology`'s and, through it, the historical
/// order of `merge_closed_switches` — see
/// [`NodeBreakerTopology::switches`](crate::topology::NodeBreakerTopology::switches)
/// for why that is load-bearing.
pub fn cgmes_node_breaker_topology(ds: &CimDataset) -> Result<CgmesNodeBreaker, CgmesError> {
    use crate::topology::model::{NodeIdx, Switch as TopoSwitch, SwitchKind};

    // Nodes, in `by_type` order.
    let cn_mrids = by_type(ds, "ConnectivityNode");
    let mut node_of_cn: HashMap<&str, usize> = HashMap::with_capacity(cn_mrids.len());
    let mut node_mrids: Vec<String> = Vec::with_capacity(cn_mrids.len());
    let mut tn_of_node: Vec<Option<String>> = Vec::with_capacity(cn_mrids.len());
    for mrid in cn_mrids {
        let cn = own(ds, mrid, "ConnectivityNode")?;
        node_of_cn.insert(mrid.as_str(), node_mrids.len());
        node_mrids.push(mrid.clone());
        tn_of_node.push(
            cn.get_ref("ConnectivityNode.TopologicalNode")
                .map(str::to_string),
        );
    }

    // Terminal -> node, and equipment -> its terminals ordered by
    // `sequenceNumber`. A terminal with no `ConnectivityNode` reference is not
    // an error: a bus-branch export has none at all, which is exactly the case
    // `CgmesTopologyMode::Auto` distinguishes.
    let mut node_of_terminal: HashMap<&str, usize> = HashMap::new();
    let mut terminals_of_equipment: HashMap<&str, Vec<(i64, &str)>> = HashMap::new();
    for t_mrid in by_type(ds, "Terminal") {
        let t = own(ds, t_mrid, "Terminal")?;
        if let Some(cn) = t.get_ref("Terminal.ConnectivityNode") {
            if let Some(&node) = node_of_cn.get(cn) {
                node_of_terminal.insert(t_mrid.as_str(), node);
            }
        }
        if let Some(ce) = t.get_ref("Terminal.ConductingEquipment") {
            terminals_of_equipment.entry(ce).or_default().push((
                t.get_i64("ACDCTerminal.sequenceNumber").unwrap_or(1),
                t_mrid.as_str(),
            ));
        }
    }
    for list in terminals_of_equipment.values_mut() {
        list.sort();
    }

    let mut topology = crate::topology::NodeBreakerTopology::new(node_mrids.len());
    let mut switch_mrids: Vec<String> = Vec::new();

    let add = |topology: &mut crate::topology::NodeBreakerTopology,
               switch_mrids: &mut Vec<String>,
               mrid: &String,
               kind: SwitchKind,
               in_service: bool,
               open: bool| {
        let Some(terms) = terminals_of_equipment.get(mrid.as_str()) else {
            return;
        };
        if terms.len() < 2 {
            return;
        }
        let (Some(&a), Some(&b)) = (
            node_of_terminal.get(terms[0].1),
            node_of_terminal.get(terms[1].1),
        ) else {
            return;
        };
        topology.add_switch(TopoSwitch {
            kind,
            nodes: [NodeIdx(a), NodeIdx(b)],
            open,
            in_service,
        });
        switch_mrids.push(mrid.clone());
    };

    for mrid in by_type(ds, "Switch") {
        let sw = own(ds, mrid, "Switch")?;
        add(
            &mut topology,
            &mut switch_mrids,
            mrid,
            SwitchKind::Generic,
            equipment_in_service(
                sw.get_bool("Equipment.inService"),
                sw.get_bool("Equipment.normallyInService"),
            ),
            sw.get_bool("Switch.open").unwrap_or(false),
        );
    }
    for mrid in by_type(ds, "Breaker") {
        let br = own(ds, mrid, "Breaker")?;
        add(
            &mut topology,
            &mut switch_mrids,
            mrid,
            SwitchKind::Breaker,
            equipment_in_service(
                br.get_bool("Equipment.inService"),
                br.get_bool("Equipment.normallyInService"),
            ),
            br.get_bool("Switch.open").unwrap_or(false),
        );
    }
    for mrid in by_type(ds, "LoadBreakSwitch") {
        let lbs = own(ds, mrid, "LoadBreakSwitch")?;
        add(
            &mut topology,
            &mut switch_mrids,
            mrid,
            SwitchKind::LoadBreakSwitch,
            equipment_in_service(
                lbs.get_bool("Equipment.inService"),
                lbs.get_bool("Equipment.normallyInService"),
            ),
            lbs.get_bool("Switch.open").unwrap_or(false),
        );
    }
    for mrid in by_type(ds, "DisconnectingCircuitBreaker") {
        let dcb = own(ds, mrid, "DisconnectingCircuitBreaker")?;
        add(
            &mut topology,
            &mut switch_mrids,
            mrid,
            SwitchKind::DisconnectingCircuitBreaker,
            equipment_in_service(
                dcb.get_bool("Equipment.inService"),
                dcb.get_bool("Equipment.normallyInService"),
            ),
            dcb.get_bool("Switch.open").unwrap_or(false),
        );
    }
    for mrid in by_type(ds, "Disconnector") {
        let d = own(ds, mrid, "Disconnector")?;
        add(
            &mut topology,
            &mut switch_mrids,
            mrid,
            SwitchKind::Disconnector,
            equipment_in_service(
                d.get_bool("Equipment.inService"),
                d.get_bool("Equipment.normallyInService"),
            ),
            d.get_bool("Switch.open").unwrap_or(false),
        );
    }
    for mrid in by_type(ds, "GroundDisconnector") {
        let g = own(ds, mrid, "GroundDisconnector")?;
        add(
            &mut topology,
            &mut switch_mrids,
            mrid,
            SwitchKind::GroundDisconnector,
            equipment_in_service(
                g.get_bool("Equipment.inService"),
                g.get_bool("Equipment.normallyInService"),
            ),
            g.get_bool("Switch.open").unwrap_or(false),
        );
    }
    for mrid in by_type(ds, "Jumper") {
        let j = own(ds, mrid, "Jumper")?;
        add(
            &mut topology,
            &mut switch_mrids,
            mrid,
            SwitchKind::Jumper,
            equipment_in_service(
                j.get_bool("Equipment.inService"),
                j.get_bool("Equipment.normallyInService"),
            ),
            j.get_bool("Switch.open").unwrap_or(false),
        );
    }
    for mrid in by_type(ds, "Cut") {
        let c = own(ds, mrid, "Cut")?;
        add(
            &mut topology,
            &mut switch_mrids,
            mrid,
            SwitchKind::Cut,
            equipment_in_service(
                c.get_bool("Equipment.inService"),
                c.get_bool("Equipment.normallyInService"),
            ),
            c.get_bool("Switch.open").unwrap_or(false),
        );
    }
    for mrid in by_type(ds, "Fuse") {
        let f = own(ds, mrid, "Fuse")?;
        add(
            &mut topology,
            &mut switch_mrids,
            mrid,
            SwitchKind::Fuse,
            equipment_in_service(
                f.get_bool("Equipment.inService"),
                f.get_bool("Equipment.normallyInService"),
            ),
            f.get_bool("Switch.open").unwrap_or(false),
        );
    }
    for mrid in by_type(ds, "Junction") {
        let j = own(ds, mrid, "Junction")?;
        add(
            &mut topology,
            &mut switch_mrids,
            mrid,
            SwitchKind::Junction,
            equipment_in_service(
                j.get_bool("Equipment.inService"),
                j.get_bool("Equipment.normallyInService"),
            ),
            false,
        );
    }

    // Busbars, for `RetentionPolicy::RetainAdjacentToBusbar`. A busbar section
    // is single-terminal equipment, so it contributes the node its one terminal
    // sits on.
    for mrid in by_type(ds, "BusbarSection") {
        let Some(terms) = terminals_of_equipment.get(mrid.as_str()) else {
            continue;
        };
        for &(_, t) in terms {
            if let Some(&node) = node_of_terminal.get(t) {
                topology.busbars.push(NodeIdx(node));
            }
        }
    }
    topology.busbars.sort_unstable();
    topology.busbars.dedup();

    Ok(CgmesNodeBreaker {
        topology,
        node_mrids,
        switch_mrids,
        tn_of_node,
    })
}

/// A `ConnectivityNode`'s nominal voltage in volts, resolved through its
/// container.
///
/// `ConnectivityNode` has no `BaseVoltage` of its own — a `TopologicalNode`
/// does, which is why the bus-branch path never needed this. The chain is
/// `ConnectivityNodeContainer`, which is a `VoltageLevel` directly or a `Bay`
/// that names one.
///
/// `None` where the container is neither — most often a CGMES `Line`
/// container holding a boundary node, which genuinely has no voltage level.
/// Measured on the four node-breaker configurations: 0 nodes with no container
/// at all, and 2/5/3/0 whose container is something else.
/// A `TopologicalNode`'s nominal voltage in V, from its `BaseVoltage`.
fn topological_node_voltage(ds: &CimDataset, tn_mrid: &str) -> Option<f64> {
    let tn = get(ds, tn_mrid, "TopologicalNode")?;
    let bv = get(
        ds,
        tn.get_ref("TopologicalNode.BaseVoltage")?,
        "BaseVoltage",
    )?;
    Some(bv.get_f64("BaseVoltage.nominalVoltage")? * 1e3)
}

fn connectivity_node_voltage(ds: &CimDataset, cn_mrid: &str) -> Option<f64> {
    let cn = get(ds, cn_mrid, "ConnectivityNode")?;
    let container = cn.get_ref("ConnectivityNode.ConnectivityNodeContainer")?;

    let vl_mrid = match get(ds, container, "VoltageLevel") {
        Some(_) => container.to_string(),
        None => {
            let bay = get(ds, container, "Bay")?;
            bay.get_ref("Bay.VoltageLevel")?.to_string()
        }
    };
    let vl = get(ds, &vl_mrid, "VoltageLevel")?;
    let bv = get(ds, vl.get_ref("VoltageLevel.BaseVoltage")?, "BaseVoltage")?;
    // CGMES gives nominalVoltage in kV; `Bus::u_rated` is documented in V.
    Some(bv.get_f64("BaseVoltage.nominalVoltage")? * 1e3)
}

/// Builds the bus skeleton from a node-breaker bus view rather than from
/// `TopologicalNode`s.
///
/// Produces exactly what [`build_ac_bus_skeleton`] does — buses, a
/// `TopologicalNode`-keyed index, and a terminal resolver — so every equipment
/// loop in [`convert_equipment`] works against it unchanged. The difference is
/// only in what a bus *is*: a group of connectivity nodes under `policy`,
/// rather than a topological node.
///
/// `idx_of` is still keyed by `TopologicalNode` mrid, populated through
/// `CgmesNodeBreaker::tn_of_node`, so the downstream code that resolves an
/// angle reference or an HVDC converter by TN keeps working. It is empty when
/// TP was not loaded, which those paths already tolerate.
fn build_node_breaker_skeleton(
    ds: &CimDataset,
    policy: &crate::topology::RetentionPolicy,
) -> Result<
    (
        Vec<Bus>,
        HashMap<String, usize>,
        TerminalIndex,
        CgmesNodeBreaker,
        crate::topology::BusView,
    ),
    CgmesError,
> {
    use crate::topology::model::{BusIdx, NodeIdx};

    let nb = cgmes_node_breaker_topology(ds)?;
    if nb.topology.n_nodes == 0 {
        return Err(CgmesError::NoTopologicalNodes);
    }
    let view = crate::topology::bus_view(&nb.topology, policy);

    // One bus per view bus. `u_rated` comes from the first member node that
    // resolves one; a bus whose members are all boundary nodes keeps 0.0,
    // which `Bus::u_rated` documents as "not set" — the same thing the
    // bus-branch path produces for a synthesized boundary bus.
    let mut buses: Vec<Bus> = (0..view.n_buses())
        .map(|b| {
            let u_rated = view
                .nodes_of(BusIdx(b))
                .iter()
                .find_map(|n| connectivity_node_voltage(ds, &nb.node_mrids[n.0]))
                // A node in no voltage level, as a boundary point's is: its
                // TopologicalNode's, which is what the bus-branch path reads.
                .or_else(|| {
                    view.nodes_of(BusIdx(b)).iter().find_map(|n| {
                        nb.tn_of_node[n.0]
                            .as_deref()
                            .and_then(|tn| topological_node_voltage(ds, tn))
                    })
                })
                .unwrap_or(0.0);
            Bus {
                idx: b,
                bus_type: BusType::PQ,
                voltage_mag: 1.0,
                voltage_ang: 0.0,
                p_spec: 0.0,
                q_spec: 0.0,
                q_min: -f64::INFINITY,
                q_max: f64::INFINITY,
                u_rated,
                zip_terms: Vec::new(),
            }
        })
        .collect();

    let mut node_of_cn: HashMap<&str, usize> = HashMap::with_capacity(nb.node_mrids.len());
    for (i, mrid) in nb.node_mrids.iter().enumerate() {
        node_of_cn.insert(mrid.as_str(), i);
    }

    // The terminal resolver, built the same way as the bus-branch one except
    // that a terminal resolves through its `ConnectivityNode` rather than its
    // `TopologicalNode`.
    let mut raw: HashMap<String, Vec<(i64, String)>> = HashMap::new();
    let mut bus_of: HashMap<String, usize> = HashMap::new();
    let mut connected_of: HashMap<String, bool> = HashMap::new();
    let mut unresolved: Vec<String> = Vec::new();
    for t_mrid in by_type(ds, "Terminal") {
        let t = own(ds, t_mrid, "Terminal")?;
        // Equipment out of service conducts nothing, as in the bus-branch resolver: a
        // contingency's load or machine is taken out this way.
        let in_service = t
            .get_ref("Terminal.ConductingEquipment")
            .and_then(|ce| ds.entries.get(ce))
            .is_none_or(|ce| {
                equipment_in_service(
                    ce.get_bool("Equipment.inService"),
                    ce.get_bool("Equipment.normallyInService"),
                )
            });
        connected_of.insert(
            t_mrid.clone(),
            in_service && t.get_bool("ACDCTerminal.connected").unwrap_or(true),
        );
        if let Some(ce) = t.get_ref("Terminal.ConductingEquipment") {
            let seq = t.get_i64("ACDCTerminal.sequenceNumber").unwrap_or(1);
            raw.entry(ce.to_string())
                .or_default()
                .push((seq, t_mrid.clone()));
        }
        match t
            .get_ref("Terminal.ConnectivityNode")
            .and_then(|cn| node_of_cn.get(cn))
        {
            Some(&node) => {
                bus_of.insert(t_mrid.clone(), view.bus_of(NodeIdx(node)).0);
            }
            None => unresolved.push(t_mrid.clone()),
        }
    }

    // A terminal with no ConnectivityNode gets a bus of its own, mirroring the
    // bus-branch path's boundary-node synthesis. It has no voltage level to
    // read, so `u_rated` stays unset.
    for t_mrid in unresolved {
        let idx = buses.len();
        buses.push(Bus {
            idx,
            bus_type: BusType::PQ,
            voltage_mag: 1.0,
            voltage_ang: 0.0,
            p_spec: 0.0,
            q_spec: 0.0,
            q_min: -f64::INFINITY,
            q_max: f64::INFINITY,
            u_rated: 0.0,
            zip_terms: Vec::new(),
        });
        bus_of.insert(t_mrid, idx);
    }

    let by_equipment = raw
        .into_iter()
        .map(|(eq, mut v)| {
            v.sort_by_key(|(seq, _)| *seq);
            (eq, v.into_iter().map(|(_, m)| m).collect())
        })
        .collect();

    // TopologicalNode -> bus, for the angle-reference and HVDC paths.
    let mut idx_of: HashMap<String, usize> = HashMap::new();
    for (node, tn) in nb.tn_of_node.iter().enumerate() {
        if let Some(tn) = tn {
            idx_of.insert(tn.clone(), view.bus_of(NodeIdx(node)).0);
        }
    }

    Ok((
        buses,
        idx_of,
        TerminalIndex {
            by_equipment,
            bus_of,
            connected_of,
        },
        nb,
        view,
    ))
}

/// Converts a CGMES dataset into a **node-breaker** network: buses from
/// connectivity nodes under `policy`, plus the branches that give retained
/// switches identity under `treatment`.
///
/// The returned transformer list is the model's own transformers followed by
/// one branch per non-degenerate retained switch, so a switch's flat branch
/// index is `lines.len() + model_transformers + n` for the *n*th entry of
/// [`BusView::retained`](crate::topology::BusView::retained) that survived. The
/// returned [`BusView`](crate::topology::BusView) is what maps those back.
///
/// With [`RetentionPolicy::MergeAll`](crate::topology::RetentionPolicy::MergeAll)
/// this is an ordinary bus-branch conversion that happens to have derived its
/// buses from EQ rather than TP — useful on a dataset with no TP profile at
/// all, which [`cgmes_to_buses_and_branches`] cannot read.
pub fn cgmes_node_breaker_to_buses_and_branches(
    ds: &CimDataset,
    s_base_va: f64,
    policy: &crate::topology::RetentionPolicy,
    treatment: crate::switches::SwitchTreatment,
) -> Result<crate::switches::NodeBreakerNetwork, CgmesError> {
    let (buses, idx_of, terms, nb, view) = build_node_breaker_skeleton(ds, policy)?;
    let converted = convert_equipment(ds, s_base_va, (buses, idx_of, terms))?;
    // The node-breaker path appends one branch per retained switch after the
    // model's own transformers, so the tap tables — which are parallel to the
    // model's transformers only — are dropped here rather than handed on
    // misaligned. Tap control over a node-breaker view is not wired up.
    let CgmesNetwork {
        buses,
        lines,
        transformers,
        shunts,
        zero_injection,
        ..
    } = converted;

    if treatment == crate::switches::SwitchTreatment::Merge && !view.retained().is_empty() {
        return Err(CgmesError::UnsupportedTransformer {
            mrid: "(retention policy)".to_string(),
            reason: "SwitchTreatment::Merge cannot represent a retained switch; use \
                     RetentionPolicy::MergeAll or SwitchTreatment::Regularize"
                .to_string(),
        });
    }

    Ok(crate::switches::NodeBreakerNetwork::new(
        buses,
        lines,
        transformers,
        shunts,
        view,
        nb.topology,
        nb.switch_mrids,
        zero_injection,
        treatment,
    ))
}

// ---------------------------------------------------------------------------
// Operational limits
// ---------------------------------------------------------------------------

/// The operating limits CGMES declares for one piece of equipment, indexed by
/// terminal.
///
/// `terminals[i]` corresponds to the same `i` that `TerminalIndex::bus` uses
/// — 0 is `sequenceNumber` 1, the branch's starting point — so a caller that
/// already knows which end of a branch it is looking at can index straight in.
/// Equipment whose limits are attached to the *equipment* rather than to a
/// terminal (CGMES permits both) has them repeated on every terminal, which is
/// the honest reading of a limit that names no side.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EquipmentLimits {
    pub terminals: Vec<crate::ratings::BranchLimits>,
}

impl EquipmentLimits {
    /// The limits of terminal `which`, or an empty set if that terminal has
    /// none.
    pub fn terminal(&self, which: usize) -> crate::ratings::BranchLimits {
        self.terminals.get(which).cloned().unwrap_or_default()
    }

    /// The tightest permanent rating over every terminal — the single number to
    /// use when a caller has one branch and no side in mind.
    pub fn tightest_patl(&self) -> Option<f64> {
        self.terminals
            .iter()
            .filter_map(|t| t.patl_a)
            .fold(None, |acc, v| {
                Some(match acc {
                    Some(a) => f64::min(a, v),
                    None => v,
                })
            })
    }
}

/// Read every `OperationalLimit` in the dataset, keyed by the mRID of the
/// equipment it applies to.
///
/// **This is the only route by which a CGMES network acquires ratings.** Until
/// this existed, `cgmes_to_buses_and_branches` produced `Line`s and
/// `Transformer`s with impedances and nothing else, so the question "is this
/// network secure" could not be asked of a CGMES input at all — even though
/// every conformity fixture in the tree carries the answer (768 `CurrentLimit`
/// objects in SmallGrid, 33,262 in RealGrid).
///
/// # What is read, and what is skipped
///
/// `CurrentLimit` only. `ActivePowerLimit`, `ApparentPowerLimit` and
/// `VoltageLimit` are recognised and **counted** rather than converted:
/// [`ratings::BranchLimits`](crate::ratings::BranchLimits) is expressed in
/// amperes, and silently folding an MVA limit into an ampere field would need a
/// voltage this function does not have. They are reported through the returned
/// `skipped` count so their absence is visible rather than assumed.
///
/// A limit is classified permanent or temporary from its
/// `OperationalLimitType`: `isInfiniteDuration`, or a `kind` of `patl`, makes it
/// the PATL; anything with an `acceptableDuration` becomes a
/// [`TemporaryLimit`](crate::ratings::TemporaryLimit). A type that says neither
/// is treated as permanent, since an unqualified limit that always applies is
/// what a bare `OperationalLimit` means.
///
/// `value` is preferred over `normalValue`, falling back to it — the conformity
/// fixtures populate `normalValue` and leave `value` absent, so a reader that
/// only looked at `value` would find every limit empty and report success.
pub fn cgmes_operational_limits(
    ds: &CimDataset,
) -> Result<(HashMap<String, EquipmentLimits>, LimitImportReport), CgmesError> {
    use crate::ratings::{BranchLimits, TemporaryLimit};

    // Terminal mRID -> (equipment mRID, 0-based position after sequence sort).
    let mut position_of: HashMap<String, (String, usize)> = HashMap::new();
    let mut by_equipment: HashMap<String, Vec<(i64, String)>> = HashMap::new();
    for mrid in by_type(ds, "Terminal") {
        let Some(t) = get(ds, mrid, "Terminal") else {
            continue;
        };
        let Some(ce) = t.get_ref("Terminal.ConductingEquipment") else {
            continue;
        };
        by_equipment.entry(ce.to_string()).or_default().push((
            t.get_i64("ACDCTerminal.sequenceNumber").unwrap_or(1),
            mrid.clone(),
        ));
    }
    let mut terminal_count: HashMap<String, usize> = HashMap::new();
    for (equipment, mut terms) in by_equipment {
        terms.sort_by_key(|(seq, _)| *seq);
        terminal_count.insert(equipment.clone(), terms.len());
        for (i, (_, t_mrid)) in terms.into_iter().enumerate() {
            position_of.insert(t_mrid, (equipment.clone(), i));
        }
    }

    // Limit-set mRID -> which terminals it covers. A set attached to the
    // equipment rather than a terminal covers all of them.
    let mut set_targets: HashMap<String, (String, Vec<usize>)> = HashMap::new();
    for mrid in by_type(ds, "OperationalLimitSet") {
        let Some(set) = get(ds, mrid, "OperationalLimitSet") else {
            continue;
        };
        if let Some(t) = set.get_ref("OperationalLimitSet.Terminal") {
            if let Some((equipment, which)) = position_of.get(t) {
                set_targets.insert(mrid.clone(), (equipment.clone(), vec![*which]));
                continue;
            }
        }
        if let Some(e) = set.get_ref("OperationalLimitSet.Equipment") {
            let n = terminal_count.get(e).copied().unwrap_or(0);
            if n > 0 {
                set_targets.insert(mrid.clone(), (e.to_string(), (0..n).collect()));
            }
        }
    }

    let mut limits: HashMap<String, EquipmentLimits> = HashMap::new();
    let mut report = LimitImportReport::default();

    for mrid in by_type(ds, "CurrentLimit") {
        let Some(limit) = get(ds, mrid, "CurrentLimit") else {
            continue;
        };
        let Some(value) = limit
            .get_f64("CurrentLimit.value")
            .or(limit.get_f64("CurrentLimit.normalValue"))
        else {
            report.without_value += 1;
            continue;
        };
        let Some(set_ref) = limit.get_ref("OperationalLimit.OperationalLimitSet") else {
            report.unattached += 1;
            continue;
        };
        let Some((equipment, which)) = set_targets.get(set_ref) else {
            report.unattached += 1;
            continue;
        };

        let (duration, permanent) = match limit.get_ref("OperationalLimit.OperationalLimitType") {
            Some(t) => match get(ds, t, "OperationalLimitType") {
                Some(kind) => {
                    let patl = kind
                        .get_bool("OperationalLimitType.isInfiniteDuration")
                        .unwrap_or(false)
                        || kind
                            .get_ref("OperationalLimitType.kind")
                            .is_some_and(|k| k.rsplit('.').next() == Some("patl"));
                    (
                        kind.get_f64("OperationalLimitType.acceptableDuration"),
                        patl || kind
                            .get_f64("OperationalLimitType.acceptableDuration")
                            .is_none(),
                    )
                }
                None => (None, true),
            },
            None => (None, true),
        };

        let entry = limits.entry(equipment.clone()).or_default();
        let needed = which.iter().copied().max().map(|m| m + 1).unwrap_or(0);
        if entry.terminals.len() < needed {
            entry.terminals.resize(needed, BranchLimits::default());
        }
        for &i in which {
            let slot = &mut entry.terminals[i];
            if permanent {
                // Several PATLs on one terminal is malformed but does occur;
                // honouring all of them means keeping the tightest.
                slot.patl_a = Some(match slot.patl_a {
                    Some(existing) => existing.min(value),
                    None => value,
                });
            } else {
                slot.tatl.push(TemporaryLimit {
                    acceptable_duration_s: duration,
                    value_a: value,
                });
            }
        }
        report.current_limits += 1;
    }

    for name in ["ActivePowerLimit", "ApparentPowerLimit", "VoltageLimit"] {
        report.skipped += by_type(ds, name).len();
    }

    Ok((limits, report))
}

/// What [`cgmes_operational_limits`] did and did not convert.
///
/// Returned rather than logged because a rating that quietly failed to import
/// reads downstream as "unlimited", which is the most dangerous possible
/// default: a security analysis on a network with no limits reports everything
/// secure.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LimitImportReport {
    /// `CurrentLimit` objects converted.
    pub current_limits: usize,
    /// Limits whose `OperationalLimitSet` named no terminal or equipment this
    /// dataset defines.
    pub unattached: usize,
    /// Limits carrying neither `value` nor `normalValue`.
    pub without_value: usize,
    /// Power and voltage limits, recognised but not expressible in amperes.
    pub skipped: usize,
}

#[cfg(test)]
mod voltage_control_tests {
    use super::*;

    /// A machine holding `bus` at `target`, sitting at that same bus — the
    /// only arrangement any vendored fixture has. `q_scheduled` is what it was
    /// dispatched to produce, which the split needs and the limits do not.
    fn reg(bus: usize, target: f64, q_min: f64, q_max: f64, id: &str) -> Regulation<'_> {
        Regulation {
            controlled_bus: bus,
            target_pu: target,
            q_min,
            q_max,
            id,
            at_bus: Some(bus),
            q_scheduled: 0.0,
        }
    }

    fn bus(idx: usize) -> Bus {
        Bus {
            idx,
            bus_type: BusType::PQ,
            voltage_mag: 1.0,
            voltage_ang: 0.0,
            p_spec: 0.0,
            q_spec: 0.0,
            // What `build_ac_bus_skeleton` starts every bus at: no limit, as
            // opposed to no capability. It is why the first contribution has
            // to assign rather than add.
            q_min: -f64::INFINITY,
            q_max: f64::INFINITY,
            u_rated: 400e3,
            zip_terms: Vec::new(),
        }
    }

    /// Two machines on one bus contribute both their capabilities, which is
    /// what the injections beside them have always done. Before this, the
    /// second `=` threw the first machine's limits away.
    #[test]
    fn two_machines_on_one_bus_sum_their_capability() {
        let mut buses = vec![bus(0), bus(1)];
        let mut vc = VoltageControl::new(2);
        vc.regulate(&mut buses, reg(1, 1.02, -2.0, 3.0, "a"));
        assert_eq!(buses[1].bus_type, BusType::PV);
        assert_eq!(
            (buses[1].q_min, buses[1].q_max),
            (-2.0, 3.0),
            "the first assigns"
        );

        vc.regulate(&mut buses, reg(1, 1.02, -1.5, 4.0, "b"));
        assert_eq!(
            (buses[1].q_min, buses[1].q_max),
            (-3.5, 7.0),
            "the second adds"
        );

        let report = vc.finish(&mut buses);
        assert_eq!(report.regulated_buses, 1);
        assert_eq!(report.shared_buses, 1);
        assert!(report.target_conflicts.is_empty());
    }

    /// One machine with no stated limit makes the bus's joint capability
    /// unlimited, which is the right reading of an absent `minQ`/`maxQ` — and
    /// the reason the accumulation must not treat ±∞ as a number to be
    /// replaced.
    #[test]
    fn an_unlimited_machine_makes_the_joint_capability_unlimited() {
        let mut buses = vec![bus(0)];
        let mut vc = VoltageControl::new(1);
        vc.regulate(&mut buses, reg(0, 1.0, -2.0, 3.0, "a"));
        vc.regulate(&mut buses, reg(0, 1.0, -f64::INFINITY, f64::INFINITY, "b"));
        assert!(buses[0].q_min.is_infinite() && buses[0].q_min < 0.0);
        assert!(buses[0].q_max.is_infinite() && buses[0].q_max > 0.0);
        assert!(!buses[0].q_min.is_nan() && !buses[0].q_max.is_nan());
    }

    /// A single machine is unaffected: it assigns, exactly as it always did.
    /// This is the case every existing fixture test depends on.
    #[test]
    fn one_machine_is_left_exactly_as_it_was() {
        let mut buses = vec![bus(0)];
        let mut vc = VoltageControl::new(1);
        vc.regulate(&mut buses, reg(0, 1.05, -1.0, 1.0, "only"));
        assert_eq!((buses[0].q_min, buses[0].q_max), (-1.0, 1.0));
        assert_eq!(buses[0].voltage_mag, 1.05);
        let report = vc.finish(&mut buses);
        assert_eq!(report.shared_buses, 0);
    }

    /// A target two controllers disagree on is **reported, not resolved**. The
    /// last writer still wins, which is what it always did — no vendored
    /// fixture has a disagreement, so any resolution rule would be untested,
    /// and choosing one here would make this a behaviour change rather than
    /// the limits-only fix it is.
    #[test]
    fn a_disagreeing_target_is_reported_and_the_last_still_wins() {
        let mut buses = vec![bus(0)];
        let mut vc = VoltageControl::new(1);
        vc.regulate(&mut buses, reg(0, 1.02, -1.0, 1.0, "first"));
        vc.regulate(&mut buses, reg(0, 1.06, -1.0, 1.0, "second"));

        assert_eq!(buses[0].voltage_mag, 1.06, "last writer still wins");
        let report = vc.finish(&mut buses);
        assert_eq!(report.target_conflicts.len(), 1);
        let c = &report.target_conflicts[0];
        assert_eq!(
            (c.bus, c.existing, c.proposed, c.id.as_str()),
            (0, 1.02, 1.06, "second")
        );
        // And the limits summed regardless — a disagreement about the target
        // says nothing about the machines' capability.
        assert_eq!((buses[0].q_min, buses[0].q_max), (-2.0, 2.0));
    }

    /// A load beside the machine is the machine's to cover: the bus's net
    /// injection is bounded by the machine's capability less the load, so the
    /// clamp fires when the machine saturates. The machine's own scheduled
    /// output is not "other" — it is what the solve replaces.
    #[test]
    fn a_load_beside_the_machine_shifts_the_bound_on_the_bus() {
        let mut buses = vec![bus(0)];
        let mut vc = VoltageControl::new(1);
        // A 0.3 p.u. reactive load, and the machine's scheduled 0.1 p.u., as
        // the import puts them in `q_spec`.
        buses[0].q_spec = -0.3 + 0.1;
        vc.regulate(
            &mut buses,
            Regulation {
                q_scheduled: 0.1,
                ..reg(0, 1.02, -1.0, 2.0, "m")
            },
        );
        let report = vc.finish(&mut buses);
        assert!((buses[0].q_min - (-1.3)).abs() < 1e-12);
        assert!((buses[0].q_max - 1.7).abs() < 1e-12);
        assert!((report.nonregulating_q[0] - (-0.3)).abs() < 1e-12);
    }

    /// Agreement within floating-point noise is agreement. Two exports of one
    /// set-point routinely differ in the last digit.
    #[test]
    fn a_negligible_difference_is_not_a_conflict() {
        let mut buses = vec![bus(0)];
        let mut vc = VoltageControl::new(1);
        vc.regulate(&mut buses, reg(0, 1.02, -1.0, 1.0, "first"));
        vc.regulate(&mut buses, reg(0, 1.02 + 1e-12, -1.0, 1.0, "second"));
        assert!(vc.finish(&mut buses).target_conflicts.is_empty());
    }
}
