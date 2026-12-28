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
//! [`model::to_model`] makes the [`Model`](crate::model::Model) of one, which every analysis takes.

use std::collections::HashMap;
use std::path::Path;

pub use cimmodel::CimDataset;
use cimmodel::Element;

mod dynamics;
pub mod gridox;
mod limits;
pub mod measurements;
pub mod model;
pub mod security;
mod taps;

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
    /// A `PowerTransformer` with a winding count this converter doesn't
    /// handle (only 2- and 3-winding are supported), or another shape this
    /// v1 converter doesn't attempt to guess at (e.g. tap changers on both
    /// ends of the same 2-winding transformer).
    UnsupportedTransformer { mrid: String, reason: String },
    /// A meter state estimation was given does not fit the network: an mRID it does not
    /// have, a bus that is not energized, a branch end that carries no flow.
    Measurement(String),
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
            CgmesError::UnsupportedTransformer { mrid, reason } => {
                write!(f, "PowerTransformer {mrid}: {reason}")
            }
            CgmesError::Measurement(what) => f.write_str(what),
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

/// Each equipment's terminals in `sequenceNumber` order.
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

fn equipment_in_service(in_service: Option<bool>, normally_in_service: Option<bool>) -> bool {
    in_service.or(normally_in_service).unwrap_or(true)
}

/// The in-service machine whose `referencePriority` is the highest (the smallest above 0), ties to
/// the first by mRID, of those `on_network` says are on it: a `SynchronousMachine` or an
/// `ExternalNetworkInjection`, which both carry one.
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
    /// `TopologicalNode` *is* the bus, whatever the switches do.
    #[default]
    BusBranchFromTp,
    /// `ConnectivityNode`s are the nodes and switches are edges between them.
    /// The buses follow the switches as the SSH sets them, not the TP's
    /// `TopologicalNode`s, so opening one splits a bus.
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
