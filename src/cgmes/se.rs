//! State estimation on a converted CGMES network, its meters placed by mRID.
//!
//! [`se_case`] is to a [`CgmesNetwork`] what [`matpower::se_case`](crate::matpower::se_case) is
//! to a MATPOWER case: the network as the power flow sees it, with no converter in between, and
//! the meters resolved onto its buses and branch ends. A meter names a `TopologicalNode` for a
//! voltage or an injection and a `Terminal` for a flow, which is how CGMES's own `Analog`s are
//! placed and what a CGMES model's mRIDs stay stable for.
//!
//! Unlike a MATPOWER case, a CGMES model says which buses can inject nothing at all:
//! [`CgmesNetwork::zero_injection`]. Those are held at zero injection exactly, as hard
//! constraints; clear the flags (or call [`SeCase::drop_zero_injection`]) to let them inject
//! whatever their meters say.
//!
//! ```no_run
//! # use gridoxide::cgmes::{cgmes_to_network, load_profiles, se};
//! # use gridoxide::measurement_file;
//! # fn f(paths: &[&std::path::Path], json: &str) -> Result<(), Box<dyn std::error::Error>> {
//! let ds = load_profiles(paths)?;
//! let net = cgmes_to_network(&ds, 100e6)?;
//! let meters = se::measurements(&measurement_file::parse(json)?)?;
//! let case = se::se_case(&net, 100e6, &meters)?;
//! # Ok(()) }
//! ```

use std::collections::HashMap;

use crate::measurement::{Measurement, MeasurementKind, Target};
use crate::measurement_file::{FileMeasurement, Kind, Place};
use crate::se::SeNetwork;
use crate::se::case::SeCase;

use super::{CgmesError, CgmesNetwork};

/// What a [`CgmesMeasurement`] measures, in CGMES's units.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CgmesQuantity {
    /// |V| at a node, per unit of the node's bus base.
    VoltagePerUnit,
    /// |V| at a node, kV line to line.
    VoltageKv,
    /// The net injection at a node, MW, positive into the network.
    ActiveInjection,
    /// The net injection at a node, MVAr, positive into the network.
    ReactiveInjection,
    /// The flow at a terminal, MW, positive from its node into its equipment, as `SvPowerFlow`.
    ActiveFlow,
    /// The flow at a terminal, MVAr, positive from its node into its equipment.
    ReactiveFlow,
}

/// One meter on a CGMES network: a node's mRID for a voltage or an injection, a terminal's for
/// a flow; `value` and `sigma` in the quantity's unit.
#[derive(Clone, Debug, PartialEq)]
pub struct CgmesMeasurement {
    pub quantity: CgmesQuantity,
    pub at: String,
    pub value: f64,
    pub sigma: f64,
}

/// A measurement file's meters ([`crate::measurement_file`]) as CGMES measurements.
///
/// Refused: a meter placed by MATPOWER `bus` or `branch_row`, or a MATPOWER branch-end kind
/// (`p_from`, …). Whether the mRID is in the network is [`se_case`]'s to check.
pub fn measurements(file: &[FileMeasurement]) -> Result<Vec<CgmesMeasurement>, CgmesError> {
    use CgmesQuantity as Q;
    file.iter()
        .enumerate()
        .map(|(k, m)| {
            let refuse = |what: String| CgmesError::Measurement(format!("measurement {k}: {what}"));
            let at = match &m.at {
                Place::Node(id) | Place::Terminal(id) => id.clone(),
                Place::Bus(_) | Place::BranchRow { .. } => {
                    return Err(refuse(
                        "placed by MATPOWER bus or branch_row; a CGMES model takes node and \
                         terminal mRIDs"
                            .into(),
                    ));
                }
            };
            let quantity = match m.kind {
                Kind::Vm => Q::VoltagePerUnit,
                Kind::VKv => Q::VoltageKv,
                Kind::PInj => Q::ActiveInjection,
                Kind::QInj => Q::ReactiveInjection,
                Kind::PFlow => Q::ActiveFlow,
                Kind::QFlow => Q::ReactiveFlow,
                Kind::PFrom | Kind::QFrom | Kind::PTo | Kind::QTo => {
                    return Err(refuse(format!(
                        "{} is a MATPOWER branch end; at a terminal it is p_flow or q_flow",
                        m.kind.name()
                    )));
                }
            };
            Ok(CgmesMeasurement {
                quantity,
                at,
                value: m.value,
                sigma: m.sigma,
            })
        })
        .collect()
}

/// The network an estimate on `net` is fitted on: which of its buses are energized, among
/// others.
pub fn se_network(net: &CgmesNetwork) -> SeNetwork {
    let mut ybus = crate::network::build_ybus(net.buses.len(), &net.lines, &net.transformers);
    crate::network::stamp_shunts(&mut ybus, &net.shunts);
    SeNetwork::from_bus_network(
        &net.buses,
        ybus.finish(),
        &net.lines,
        &net.transformers,
        &net.shunts,
        net.zero_injection.clone(),
    )
}

/// A state-estimation case on `net`, with `measurements` placed on it.
///
/// `s_base_va` must be the base `net` was converted on: powers are per unit of it. Node ids of
/// the result ([`SeCase::node_idx`]) are bus indices; [`CgmesNetwork::bus_ids`] names them.
///
/// Refused: an mRID that is not a `TopologicalNode` (for a voltage or an injection) or a
/// `Terminal` of a branch carrying flow (for a flow: a line or transformer end, connected at
/// both ends); a bus that is not energized; a voltage in kV on a bus with no rated voltage; a
/// value that is not finite or a sigma that is not positive; no meters at all.
pub fn se_case(
    net: &CgmesNetwork,
    s_base_va: f64,
    measurements: &[CgmesMeasurement],
) -> Result<SeCase, CgmesError> {
    use CgmesQuantity as Q;

    let n = net.buses.len();
    let network = se_network(net);
    let s_base_mva = s_base_va / 1e6;
    let refuse = |what: String| Err(CgmesError::Measurement(what));

    let mut rows = Vec::with_capacity(measurements.len());
    for m in measurements {
        let what = format!("{:?} at {}", m.quantity, m.at);
        if !(m.sigma.is_finite() && m.sigma > 0.0 && m.value.is_finite()) {
            return refuse(format!(
                "{what} has value {} and sigma {}; a measurement needs a finite value and a \
                 positive sigma",
                m.value, m.sigma
            ));
        }
        let bus = || match net.node_bus.get(&m.at) {
            Some(&i) if network.energized[i] => Ok(i),
            Some(_) => Err(CgmesError::Measurement(format!(
                "{what}: the node's bus is not energized"
            ))),
            None => Err(CgmesError::Measurement(format!(
                "{what}: no TopologicalNode with this mRID"
            ))),
        };
        let branch_end = || {
            let Some(&(branch, terminal)) = net.terminal_branch.get(&m.at) else {
                return Err(CgmesError::Measurement(format!(
                    "{what}: no Terminal of a line or transformer carrying flow with this mRID"
                )));
            };
            if let Some(t) = branch
                .checked_sub(net.lines.len())
                .map(|k| &net.transformers[k])
                && (t.from_status == 0 || t.to_status == 0)
            {
                return Err(CgmesError::Measurement(format!(
                    "{what}: the transformer is open at one end and carries no flow"
                )));
            }
            Ok(Target::BranchTerminal { branch, terminal })
        };
        let (kind, target, value, sigma) = match m.quantity {
            Q::VoltagePerUnit => (
                MeasurementKind::VoltageMagnitude,
                Target::Bus(bus()?),
                m.value,
                m.sigma,
            ),
            Q::VoltageKv => {
                let i = bus()?;
                let base_kv = net.buses[i].u_rated / 1e3;
                if !base_kv.is_finite() || base_kv <= 0.0 {
                    return refuse(format!("{what}: the bus has no rated voltage to divide by"));
                }
                (
                    MeasurementKind::VoltageMagnitude,
                    Target::Bus(i),
                    m.value / base_kv,
                    m.sigma / base_kv,
                )
            }
            Q::ActiveInjection | Q::ReactiveInjection => (
                if m.quantity == Q::ActiveInjection {
                    MeasurementKind::ActivePower
                } else {
                    MeasurementKind::ReactivePower
                },
                Target::Bus(bus()?),
                m.value / s_base_mva,
                m.sigma / s_base_mva,
            ),
            Q::ActiveFlow | Q::ReactiveFlow => (
                if m.quantity == Q::ActiveFlow {
                    MeasurementKind::ActivePower
                } else {
                    MeasurementKind::ReactivePower
                },
                branch_end()?,
                m.value / s_base_mva,
                m.sigma / s_base_mva,
            ),
        };
        rows.push(Measurement {
            kind,
            target,
            value,
            sigma,
        });
    }
    if rows.is_empty() {
        return refuse("no measurements: there is nothing to estimate from".into());
    }

    let node_idx: HashMap<u64, usize> = (0..n).map(|i| (i as u64, i)).collect();
    Ok(SeCase {
        network,
        buses: net.buses.clone(),
        measurements: rows,
        node_idx,
        phases: 1,
    })
}
