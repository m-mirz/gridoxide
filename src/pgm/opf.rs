//! OPF from a PGM document and its companion OPF document: the network
//! [`opf::dc`](crate::opf::dc) optimizes, and the [`Model`](crate::model::Model)
//! whose AC problem [`opf::from_model`](crate::opf::from_model) solves.

use std::collections::HashMap;

use crate::linear::btheta::DcBranch;
use crate::opf::OpfError;
use crate::opf::dc::{DcGenerator, DcLoad, DcOpfNetwork};
use crate::opf::model::OpfData;

/// Builds the network from a PGM document and its companion OPF document.
///
/// Three things need care, and each is a place a naive assembly goes
/// wrong:
///
/// - **The per-unit base must be the OPF document's.** `pgm_to_network`
///   takes `s_base_va`, and passing anything other than
///   `base_mva · 1e6` would put the network's per-unit powers on a
///   different base from the cost curves', which is invisible until the
///   dispatch comes out scaled.
/// - **The synthesized source branches and buses are dropped.** Converting
///   a PGM document appends a virtual slack bus per `source`, joined by an
///   impedance branch. That is right for a power flow, where the source's
///   output is an unknown; here the source's generator is a decision
///   variable listed in the OPF document, so the virtual pair would double
///   it. The physical end of a source branch is the reference bus.
/// - **Branch limits are keyed by PGM component id, not by flat index.**
///   `PgmNetwork::branch_idx` is the translation.
///
/// `approximation` picks how branch susceptance is formed, and it is not a
/// cosmetic choice — see [`DcOpfOptions`](crate::opf::dc::DcOpfOptions) for
/// the measured effect on the published baseline. [`DcApproximation::IgnoreG`] is what OPF should
/// normally use.
///
/// [`DcApproximation::IgnoreG`]: crate::linear::DcApproximation::IgnoreG
pub fn dc_opf_network_from_pgm(
    input: super::PgmInput,
    opf: &OpfData,
    freq_hz: f64,
    approximation: crate::linear::DcApproximation,
) -> Result<DcOpfNetwork, OpfError> {
    let base_mva = opf.base_mva;
    let s_base_va = base_mva * 1e6;

    let loads_raw: Vec<(u64, f64)> = input
        .data
        .sym_load
        .iter()
        .filter(|l| l.status != 0)
        .map(|l| (l.node, l.p_specified))
        .collect();
    let n_physical = input.data.node.len();

    let net = super::pgm_to_network(input, s_base_va, freq_hz);
    let branches: Vec<DcBranch> = crate::linear::btheta::dc_branches(
        &net.lines,
        &net.transformers,
        crate::linear::DcOptions {
            approximation,
            ..crate::linear::DcOptions::default()
        },
    )
    .into_iter()
    // A branch touching a virtual bus is a synthesized source connection.
    .filter(|b| b.from < n_physical && b.to < n_physical)
    .collect();

    // The reference is the physical bus a source attaches to. Falling back
    // to bus 0 keeps a source-less document solvable rather than erroring
    // on something the OPF itself does not need.
    let reference = net
        .source_branch_idx
        .values()
        .filter_map(|&flat| net.lines.get(flat))
        .map(|line| line.to.min(line.from))
        .find(|&bus| bus < n_physical)
        .unwrap_or(0);

    let mut limits = HashMap::new();
    for limit in &opf.branch_limit {
        let Some(&flat) = net.branch_idx.get(&limit.id) else {
            continue;
        };
        limits.insert(flat, limit.rate_pu(base_mva));
    }

    let mut generators = Vec::with_capacity(opf.generator.len());
    for g in &opf.generator {
        let Some(&bus) = net.node_idx.get(&g.node) else {
            return Err(OpfError::Backend(format!(
                "generator {} sits on node {}, which is not in the network document",
                g.index, g.node
            )));
        };
        let (p_min, p_max) = g.p_limits_pu(base_mva);
        generators.push(DcGenerator {
            index: g.index,
            bus,
            p_min,
            p_max,
            cost: g.cost.as_ref().map(|c| c.to_per_unit(base_mva)),
        });
    }

    let mut loads = Vec::new();
    for (node, p_specified) in loads_raw {
        let Some(&bus) = net.node_idx.get(&node) else {
            continue;
        };
        loads.push(DcLoad {
            bus,
            p: p_specified / s_base_va,
        });
    }

    Ok(DcOpfNetwork {
        n_buses: n_physical,
        reference,
        branches,
        limits,
        generators,
        loads,
        angle_limits: Vec::new(),
        base_mva,
    })
}

/// The model of a document and its companion OPF document, whose generators, costs and limits are
/// those of an optimal power flow.
///
/// - **Generators** are the companion's, `generator 3` the one of index 3. The document's own feed
///   in what the case had them at, which is what is to be found here. One without a cost is free.
/// - **The source** is the document's angle reference. It is left out: what it would feed in has no
///   cost and no limits. Its angle goes to the node, or to that of the first generator if none is
///   at the source.
/// - **Limits** of branches are by component id, those of voltages by node.
pub fn to_model(
    input: &super::PgmInput,
    opf: &OpfData,
    freq_hz: f64,
) -> Result<crate::model::Model, crate::model::ModelError> {
    use crate::cost::CostCurve;
    use crate::model::{Generator, ModelError, Table};

    let invalid = |what: String| ModelError::Invalid(what);
    let mut model = super::model::to_model(input, freq_hz)?;
    model.base_mva = opf.base_mva;
    model.external_grids = Table::default();
    model.generators = Table::default();
    for g in &opf.generator {
        let (id, node) = (format!("generator {}", g.index), g.node.to_string());
        let kv = match model.nodes.get(&node) {
            Some(node) => node.kv,
            None => {
                return Err(invalid(format!(
                    "{id} sits on node {node}, which is not in the network document"
                )));
            }
        };
        let free = || CostCurve::Polynomial {
            coefficients: vec![0.0],
        };
        let generator = Generator {
            voltage: Some(kv),
            p_min: Some(g.p_min),
            p_max: Some(g.p_max),
            q_min: g.q_min,
            q_max: g.q_max,
            cost: Some(g.cost.clone().unwrap_or_else(free)),
            ..Generator::new(node, 0.0, 0.0)
        };
        if model.generators.insert(&id, generator).is_some() {
            return Err(invalid(format!("there are two of {id}")));
        }
    }
    let generates = |node: &str| model.generators.iter().any(|(_, g)| g.node == node);
    let reference = (input.data.source.iter())
        .filter(|s| s.status != 0)
        .map(|s| (s.node.to_string(), s.u_ref_angle.to_degrees()))
        .find(|(node, _)| generates(node))
        .or_else(|| Some((opf.generator.first()?.node.to_string(), 0.0)));
    if let Some((node, angle)) = reference {
        let node = model.nodes.get_mut(&node).expect("a generator's node");
        node.reference = Some(angle);
    }
    for limit in opf.branch_limit.iter().filter(|limit| !limit.unlimited) {
        let id = limit.id.to_string();
        if let Some(line) = model.lines.get_mut(&id) {
            line.rating_mva = Some(limit.rate_a);
        } else if let Some(transformer) = model.transformers.get_mut(&id) {
            transformer.rating_mva = Some(limit.rate_a);
        }
    }
    for limit in &opf.bus_voltage {
        if let Some(node) = model.nodes.get_mut(&limit.node.to_string()) {
            node.v_min = Some(limit.v_min * node.kv);
            node.v_max = Some(limit.v_max * node.kv);
        }
    }
    Ok(model)
}
