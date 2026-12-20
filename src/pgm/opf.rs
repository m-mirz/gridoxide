//! OPF from a PGM document and its companion OPF document: the
//! [`Model`](crate::model::Model) that [`opf::from_model`](crate::opf::from_model) solves, AC or DC.

use crate::opf::model::OpfData;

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
    use crate::model::cost::CostCurve;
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
