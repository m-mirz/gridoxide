//! A Dynawo case from its IIDM network: the static network read from the IIDM
//! file, the dynamic models from the `.dyd`/`.par` pair, joined by
//! [`dyd::case_from_network`](crate::dynamics::dyd::case_from_network).

use std::path::Path;

use num_complex::Complex;

use crate::dynamics::DynamicSystem;
use crate::dynamics::dyd::{
    CaseOptions, DydError, DydWarning, StaticLoad, StaticNetwork, case_from_network, read_dyd,
    read_par,
};
use crate::model::{Model, Transformer};

fn nominal(model: &Model, node: &str) -> Option<f64> {
    model.nodes.get(node).map(|n| n.kv)
}

/// Reads a whole Dynawo case — the IIDM network and the `.dyd`/`.par` pair —
/// and returns a system ready to integrate.
///
/// The IIDM states each generator's id, which is what a `blackBoxModel`'s
/// `staticId` names, and each load's `p0`/`q0`, which is what recovers a
/// machine's own terminal power from its bus's — see
/// [`case_from_network`].
///
/// A generator holds the voltage the file records for its bus, where it has one. Dynawo starts from
/// the recorded state, and a generator at a reactive limit is not at its `targetV` there.
///
/// Dynawo has the voltages at a line's ends each per unit of their own level. Between two nominal
/// voltages a line is thus a transformer of their ratio, its impedance seen from the second one.
pub fn load_case(
    iidm_path: impl AsRef<Path>,
    dyd_path: impl AsRef<Path>,
    par_path: impl AsRef<Path>,
    opts: CaseOptions,
) -> Result<(DynamicSystem, Vec<DydWarning>), DydError> {
    let failed = |e: &dyn std::fmt::Display| DydError::Iidm(e.to_string());
    let (mut model, solved_kv) = super::read_solved(iidm_path).map_err(|e| failed(&e))?;
    for id in model.generators.ids().to_vec() {
        let g = model.generators.get_mut(&id).expect("its own id");
        if let (Some(voltage), Some(solved)) = (&mut g.voltage, solved_kv.get(&g.node)) {
            *voltage = *solved;
        }
    }
    let between_levels: Vec<String> = (model.lines.iter())
        .filter(|(_, line)| nominal(&model, &line.from) != nominal(&model, &line.to))
        .map(|(id, _)| id.to_string())
        .collect();
    for id in between_levels {
        let line = model.lines.remove(&id).expect("its own id");
        let rated_kv = [&line.from, &line.to].map(|node| nominal(&model, node).unwrap_or(f64::NAN));
        let transformer = Transformer {
            name: line.name,
            in_service: line.in_service,
            g: line.g,
            b: line.b,
            ..Transformer::new(line.from, line.to, rated_kv, line.r, line.x)
        };
        model.transformers.insert(id, transformer);
    }
    let network = model.balanced().map_err(|e| failed(&e))?;
    let dyd = read_dyd(dyd_path)?;
    let par = read_par(par_path)?;

    let bus_of = |node: &str| {
        let node = model.nodes.position(node)?;
        network.topology.bus_of_node[node]
    };
    let generators = (model.generators.iter())
        .filter(|(_, g)| g.in_service)
        .filter_map(|(id, g)| Some((id.to_string(), bus_of(&g.node)?)))
        .collect();
    let loads = (model.loads.iter())
        .filter(|(_, l)| l.in_service)
        .filter_map(|(id, l)| {
            Some(StaticLoad {
                id: id.to_string(),
                bus: bus_of(&l.node)?,
                s: -Complex::new(l.p.total(), l.q.total()) / model.base_mva,
            })
        })
        .collect();

    case_from_network(
        &StaticNetwork {
            buses: &network.buses,
            lines: &network.lines,
            transformers: &network.transformers,
            shunts: &network.shunts,
            base_mva: model.base_mva,
            generators,
            loads,
        },
        &dyd,
        &par,
        opts,
    )
}
