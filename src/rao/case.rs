//! The network of a security analysis and of an optimization of remedial actions, from a
//! [`Model`].

use std::collections::BTreeMap;

use crate::model::{BalancedNetwork, Model, ModelError};
use crate::network::ShuntAdm;
use crate::network::{Bus, Line, TapChanger, Transformer};

use super::{Crac, Network, Resolution};

/// What a [`Network`] borrows.
///
/// Every switch is a branch, so that an action can operate it, and what is out of service is there
/// as an open branch. See [`BalancedNetwork::operable`].
#[derive(Clone, Debug)]
pub struct Case {
    pub buses: Vec<Bus>,
    pub lines: Vec<Line>,
    pub transformers: Vec<Transformer>,
    pub shunts: Vec<ShuntAdm>,
    /// Flat branch index → the id of the line, transformer or switch.
    pub branch_ids: Vec<String>,
    /// Bus index → the id of its node.
    pub bus_ids: Vec<String>,
    /// The bus of each generator and load, by id: what a CRAC names for a redispatch.
    pub injections: Vec<(String, usize)>,
    /// Flat indices of the branches that are open in the model.
    pub initially_open: Vec<usize>,
    /// Flat indices of the switches.
    pub switches: Vec<usize>,
    pub bus_countries: Vec<Option<String>>,
    /// Per bus, what its generators feed in, per unit, and 0 where they draw.
    pub generation: Vec<f64>,
    /// By transformer.
    pub tap_changers: Vec<Option<TapChanger>>,
    pub base_mva: f64,
    pub notes: Vec<crate::model::Note>,
}

impl Case {
    pub fn new(model: &Model) -> Result<Self, ModelError> {
        let (network, initially_open) = BalancedNetwork::operable(model)?;
        let of_branch = network.branch_ids(model);
        let bus_of = |node: &str| {
            let node = model.nodes.position(node)?;
            network.topology.bus_of_node[node]
        };
        let mut bus_countries = vec![None; network.buses.len()];
        for ((_, node), bus) in model.nodes.iter().zip(&network.topology.bus_of_node) {
            if let Some(bus) = *bus {
                bus_countries[bus] = node.country.clone();
            }
        }
        let mut generation = vec![0.0; network.buses.len()];
        // One name per injection. A generator comes first where a load has the same.
        let mut injections: BTreeMap<String, usize> = BTreeMap::new();
        for (id, g) in model.generators.iter().filter(|(_, g)| g.in_service) {
            if let Some(bus) = bus_of(&g.node) {
                generation[bus] += g.p.total() / model.base_mva;
                injections.insert(id.to_string(), bus);
            }
        }
        for (id, load) in model.loads.iter().filter(|(_, l)| l.in_service) {
            if let Some(bus) = bus_of(&load.node) {
                injections.entry(id.to_string()).or_insert(bus);
            }
        }
        for g in &mut generation {
            *g = g.max(0.0);
        }
        Ok(Self {
            branch_ids: of_branch.iter().map(|(id, _)| id.to_string()).collect(),
            bus_ids: network.bus_ids(model),
            injections: injections.into_iter().collect(),
            initially_open,
            switches: network.switch_branch.iter().flatten().copied().collect(),
            bus_countries,
            generation,
            base_mva: model.base_mva,
            notes: [&*model.notes, &*network.notes].concat(),
            buses: network.buses,
            lines: network.lines,
            transformers: network.transformers,
            shunts: network.shunts,
            tap_changers: network.changers,
        })
    }

    pub fn network(&self) -> Network<'_> {
        Network {
            buses: &self.buses,
            lines: &self.lines,
            transformers: &self.transformers,
            branch_ids: &self.branch_ids,
            bus_ids: &self.bus_ids,
            initially_open: &self.initially_open,
            bus_countries: &self.bus_countries,
            shunts: &self.shunts,
            generation: &self.generation,
            tap_changers: &self.tap_changers,
            switches: &self.switches,
            base_mva: self.base_mva,
        }
    }

    /// Where what `crac` names is in this network.
    pub fn resolve(&self, crac: &Crac) -> Resolution {
        Resolution::with_bus_aliases(crac, &self.branch_ids, &self.bus_ids, &self.injections)
    }
}
