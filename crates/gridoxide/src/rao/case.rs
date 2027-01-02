//! The network of a security analysis and of an optimization of remedial actions, from a
//! [`Model`].

use std::collections::BTreeMap;

use crate::model::{BalancedNetwork, BranchEnd, Model, ModelError};
use crate::network::ShuntAdm;
use crate::network::branch_flow::Terminal;
use crate::network::{Bus, Line, TapChanger, Transformer};

use super::{Network, Problem, Resolution};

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
    /// Flat branch index → the id of the line, transformer or switch, and of three windings
    /// `"{id} winding {w}"`, `w` from 0.
    pub branch_ids: Vec<String>,
    /// The flat branch index of each end of a line or transformer, and its terminal there.
    pub ends: BTreeMap<BranchEnd, (usize, Terminal)>,
    /// Bus index → the id of its node.
    pub bus_ids: Vec<String>,
    /// The bus of each generator and load, by id: what a problem names for a redispatch.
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
        let bus_of = |node: &str| {
            let node = model.nodes.position(node)?;
            network.topology.bus_of_node[node]
        };
        let mut ends = BTreeMap::new();
        let mut add = |ids: &[String], of: Vec<&[Option<(usize, Terminal)>]>| {
            for (id, at) in ids.iter().zip(of) {
                for (end, at) in at.iter().enumerate() {
                    let branch = id.clone();
                    ends.extend(at.map(|at| (BranchEnd { branch, end }, at)));
                }
            }
        };
        let lines = network.line_ends.iter().map(|e| &e[..]).collect();
        add(model.lines.ids(), lines);
        let two = network.transformer_ends.iter().map(|e| &e[..]).collect();
        add(model.transformers.ids(), two);
        let three = network.transformer3_ends.iter().map(|e| &e[..]).collect();
        add(model.transformers3.ids(), three);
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
            branch_ids: network.branch_names(model),
            ends,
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

    /// The bus at a terminal of a branch, by its flat index.
    pub(super) fn terminal_bus(&self, branch: usize, terminal: Terminal) -> usize {
        let (from, to) = match branch.checked_sub(self.lines.len()) {
            None => (self.lines[branch].from, self.lines[branch].to),
            Some(t) => (self.transformers[t].from, self.transformers[t].to),
        };
        match terminal {
            Terminal::From => from,
            Terminal::To => to,
        }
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

    /// Where what `problem` names is in this network.
    pub fn resolve(&self, problem: &Problem) -> Resolution {
        Resolution::with_bus_aliases(problem, &self.branch_ids, &self.bus_ids, &self.injections)
    }
}
