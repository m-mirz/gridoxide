//! Short circuits on a model: what is asked, what comes out, and power-grid-model's way to find it.
//! IEC 60909's is in [`iec`](super::iec).

use num_complex::Complex;
use serde::{Deserialize, Serialize};

use super::topology::{Branches, Topology};
use super::unbalanced::Passive;
use super::{Correction, Decision, IecNetwork, Model, ModelError, Table};
use crate::network::branch_flow::Terminal;
use crate::network::source_impedance_pu_seq;
use crate::shortcircuit::{
    self, FaultAdmittance, FaultPhase, FaultType, ScNetwork3Ph, ScSource, ShortCircuitError,
    VoltageScaling,
};

type Phases = [Complex<f64>; 3];

/// A short circuit at a node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fault {
    pub node: String,
    #[serde(rename = "type")]
    pub kind: FaultType,
    /// `None`: phase a, or b and c of a two-phase fault.
    pub phase: Option<FaultPhase>,
    /// The fault's own resistance and reactance, ohm: to earth, or between the phases of a two-phase
    /// fault.
    #[serde(default)]
    pub r: f64,
    #[serde(default)]
    pub x: f64,
}

impl Fault {
    /// One without an impedance of its own.
    pub fn bolted(node: impl Into<String>, kind: FaultType) -> Self {
        Self {
            node: node.into(),
            kind,
            phase: None,
            r: 0.0,
            x: 0.0,
        }
    }

    pub(super) fn phase(&self) -> Result<FaultPhase, ModelError> {
        let phase = self.phase.unwrap_or_else(|| self.kind.default_phase());
        if !phase.fits(self.kind) {
            return Err(self.invalid("its phases are not those of its type"));
        }
        Ok(phase)
    }

    pub(super) fn bus(&self, topology: &Topology, model: &Model) -> Result<usize, ModelError> {
        if !(self.r.is_finite() && self.x.is_finite()) {
            return Err(self.invalid("its impedance is not a value"));
        }
        topology
            .bus(model, "fault at", &self.node, &self.node)?
            .ok_or_else(|| self.invalid("the node is out of service"))
    }

    fn invalid(&self, what: &str) -> ModelError {
        ModelError::Invalid(format!("fault at \"{}\": {what}", self.node))
    }
}

/// How the sources drive a fault.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShortCircuitMethod {
    /// IEC 60909's equivalent voltage source at the fault, with its correction factors. Every source
    /// is its impedance only; line charging and shunts are left out.
    #[default]
    Iec60909,
    /// Each external grid behind its own voltage, as power-grid-model has it, on the network with its
    /// line charging and shunts. Machines feed nothing.
    Sources,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShortCircuitOptions {
    pub method: ShortCircuitMethod,
    pub scaling: VoltageScaling,
    /// How long after the fault a breaker opens at the earliest, s: for the breaking current.
    pub breaking_delay: f64,
}

impl Default for ShortCircuitOptions {
    fn default() -> Self {
        Self {
            method: ShortCircuitMethod::default(),
            scaling: VoltageScaling::default(),
            breaking_delay: 0.1,
        }
    }
}

/// What one fault draws. Currents are in A.
#[derive(Clone, Debug)]
pub struct FaultCurrent {
    pub fault: Fault,
    /// Into the fault, by phase.
    pub current: Phases,
    /// The largest of them: the initial symmetrical short-circuit current.
    pub ik: f64,
    /// √3 · nominal voltage · `ik`, MVA.
    pub power_mva: f64,
    /// What flows to earth.
    pub earth: f64,
    /// The highest instantaneous value. By IEC 60909 for faults clear of earth and three-phase ones.
    pub peak: Option<f64>,
    /// The symmetrical current a breaker has to open, by IEC 60909.
    pub breaking: Option<f64>,
    /// What the fault sees of the grid in the zero, positive and negative sequence, ohm. `None`
    /// where a sequence has no path to earth, and by the method of sources.
    pub impedance: [Option<Complex<f64>>; 3],
}

impl FaultCurrent {
    pub(super) fn new(fault: &Fault, current: Phases, kv: f64) -> Self {
        let ik = current.iter().map(|i| i.norm()).fold(0.0, f64::max);
        Self {
            fault: fault.clone(),
            current,
            ik,
            power_mva: 3f64.sqrt() * kv * ik / 1e3,
            earth: current.iter().sum::<Complex<f64>>().norm(),
            peak: None,
            breaking: None,
            impedance: [None; 3],
        }
    }
}

/// A short circuit by the ids of the model. Currents are in A, by phase.
#[derive(Clone, Debug, Default)]
pub struct ShortCircuit {
    pub faults: Vec<FaultCurrent>,
    /// Voltages to earth during the fault, per unit of the nominal one. A node nothing feeds is not in
    /// it.
    pub voltages: Table<Phases>,
    /// Into the line at `from` and at `to`.
    pub lines: Table<[Phases; 2]>,
    pub transformers: Table<[Phases; 2]>,
    pub transformers3: Table<[Phases; 3]>,
    /// What each feeds in.
    pub generators: Table<Phases>,
    /// What motors, and what else has an [`Infeed`](super::Infeed) among the loads, feed in.
    pub loads: Table<Phases>,
    pub external_grids: Table<Phases>,
    /// What each draws.
    pub shunts: Table<Phases>,
    /// IEC 60909's correction factors.
    pub corrections: Vec<Correction>,
    /// Data the model does not have, and what was taken instead.
    pub assumed: Vec<Decision>,
    /// What may feed the fault but is not in the result, for want of data.
    pub left_out: Vec<Decision>,
}

/// What `at` says of each end of a branch, for those with one.
pub(super) fn ends_of<T, E: Copy, const N: usize>(
    table: &Table<T>,
    ends: &[[Option<E>; N]],
    at: impl Fn(E) -> Phases,
) -> Table<[Phases; N]> {
    let mut out = Table::default();
    for (id, ends) in table.ids().iter().zip(ends) {
        if ends.iter().any(Option::is_some) {
            out.insert(
                id.as_str(),
                ends.map(|end| end.map_or_else(Phases::default, &at)),
            );
        }
    }
    out
}

pub(super) fn solve(
    model: &Model,
    faults: &[Fault],
    options: ShortCircuitOptions,
) -> Result<ShortCircuit, ModelError> {
    match options.method {
        ShortCircuitMethod::Iec60909 => {
            let [fault] = faults else {
                return Err(ModelError::Invalid(format!(
                    "IEC 60909's method takes one fault at a time, not {}; the method of sources \
                     takes several",
                    faults.len()
                )));
            };
            let network = IecNetwork::new(model, options.scaling)?;
            let mut results =
                network.solve(model, std::slice::from_ref(fault), options.breaking_delay)?;
            Ok(results.remove(0))
        }
        ShortCircuitMethod::Sources => by_sources(model, faults, options.scaling),
    }
}

fn by_sources(
    model: &Model,
    faults: &[Fault],
    scaling: VoltageScaling,
) -> Result<ShortCircuit, ModelError> {
    let topology = Topology::new(model)?;
    let from_model = Branches::new(model, &topology, false)?;
    let base = model.base_mva;
    let passive = Passive::new(model, &topology, &from_model)?;

    let mut sources = Vec::new();
    let mut source_of = Vec::new();
    let mut missing = Vec::new();
    for (k, (id, grid)) in model.external_grids.iter().enumerate() {
        let at = topology.bus(model, "external grid", id, &grid.node)?;
        // For what it refuses. An ideal grid has no current, however small its impedance is taken.
        super::topology::grid_impedance(id, grid, base)?;
        let Some(at) = at.filter(|_| grid.in_service) else {
            continue;
        };
        let Some(power) = grid.short_circuit_mva else {
            missing.push(format!("external grid \"{id}\""));
            continue;
        };
        if grid.z0_over_z1 <= 0.0 {
            return Err(super::topology::invalid(
                "external grid",
                id,
                format_args!("its z0_over_z1 is {}", grid.z0_over_z1),
            ));
        }
        let (r1, x1, r0, x0) = source_impedance_pu_seq(power, grid.r_over_x, grid.z0_over_z1, base);
        sources.push(ScSource {
            node: at,
            y1: Complex::new(r1, x1).inv(),
            y0: Complex::new(r0, x0).inv(),
            angle: grid.angle.to_radians(),
        });
        source_of.push(k);
    }
    if !missing.is_empty() {
        return Err(ModelError::Missing {
            what: "a short circuit needs the short-circuit power, which is",
            elements: missing,
        });
    }

    if sources.is_empty() {
        return Err(ModelError::Unsupported(
            "the method of sources has the external grids alone feed a fault, and the model has none \
             in service; IEC 60909's has the machines too"
                .into(),
        ));
    }

    let kv: Vec<f64> = (topology.kv.iter().chain(&from_model.stars))
        .copied()
        .collect();
    let at_fault = faults
        .iter()
        .map(|f| {
            let bus = f.bus(&topology, model)?;
            let z = Complex::new(f.r, f.x) * base / (kv[bus] * kv[bus]);
            Ok(shortcircuit::Fault {
                bus,
                fault_type: f.kind,
                fault_phase: f.phase()?,
                y_fault: if z == Complex::default() {
                    FaultAdmittance::Bolted
                } else {
                    FaultAdmittance::Finite(z.inv())
                },
            })
        })
        .collect::<Result<Vec<_>, ModelError>>()?;

    let network = ScNetwork3Ph {
        n_nodes: kv.len(),
        branches: passive.branches,
        shunts: passive.shunts,
        sources,
        u_rated: kv.iter().map(|kv| kv * 1e3).collect(),
        s_base_va: base * 1e6,
    };
    let report = shortcircuit::short_circuit(&network, &at_fault, scaling).map_err(failed)?;

    let mut out = ShortCircuit {
        faults: faults
            .iter()
            .zip(&at_fault)
            .zip(&report.faults)
            .map(|((f, at), &i)| FaultCurrent::new(f, i, kv[at.bus]))
            .collect(),
        voltages: voltages(model, &topology, |bus| {
            report.energized[bus].then(|| report.voltages[bus])
        }),
        ..Default::default()
    };
    let end = |(k, terminal): (usize, Terminal)| {
        report.branches[k][match terminal {
            Terminal::From => 0,
            Terminal::To => 1,
        }]
    };
    out.lines = ends_of(&model.lines, &passive.line_ends, end);
    out.transformers = ends_of(&model.transformers, &passive.transformer_ends, end);
    out.transformers3 = ends_of(&model.transformers3, &passive.transformer3_ends, end);
    for (&k, &i) in source_of.iter().zip(&report.sources) {
        (out.external_grids).insert(model.external_grids.ids()[k].as_str(), i);
    }
    for (&k, &i) in passive.shunt_of.iter().zip(&report.shunts) {
        out.shunts.insert(model.shunts.ids()[k].as_str(), i);
    }
    Ok(out)
}

pub(super) fn failed(e: ShortCircuitError) -> ModelError {
    ModelError::Unsupported(e.to_string())
}

/// Per unit of each node's own nominal voltage.
pub(super) fn voltages(
    model: &Model,
    topology: &Topology,
    of: impl Fn(usize) -> Option<Phases>,
) -> Table<Phases> {
    let mut out = Table::default();
    for ((id, node), bus) in model.nodes.iter().zip(&topology.bus_of_node) {
        if let Some((bus, v)) = bus.and_then(|bus| Some((bus, of(bus)?))) {
            out.insert(id, v.map(|v| v * (topology.kv[bus] / node.kv)));
        }
    }
    out
}
