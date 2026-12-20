//! State estimation on a CGMES model, its meters placed by mRID.
//!
//! The MATPOWER cases of benchmark-grids, converted to CGMES by cimoxide-import, carry the same
//! network as the case itself, so one set of meters, taken at the solved state with MATPOWER's own
//! formulas (`matpower_se_test::measurements_at`) and placed by the converted model's
//! `TopologicalNode` and `Terminal` mRIDs, must estimate the state of the case. Noise-free and
//! complete, the meters determine it exactly, so a meter placed on the wrong node, the wrong end of
//! its branch, with the wrong sign or in the wrong unit misses it.
//!
//! The mRIDs are found as cimimport describes its objects: `MATPOWER bus {n}` on a node,
//! `MATPOWER branch {row + 1}` on a branch. Which of a branch's terminals is MATPOWER's from end is
//! by the node it is at, since a transformer's terminals may be numbered the other way round.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use gridoxide::cgmes::measurements::add_measurements;
use gridoxide::cgmes::model::to_model;
use gridoxide::cgmes::{CgmesTopologyMode, CimDataset, load_profiles};
use gridoxide::measurement_file::{FileMeasurement, Kind, MeasurementFile, Place};
use gridoxide::model::{Model, StateEstimation};
use gridoxide::se::nr::SeStatus;

use crate::matpower_se_test::{Solved, case_path, measurements_at, solved};

/// A case, and what it is as CGMES.
pub(crate) struct Converted {
    pub(crate) solved: Solved,
    pub(crate) ds: CimDataset,
    pub(crate) model: Model,
    /// The converted profiles' files.
    pub(crate) paths: Vec<PathBuf>,
    nodes: HashMap<String, String>,
}

pub(crate) fn convert(name: &str) -> Option<Converted> {
    let text = std::fs::read_to_string(case_path(name)?).unwrap();
    let converted = cimimport::matpower(name, &text, &Default::default()).expect("convert");
    // One directory per test thread: the tests convert the same case at once.
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("cgmes-se")
        .join(format!("{name}-{:?}", std::thread::current().id()));
    std::fs::create_dir_all(&dir).unwrap();
    let paths: Vec<PathBuf> = converted
        .files
        .iter()
        .map(|(file, xml)| {
            let path = dir.join(file);
            std::fs::write(&path, xml).unwrap();
            path
        })
        .collect();
    let refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    let ds = load_profiles(&refs).expect("decode the converted profiles");
    Some(Converted {
        solved: solved(name)?,
        model: to_model(&ds, CgmesTopologyMode::Auto).expect("read CGMES"),
        nodes: described(&ds, &["TopologicalNode"]),
        ds,
        paths,
    })
}

/// `IdentifiedObject.description` → mRID, over `classes`.
fn described(ds: &CimDataset, classes: &[&str]) -> HashMap<String, String> {
    classes
        .iter()
        .filter_map(|class| ds.by_type.get(*class))
        .flatten()
        .filter_map(|id| {
            let d = ds.entries[id].get_str("IdentifiedObject.description")?;
            Some((d.to_string(), id.clone()))
        })
        .collect()
}

impl Converted {
    /// The node of the bus numbered `number`.
    pub(crate) fn node(&self, number: u64) -> &str {
        &self.nodes[&format!("MATPOWER bus {number}")]
    }

    /// The same in the model, which may be made of the `ConnectivityNode`s.
    pub(crate) fn model_node(&self, number: u64) -> &str {
        let node = self.node(number);
        if self.model.nodes.contains(node) {
            return node;
        }
        (self.ds.by_type["ConnectivityNode"].iter())
            .find(|n| {
                let around = self.ds.entries[*n].get_ref("ConnectivityNode.TopologicalNode");
                around == Some(node)
            })
            .expect("a node")
    }

    /// The `TopologicalNode` that a terminal is at.
    pub(crate) fn node_of_terminal(&self, terminal: &str) -> Option<&str> {
        self.ds.entries[terminal].get_ref("Terminal.TopologicalNode")
    }

    /// Per `mpc.branch` row, its terminal at MATPOWER's from end and at its to end.
    pub(crate) fn branch_ends(&self) -> HashMap<u64, [String; 2]> {
        let equipment = described(
            &self.ds,
            &["ACLineSegment", "PowerTransformer", "SeriesCompensator"],
        );
        let mut terminals: HashMap<&str, Vec<&String>> = HashMap::new();
        for t in &self.ds.by_type["Terminal"] {
            if let Some(eq) = self.ds.entries[t].get_ref("Terminal.ConductingEquipment") {
                terminals.entry(eq).or_default().push(t);
            }
        }
        let mut out = HashMap::new();
        for (row, br) in self.solved.case.branch.iter().enumerate() {
            let Some(eq) = equipment.get(&format!("MATPOWER branch {}", row + 1)) else {
                continue;
            };
            let at = |bus: f64| {
                let node = Some(self.node(bus as u64));
                let mut here = terminals[eq.as_str()].iter();
                here.find(|t| self.node_of_terminal(t) == node)
                    .map(|t| t.to_string())
            };
            if let (Some(f), Some(t)) = (at(br[0]), at(br[1])) {
                out.insert(row as u64, [f, t]);
            }
        }
        out
    }

    /// `meters`, placed by mRID; every other voltage in kV rather than per unit.
    fn by_mrid(&self, meters: &[FileMeasurement]) -> Vec<FileMeasurement> {
        let ends = self.branch_ends();
        let bus = self.solved.case.bus.iter();
        let base_kv: HashMap<u64, f64> = bus.map(|b| (b[0] as u64, b[9])).collect();
        let one = |(k, m): (usize, &FileMeasurement)| {
            let (kind, at, scale) = match (&m.at, m.kind) {
                (Place::Bus(n), kind) => {
                    let node = Place::Node(self.node(*n).to_string());
                    match kind {
                        Kind::Vm if k % 2 == 1 && base_kv[n] > 0.0 => (Kind::VKv, node, base_kv[n]),
                        kind => (kind, node, 1.0),
                    }
                }
                (Place::BranchRow { row, .. }, kind) => {
                    let end = usize::from(matches!(kind, Kind::PTo | Kind::QTo));
                    let kind = match kind {
                        Kind::PFrom | Kind::PTo => Kind::PFlow,
                        _ => Kind::QFlow,
                    };
                    (kind, Place::Terminal(ends[row][end].clone()), 1.0)
                }
                other => panic!("{other:?} is not of a MATPOWER case"),
            };
            FileMeasurement {
                kind,
                at,
                value: m.value * scale,
                sigma: m.sigma * scale,
            }
        };
        meters.iter().enumerate().map(one).collect()
    }

    /// The model with these meters and no others.
    fn with(&self, meters: Vec<FileMeasurement>) -> Model {
        let file = MeasurementFile {
            meters,
            ..Default::default()
        };
        let mut model = self.model.clone();
        add_measurements(&mut model, &self.ds, &file).unwrap();
        model
    }

    pub(crate) fn assert_state(&self, what: &str, got: &StateEstimation<f64>, tolerance: f64) {
        assert_eq!(got.status, SeStatus::Converged, "{what}");
        assert!(got.objective < 1e-9, "{what}: {:.3e}", got.objective);
        let mut turn = None;
        for (id, t) in self.solved.truth.voltages.iter() {
            let number = id.strip_prefix("bus ").unwrap().parse().unwrap();
            let v = got.voltages.get(self.model_node(number)).unwrap();
            let off = (v.angle - t.angle).to_radians();
            let off = off - *turn.get_or_insert(off);
            assert!((v.pu - t.pu).abs() < tolerance, "{what} {id}: {v:?}, {t:?}");
            assert!(off.sin().abs() < tolerance, "{what} {id}: {v:?}, {t:?}");
        }
    }
}

#[test]
fn meters_by_mrid_estimate_the_state_they_were_taken_at() {
    for name in ["case14", "case118", "case300", "case1354pegase"] {
        let Some(c) = convert(name) else {
            return;
        };
        let meters = measurements_at(&c.solved);
        let model = c.with(c.by_mrid(&meters));
        assert_eq!(model.measurements.len(), meters.len(), "{name}");
        let got = model.state_estimation(&Default::default()).unwrap();
        assert!(got.unused.is_empty(), "{name}: {:?}", got.unused);
        c.assert_state(name, &got, 1e-7);
    }
}

/// A gross error on one flow is the measurement bad-data detection names.
#[test]
fn a_gross_error_by_mrid_is_named() {
    let Some(c) = convert("case14") else {
        return;
    };
    let mut meters = c.by_mrid(&measurements_at(&c.solved));
    let wrong = (meters.iter_mut())
        .find(|m| m.kind == Kind::PFlow)
        .expect("a flow meter");
    wrong.value += 30.0 * wrong.sigma;
    let Place::Terminal(at) = wrong.at.clone() else {
        panic!("a flow is at a terminal")
    };

    let got = c
        .with(meters)
        .state_estimation(&Default::default())
        .unwrap();
    assert_eq!(got.status, SeStatus::Converged);
    assert!(got.chi_squared.unwrap().p_value < 0.05);
    let worst = (got.residuals.iter())
        .max_by(|a, b| {
            let of = |r: &gridoxide::model::Residual| r.normalized.unwrap_or(0.0).abs();
            of(a).total_cmp(&of(b))
        })
        .unwrap();
    assert_eq!(worst.measurements, [format!("p_flow {at}")]);
}

/// A meter on nothing the model has is refused by name.
#[test]
fn a_meter_on_nothing_is_refused() {
    let Some(c) = convert("case14") else {
        return;
    };
    let one = |kind, at: Place| {
        let file = MeasurementFile {
            meters: vec![FileMeasurement {
                kind,
                at,
                value: 1.0,
                sigma: 0.01,
            }],
            ..Default::default()
        };
        let mut model = c.model.clone();
        let error = add_measurements(&mut model, &c.ds, &file).unwrap_err();
        assert!(model.measurements.is_empty());
        error.to_string()
    };
    assert!(one(Kind::Vm, Place::Node("_nowhere".into())).contains("no node with the mRID"));
    let nowhere = one(Kind::PFlow, Place::Terminal("_nowhere".into()));
    assert!(nowhere.contains("no branch or equipment"), "{nowhere}");
    assert!(one(Kind::PInj, Place::Bus(1)).contains("node and terminal mRIDs"));
}

/// The power at equipment's own terminal is what it consumes, whichever way the model has it.
#[test]
fn a_meter_at_equipment_reads_what_it_consumes() {
    let Some(c) = convert("case14") else {
        return;
    };
    let terminal_of = |class: &str, node: &str| {
        (c.ds.by_type["Terminal"].iter())
            .find(|t| {
                let equipment = c.ds.entries[*t].get_ref("Terminal.ConductingEquipment");
                equipment.is_some_and(|e| c.ds.entries[e].type_name() == class)
                    && c.node_of_terminal(t) == Some(node)
            })
            .expect("a terminal")
            .clone()
    };
    // Bus 3 has a synchronous condenser and a load of 94.2 MW.
    let node = c.node(3);
    let mut meters = c.by_mrid(&measurements_at(&c.solved));
    for (class, value) in [("EnergyConsumer", 94.2), ("SynchronousMachine", 0.0)] {
        meters.push(FileMeasurement {
            kind: Kind::PFlow,
            at: Place::Terminal(terminal_of(class, node)),
            value,
            sigma: 0.1,
        });
    }
    let got = c
        .with(meters)
        .state_estimation(&Default::default())
        .unwrap();
    assert!(got.unused.is_empty(), "{:?}", got.unused);
    c.assert_state("case14", &got, 1e-7);
}
