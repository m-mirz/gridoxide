//! State estimation on a CGMES model, its meters placed by mRID (`cgmes::se`).
//!
//! The MATPOWER cases of benchmark-grids, converted to CGMES by cimoxide-import, carry the same
//! network as [`matpower::read`] reads, so one set of meters, taken at the solved state with
//! MATPOWER's own formulas (`matpower_se_test::measurements_at`) and placed once by bus number
//! and branch row and once by the converted model's `TopologicalNode` and `Terminal` mRIDs,
//! must estimate the same state both ways. Noise-free and complete, the meters determine that
//! state exactly, so a meter placed on the wrong node, the wrong end of its branch, with the
//! wrong sign or in the wrong unit misses it.
//!
//! The mRIDs are found as cimimport describes its objects: `MATPOWER bus {n}` on a node,
//! `MATPOWER branch {row + 1}` on a branch; which of a branch's terminals is MATPOWER's from
//! end is read off the network, not assumed, since a transformer's terminals may be numbered
//! the other way round.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use num_complex::Complex;

use gridoxide::cgmes::{CgmesNetwork, CimDataset, cgmes_to_network, load_profiles, se};
use gridoxide::matpower::{self, CaseMeasurement, MatpowerCase, MeasuredQuantity as Q};
use gridoxide::measurement_file::{FileMeasurement, Kind, Place};
use gridoxide::se::bad_data::{self, Candidates};
use gridoxide::se::case::SeCase;
use gridoxide::se::constraints::Constraints;
use gridoxide::se::jacobian::StateLayout;
use gridoxide::se::nr::{SeOptions, SeReport, SeStatus, estimate, linear_start};
use gridoxide::solver::SolveStatus;
use gridoxide::types::Bus;
use gridoxide::{PowerFlowInit, PowerFlowOptions, TapData, run_power_flow};

use crate::matpower_se_test::{case_path, measurements_at};

/// A case read directly, the same case converted to CGMES, and the state it solves to.
pub(crate) struct Converted {
    pub(crate) case: MatpowerCase,
    pub(crate) direct: matpower::MatpowerNetwork,
    pub(crate) ds: CimDataset,
    pub(crate) net: CgmesNetwork,
    pub(crate) truth: Vec<Complex<f64>>,
    /// The converted profiles' files.
    pub(crate) paths: Vec<PathBuf>,
}

pub(crate) fn convert(name: &str) -> Option<Converted> {
    let path = case_path(name)?;
    let text = std::fs::read_to_string(&path).unwrap();
    let case = matpower::parse(&text).unwrap();
    let direct = matpower::read(&path).unwrap();
    let solved = run_power_flow(
        direct.buses.clone(),
        &direct.lines,
        &direct.transformers,
        &direct.shunts,
        TapData::none(),
        PowerFlowOptions {
            init: PowerFlowInit::Flat,
            tol: 1e-10,
            max_iter: 30,
            ..Default::default()
        },
    );
    assert_eq!(solved.stats.status, SolveStatus::Converged, "{name}");
    let truth = solved
        .buses
        .iter()
        .map(|b| Complex::from_polar(b.voltage_mag, b.voltage_ang))
        .collect();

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
    let net = cgmes_to_network(&ds, direct.base_mva * 1e6).expect("read CGMES");
    Some(Converted {
        case,
        direct,
        ds,
        net,
        truth,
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
    /// The MATPOWER bus numbered `number`'s node.
    pub(crate) fn node(&self, number: u64) -> String {
        let nodes = described(&self.ds, &["TopologicalNode"]);
        nodes[&format!("MATPOWER bus {number}")].clone()
    }

    /// The CGMES bus of MATPOWER bus `number`.
    pub(crate) fn bus(&self, number: u64) -> usize {
        self.net.node_bus[&self.node(number)]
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
        let lines = self.net.lines.len();
        let ends_of = |branch: usize| {
            if branch < lines {
                (self.net.lines[branch].from, self.net.lines[branch].to)
            } else {
                let t = &self.net.transformers[branch - lines];
                (t.from, t.to)
            }
        };
        let mut out = HashMap::new();
        for (row, br) in self.case.branch.iter().enumerate() {
            let Some(eq) = equipment.get(&format!("MATPOWER branch {}", row + 1)) else {
                continue;
            };
            let from = self.bus(br[0] as u64);
            let mut ends: [Option<String>; 2] = [None, None];
            for &t in terminals.get(eq.as_str()).into_iter().flatten() {
                let Some(&(branch, side)) = self.net.terminal_branch.get(t) else {
                    continue;
                };
                let (f, to) = ends_of(branch);
                let at = if side == gridoxide::branch_flow::Terminal::From {
                    f
                } else {
                    to
                };
                ends[usize::from(at != from)] = Some(t.clone());
            }
            if let [Some(f), Some(t)] = ends {
                out.insert(row as u64, [f, t]);
            }
        }
        out
    }

    /// `meters`, placed by mRID; every other voltage in kV rather than per unit.
    fn by_mrid(&self, meters: &[CaseMeasurement]) -> Vec<FileMeasurement> {
        let ends = self.branch_ends();
        let base_kv: HashMap<u64, f64> =
            self.case.bus.iter().map(|b| (b[0] as u64, b[9])).collect();
        meters
            .iter()
            .enumerate()
            .map(|(k, m)| {
                let node = || Place::Node(self.node(m.at));
                let end = |i: usize| Place::Terminal(ends[&m.at][i].clone());
                let (kind, at, scale) = match m.quantity {
                    Q::VoltageMagnitude if k % 2 == 1 && base_kv[&m.at] > 0.0 => {
                        (Kind::VKv, node(), base_kv[&m.at])
                    }
                    Q::VoltageMagnitude => (Kind::Vm, node(), 1.0),
                    Q::ActiveInjection => (Kind::PInj, node(), 1.0),
                    Q::ReactiveInjection => (Kind::QInj, node(), 1.0),
                    Q::ActiveFlowFrom => (Kind::PFlow, end(0), 1.0),
                    Q::ReactiveFlowFrom => (Kind::QFlow, end(0), 1.0),
                    Q::ActiveFlowTo => (Kind::PFlow, end(1), 1.0),
                    Q::ReactiveFlowTo => (Kind::QFlow, end(1), 1.0),
                };
                FileMeasurement {
                    kind,
                    at,
                    value: m.value * scale,
                    sigma: m.sigma * scale,
                }
            })
            .collect()
    }

    fn cgmes_case(&self, meters: &[FileMeasurement]) -> SeCase {
        let rows = se::measurements(meters).unwrap();
        se::se_case(&self.net, self.direct.base_mva * 1e6, &rows).unwrap()
    }
}

pub(crate) fn run(case: &SeCase) -> (Vec<Bus>, SeReport) {
    let mut buses = case.buses.clone();
    linear_start(&mut buses, &case.network, &case.measurements);
    let report = estimate(
        &case.measurements,
        &mut buses,
        &case.network,
        &SeOptions::default(),
    );
    (buses, report)
}

/// Per MATPOWER bus, |V| and the angle from bus `reference`: `bus_of` maps a bus number onto
/// `buses`.
fn state(
    buses: &[Bus],
    numbers: &[u64],
    bus_of: impl Fn(u64) -> usize,
    reference: u64,
) -> Vec<(f64, f64)> {
    let r = buses[bus_of(reference)].voltage_ang;
    numbers
        .iter()
        .map(|&n| {
            let b = &buses[bus_of(n)];
            (b.voltage_mag, b.voltage_ang - r)
        })
        .collect()
}

/// The same meters, by bus number and branch row and by mRID, estimate the same state, and it
/// is the one they were taken at.
#[test]
fn estimates_the_same_state_by_mrid_as_by_bus_number() {
    for name in ["case14", "case118", "case300", "case1354pegase"] {
        let Some(c) = convert(name) else {
            return;
        };
        let meters = measurements_at(&c.case, &c.truth);

        let direct = matpower::se_case(&c.direct, &meters).unwrap();
        let (direct_buses, report) = run(&direct);
        assert_eq!(
            report.status,
            SeStatus::Converged,
            "{name} direct: {report:?}"
        );

        let through = c.cgmes_case(&c.by_mrid(&meters));
        assert_eq!(through.measurements.len(), meters.len(), "{name}");
        let (cgmes_buses, report) = run(&through);
        assert_eq!(
            report.status,
            SeStatus::Converged,
            "{name} CGMES: {report:?}"
        );
        assert!(
            report.objective < 1e-9,
            "{name}: objective {:.3e}",
            report.objective
        );

        // Isolated buses are not estimated: compare the energized ones.
        let numbers: Vec<u64> = c
            .direct
            .bus_numbers
            .iter()
            .enumerate()
            .filter(|(i, _)| direct.network.energized[*i])
            .map(|(_, &n)| n)
            .collect();
        let index: HashMap<u64, usize> = c
            .direct
            .bus_numbers
            .iter()
            .enumerate()
            .map(|(i, &n)| (n, i))
            .collect();
        let reference = numbers[0];
        let truth: Vec<(f64, f64)> = numbers
            .iter()
            .map(|n| {
                let (v, r) = (c.truth[index[n]], c.truth[index[&reference]]);
                (v.norm(), v.arg() - r.arg())
            })
            .collect();
        let by_number = state(&direct_buses, &numbers, |n| index[&n], reference);
        let by_mrid = state(&cgmes_buses, &numbers, |n| c.bus(n), reference);
        for (k, n) in numbers.iter().enumerate() {
            for (what, got) in [("by bus number", by_number[k]), ("by mRID", by_mrid[k])] {
                assert!(
                    (got.0 - truth[k].0).abs() < 1e-7 && (got.1 - truth[k].1).abs() < 1e-7,
                    "{name} bus {n} {what}: {got:?} estimated, {:?} true",
                    truth[k]
                );
            }
        }
    }
}

/// A gross error on one flow is the measurement bad-data detection names.
#[test]
fn a_gross_error_by_mrid_is_named() {
    let Some(c) = convert("case14") else {
        return;
    };
    let meters = measurements_at(&c.case, &c.truth);
    let mut file = c.by_mrid(&meters);
    let wrong = file
        .iter()
        .position(|m| m.kind == Kind::PFlow)
        .expect("a flow meter");
    file[wrong].value += 30.0 * file[wrong].sigma;

    let case = c.cgmes_case(&file);
    let (buses, report) = run(&case);
    assert_eq!(report.status, SeStatus::Converged, "{report:?}");
    let layout = StateLayout::new(&buses, &case.measurements, &case.network);
    let bad = bad_data::analyze(
        &case.measurements,
        &report.residuals,
        &buses,
        &case.network,
        &layout,
        &Constraints::new(&case.network),
        Candidates::default(),
    );
    assert!(bad.rejects_at(0.05), "chi-squared {}", bad.chi_squared);
    assert_eq!(bad.worst().map(|s| s.measurement), Some(wrong));
}

/// A meter on nothing the network carries is refused by name.
#[test]
fn a_meter_on_nothing_is_refused() {
    let Some(c) = convert("case14") else {
        return;
    };
    let base = c.direct.base_mva * 1e6;
    let one = |kind, at: Place| {
        let file = [FileMeasurement {
            kind,
            at,
            value: 1.0,
            sigma: 0.01,
        }];
        match se::measurements(&file) {
            Err(e) => e.to_string(),
            Ok(rows) => se::se_case(&c.net, base, &rows)
                .map(|_| ())
                .unwrap_err()
                .to_string(),
        }
    };
    assert!(
        one(Kind::Vm, Place::Node("_nowhere".into())).contains("no TopologicalNode"),
        "unknown node"
    );
    // A load's terminal is no branch end.
    let load = &c.ds.by_type["Terminal"]
        .iter()
        .find(|t| {
            c.ds.entries[*t]
                .get_ref("Terminal.ConductingEquipment")
                .is_some_and(|eq| c.ds.entries[eq].type_name() == "EnergyConsumer")
        })
        .expect("a load terminal");
    assert!(
        one(Kind::PFlow, Place::Terminal((*load).clone())).contains("no Terminal of a line"),
        "a load's terminal"
    );
    assert!(one(Kind::PInj, Place::Bus(1)).contains("node and terminal mRIDs"));
    assert!(
        se::se_case(&c.net, base, &[])
            .map(|_| ())
            .unwrap_err()
            .to_string()
            .contains("no measurements")
    );
}

/// A MATPOWER case refuses CGMES meters, and a branch row the file names wrongly.
#[test]
fn a_matpower_case_refuses_what_is_not_its_own() {
    let Some(path) = case_path("case14") else {
        return;
    };
    let case = matpower::parse(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let one = |kind, at| {
        let file = [FileMeasurement {
            kind,
            at,
            value: 1.0,
            sigma: 0.01,
        }];
        matpower::case_measurements(&case, &file)
            .map(|_| ())
            .unwrap_err()
            .to_string()
    };
    assert!(one(Kind::Vm, Place::Node("_n".into())).contains("bus and branch_row"));
    assert!(one(Kind::PFlow, Place::Terminal("_t".into())).contains("CGMES meter"));
    let shifted = Place::BranchRow {
        row: 1,
        from_bus: Some(1),
        to_bus: Some(2),
    };
    assert!(one(Kind::PFrom, shifted).contains("says branch row 1 has to_bus 2"));
    let past = Place::BranchRow {
        row: 99,
        from_bus: None,
        to_bus: None,
    };
    assert!(one(Kind::PFrom, past).contains("mpc.branch has 20 rows"));
}

/// The power flow hands back the network it solved, as a conversion of its own gives it, so that
/// a state estimate of the state solved need not convert the model again.
#[test]
fn the_power_flow_hands_back_the_network_it_solved() {
    use gridoxide::security_analysis::{SecurityOptions, solve, solve_with_network};

    let Some(c) = convert("case14") else {
        return;
    };
    let options = SecurityOptions::default();
    let (state, net) = solve_with_network(&c.ds, &options).unwrap();

    let alone = solve(&c.ds, &options).unwrap();
    assert_eq!(format!("{:?}", state.buses), format!("{:?}", alone.buses));
    assert_eq!(state.bus_of, alone.bus_of);
    assert_eq!(state.bus_of_terminal, alone.bus_of_terminal);
    assert_eq!(state.flows, alone.flows);

    // Its buses as converted, not as solved.
    assert_eq!(format!("{:?}", net.buses), format!("{:?}", c.net.buses));
    assert_eq!(format!("{:?}", net.lines), format!("{:?}", c.net.lines));
    assert_eq!(
        format!("{:?}", net.transformers),
        format!("{:?}", c.net.transformers)
    );
    assert_eq!(format!("{:?}", net.shunts), format!("{:?}", c.net.shunts));
    assert_eq!(net.bus_ids, c.net.bus_ids);
    assert_eq!(net.node_bus, c.net.node_bus);
    assert_eq!(net.terminal_bus, c.net.terminal_bus);
    assert_eq!(net.terminal_branch, c.net.terminal_branch);
    assert_eq!(net.zero_injection, c.net.zero_injection);
    assert!(
        state
            .buses
            .iter()
            .zip(&net.buses)
            .any(|(s, n)| s.voltage_ang != n.voltage_ang),
        "the state is solved, the network's buses are not"
    );
}
