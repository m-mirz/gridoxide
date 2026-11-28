//! CGMES branch and bus identity: what a CRAC names its elements by.
//!
//! The importer produced buses, branches, shunts and tap tables and no way to
//! *name* any of them, so a CRAC — which resolves its network elements by
//! string — matched nothing on a CGMES network however well converted. This is
//! the naming half of making a CGMES-sourced phase shifter usable; the tap
//! table (`cgmes_tap_table_test.rs`) was the modelling half.
//!
//! The identifier is the mRID of the `ConductingEquipment` the branch came
//! from, which is what powsybl gives an IIDM element converted from CGMES and
//! therefore what a CRAC written against such a network names.

use std::path::{Path, PathBuf};

use gridoxide::cgmes::{CgmesNetwork, cgmes_to_network, load_profiles};

fn config(dir: &str) -> Option<PathBuf> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/CGMES-Test-Configurations/v3.0")
        .join(dir);
    path.exists().then_some(path)
}

fn network(dir: &str) -> Option<CgmesNetwork> {
    let dir = config(dir)?;
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("configuration directory")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "xml"))
        .collect();
    paths.sort();
    let refs: Vec<&Path> = paths.iter().map(|p| p.as_path()).collect();
    let ds = load_profiles(&refs).expect("failed to decode CGMES profiles");
    Some(cgmes_to_network(&ds, 100e6).expect("conversion failed"))
}

const CONFIGS: [&str; 6] = [
    "Svedala/Svedala-Merged",
    "FullGrid/FullGrid-Merged",
    "SmallGrid/SmallGrid-Merged",
    "MiniGrid/MiniGrid-Merged",
    "PowerFlow/PowerFlow",
    "PST/PST_PhaseTapChangerLinear_Type1",
];

/// Parallel, complete and unique — the three properties `Resolution` needs.
///
/// Unique matters most: `Resolution::with_buses` keeps the *first* index for a
/// repeated id, so a duplicate would silently make one element unreachable and
/// point every mention of it at another.
#[test]
fn every_branch_and_bus_has_its_own_identifier() {
    let mut checked = 0;
    for name in CONFIGS {
        let Some(net) = network(name) else { continue };
        assert_eq!(
            net.branch_ids.len(),
            net.lines.len() + net.transformers.len(),
            "{name}: branch_ids must be parallel to lines-then-transformers"
        );
        assert_eq!(
            net.bus_ids.len(),
            net.buses.len(),
            "{name}: bus_ids must be parallel to buses"
        );

        for (i, id) in net.branch_ids.iter().enumerate() {
            assert!(!id.is_empty(), "{name}: branch {i} has no identifier");
        }
        for (i, id) in net.bus_ids.iter().enumerate() {
            assert!(!id.is_empty(), "{name}: bus {i} has no identifier");
        }

        let mut seen: Vec<&str> = net.branch_ids.iter().map(String::as_str).collect();
        seen.sort_unstable();
        let before = seen.len();
        seen.dedup();
        assert_eq!(
            before,
            seen.len(),
            "{name}: two branches share an identifier"
        );

        let mut bus_seen: Vec<&str> = net.bus_ids.iter().map(String::as_str).collect();
        bus_seen.sort_unstable();
        let before = bus_seen.len();
        bus_seen.dedup();
        assert_eq!(
            before,
            bus_seen.len(),
            "{name}: two buses share an identifier"
        );

        checked += net.branch_ids.len();
    }
    assert!(
        checked > 100,
        "expected the fixture set to contribute branches, got {checked}"
    );
}

/// The identifiers are the model's own, not invented — every one resolves back
/// to an object the document declares, and a transformer's is its
/// `PowerTransformer`.
///
/// The single exception is a three-winding star point, which no document names.
#[test]
fn identifiers_come_from_the_document() {
    let Some(dir) = config("MiniGrid/MiniGrid-Merged") else {
        eprintln!("skipping: MiniGrid fixture not checked out");
        return;
    };
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("configuration directory")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "xml"))
        .collect();
    paths.sort();
    let text: String = paths
        .iter()
        .map(|p| std::fs::read_to_string(p).unwrap_or_default())
        .collect::<Vec<_>>()
        .join("\n");
    let net = network("MiniGrid/MiniGrid-Merged").expect("network");

    // MiniGrid is the fixture with three-winding transformers, so it exercises
    // both the ordinary case and the exception.
    let stars = net
        .bus_ids
        .iter()
        .filter(|id| id.ends_with("_star"))
        .count();
    assert!(
        stars > 0,
        "MiniGrid should have at least one three-winding star point"
    );

    for id in net.branch_ids.iter().chain(net.bus_ids.iter()) {
        if id.ends_with("_star") {
            continue;
        }
        assert!(
            text.contains(id.as_str()),
            "identifier {id} appears nowhere in the CGMES document"
        );
    }
}

/// The end-to-end property this exists for: a CRAC naming CGMES elements
/// resolves against the imported network.
///
/// Built from the structs rather than from JSON, so the test is about
/// resolution and not about the document format.
#[cfg(feature = "rao")]
#[test]
fn a_crac_resolves_against_an_imported_cgmes_network() {
    use gridoxide::rao::{
        Crac, FlowCnec, Instant, InstantKind, Resolution, Side, State, Threshold, Unit,
    };

    let Some(net) = network("SmallGrid/SmallGrid-Merged") else {
        eprintln!("skipping: SmallGrid fixture not checked out");
        return;
    };
    // Name a line and a transformer out of the imported model, which is what a
    // CRAC author would copy off the document.
    let line = net.branch_ids[0].clone();
    let transformer = net.branch_ids[net.lines.len()].clone();
    let cnec = |id: &str, element: &String| FlowCnec {
        id: id.to_string(),
        network_element: element.clone(),
        state: State::preventive(0),
        thresholds: vec![Threshold {
            unit: Unit::Megawatt,
            min: None,
            max: Some(100.0),
            side: Side::Both,
        }],
        reliability_margin: 0.0,
        optimized: true,
        monitored: false,
        operator: None,
        i_max: None,
        nominal_v: None,
    };
    let crac = Crac {
        id: "t".into(),
        name: None,
        instants: vec![Instant {
            id: "preventive".into(),
            kind: InstantKind::Preventive,
        }],
        contingencies: Vec::new(),
        flow_cnecs: vec![cnec("a", &line), cnec("b", &transformer)],
        network_actions: Vec::new(),
        range_actions: Vec::new(),
        usage_limits: Vec::new(),
        angle_cnecs: 0,
        voltage_cnecs: 0,
    };

    let resolution = Resolution::with_buses(&crac, &net.branch_ids, &net.bus_ids);
    assert!(
        resolution.is_complete(),
        "a CRAC naming imported elements should resolve: {:?}",
        resolution.unresolved
    );
    assert_eq!(resolution.branch(&line), Some(0));
    assert_eq!(resolution.branch(&transformer), Some(net.lines.len()));
}

/// The order is the same on every import.
///
/// `CimDataset::merge` iterates a hash map, so `by_type` lists elements first
/// seen in a merged profile in hash order — and a CGMES import is almost
/// always several profiles merged. The transformer loop had imposed its
/// own order for exactly this reason; the line loops had not, and their indices
/// genuinely shuffled, so a branch's flat index differed between two imports of
/// the same files. Nothing asserted on a line index, so it never surfaced. It
/// surfaces the moment a branch has a name and a CRAC resolves to an index.
///
/// Two imports in one process were a real test of it under cimoxide 0.3, which
/// seeded each map differently, so the two datasets iterated differently and
/// before `sorted_mrids` the two line orders disagreed. cimoxide 0.6 hashes
/// with a fixed seed and iterates the same way twice, so what this still
/// catches is gridoxide's own `HashMap`s, which `RandomState` seeds per map.
#[test]
fn two_imports_of_the_same_model_agree_on_every_index() {
    for name in CONFIGS {
        let Some(first) = network(name) else { continue };
        let second = network(name).expect("second import");
        assert_eq!(
            first.branch_ids, second.branch_ids,
            "{name}: two imports disagree about which branch is which"
        );
        assert_eq!(
            first.bus_ids, second.bus_ids,
            "{name}: two imports disagree about which bus is which"
        );
        // And the electrical model itself, so the identifiers are not merely
        // consistent with each other but with the network they name.
        assert_eq!(first.lines.len(), second.lines.len(), "{name}: line count");
        for (i, (a, b)) in first.lines.iter().zip(&second.lines).enumerate() {
            assert_eq!((a.from, a.to), (b.from, b.to), "{name}: line {i} moved");
        }
    }
}

/// Buses synthesized for boundary `ConnectivityNode`s are numbered the same on
/// every import too.
///
/// MicroGrid BE without the boundary TP leaves several boundary nodes with no
/// `TopologicalNode`, and each becomes a bus of its own. They were numbered in
/// `HashMap` order, so the buses after the TP ones — and every line ending on
/// one — moved between imports. Four imports, so a shuffle of a handful of
/// buses is all but certain to show.
#[test]
fn boundary_buses_are_numbered_the_same_on_every_import() {
    let Some(dir) = config("MicroGrid/MicroGid-BaseCase/MicroGrid-BE-MAS") else {
        eprintln!("skipping: MicroGrid fixture not checked out");
        return;
    };
    let eq_bd = dir.join("../MicroGrid-BD-MAS/20171002T0930Z_ENTSO-E_EQ_BD_2.xml");
    let files =
        ["EQ", "SSH", "TP", "SV"].map(|p| dir.join(format!("20210325T1530Z_1D_BE_{p}_001.xml")));
    let mut refs: Vec<&Path> = vec![&eq_bd];
    refs.extend(files.iter().map(|p| p.as_path()));
    let import = || {
        let ds = load_profiles(&refs).expect("failed to decode CGMES profiles");
        cgmes_to_network(&ds, 100e6).expect("conversion failed")
    };

    let first = import();
    let tp_buses = first.bus_ids.iter().filter(|id| !id.is_empty()).count();
    assert!(
        first.buses.len() > tp_buses + 1,
        "expected several synthesized boundary buses"
    );
    for _ in 0..3 {
        let again = import();
        let u = |n: &CgmesNetwork| n.buses.iter().map(|b| b.u_rated).collect::<Vec<_>>();
        assert_eq!(u(&first), u(&again), "a boundary bus moved");
        let ends = |n: &CgmesNetwork| n.lines.iter().map(|l| (l.from, l.to)).collect::<Vec<_>>();
        assert_eq!(ends(&first), ends(&again), "a line's ends moved");
    }
}

/// The whole point: a **phase-shifter range action on a CGMES network**.
///
/// This is what the two halves were for. `cgmes_tap_table_test.rs` gave the
/// shifter every position it can take; this file gave the branch a name a CRAC
/// can call it by; and `run_security` / `run_rao` in `crates/gridoxide-cli/src/main.rs` accept a
/// directory of profiles. With any of the three missing the optimizer either
/// cannot find the element, cannot move it, or is never handed it.
///
/// `PST_PhaseTapChangerLinear_Type1` is the fixture with a real phase shifter —
/// 21 positions spanning ±10°, currently on 6. The assertion is that the
/// optimizer *uses* it: the CNEC is given a threshold tight enough that sitting
/// still is not an answer, and the tap has to move to a position the changer
/// actually has.
#[cfg(feature = "rao")]
#[test]
fn a_phase_shifter_range_action_works_on_a_cgmes_network() {
    use gridoxide::opf::ipm::IpmSolver;
    use gridoxide::rao::{
        Crac, FlowCnec, Instant, InstantKind, Network, Range, RangeAction, RangeActionKind,
        RangeKind, Resolution, SearchOptions, Side, State, Threshold, Unit, UsageRule, run,
    };

    let Some(net) = network("PST/PST_PhaseTapChangerLinear_Type1") else {
        eprintln!("skipping: PST fixture not checked out");
        return;
    };
    // The one phase shifter in the model, found the way a CRAC author would:
    // the branch whose tap table actually changes the angle.
    let (offset, changer) = net
        .tap_changers
        .iter()
        .enumerate()
        .find_map(|(i, c)| {
            let c = c.as_ref()?;
            let span = c.angle_deg(c.high())? - c.angle_deg(c.low)?;
            (span.abs() > 1.0).then_some((i, c))
        })
        .expect("the PST fixture has a phase shifter");
    let element = net.branch_ids[net.lines.len() + offset].clone();
    let table: Vec<(i32, f64)> = (changer.low..=changer.high())
        .filter_map(|t| changer.angle_deg(t).map(|a| (t, a)))
        .collect();

    // A CNEC on the shifter's own branch, with a threshold under the flow it
    // currently carries, so doing nothing is not an answer.
    let view = Network {
        generation: &[],
        buses: &net.buses,
        lines: &net.lines,
        transformers: &net.transformers,
        branch_ids: &net.branch_ids,
        bus_ids: &net.bus_ids,
        initially_open: &[],
        bus_countries: &[],
        shunts: &net.shunts,
        tap_changers: &net.tap_changers,
        switches: &[],
        base_mva: 100.0,
    };
    let crac = Crac {
        id: "pst".into(),
        name: None,
        instants: vec![Instant {
            id: "preventive".into(),
            kind: InstantKind::Preventive,
        }],
        contingencies: Vec::new(),
        flow_cnecs: vec![FlowCnec {
            id: "on the shifter".into(),
            network_element: element.clone(),
            state: State::preventive(0),
            thresholds: vec![Threshold {
                unit: Unit::Megawatt,
                min: Some(-20.0),
                max: Some(20.0),
                side: Side::Both,
            }],
            reliability_margin: 0.0,
            optimized: true,
            monitored: false,
            operator: None,
            i_max: None,
            nominal_v: None,
        }],
        network_actions: Vec::new(),
        range_actions: vec![RangeAction {
            id: "pst".into(),
            name: None,
            operator: None,
            usage_rules: vec![UsageRule::OnInstant { instant: 0 }],
            kind: RangeActionKind::Pst {
                element: element.clone(),
                initial_tap: changer.position,
                tap_to_angle: table,
            },
            ranges: vec![Range {
                kind: RangeKind::Absolute,
                min: Some(changer.low as f64),
                max: Some(changer.high() as f64),
            }],
            speed: None,
            activation_cost: None,
            variation_cost: None,
            group: None,
        }],
        usage_limits: Vec::new(),
        angle_cnecs: 0,
        voltage_cnecs: 0,
    };

    let resolution = Resolution::with_buses(&crac, &net.branch_ids, &net.bus_ids);
    assert!(
        resolution.is_complete(),
        "the range action's element must resolve: {:?}",
        resolution.unresolved
    );

    let mut solver = IpmSolver::new();
    let plan = run(
        &crac,
        &view,
        &resolution,
        &mut solver,
        &SearchOptions::default(),
    );

    let setpoint = plan
        .preventive
        .setpoints
        .iter()
        .find(|s| s.action == 0)
        .expect("the shifter should be offered a set-point");
    let tap = setpoint.tap.expect("a phase shifter's set-point is a tap");
    assert!(
        (changer.low..=changer.high()).contains(&tap),
        "tap {tap} is outside the changer's own range {}..={}",
        changer.low,
        changer.high()
    );
    assert!(
        setpoint.moved(),
        "the CNEC is overloaded at the starting tap, so the optimizer should move the shifter"
    );
    assert!(
        plan.improvement() > 0.0,
        "moving it should improve the margin, not merely change it ({} MW)",
        plan.improvement()
    );
}

/// Per-bus generation, which is what a distributed slack weights by.
///
/// Not a refinement. It has been measured what happens when an AC
/// slack is weighted by *net injection* instead — on one fixture it pushes an
/// entire 1000 MW make-up back through the country that just lost it and over
/// the line being measured, 1165 A against a true 1000 — and records that the
/// wrong weighting is the one that looks innocent. A CGMES model reaching the
/// RAO got exactly that, because the importer kept no generation.
///
/// Gated structurally rather than behaviourally: no CGMES CRAC exists to score
/// against, so what is asserted is the contract the slack relies on — parallel
/// to the buses, never negative, and summing to the production the document
/// actually declares.
#[test]
fn generation_is_a_usable_slack_weight() {
    for name in CONFIGS {
        let Some(net) = network(name) else { continue };
        assert_eq!(
            net.generation.len(),
            net.buses.len(),
            "{name}: generation must be parallel to buses"
        );
        for (i, g) in net.generation.iter().enumerate() {
            assert!(
                g.is_finite() && *g >= 0.0,
                "{name}: bus {i} has generation {g}, which is not a weight"
            );
        }
    }
}

/// And the total is the machines' own, not an artefact of the conversion.
///
/// Summed independently from the CGMES documents — every `SynchronousMachine`
/// with a negative `p` (CGMES's load sign convention, so negative is
/// production) — and compared against what the importer accumulated. The two
/// can differ only by machines the importer dropped as out of service or
/// disconnected, so this asserts the importer's total never *exceeds* the
/// document's, and that a fixture with machines produces something.
#[test]
fn generation_totals_come_from_the_machines() {
    let mut fixtures_with_machines = 0;
    for name in CONFIGS {
        let Some(dir) = config(name) else { continue };
        let net = network(name).expect("network");

        let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
            .expect("configuration directory")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "xml"))
            .collect();
        paths.sort();
        let text: String = paths
            .iter()
            .map(|p| std::fs::read_to_string(p).unwrap_or_default())
            .collect::<Vec<_>>()
            .join("\n");

        // Every `<cim:RotatingMachine.p>` on a SynchronousMachine, as the SSH
        // profile writes it. Production is negative in CGMES's convention, so
        // the declared production is the negated sum of the negative ones.
        let declared: f64 = text
            .match_indices("<cim:RotatingMachine.p>")
            .filter_map(|(at, tag)| {
                let rest = &text[at + tag.len()..];
                let end = rest.find('<')?;
                rest[..end].trim().parse::<f64>().ok()
            })
            .filter(|p| *p < 0.0)
            .map(|p| -p)
            .sum();

        let imported: f64 = net.generation.iter().sum::<f64>() * 100.0; // per-unit at 100 MVA
        if declared > 0.0 {
            fixtures_with_machines += 1;
            assert!(
                imported > 0.0,
                "{name}: the document declares {declared:.1} MW of production and \
                 the importer kept none"
            );
        }
        assert!(
            imported <= declared + 1e-6,
            "{name}: imported {imported:.3} MW exceeds the {declared:.3} MW declared — \
             generation should only ever be a subset, dropped for out-of-service machines"
        );
    }
    assert!(
        fixtures_with_machines > 0,
        "no fixture contributed a machine"
    );
}

/// A merged bus answers to **every** `TopologicalNode` mRID that went into it.
///
/// The skeleton merges galvanically-joined nodes, so one bus can carry several
/// mRIDs while `bus_ids` has to name it with one — a network has one node where
/// the documents have several. Which of them a CRAC uses is its author's
/// business: they are all names for the same node in the model both were written
/// against.
///
/// Two of the conformity configurations have real merged buses — FullGrid has
/// two (one of four nodes) and SmallGrid one of **five** — so this is measured
/// rather than imagined, which is why it was worth building at all.
///
/// The test is a *pair*: the same CRAC against `with_buses` and against
/// `with_bus_aliases`. Asserting only that the alias resolves would pass just as
/// well if every name resolved for some unrelated reason, and the point is the
/// difference.
#[cfg(feature = "rao")]
#[test]
fn a_crac_may_name_any_node_merged_into_a_bus() {
    use gridoxide::rao::Resolution;
    use gridoxide::rao::crac::{Crac, Range, RangeAction, RangeActionKind, RangeKind};

    let mut checked = 0;
    for name in CONFIGS {
        let Some(net) = network(name) else { continue };
        let mut by_bus: std::collections::BTreeMap<usize, Vec<&str>> =
            std::collections::BTreeMap::new();
        for (id, i) in &net.bus_aliases {
            by_bus.entry(*i).or_default().push(id.as_str());
        }
        for (bus, ids) in by_bus.iter().filter(|(_, v)| v.len() > 1) {
            // Every name that is not the one `bus_ids` chose.
            for alias in ids.iter().filter(|id| **id != net.bus_ids[*bus]) {
                let crac = Crac {
                    range_actions: vec![RangeAction {
                        id: "redispatch".into(),
                        name: None,
                        operator: None,
                        speed: None,
                        activation_cost: None,
                        variation_cost: None,
                        group: None,
                        kind: RangeActionKind::Injection {
                            distribution: vec![((*alias).to_string(), 1.0)],
                        },
                        ranges: vec![Range {
                            kind: RangeKind::Absolute,
                            min: Some(-100.0),
                            max: Some(100.0),
                        }],
                        usage_rules: Vec::new(),
                    }],
                    ..Crac::default()
                };

                // Without the aliases the name is simply not in the network.
                let blind = Resolution::with_buses(&crac, &net.branch_ids, &net.bus_ids);
                assert_eq!(
                    blind.bus(alias),
                    None,
                    "{name}: {alias} should be unresolvable without aliases — if it is not, \
                     this test is no longer measuring anything"
                );
                assert_eq!(blind.unresolved, vec![(*alias).to_string()], "{name}");

                // With them it resolves, and to the same bus the canonical name
                // does — the whole claim, since a name that resolved to the
                // wrong bus would be worse than one that did not resolve.
                let seeing = Resolution::with_bus_aliases(
                    &crac,
                    &net.branch_ids,
                    &net.bus_ids,
                    &net.bus_aliases,
                );
                assert_eq!(seeing.bus(alias), Some(*bus), "{name}: {alias}");
                assert!(seeing.is_complete(), "{name}: {alias}");
                checked += 1;
            }
        }
    }
    assert!(
        checked >= 6,
        "expected several merged nodes across the conformity set, checked {checked}"
    );
}

/// `bus_aliases` names every bus the documents name, and does it the same way
/// twice.
///
/// The exception is a three-winding transformer's **star point**, which no
/// document names — it is synthesized as `{PowerTransformer mRID}_star` — so
/// nothing can name it in a CRAC and it has no alias. MiniGrid is the case:
/// 15 buses, 13 aliased.
#[test]
fn bus_aliases_cover_every_named_bus_and_are_ordered() {
    let mut checked = 0;
    for name in CONFIGS {
        let Some(net) = network(name) else { continue };
        let mut sorted = net.bus_aliases.clone();
        sorted.sort();
        assert_eq!(
            net.bus_aliases, sorted,
            "{name}: aliases must be sorted by mRID"
        );

        let aliased: std::collections::BTreeSet<usize> =
            net.bus_aliases.iter().map(|(_, i)| *i).collect();
        for (i, id) in net.bus_ids.iter().enumerate() {
            if id.ends_with("_star") {
                assert!(
                    !aliased.contains(&i),
                    "{name}: a star point has no document name"
                );
                continue;
            }
            assert!(
                aliased.contains(&i),
                "{name}: bus {i} ({id}) has no alias entry"
            );
            // The canonical name is itself one of the aliases, so the relation
            // is whole rather than a correction to `bus_ids`.
            assert!(
                net.bus_aliases.iter().any(|(a, j)| a == id && *j == i),
                "{name}: {id} should appear among its own bus's aliases"
            );
        }
        for (_, i) in &net.bus_aliases {
            assert!(
                *i < net.buses.len(),
                "{name}: alias points past the bus list"
            );
        }
        checked += 1;
    }
    assert!(
        checked >= 4,
        "expected several configurations, checked {checked}"
    );
}
