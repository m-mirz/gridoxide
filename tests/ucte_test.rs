//! UCTE-DEF import.
//!
//! That a file parses says little: every column could be off by one. What pins the conventions (the
//! sign of the generation, the voltage by the node's code, the side a transformer's tap is on, the
//! angles of a phase shifter) is to solve the network and to meet pypowsybl's voltages and flows,
//! which `tests/data/ucte` has.

use std::path::PathBuf;

use gridoxide::model::Kind;
use gridoxide::model::{Model, TapChanger, TapControl, TapStep};
use gridoxide::network::{Bus, BusType};
use gridoxide::powerflow::PowerFlowOptions;
use gridoxide::ucte::{self, UcteError};

mod openrao;
mod pypowsybl;

fn fixture(name: &str) -> PathBuf {
    openrao::fixture(name)
}

fn read(name: &str) -> Model {
    ucte::read(fixture(name)).expect("import")
}

/// The bus a node is on, as an analysis of one phase has it.
fn bus(model: &Model, node: &str) -> Bus {
    let network = model.balanced().expect("a valid model");
    let node = model.nodes.position(node).expect("a node");
    network.buses[network.topology.bus_of_node[node].expect("in service")].clone()
}

fn changer(model: &Model) -> &TapChanger {
    (model.transformers.iter())
        .find_map(|(_, t)| t.tap.as_ref())
        .expect("a tap changer")
}

fn step(changer: &TapChanger, position: i32) -> TapStep {
    changer.step(position, 400.0).expect("a step")
}

/// The largest differences from the reference: per unit, degrees, and MW or MVAr.
///
/// Over the nodes and branches both have: pypowsybl joins the halves of a tie line at an X-node.
/// The angles are from a node they share, as the two need not take the same one as reference.
fn worst_deviation(model: &Model, name: &str) -> (f64, f64, f64) {
    let expected = pypowsybl::reference("ucte", name);
    let solved = pypowsybl::solve(model);
    let mut shared: Vec<&String> = (solved.voltages.keys())
        .filter(|id| expected.voltages.contains_key(*id))
        .collect();
    shared.sort();
    assert!(shared.len() >= 5, "only {} nodes compared", shared.len());
    let shift = solved.voltages[shared[0]].1 - expected.voltages[shared[0]].1;
    let (mut dv, mut da) = (0.0f64, 0.0f64);
    for id in shared {
        let (v, angle) = solved.voltages[id];
        let (expected_v, expected_angle) = expected.voltages[id];
        dv = dv.max((v - expected_v).abs());
        da = da.max((angle - shift - expected_angle).abs());
    }
    let (df, branches, reversed) = pypowsybl::worst_flow(&solved, &expected);
    assert!(branches >= 5, "only {branches} branches compared");
    assert_eq!(reversed, 0, "branches with their ends exchanged");
    (dv, da, df)
}

#[test]
fn the_twelve_node_case_matches_pypowsybl_to_solver_tolerance() {
    let (dv, da, df) = worst_deviation(&read("TestCase12Nodes.uct"), "TestCase12Nodes");
    assert!(dv < 1e-9, "worst |V| deviation {dv}");
    assert!(da < 1e-6, "worst angle deviation {da} deg");
    assert!(df < 1e-3, "worst flow deviation {df} MW/MVAr");
}

/// 400/225 kV transformers, X-nodes, and a symmetrical phase shifter at tap 3.
///
/// A transformer the wrong way round turns the sign of its flow, an impedance on the wrong side is
/// about 3 % off, and a wrong tap formula moves the shifter's flow by hundreds of MW.
#[test]
fn cases_with_transformers_x_nodes_and_couplers_match_pypowsybl() {
    for name in [
        "TestCase_severalVoltageLevels_Xnodes",
        "TestCase16Nodes_with_different_imax",
        "TestCase16Nodes",
    ] {
        let (dv, da, df) = worst_deviation(&read(&format!("{name}.uct")), name);
        // What is left is the magnetizing admittance of two transformers, which IIDM has at the
        // second winding alone and the model half at each.
        assert!(dv < 1e-9, "{name}: worst |V| deviation {dv}");
        assert!(da < 1e-3, "{name}: worst angle deviation {da} deg");
        assert!(df < 0.5, "{name}: worst flow deviation {df} MW/MVAr");
    }
}

/// At tap 0 every formula agrees. At the last one a wrong angle moves several hundred MW.
#[test]
fn a_phase_shifter_at_its_extreme_tap_matches_pypowsybl() {
    let model = read("TestCase12NodesDifferentPstTap.uct");
    assert_eq!(changer(&model).position, 16);
    assert!(step(changer(&model), 16).angle.abs() > 5.0);
    let (dv, da, df) = worst_deviation(&model, "TestCase12NodesDifferentPstTap");
    assert!(dv < 1e-9, "worst |V| deviation {dv}");
    assert!(da < 1e-6, "worst angle deviation {da} deg");
    assert!(df < 1e-3, "worst flow deviation {df} MW/MVAr");
}

#[test]
fn generation_is_negative_in_the_file_and_positive_in_the_model() {
    let model = read("TestCase12Nodes.uct");
    let generator = model.generators.get("BBE1AA1_generator").expect("there");
    assert_eq!(generator.p.total(), 1500.0);
    assert_eq!(model.loads.get("BBE1AA1_load").unwrap().p.total(), 2500.0);
    // Its limits are negative too.
    assert_eq!(generator.q_min, Some(-9000.0));
    assert_eq!(generator.q_max, Some(9000.0));
}

/// Character 7 of the code is the voltage level. The record's own voltage is what is held there.
#[test]
fn nominal_voltage_comes_from_the_node_code_not_the_record() {
    let model = read("TestCase12Nodes.uct");
    assert_eq!(model.nodes.get("BBE1AA1").unwrap().kv, 380.0);
    let generator = model.generators.get("BBE1AA1_generator").unwrap();
    assert_eq!(generator.voltage, Some(400.0));
    let model = read("TestCase_severalVoltageLevels_Xnodes.uct");
    assert_eq!(model.nodes.get("BBE1AA2").unwrap().kv, 220.0);
}

/// The impedance is seen from node 1 and the tap is at node 2. In the model the impedance is seen
/// from `to`.
#[test]
fn a_transformer_is_reversed_relative_to_the_file() {
    let model = read("TestCase12Nodes.uct");
    assert_eq!(model.transformers.ids(), ["BBE2AA1  BBE3AA1  1"]);
    let transformer = model.transformers.get("BBE2AA1  BBE3AA1  1").unwrap();
    assert_eq!(transformer.from, "BBE3AA1");
    assert_eq!(transformer.to, "BBE2AA1");
    // The current limit is for the first node of the record.
    assert_eq!(transformer.rating_a[0], None);
    assert!(transformer.rating_a[1].is_some());
}

#[test]
fn a_line_carries_its_current_rating_at_both_ends() {
    let model = read("TestCase12Nodes.uct");
    let line = model.lines.get("BBE1AA1  BBE2AA1  1").expect("there");
    assert_eq!(line.rating_a, [Some(5000.0); 2]);
}

/// `##R`: du = -0.68 %, theta = 90°, n = 16, at tap 0.
#[test]
fn a_symmetrical_phase_shifter_yields_a_full_tap_table() {
    let model = read("TestCase12Nodes.uct");
    let changer = changer(&model);
    assert_eq!(changer.range(), (-16, 16));
    assert_eq!(changer.table.as_ref().map(Vec::len), Some(33));
    assert_eq!(changer.position, 0);
    for position in -16..=16 {
        let ratio = step(changer, position).ratio;
        assert!((ratio - 1.0).abs() < 1e-12, "tap {position}: {ratio}");
    }
    assert!(step(changer, 0).angle.abs() < 1e-12);
    let (low, high) = (step(changer, -16).angle, step(changer, 16).angle);
    assert!((low + high).abs() < 1e-12, "{low} and {high}");
    assert!(high.abs() > 5.0, "16 taps of 0.68 % are {high} degrees");
}

#[test]
fn a_tap_position_counts_with_its_sign() {
    let model = read("TestCase16Nodes_with_different_imax.uct");
    let mut positions: Vec<i32> = (model.transformers.iter())
        .filter_map(|(_, t)| t.tap.as_ref())
        .map(|c| c.position)
        .collect();
    positions.sort();
    assert_eq!(positions, [0, 5]);
    assert_eq!(changer(&read("3nodes_pst.uct")).position, -8);
}

/// A remedial action may close it.
#[test]
fn out_of_service_branches_are_kept() {
    let model = read("TestCase16Nodes.uct");
    let open: Vec<&str> = (model.lines.iter())
        .filter(|(_, line)| line.in_service != true.into())
        .map(|(id, _)| id)
        .collect();
    assert!(!open.is_empty(), "this file has a line out of operation");
    let result = model.power_flow(PowerFlowOptions::default()).unwrap();
    for id in open {
        assert!(result.lines.get(id).is_none_or(|[a, _]| a.p == 0.0));
    }
}

#[test]
fn a_busbar_coupler_is_a_switch() {
    let model = read("TestCase16Nodes_with_different_imax.uct");
    let (_, coupler) = (model.switches.iter())
        .find(|(id, _)| id.starts_with("BBE1AA1  BBE4AA1"))
        .expect("a coupler");
    assert!(!coupler.open);
    assert_eq!((&*coupler.from, &*coupler.to), ("BBE1AA1", "BBE4AA1"));
    let result = pypowsybl::solve(&model);
    assert_eq!(result.voltages["BBE1AA1"], result.voltages["BBE4AA1"]);
}

/// UCTE names a transformer and a line by the same 19 characters.
#[test]
fn a_line_and_a_transformer_may_have_one_id_but_not_two_lines() {
    let nodes = "##N\n##ZBE\nBBE1AA1  BE1          0 2 400.00   0.00   0.00   0.00   0.00\n\
                 BBE2AA1  BE2          0 0 400.00  50.00  10.00\n";
    let line = "BBE1AA1  BBE2AA1  1 0 1.0000 10.000 0.000000   5000\n";
    let transformer =
        "BBE1AA1  BBE2AA1  1 0 400.00 400.00 1000.00 0.5000 10.000 0.0000 0.0000   5000\n";
    let model = ucte::parse(format!("{nodes}##L\n{line}##T\n{transformer}").as_bytes()).unwrap();
    assert_eq!(model.lines.ids(), model.transformers.ids());
    let twice = ucte::parse(format!("{nodes}##L\n{line}{line}").as_bytes());
    assert!(
        matches!(twice, Err(UcteError::Twice { .. })),
        "{:?}",
        twice.err()
    );
}

#[test]
fn x_nodes_are_kept_and_said_so() {
    let model = read("TestCase_severalVoltageLevels_Xnodes.uct");
    assert!(model.nodes.ids().iter().any(|id| id.starts_with('X')));
    assert!(model.notes.iter().any(|n| n.kind == Kind::XNodes));
}

/// None of the files has a node of type 3, so the reader decides for one, and the same each time.
#[test]
fn the_angle_reference_is_chosen_and_announced() {
    let model = read("TestCase12Nodes.uct");
    let references: Vec<&str> = (model.nodes.iter())
        .filter(|(_, node)| node.reference.is_some())
        .map(|(id, _)| id)
        .collect();
    assert_eq!(references, ["BBE2AA1"]);
    assert!((model.notes.iter()).any(|n| n.kind == Kind::ReferenceChosen && n.ids == ["BBE2AA1"]));
    assert_eq!(bus(&model, "BBE2AA1").bus_type, BusType::Slack);
}

/// Skipping the records would leave three nodes out.
#[test]
fn data_before_any_block_header_is_rejected() {
    let error = ucte::read(fixture("TestCase12Nodes_wrong.uct")).unwrap_err();
    assert!(
        matches!(error, UcteError::DataOutsideBlock { .. }),
        "{error}"
    );
}

/// Files stop at the last field they have a value for.
#[test]
fn a_short_record_is_tolerated_when_only_trailing_fields_are_missing() {
    let document = b"##N\n##ZBE\nBBE1AA1  BE1          0 2 400.00 2500.00\n";
    let model = ucte::parse(document).expect("import");
    assert_eq!(model.nodes.len(), 1);
    assert_eq!(model.loads.get("BBE1AA1_load").unwrap().p.total(), 2500.0);
}

/// Read as UTF-8, the accent would make the line shorter and move every field after it.
#[test]
fn latin_one_names_do_not_shift_the_columns() {
    let mut bytes = std::fs::read(fixture("TestCase12Nodes.uct")).expect("file");
    let plain = ucte::parse(&bytes).expect("import");
    let start = (bytes.windows(7))
        .position(|w| w == b"BBE1AA1")
        .expect("the first node");
    bytes[start + 9] = 0xC9; // É, in the name
    let accented = ucte::parse(&bytes).expect("import");
    assert!(accented.loads.iter().eq(plain.loads.iter()));
    assert!(accented.generators.iter().eq(plain.generators.iter()));
}

/// A transformer whose `##R` record is given. No file states what a regulation is to hold.
fn regulated(record: &str) -> Model {
    let document = format!(
        "##N\n##ZBE\n\
         BBE1AA1  BE1          0 2 400.00   0.00   0.00   0.00   0.00\n\
         BBE2AA1  BE2          0 0 225.00  50.00  10.00\n\
         ##T\n\
         BBE1AA1  BBE2AA1  1 0 400.00 225.00 1000.00 0.5000 10.000 0.0000 0.0000   5000\n\
         ##R\n{record}\n"
    );
    ucte::parse(document.as_bytes()).expect("import")
}

/// Columns 33–38, kV.
#[test]
fn a_ratio_regulations_held_voltage_is_read() {
    let model = regulated("BBE1AA1  BBE2AA1  1  1.50  10   2225.00");
    match changer(&model).control.as_ref().expect("a control") {
        TapControl::Voltage {
            target, enabled, ..
        } => assert!(*target == 225.0 && *enabled, "{target}"),
        other => panic!("{other:?}"),
    }
}

/// Columns 58–63, MW.
#[test]
fn an_angle_regulations_held_power_is_read() {
    let model = regulated("BBE1AA1  BBE2AA1  1                    -0.68 90.00  16   0-65.00SYMM");
    match changer(&model).control.as_ref().expect("a control") {
        TapControl::ActivePower { branch, target, .. } => {
            assert_eq!(branch, "BBE1AA1  BBE2AA1  1");
            assert_eq!(target.abs(), 65.0);
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn every_file_reads_and_none_states_what_a_regulation_holds() {
    let names = openrao::names_with_extension("uct");
    assert!(!names.is_empty());
    for name in (names.into_iter()).filter(|n| *n != "TestCase12Nodes_wrong.uct") {
        let model = ucte::read(fixture(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let held = (model.transformers.iter())
            .filter_map(|(_, t)| t.tap.as_ref())
            .any(|c| c.control.is_some());
        assert!(!held, "{name} states what a regulation holds");
    }
}

/// `##ZBE` begins the nodes of Belgium. What the countries agreed to exchange is not in the format.
#[test]
fn countries_are_areas_without_an_agreed_export() {
    let model = read("TestCase12Nodes.uct");
    assert_eq!(model.areas.ids(), ["BE", "DE", "FR", "NL"]);
    for (id, area) in model.areas.iter() {
        assert_eq!(area.export, None);
        let nodes = || (model.nodes.iter()).filter(|(_, n)| n.area.as_deref() == Some(id));
        assert_eq!(nodes().count(), 3, "{id}");
        assert!(nodes().all(|(_, n)| n.country.as_deref() == Some(id)));
    }
    let options = PowerFlowOptions {
        tol: 1e-11,
        ..Default::default()
    };
    let result = model.power_flow(options).unwrap();
    let exports: Vec<f64> = result.areas.iter().map(|(_, mw)| *mw).collect();
    // The ties have no losses.
    assert!(exports.iter().sum::<f64>().abs() < 1e-6, "{exports:?}");
    assert!((exports[0] - 2000.0).abs() < 1e-6, "{exports:?}");
    assert!((exports[1] + 2500.0).abs() < 1e-6, "{exports:?}");
}

#[test]
fn a_node_s_reactive_limits_bound_its_generation_with_its_load_beside_it() {
    let text = std::fs::read_to_string(fixture("TestCase12Nodes.uct")).expect("file");
    let line = "BBE1AA1  BE1          0 2 400.00 2500.00 0.00000 -1500.0";
    assert!(text.contains(line));
    let text = text.replace(
        line,
        "BBE1AA1  BE1          0 2 400.00 2500.00 300.000 -1500.0",
    );
    let bus = bus(&ucte::parse(text.as_bytes()).expect("import"), "BBE1AA1");
    assert_eq!(bus.bus_type, BusType::PV);
    assert!((bus.q_min - (-93.0)).abs() < 1e-9, "q_min {}", bus.q_min);
    assert!((bus.q_max - 87.0).abs() < 1e-9, "q_max {}", bus.q_max);
}
