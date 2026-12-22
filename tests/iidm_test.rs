//! PowSyBl IIDM import.
//!
//! Three of these files are pypowsybl's exports of UCTE files that `ucte_test.rs` compares with
//! pypowsybl. So one network is read by two readers that share no code, and has to have one
//! solution. What UCTE cannot express, which is node-breaker topology and the newer and older
//! spellings of IIDM, is compared with pypowsybl's solution in `tests/data/iidm`.

use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};

use gridoxide::iidm;
use gridoxide::model::Kind;
use gridoxide::model::{Model, TapChanger, TapControl, TemporaryLimit};
use gridoxide::network::Bus;
use gridoxide::powerflow::PowerFlowOptions;

mod openrao;
mod pypowsybl;

fn fixture(name: &str) -> PathBuf {
    openrao::fixture(name)
}

fn read(name: &str) -> Model {
    iidm::read(fixture(name)).expect("import")
}

fn read_ucte(name: &str) -> Model {
    gridoxide::ucte::read(fixture(name)).expect("import")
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

// ---------------------------------------------------------------------------
// One network, two readers
// ---------------------------------------------------------------------------

/// Twelve nodes with a phase shifter, at neutral and at its last tap, then X-nodes, which IIDM has
/// as boundary lines with a pairing key.
#[test]
fn ucte_and_iidm_have_the_same_solution() {
    for (name, boundaries) in [
        ("TestCase12Nodes", false),
        ("TestCase12NodesDifferentPstTap", false),
        ("TestCase_severalVoltageLevels_Xnodes", true),
    ] {
        let ucte = read_ucte(&format!("{name}.uct"));
        let iidm = read(&format!("{name}.xiidm"));
        assert_eq!(ucte.nodes.len(), iidm.nodes.len(), "{name}");
        let (a, b) = (pypowsybl::solve(&ucte), pypowsybl::solve(&iidm));
        let (worst, shared, reversed) = pypowsybl::worst_flow(&a, &b);
        assert_eq!((shared, shared), (a.flows.len(), b.flows.len()), "{name}");
        assert!(worst < 1e-6, "{name}: {worst} MW/MVAr");
        assert_eq!(reversed > 0, boundaries, "{name}");
    }
}

/// What no flow shows: reactive limits, current limits, tap positions, areas.
#[test]
fn ucte_and_iidm_state_the_same() {
    for name in ["TestCase12Nodes", "TestCase12NodesDifferentPstTap"] {
        let ucte = read_ucte(&format!("{name}.uct"));
        let iidm = read(&format!("{name}.xiidm"));
        let mut limited = 0;
        // Pypowsybl keeps the blank at the end of a node's code.
        for (id, of) in ucte.nodes.iter() {
            let other = (iidm.nodes.ids().iter())
                .find(|other| other.trim_end() == id)
                .expect("the same code");
            let (u, i) = (bus(&ucte, id), bus(&iidm, other));
            assert_eq!(u.bus_type, i.bus_type, "{name}, {id}");
            for (u, i) in [(u.q_min, i.q_min), (u.q_max, i.q_max)] {
                assert!(
                    u == i || (u - i).abs() < 1e-9,
                    "{name}, {id}: {u} against {i}"
                );
            }
            limited += usize::from(u.q_min.is_finite());
            let other = iidm.nodes.get(other).unwrap();
            assert_eq!(of.area, other.area, "{name}, {id}");
        }
        assert!(limited >= 5, "{name}: {limited} nodes with reactive limits");

        let mut compared = 0;
        for (id, line) in ucte.lines.iter() {
            let other = iidm.lines.get(id).expect("the same id");
            for (u, i) in line.rating_a.iter().zip(other.rating_a) {
                if let (Some(u), Some(i)) = (u, i) {
                    assert!((u - i).abs() < 1e-6, "{name}, {id}: {u} against {i}");
                    compared += 1;
                }
            }
        }
        assert!(compared > 0, "{name}: no limits compared");
        assert_eq!(changer(&ucte).position, changer(&iidm).position, "{name}");
        assert!(ucte.areas.iter().eq(iidm.areas.iter()), "{name}");
    }
}

// ---------------------------------------------------------------------------
// Against pypowsybl
// ---------------------------------------------------------------------------

/// `nordic32` has 52 nodes and 80 branches, `voltage_monitoring` a node-breaker voltage level, and
/// `TestCase2Nodes` is IIDM 1.0.
#[test]
fn native_cases_match_pypowsybl() {
    for (name, branches, tolerance) in [
        // Half of a transformer's shunt admittance at each winding, where IIDM has it at one.
        ("nordic32", 75, 0.05),
        ("voltage_monitoring", 4, 0.05),
        ("TestCase2Nodes", 2, 1e-3),
    ] {
        let solved = pypowsybl::solve(&read(&format!("{name}.xiidm")));
        let expected = pypowsybl::reference("iidm", name);
        let (worst, shared, _) = pypowsybl::worst_flow(&solved, &expected);
        assert!(shared >= branches, "{name}: {shared} branches compared");
        assert!(worst < tolerance, "{name}: {worst} MW/MVAr");
    }
}

/// A ratio tap raises side 2, and older schemas have a shunt's susceptance on the `shunt` element.
///
/// Dynawo's IEEE 14 has three transformers off nominal and one bank, and states the voltages it
/// solves to. With the taps the wrong way round nodes are off by up to 3.5 %, without the bank by
/// 1.8 %. The stated values are rounded, which the tolerance is for.
#[test]
fn ratio_taps_give_the_voltages_the_file_states() {
    let path =
        Path::new(crate::REPO).join("tests/data/benchmark-grids/dynawo/ieee14_fault/IEEE14.iidm");
    let result = (iidm::read(&path).unwrap())
        .power_flow(PowerFlowOptions::default())
        .unwrap();
    assert!(result.converged);
    let text = std::fs::read_to_string(path).unwrap();
    let attribute = |line: &str, name: &str| -> String {
        let from = line.find(&format!(" {name}=\"")).unwrap() + name.len() + 3;
        line[from..from + line[from..].find('"').unwrap()].to_string()
    };
    let mut seen = 0;
    for line in text.lines().filter(|l| l.contains("<iidm:bus ")) {
        let id = attribute(line, "id");
        let stated: f64 = attribute(line, "v").parse().unwrap();
        let got = result.voltages.get(&id).unwrap().kv;
        assert!(
            (got / stated - 1.0).abs() < 2e-3,
            "{id}: {got:.3} kV against the file's {stated:.3}"
        );
        seen += 1;
    }
    assert_eq!(seen, 14);
}

/// Two nominal voltages and the π of a transformer: 14 and 20 kV, 1 to 1 in per unit.
#[test]
fn a_line_whose_shunts_make_up_for_the_nominal_voltages_is_a_transformer() {
    let document = |b: [f64; 2]| {
        transformer("")
            .replace(r#"nominalV="400.0""#, r#"nominalV="14.0""#)
            .replace(r#"nominalV="225.0""#, r#"nominalV="20.0""#)
            .replace("twoWindingsTransformer", "line")
            .replace(
                r#"r="0.5" x="10.0" g="0.0" b="0.0""#,
                &format!(r#"r="0.0" x="0.49322" b1="{}" b2="{}""#, b[0], b[1]),
            )
    };
    // Of the IEEE 14-bus case, as powsybl converts it.
    let model = iidm::parse(&document([-0.8689254867430936, 0.6082478407201655])).unwrap();
    assert!(model.lines.is_empty());
    let of = model.transformers.get("T").expect("a transformer");
    assert_eq!(of.rated_kv, [14.0, 20.0]);
    assert!((of.x - 0.7046).abs() < 1e-12, "{}", of.x);
    assert!(of.b.abs() < 1e-12, "{}", of.b);
    let model = iidm::parse(&document([0.0, 0.0])).unwrap();
    assert!(model.transformers.is_empty() && model.lines.contains("T"));
}

// ---------------------------------------------------------------------------
// Versions, limits, taps, topology
// ---------------------------------------------------------------------------

#[test]
fn every_schema_version_reads() {
    let mut versions = BTreeSet::new();
    for name in openrao::names_with_extension("xiidm") {
        let text = std::fs::read_to_string(fixture(name)).expect("file");
        let model = iidm::parse(&text).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(!model.nodes.is_empty(), "{name}");
        let schema = text.split("/schema/iidm/").nth(1).expect("a schema");
        versions.insert(schema.split('"').next().unwrap().to_string());
    }
    assert!(versions.len() >= 4, "{versions:?}");
    assert!(versions.contains("1_0"), "{versions:?}");
}

/// A voltage level with one node, `B`, and what `equipment` has, after `areas`.
fn one_node(areas: &str, equipment: &str) -> Model {
    let document = format!(
        r#"<?xml version='1.0'?>
<iidm:network xmlns:iidm="http://www.powsybl.org/schema/iidm/1_14" id="n">
{areas}
  <iidm:substation id="S" country="FR">
    <iidm:voltageLevel id="VL" nominalV="400.0" topologyKind="BUS_BREAKER">
      <iidm:busBreakerTopology><iidm:bus id="B"/></iidm:busBreakerTopology>
      <iidm:load id="L" p0="10.0" q0="1.0" bus="B" connectableBus="B"/>
{equipment}
    </iidm:voltageLevel>
  </iidm:substation>
</iidm:network>"#
    );
    iidm::parse(&document).expect("import")
}

#[test]
fn an_unknown_element_is_skipped_and_named() {
    let model = one_node("", r#"<iidm:somethingNobodyHasHeardOf id="Z"/>"#);
    assert_eq!(model.nodes.ids(), ["B"]);
    assert_eq!(model.nodes.get("B").unwrap().country.as_deref(), Some("FR"));
    assert!(
        (model.notes.iter())
            .any(|n| n.kind == Kind::NotRead && n.text.contains("somethingNobodyHasHeardOf")),
        "{:?}",
        model.notes
    );
}

/// Its transfer is missing from the network, which the notes say. Its reactive limits are not the
/// generator's that comes before it.
#[test]
fn an_hvdc_converter_station_is_no_generator() {
    let model = one_node(
        "",
        r#"<iidm:generator id="G" voltageRegulatorOn="true" targetP="50.0" targetV="400.0" bus="B" connectableBus="B">
        <iidm:minMaxReactiveLimits minQ="-100.0" maxQ="100.0"/>
      </iidm:generator>
      <iidm:vscConverterStation id="VSC" voltageRegulatorOn="false" lossFactor="1.1" reactivePowerSetpoint="0.0" bus="B" connectableBus="B">
        <iidm:minMaxReactiveLimits minQ="-5.0" maxQ="5.0"/>
      </iidm:vscConverterStation>"#,
    );
    assert!((model.notes.iter()).any(|n| n.text.contains("vscConverterStation")));
    assert_eq!(model.generators.ids(), ["G"]);
    assert_eq!(model.generators.get("G").unwrap().q_max, Some(100.0));
}

/// The susceptance is per section.
#[test]
fn a_shunt_is_scaled_by_its_section_count() {
    // The element's name up to 1.15 and from 1.16 on.
    for element in ["shunt", "shuntCompensator"] {
        let b = |sections: u32| {
            let model = one_node(
                "",
                &format!(
                    r#"<iidm:{element} id="SH" sectionCount="{sections}" bus="B" connectableBus="B">
        <iidm:shuntLinearModel bPerSection="0.001" gPerSection="0.0" maximumSectionCount="4"/>
      </iidm:{element}>"#
                ),
            );
            model.shunts.get("SH").expect("a shunt").b
        };
        assert!((b(1) - 0.001).abs() < 1e-15, "{element}");
        assert!((b(3) - 0.003).abs() < 1e-15, "{element}");
    }
}

/// `currentLimits1`, and in newer files a `currentLimits` within an `operationalLimitsGroup1`.
#[test]
fn both_limit_spellings_are_read_for_each_end() {
    let ratings = |name: &str| -> Vec<[Option<f64>; 2]> {
        let model = read(name);
        (model.lines.iter().map(|(_, l)| l.rating_a))
            .chain(model.transformers.iter().map(|(_, t)| t.rating_a))
            .collect()
    };
    let old = ratings("TestCase2Nodes.xiidm");
    assert!(old.iter().flatten().any(Option::is_some));
    let new = ratings("network_with_dangling_lines.xiidm");
    assert!(new.iter().any(|[a, b]| a.is_some() != b.is_some()));
}

/// One without a duration is for what may flow without end.
#[test]
fn temporary_limits_keep_their_duration() {
    let line = read("network_one_voltage_level.xiidm");
    let line = line.lines.get("CJ").expect("a line");
    assert_eq!(line.rating_a, [Some(931.0); 2]);
    let limit = |amps, duration| TemporaryLimit { amps, duration };
    let second = vec![limit(1640.0, None), limit(2000.0, Some(60.0))];
    assert_eq!(line.temporary_a, [Vec::new(), second]);
}

#[test]
fn a_phase_tap_changer_becomes_a_tap_table() {
    let model = read("TestCase12NodesDifferentPstTap.xiidm");
    let changer = changer(&model);
    let table = changer.table.as_ref().expect("a table");
    assert!(table.len() > 1);
    assert_eq!(changer.position, changer.high);
    assert!(table[table.len() - 1].angle.abs() > 1.0);
}

#[test]
fn a_node_breaker_level_keeps_its_switches() {
    let model = read("voltage_monitoring.xiidm");
    assert!(model.switches.ids().iter().any(|id| id.contains("Break")));
    let merged = model.balanced().unwrap().buses.len();
    assert!(merged < model.nodes.len());
    let switches: HashSet<&str> = model.switches.ids().iter().map(String::as_str).collect();
    let kept = gridoxide::model::BalancedNetwork::retaining(&model, &switches).unwrap();
    assert!(kept.buses.len() > merged);
}

/// A remedial action may connect it.
#[test]
fn disconnected_equipment_is_kept_out_of_service() {
    let model = one_node(
        "",
        r#"<iidm:load id="L2" p0="5.0" q0="1.0" connectableBus="B"/>"#,
    );
    let load = model.loads.get("L2").expect("kept");
    assert_eq!(load.node, "B");
    assert!(!load.in_service);
}

#[test]
fn the_angle_reference_is_chosen_and_announced() {
    let model = read("nordic32.xiidm");
    let references: Vec<&str> = (model.nodes.iter())
        .filter(|(_, node)| node.reference.is_some())
        .map(|(id, _)| id)
        .collect();
    let &[reference] = &references[..] else {
        panic!("{references:?}");
    };
    assert!((model.notes.iter()).any(|n| n.kind == Kind::ReferenceChosen && n.ids == [reference]));
}

/// It is in no voltage level that could state one.
#[test]
fn a_boundary_node_has_the_nominal_voltage_of_its_line() {
    let model = read("network_with_dangling_lines.xiidm");
    for (id, node) in model.nodes.iter() {
        assert!(node.kv > 100.0, "{id}: {} kV", node.kv);
    }
}

// ---------------------------------------------------------------------------
// Tap regulation and reactive limits
// ---------------------------------------------------------------------------

/// A generator at `B1`, a load at `B2`, and a transformer with the given tap changer.
fn transformer(changer: &str) -> String {
    format!(
        r#"<?xml version='1.0'?>
<iidm:network xmlns:iidm="http://www.powsybl.org/schema/iidm/1_14" id="n">
  <iidm:substation id="S">
    <iidm:voltageLevel id="VL1" nominalV="400.0" topologyKind="BUS_BREAKER">
      <iidm:busBreakerTopology><iidm:bus id="B1"/></iidm:busBreakerTopology>
      <iidm:generator id="G" energySource="OTHER" minP="0" maxP="100" voltageRegulatorOn="true"
                      targetP="10" targetV="400" targetQ="0" bus="B1" connectableBus="B1">
        <iidm:minMaxReactiveLimits minQ="-100" maxQ="100"/>
      </iidm:generator>
    </iidm:voltageLevel>
    <iidm:voltageLevel id="VL2" nominalV="225.0" topologyKind="BUS_BREAKER">
      <iidm:busBreakerTopology><iidm:bus id="B2"/></iidm:busBreakerTopology>
      <iidm:load id="L" p0="10.0" q0="1.0" bus="B2" connectableBus="B2"/>
    </iidm:voltageLevel>
    <iidm:twoWindingsTransformer id="T" r="0.5" x="10.0" g="0.0" b="0.0"
        ratedU1="400.0" ratedU2="225.0" bus1="B1" connectableBus1="B1"
        voltageLevelId1="VL1" bus2="B2" connectableBus2="B2" voltageLevelId2="VL2">
{changer}
    </iidm:twoWindingsTransformer>
  </iidm:substation>
</iidm:network>"#
    )
}

fn ratio_changer(attributes: &str) -> Model {
    let document = transformer(&format!(
        r#"<iidm:ratioTapChanger lowTapPosition="0" tapPosition="1" loadTapChangingCapabilities="true" {attributes}>
      <iidm:step rho="0.98" r="0" x="0" g="0" b="0"/>
      <iidm:step rho="1.00" r="0" x="0" g="0" b="0"/>
      <iidm:step rho="1.02" r="0" x="0" g="0" b="0"/>
    </iidm:ratioTapChanger>"#
    ));
    iidm::parse(&document).expect("import")
}

fn phase_changer(attributes: &str) -> Model {
    let document = transformer(&format!(
        r#"<iidm:phaseTapChanger lowTapPosition="0" tapPosition="1" {attributes}>
      <iidm:step rho="1.0" alpha="-5.0" r="0" x="0" g="0" b="0"/>
      <iidm:step rho="1.0" alpha="0.0" r="0" x="0" g="0" b="0"/>
      <iidm:step rho="1.0" alpha="5.0" r="0" x="0" g="0" b="0"/>
    </iidm:phaseTapChanger>"#
    ));
    iidm::parse(&document).expect("import")
}

#[test]
fn a_ratio_tap_changer_holds_a_voltage_while_it_regulates() {
    for regulating in [true, false] {
        let model = ratio_changer(&format!(
            r#"regulating="{regulating}" targetV="220.5" targetDeadband="2.25""#
        ));
        let expected = TapControl::Voltage {
            node: "B2".to_string(),
            target: 220.5,
            deadband: 2.25,
            enabled: regulating,
        };
        let changer = changer(&model);
        assert_eq!(changer.position, 1);
        match regulating {
            true => assert_eq!(changer.control, Some(expected)),
            // Whether it is kept as disabled or left out, it does not move.
            false => assert!(!changer.control.as_ref().is_some_and(TapControl::enabled)),
        }
    }
}

#[test]
fn a_phase_tap_changer_holds_an_active_power() {
    let model = phase_changer(
        r#"regulating="true" regulationMode="ACTIVE_POWER_CONTROL" regulationValue="-65.0" targetDeadband="35.0""#,
    );
    match changer(&model).control.as_ref().expect("a control") {
        TapControl::ActivePower {
            branch,
            target,
            deadband,
            enabled,
            ..
        } => {
            assert_eq!(branch, "T");
            assert_eq!((*target, *deadband, *enabled), (-65.0, 35.0, true));
        }
        other => panic!("{other:?}"),
    }
}

/// Read as a power, its amperes would be held as megawatts.
#[test]
fn a_phase_tap_changer_that_limits_a_current_holds_nothing_and_is_noted() {
    let model = phase_changer(
        r#"regulating="true" regulationMode="CURRENT_LIMITER" regulationValue="500.0""#,
    );
    assert_eq!(changer(&model).control, None);
    assert!((model.notes.iter()).any(|n| n.kind == Kind::CurrentLimiter));
}

/// A limit that depends on the output is taken where it is widest: -59.3 MVAr at 0 MW here and
/// -54.55 at 70.
#[test]
fn a_capability_curve_becomes_its_envelope_and_is_noted() {
    let model = read("network_one_voltage_level.xiidm");
    assert!((model.notes.iter()).any(|n| n.kind == Kind::ReactiveCurve));
    assert!((model.generators.iter()).any(|(_, g)| g.q_min == Some(-59.3)));
}

/// The limits are those of the output of the generators that hold the voltage. The load takes from
/// that, and `G3` holds none.
#[test]
fn a_bus_has_the_reactive_limits_of_its_generators_less_its_load() {
    let others = r#"      </iidm:generator>
      <iidm:generator id="G2" minP="0" maxP="50" voltageRegulatorOn="true"
                      targetP="5" targetV="400" targetQ="0" bus="B1" connectableBus="B1">
        <iidm:minMaxReactiveLimits minQ="-50" maxQ="60"/>
      </iidm:generator>
      <iidm:generator id="G3" minP="0" maxP="50" voltageRegulatorOn="false"
                      targetP="5" targetQ="0" bus="B1" connectableBus="B1">
        <iidm:minMaxReactiveLimits minQ="-7" maxQ="7"/>
      </iidm:generator>
      <iidm:load id="L1" p0="5.0" q0="30.0" bus="B1" connectableBus="B1"/>"#;
    let document = transformer("").replacen("      </iidm:generator>", others, 1);
    let model = iidm::parse(&document).expect("import");
    let bus = bus(&model, "B1");
    assert!((bus.q_min * model.base_mva + 180.0).abs() < 1e-9);
    assert!((bus.q_max * model.base_mva - 130.0).abs() < 1e-9);
}

// ---------------------------------------------------------------------------
// Control areas
// ---------------------------------------------------------------------------

#[test]
fn boundary_nodes_belong_to_no_area() {
    let model = read("TestCase_severalVoltageLevels_Xnodes.xiidm");
    assert_eq!(model.areas.len(), 4);
    let outside = model.nodes.iter().filter(|(_, n)| n.area.is_none());
    assert!(outside.count() > 0);
}

/// IIDM states what an area imports, the model what it exports.
#[test]
fn a_control_area_states_its_export_and_other_areas_are_left_out() {
    let areas = r#"  <iidm:area id="Z1" areaType="BiddingZone" interchangeTarget="10.0">
    <iidm:voltageLevelRef id="VL"/>
  </iidm:area>
  <iidm:area id="C1" areaType="ControlArea" interchangeTarget="-25.0">
    <iidm:voltageLevelRef id="VL"/>
    <iidm:voltageLevelRef id="NOT_A_LEVEL"/>
  </iidm:area>"#;
    let model = one_node(areas, "");
    assert_eq!(model.areas.ids(), ["C1"]);
    assert_eq!(model.areas.get("C1").unwrap().export, Some(25.0));
    assert_eq!(model.nodes.get("B").unwrap().area.as_deref(), Some("C1"));
    for kind in [Kind::AreaLeftOut, Kind::UnknownVoltageLevel] {
        assert!(
            model.notes.iter().any(|n| n.kind == kind),
            "{:?}",
            model.notes
        );
    }
}

/// powsybl's `two_area_case`, the one file with an agreed interchange: area 1 exports 400 MW to
/// area 2. It is read where `references/powsybl-core` is there.
#[test]
fn a_stated_interchange_is_reached() {
    let path = Path::new(crate::REPO)
        .join("references/powsybl-core/psse/psse-converter/src/test/resources/two_area_case.xiidm");
    if !path.exists() {
        eprintln!("skipping: references/powsybl-core is not there");
        return;
    }
    let model = iidm::read(&path).expect("import");
    let exports: Vec<_> = model.areas.iter().map(|(_, a)| a.export).collect();
    assert_eq!(exports, [Some(400.0), Some(-400.0)]);
    let options = PowerFlowOptions {
        area_interchange: Some(model.area_interchange().unwrap()),
        ..Default::default()
    };
    let result = model.power_flow(options).unwrap();
    assert!(result.converged);
    // The other one has the angle reference, which takes the losses.
    assert!(
        (result.areas.iter())
            .any(|(id, mw)| { (mw - model.areas.get(id).unwrap().export.unwrap()).abs() < 1e-3 }),
        "{:?}",
        result.areas
    );
}
