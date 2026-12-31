//! CGMES read into a [`Model`](gridoxide::model::Model): what is in it, and that changing it is
//! changing the documents. `cgmes_sv_test.rs` has its solutions against the published ones.

use std::path::PathBuf;

use gridoxide::cgmes::CgmesTopologyMode::{self, BusBranchFromTp, NodeBreakerFromEq};
use gridoxide::cgmes::CimDataset;
use gridoxide::cgmes::model::to_model;
use gridoxide::model::{ConverterControl, Model};
use gridoxide::model::{Kind, Note};
use gridoxide::powerflow::PowerFlowOptions;
use num_complex::Complex;

mod cgmes_common;
use cgmes_common::{data, decode};

fn merge_ssh(ds: &mut CimDataset, objects: &str) {
    let ssh = format!(
        r##"<rdf:RDF xmlns:cim="http://iec.ch/TC57/CIM100#" xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">{objects}</rdf:RDF>"##
    );
    ds.merge(CimDataset::decode_str(&ssh).expect("an SSH"));
}

fn conformity(dir: &str) -> Option<PathBuf> {
    data(&format!("CGMES-Test-Configurations/v3.0/{dir}"))
}

fn relicapgrid(areas: &[&str]) -> Option<CimDataset> {
    let root = data("relicapgrid/Instance")?;
    let areas = areas.iter().chain(&["commonData"]);
    let dirs: Vec<PathBuf> = areas.map(|a| root.join(a).join("Grid/cimxml")).collect();
    Some(decode(&dirs))
}

/// Each IGM of ReliCapGrid, and all of them merged, where one angle reference is kept of those that
/// meet and the injections at the boundaries between them go.
///
/// Espheim's switches connect a machine the SV has on a dead node. From them too the model has one
/// reference per connected part.
#[test]
fn relicapgrid_is_solved_alone_and_merged() {
    let igms = [
        "Belgovia",
        "Britheim",
        "Espheim",
        "Galia",
        "Nordheim",
        "Portheim",
        "Svedala",
        "Jotunheim",
        "DC-Espheim-Svedala",
        "DC-Nordheim-Galia",
    ];
    let mut cases: Vec<&[&str]> = igms.iter().map(std::slice::from_ref).collect();
    cases.push(&igms);
    for areas in cases {
        let Some(ds) = relicapgrid(areas) else {
            return;
        };
        for mode in [BusBranchFromTp, NodeBreakerFromEq] {
            let model = to_model(&ds, mode).unwrap();
            let result = model.power_flow(PowerFlowOptions::default()).unwrap();
            assert!(result.converged, "{areas:?} {mode:?}");
            if areas.len() > 1 && mode == BusBranchFromTp {
                let unused = |(_, l): &(&str, &gridoxide::model::Load)| !l.in_service;
                assert!(model.loads.iter().filter(unused).count() >= 29);
            }
        }
    }
}

/// Reading a grid twice gives the same model, with everything in the same order.
#[test]
fn a_grid_is_read_the_same_twice() {
    for dir in [
        "Svedala/Svedala-Merged",
        "MicroGrid/MicroGrid-Type1/MicroGrid-Type1-Merged",
    ] {
        let Some(path) = conformity(dir) else { return };
        let read = || to_model(&decode(std::slice::from_ref(&path)), NodeBreakerFromEq).unwrap();
        let (a, b) = (read(), read());
        assert!(a.nodes.iter().eq(b.nodes.iter()), "{dir}");
        assert!(a.switches.iter().eq(b.switches.iter()), "{dir}");
        assert!(a.lines.iter().eq(b.lines.iter()), "{dir}");
        assert!(a.transformers.iter().eq(b.transformers.iter()), "{dir}");
        assert!(a.generators.iter().eq(b.generators.iter()), "{dir}");
    }
}

/// The largest difference of two solutions at a node, per unit, and how many nodes only one has.
fn apart(a: &Model, b: &Model) -> (f64, usize) {
    let solve = |m: &Model| {
        m.power_flow(PowerFlowOptions::default())
            .expect("a power flow")
    };
    let (a, b) = (solve(a), solve(b));
    assert!(a.converged && b.converged);
    let at = |v: &gridoxide::model::Voltage<f64>| Complex::from_polar(v.pu, v.angle.to_radians());
    let both = a
        .voltages
        .iter()
        .filter_map(|(id, v)| Some((at(v), at(b.voltages.get(id)?))));
    let both: Vec<f64> = both.map(|(a, b)| (a - b).norm()).collect();
    let alone = a.voltages.len() + b.voltages.len() - 2 * both.len();
    (both.into_iter().fold(0.0, f64::max), alone)
}

/// Operating a breaker and changing a load in the model gives what the same change in the
/// documents gives.
#[test]
fn a_changed_model_is_the_model_of_the_changed_documents() {
    let Some(mut ds) = relicapgrid(&["Svedala"]) else {
        return;
    };
    let before = to_model(&ds, CgmesTopologyMode::Auto).unwrap();
    let mut breakers: Vec<String> = (ds.by_type["Breaker"].iter())
        .filter(|id| before.switches.get(id).is_some_and(|s| !s.open))
        .cloned()
        .collect();
    breakers.sort();
    let mut moved = 0;
    for breaker in breakers.iter().take(8) {
        let state = |open: bool| {
            format!(
                r##"<cim:Breaker rdf:about="#{breaker}"><cim:Switch.open>{open}</cim:Switch.open></cim:Breaker>"##
            )
        };
        merge_ssh(&mut ds, &state(true));
        let read = to_model(&ds, CgmesTopologyMode::Auto).unwrap();
        merge_ssh(&mut ds, &state(false));
        let mut changed = before.clone();
        changed.switches.get_mut(breaker).unwrap().open = true;
        let (difference, alone) = apart(&read, &changed);
        assert!(
            difference < 1e-9 && alone == 0,
            "{breaker}: {difference}, {alone}"
        );
        moved += usize::from(apart(&before, &changed) != (0.0, 0));
    }
    assert!(moved >= 5, "{moved} of 8 breakers change anything");

    let (load, p) = before
        .loads
        .iter()
        .find(|(id, l)| ds.by_type["ConformLoad"].iter().any(|m| m == id) && l.p.total() > 1.0)
        .map(|(id, l)| (id.to_string(), l.p.total() + 20.0))
        .expect("a load");
    merge_ssh(
        &mut ds,
        &format!(
            r##"<cim:ConformLoad rdf:about="#{load}"><cim:EnergyConsumer.p>{p}</cim:EnergyConsumer.p></cim:ConformLoad>"##
        ),
    );
    let read = to_model(&ds, CgmesTopologyMode::Auto).unwrap();
    let mut changed = before.clone();
    changed.loads.get_mut(&load).unwrap().p = p.into();
    assert_eq!(apart(&read, &changed), (0.0, 0));
    assert!(apart(&before, &changed).0 > 1e-6);
}

/// BE-G1, on a 10.5 kV node, holds the 115.5 kV side of its own step-up transformer, with the
/// reactive power that takes.
#[test]
fn a_generator_holds_the_voltage_of_another_node() {
    let Some(path) = conformity("MicroGrid/MicroGrid-Type1/MicroGrid-Type1-Merged") else {
        return;
    };
    let model = to_model(&decode(&[path]), BusBranchFromTp).unwrap();
    let remote = |(_, g): &(&str, &gridoxide::model::Generator)| g.voltage_node.is_some();
    let (id, g) = model.generators.iter().find(remote).expect("BE-G1");
    let result = model.power_flow(PowerFlowOptions::default()).unwrap();
    let held = result
        .voltages
        .get(g.voltage_node.as_ref().unwrap())
        .unwrap();
    assert!((held.kv - g.voltage.unwrap()).abs() < 0.01, "{held:?}");
    assert!((held.kv - 115.5).abs() < 0.01, "{held:?}");
    let output = result.generators.get(id).unwrap();
    assert!((output.q - g.q.total()).abs() > 10.0, "{output:?}");
}

/// A shifter's table turns the voltage, and moving the position in the model moves the flow.
#[test]
fn a_tap_position_is_changed_in_the_model() {
    let Some(path) = conformity("PST/PST_PhaseTapChangerTable_Type3") else {
        return;
    };
    let mut model = to_model(&decode(&[path]), BusBranchFromTp).unwrap();
    let (id, position, low) = model
        .transformers
        .iter()
        .find_map(|(id, t)| {
            let tap = t.tap.as_ref()?;
            let turns = tap.table.as_ref()?.iter().any(|s| s.angle.abs() > 1.0);
            turns.then(|| (id.to_string(), tap.position, tap.low))
        })
        .expect("a phase shifter");
    let flow = |m: &Model| {
        let result = m.power_flow(PowerFlowOptions::default()).unwrap();
        assert!(result.converged);
        result.transformers.get(&id).unwrap()[0].p
    };
    let before = flow(&model);
    assert_ne!(position, low);
    model
        .transformers
        .get_mut(&id)
        .unwrap()
        .tap
        .as_mut()
        .unwrap()
        .position = low;
    assert!((flow(&model) - before).abs() > 1.0);
}

/// MicroGrid's `GeneratingUnit`s, `VoltageLevel`s and `CurrentLimit`s as the limits of what they are
/// for.
#[test]
fn limits_are_read_with_the_equipment() {
    let Some(path) = conformity("MicroGrid/MicroGrid-Type1/MicroGrid-Type1-Merged") else {
        return;
    };
    let model = to_model(&decode(&[path]), BusBranchFromTp).unwrap();
    for (id, g) in model.generators.iter() {
        assert!(g.p_min.unwrap() <= g.p_max.unwrap(), "{id}");
    }
    let highest = model
        .nodes
        .iter()
        .filter_map(|(_, n)| Some(n.v_max? / n.kv));
    let highest: Vec<f64> = highest.collect();
    assert_eq!(highest.len(), 12);
    assert!(
        highest.iter().all(|v| (v - 1.1).abs() < 1e-9),
        "{highest:?}"
    );
    let ends = (model.lines.iter().flat_map(|(_, l)| l.rating_a))
        .chain(model.transformers.iter().flat_map(|(_, t)| t.rating_a))
        .chain(model.transformers3.iter().flat_map(|(_, t)| t.rating_a));
    assert!(ends.into_iter().all(|amps| amps.is_some_and(|a| a > 0.0)));
}

/// The published state of two of ReliCapGrid's DC links: a bipole whose neutral carries the current
/// of both poles, and a symmetrical monopole without earth. That of the third, between Espheim and
/// Svedala, has 29 MW on the DC side of a converter and 10 MW on its AC side.
///
/// What the converters hold is taken from the published state, since the SSH's set-points are not
/// those it was solved for.
#[test]
fn dc_links_are_in_their_published_state() {
    for (area, converters) in [("DC-Nordheim-Galia", 4), ("Britheim", 2)] {
        let Some(ds) = relicapgrid(&[area]) else {
            return;
        };
        let mut model = to_model(&ds, BusBranchFromTp).unwrap();
        let ids = model.converters.ids().to_vec();
        assert_eq!(ids.len(), converters, "{area}");
        let published = |id: &str, key: &str| {
            let value = ds.entries[id].get_f64(&format!("ACDCConverter.{key}"));
            value.unwrap_or_else(|| panic!("{area}: {id} has no {key}"))
        };
        for id in &ids {
            let target = match model.converters.get(id).unwrap().control {
                ConverterControl::DcVoltage { .. } => ConverterControl::DcVoltage {
                    target: published(id, "udc"),
                },
                _ => ConverterControl::Power {
                    target: published(id, "p"),
                },
            };
            model.converters.get_mut(id).unwrap().control = target;
        }
        let result = model.power_flow(PowerFlowOptions::default()).unwrap();
        for id in &ids {
            let c = result.converters.get(id).unwrap();
            for (what, here, there, within) in [
                ("udc", c.dc_kv, published(id, "udc"), 2e-3),
                ("idc", c.dc_current, published(id, "idc"), 0.02),
                ("p", c.p, published(id, "p"), 0.03),
                ("poleLossP", c.loss, published(id, "poleLossP"), 0.03),
            ] {
                assert!(
                    (here - there).abs() < within,
                    "{area}: {id}: {what} is {here}, published {there}"
                );
            }
        }
    }
}

/// Most of what the converters between Espheim and Svedala lose depends on the current, which that of
/// the other two links hardly does. The published loss is at the published current.
#[test]
fn a_converter_loses_what_is_published_at_its_current() {
    let Some(ds) = relicapgrid(&["DC-Espheim-Svedala"]) else {
        return;
    };
    let model = to_model(&ds, BusBranchFromTp).unwrap();
    assert_eq!(model.converters.ids().len(), 2);
    for (id, c) in model.converters.iter() {
        let published = |key: &str| {
            let value = ds.entries[id].get_f64(&format!("ACDCConverter.{key}"));
            value.unwrap()
        };
        let ka = published("idc").abs() / 1e3;
        let loss = c.loss_idle + c.loss_linear * ka + c.loss_quadratic * ka * ka;
        let there = published("poleLossP");
        assert!(
            (loss - there).abs() < 1e-6,
            "{id}: {loss}, published {there}"
        );
    }
}

/// ReliCapGrid's CO_UC7 and CO_UC8: without its converter or its line a link transfers nothing at
/// either end.
#[test]
fn a_dc_link_transfers_nothing_without_a_converter_or_its_line() {
    let Some(ds) = relicapgrid(&["DC-Espheim-Svedala"]) else {
        return;
    };
    let intact = to_model(&ds, BusBranchFromTp).unwrap();
    let carried = |model: &Model| {
        let result = model.power_flow(PowerFlowOptions::default()).unwrap();
        let converters = result.converters.iter();
        let p: Vec<f64> = converters.map(|(_, c)| c.p.abs().max(c.q.abs())).collect();
        (
            p.iter().filter(|p| **p > 5.0).count(),
            p.into_iter().fold(0.0, f64::max),
        )
    };
    assert_eq!(carried(&intact).0, 2);
    let mut open = intact.clone();
    let line = open
        .dc_lines
        .get_mut("_be09fc02-de3f-49e4-aa84-94803bcc5d76");
    line.expect("DC-Line-EH_SD1").in_service = false;
    // But for the idle loss of a converter left connected.
    assert!(carried(&open).1 < 1e-4, "{}", carried(&open).1);
    let mut out = intact.clone();
    let converter = out
        .converters
        .get_mut("_038ce404-30dc-4289-b9db-7076cb870b8e");
    converter.expect("DC-3P-Convert-1").in_service = false;
    assert!(carried(&out).1 < 1e-4, "{}", carried(&out).1);
}

/// The areas with how many nodes are in each and what it is to export, and how many are in none.
///
/// A tie flow is at the boundary, where two areas' lines meet at one node: the area is what is at
/// the other end of the line. MicroGrid's five border nodes are in neither.
#[test]
fn control_areas_are_what_their_tie_flows_enclose() {
    type Areas = &'static [(&'static str, usize, f64)];
    let small: Areas = &[("_CA_GB", 164, 210.0)];
    let type1: Areas = &[("BE", 7, -236.9771), ("NL", 5, 236.9771)];
    let type2: Areas = &[
        ("BE", 11, -237.9488),
        ("HVDC", 4, -8.148909),
        ("NL", 5, 247.346),
    ];
    let mut cases = Vec::new();
    for (dir, areas, outside) in [
        ("MicroGrid/MicroGrid-Type1/MicroGrid-Type1-Merged", type1, 5),
        ("MicroGrid/MicroGrid-Type2/MicroGrid-Type2-Merged", type2, 6),
        ("MiniGrid/MiniGrid-Merged", &[("_CA_A1", 11, 0.0)], 2),
        ("SmallGrid/SmallGrid-Merged", small, 3),
        // Its area has no tie flow, so nothing says where it ends.
        ("Svedala/Svedala-Merged", &[], 191),
    ] {
        cases.extend(conformity(dir).map(|path| (dir, decode(&[path]), areas, outside)));
    }
    let igms = ["Belgovia", "Britheim", "Galia", "Nordheim", "Svedala"];
    // Nordheim's only tie flow is at a machine, which says nothing about where the area ends.
    let merged: Areas = &[
        ("Belgovia", 7, -222.25),
        ("Britheim", 2, 99.9),
        ("Galia", 5, -92.7),
        ("Svedala", 230, 622.5),
    ];
    cases.extend(relicapgrid(&igms).map(|ds| ("ReliCapGrid", ds, merged, 18)));
    for (name, ds, areas, outside) in cases {
        let model = to_model(&ds, BusBranchFromTp).unwrap();
        let within = |area: Option<&str>| {
            let nodes = model.nodes.iter();
            nodes.filter(|(_, n)| n.area.as_deref() == area).count()
        };
        let mut found: Vec<_> = (model.areas.iter())
            .map(|(id, a)| {
                (
                    a.name.as_deref().unwrap(),
                    within(Some(id)),
                    a.export.unwrap(),
                )
            })
            .collect();
        found.sort_by_key(|area| area.0);
        assert_eq!(found, areas, "{name}");
        assert_eq!(within(None), outside, "{name}");
        let left_out = |note: &Note| note.kind == Kind::AreaLeftOut;
        assert_eq!(
            model.notes.iter().any(left_out),
            name.starts_with("Svedala") || name == "ReliCapGrid",
            "{name}: {:?}",
            model.notes
        );
    }
}

/// A tie flow at the boundary counts what flows in there as flowing into the area. At the other end
/// of the same line it is the other way round, and the area is the same.
#[test]
fn a_tie_flow_may_be_at_either_end_of_its_line() {
    let Some(dir) = conformity("MicroGrid/MicroGrid-Type1/MicroGrid-Type1-Merged") else {
        return;
    };
    let mut ds = decode(&[dir]);
    let areas = |ds: &CimDataset| -> Vec<Option<String>> {
        let model = to_model(ds, BusBranchFromTp).unwrap();
        model.nodes.iter().map(|(_, n)| n.area.clone()).collect()
    };
    let at_the_boundary = areas(&ds);

    let id = |reference: &str| reference.trim_start_matches('#').to_string();
    let equipment = |terminal: &str| {
        let terminal = ds.entries.get(terminal).unwrap();
        id(terminal.get_ref("Terminal.ConductingEquipment").unwrap())
    };
    let mut turned = String::new();
    for tie in &ds.by_type["TieFlow"] {
        let terminal = id((ds.entries[tie].get_ref("TieFlow.Terminal")).unwrap());
        let of = equipment(&terminal);
        let other = (ds.by_type["Terminal"].iter())
            .find(|t| **t != terminal && equipment(t) == of)
            .unwrap();
        turned += &format!(
            "<cim:TieFlow rdf:about=\"#{tie}\"><cim:TieFlow.Terminal rdf:resource=\"#{other}\"/>\
             <cim:TieFlow.positiveFlowIn>false</cim:TieFlow.positiveFlowIn></cim:TieFlow>"
        );
    }
    merge_ssh(&mut ds, &turned);
    assert_eq!(areas(&ds), at_the_boundary);
}

/// SmallGrid's published state is on its schedule, and MicroGrid's is not until it is held.
#[test]
fn control_areas_export_what_their_documents_schedule() {
    let Some(dir) = conformity("SmallGrid/SmallGrid-Merged") else {
        return;
    };
    let small = to_model(&decode(&[dir]), BusBranchFromTp).unwrap();
    let result = small.power_flow(PowerFlowOptions::default()).unwrap();
    let (_, export) = result.areas.iter().next().unwrap();
    assert!((export - 210.0).abs() < 0.5, "{export}");

    let dir = conformity("MicroGrid/MicroGrid-Type1/MicroGrid-Type1-Merged").unwrap();
    for mode in [BusBranchFromTp, NodeBreakerFromEq] {
        let micro = to_model(&decode(std::slice::from_ref(&dir)), mode).unwrap();
        let off = |options: PowerFlowOptions| {
            let result = micro.power_flow(options).unwrap();
            assert!(result.converged);
            let off = (micro.areas.iter())
                .map(|(id, a)| (result.areas.get(id).unwrap() - a.export.unwrap()).abs());
            off.fold(f64::INFINITY, f64::min)
        };
        assert!(off(PowerFlowOptions::default()) > 10.0);
        let held = PowerFlowOptions {
            area_interchange: Some(micro.area_interchange().unwrap()),
            max_outer_iter: 60,
            ..Default::default()
        };
        assert!(off(held) < 2e-3);
    }
}
