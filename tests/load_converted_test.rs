//! PSS/E, PowerFactory and pandapower files, which `load::model` converts to CGMES in memory: the model is the one
//! read from the CGMES files the same conversion writes.

use std::path::{Path, PathBuf};

use gridoxide::load::{Buses, Format, ReadOptions, converted, detect, load, model};
use gridoxide::model::{Kind, Model};

const TWO_RAW: &str = "0, 100.0, 33, 0, 0, 50.0
TWO

1,'ONE',110,3,1,1,1,1.02,0
2,'TWO',110,1,1,1,1,0.98,-3
0 / BUS
2,'1',1,1,1,30,10
0 / LOAD
0 / SHUNT
1,'1',50,10,99,-99,1.02,0,100,0,1,0,0,1,1,100,80,10
0 / GENERATOR
1,2,'1',0.01,0.1,0.02
0 / BRANCH
0 / TRANSFORMER
0 / AREA
0 / TWO-TERMINAL DC
0 / VSC DC
0 / IMPEDANCE CORRECTION
0 / MULTI-TERMINAL DC
0 / MULTI-SECTION LINE
0 / ZONE
0 / INTER-AREA TRANSFER
0 / OWNER
'SSSC',2,1,1,10,5,1,0
0 / FACTS
Q
";

const TWO_DGS: &str = "$$General;ID(a:40);Descr(a:40);Val(a:40)
1;Version;5.0
$$ElmNet;ID(a:40);loc_name(a:40);fold_id(p);frnom(r)
2;Net;;50
$$ElmTerm;ID(a:40);loc_name(a:40);fold_id(p);iUsage(i);uknom(r);outserv(i)
10;ONE;2;0;110;0
11;TWO;2;0;110;0
$$StaCubic;ID(a:40);loc_name(a:40);fold_id(p);obj_bus(i);obj_id(p)
20;C1;10;0;30
21;C2;11;1;30
22;C3;10;0;32
23;C4;11;0;33
$$ElmLne;ID(a:40);loc_name(a:40);fold_id(p);typ_id(p);dline(r);fline(r);nlnum(i);outserv(i)
30;L1;2;60;10;1;1;0
$$TypLne;ID(a:40);loc_name(a:40);sline(r);rline(r);xline(r);cline(r)
60;AC;0.6;0.1;0.4;0.01
$$ElmXnet;ID(a:40);loc_name(a:40);fold_id(p);bustp(a:2);usetp(r);phiini(r);outserv(i)
32;Grid;2;SL;1.02;0;0
$$ElmLod;ID(a:40);loc_name(a:40);fold_id(p);mode_inp(a:3);plini(r);qlini(r);scale0(r);outserv(i)
33;D1;2;PQ;30;10;1;0
";

/// The same grid as pandapower's `to_json` writes it.
fn two_pandapower() -> String {
    let table = |columns: serde_json::Value, rows: serde_json::Value| {
        let index: Vec<usize> = (0..rows.as_array().unwrap().len()).collect();
        let frame = serde_json::json!({"columns": columns, "index": index, "data": rows});
        serde_json::json!({"_class": "DataFrame", "_object": frame.to_string(), "orient": "split"})
    };
    use serde_json::json;
    let bus = table(
        json!(["name", "vn_kv", "type", "in_service"]),
        json!([["ONE", 110.0, "b", true], ["TWO", 110.0, "b", true]]),
    );
    let grid = table(
        json!(["name", "bus", "vm_pu", "va_degree", "in_service"]),
        json!([["Grid", 0, 1.02, 0.0, true]]),
    );
    let load = table(
        json!(["name", "bus", "p_mw", "q_mvar", "scaling", "in_service"]),
        json!([["D1", 1, 30.0, 10.0, 1.0, true]]),
    );
    let line = table(
        json!([
            "name",
            "from_bus",
            "to_bus",
            "length_km",
            "r_ohm_per_km",
            "x_ohm_per_km",
            "c_nf_per_km",
            "g_us_per_km",
            "max_i_ka",
            "df",
            "parallel",
            "in_service"
        ]),
        json!([["L1", 0, 1, 10.0, 0.1, 0.4, 10.0, 0.0, 0.6, 1.0, 1, true]]),
    );
    // Its class comes first, as `to_json` has it: a file is told by its beginning.
    let tables = json!({
        "bus": bus, "ext_grid": grid, "load": load, "line": line,
        "f_hz": 50.0, "sn_mva": 1.0, "format_version": "3.1.0", "name": "TWO"
    });
    format!(
        r#"{{"_module": "pandapower.auxiliary", "_class": "pandapowerNet", "_object": {tables}}}"#
    )
}

/// An empty directory for the test `name`.
fn fresh(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The file `name` read as it is, and through the CGMES files it is converted to.
fn both(dir: &Path, name: &str, text: &str, options: &ReadOptions) -> [Model; 2] {
    let file = dir.join(name);
    std::fs::write(&file, text).unwrap();
    let cgmes = dir.join("cgmes");
    std::fs::create_dir_all(&cgmes).unwrap();
    let written = cimimport::convert(name, text.as_bytes(), &Default::default()).unwrap();
    for (name, xml) in &written.files {
        std::fs::write(cgmes.join(name), xml).unwrap();
    }
    let direct = model(&[file], options).unwrap();
    let said: Vec<&String> = (direct.notes.iter())
        .filter(|n| n.kind == Kind::Conversion)
        .map(|n| &n.text)
        .collect();
    assert_eq!(said, written.notes.iter().collect::<Vec<_>>(), "{name}");
    [direct, model(&[cgmes], options).unwrap()]
}

/// All a model says, without its tables' lookups by id, which a hash map prints in any order, and
/// the count of its changes.
fn content(model: &Model) -> Vec<String> {
    let all = format!("{model:#?}");
    let lookup = |line: &str| line.contains("\": ") && line.starts_with('"');
    let own = |line: &str| lookup(line) || line.starts_with("revision: ");
    let lines = all.lines().filter(|line| !own(line.trim_start()));
    lines.map(str::to_string).collect()
}

#[test]
fn a_file_is_the_model_of_the_cgmes_it_is_converted_to() {
    let two_json = two_pandapower();
    for (name, text) in [
        ("two.raw", TWO_RAW),
        ("two.dgs", TWO_DGS),
        ("two.json", &two_json),
    ] {
        for buses in [Buses::Switches, Buses::Reported] {
            let options = ReadOptions {
                buses,
                ..Default::default()
            };
            let dir = fresh(&format!("load-converted-{name}"));
            let [mut direct, mut through_files] = both(&dir, name, text, &options);
            // Named after the file and the directory, and the conversion's notes are the file's.
            direct.name.clear();
            through_files.name.clear();
            direct.notes.retain(|n| n.kind != Kind::Conversion);
            let (direct, through_files) = (content(&direct), content(&through_files));
            for (ours, theirs) in direct.iter().zip(&through_files) {
                assert_eq!(ours, theirs, "{name}, {buses:?}");
            }
            assert_eq!(direct.len(), through_files.len(), "{name}, {buses:?}");
        }
    }
}

#[test]
fn the_format_is_told_by_the_extension() {
    let two_json = two_pandapower();
    let dir = fresh("load-converted-format");
    for (name, text, format) in [
        ("two.raw", TWO_RAW, Format::Psse),
        ("TWO.RAW", TWO_RAW, Format::Psse),
        ("two.dgs", TWO_DGS, Format::Dgs),
        ("two.json", &two_json, Format::Pandapower),
    ] {
        let file = dir.join(name);
        std::fs::write(&file, text).unwrap();
        assert_eq!(detect(&file), Some(format));
        let network = load(file.to_str().unwrap()).unwrap();
        assert_eq!(network.format, format);
        let mut labels = network.labels.clone();
        labels.sort();
        assert_eq!(labels, ["ONE", "TWO"], "{name}");
        assert!(network.solve(&Default::default()).unwrap().converged());
    }
    // Another `.json` file is a power-grid-model document, if any.
    let pgm = dir.join("pgm.json");
    std::fs::write(&pgm, r#"{"version": "1.0", "type": "input", "data": {}}"#).unwrap();
    assert_eq!(detect(&pgm), None);
}

#[test]
fn measurements_refer_to_the_converted_objects() {
    let dir = fresh("load-converted-measured");
    let [direct, _] = both(&dir, "two.raw", TWO_RAW, &Default::default());
    let options = |id: &str| {
        let list = format!(
            r#"{{"measurements": [{{"kind": "vm", "node": "{id}", "value": 1.02, "sigma": 0.01}}]}}"#
        );
        let path = dir.join("meters.json");
        std::fs::write(&path, list).unwrap();
        ReadOptions {
            measurements: Some(path),
            buses: Buses::Reported,
            ..Default::default()
        }
    };
    let file = [dir.join("two.raw")];
    let reported = ReadOptions {
        buses: Buses::Reported,
        ..Default::default()
    };
    let nodes = model(&file, &reported).unwrap().nodes;
    let measured = model(&file, &options(&nodes.ids()[0])).unwrap();
    assert_eq!(
        (direct.measurements.len(), measured.measurements.len()),
        (0, 1)
    );
    model(&file, &options("no-such-node")).unwrap_err();
}

/// What CGMES has no place for comes with the objects, as from the file `gridox import` writes.
#[test]
fn the_source_section_is_read_with_the_objects() {
    use gridoxide::gridox_file::GridoxFile;
    let dir = fresh("load-converted-source");
    let read = |name: &str, text: &str| {
        let file = dir.join(name);
        std::fs::write(&file, text).unwrap();
        let read = converted(&file).unwrap();
        let written = cimimport::convert(name, text.as_bytes(), &Default::default()).unwrap();
        let unread = GridoxFile {
            models: written.models.clone(),
            source: Some(serde_json::from_str(&written.source.to_json(name)).unwrap()),
            ..Default::default()
        };
        assert_eq!(read.file.models, written.models);
        (read, unread)
    };
    let (psse, as_written) = read("two.raw", TWO_RAW);
    assert_eq!(psse.file, as_written);
    let source = psse.file.source.unwrap();
    assert_eq!((&*source.format, &*source.file), ("psse", "two.raw"));
    assert!(source.records.iter().any(|r| r.table == "facts"));

    #[cfg(all(feature = "opf", feature = "matpower"))]
    {
        let case = "function mpc = two\nmpc.version = '2';\nmpc.baseMVA = 100;\n\
            mpc.bus = [1 3 0 0 0 0 1 1 0 110 1 1.1 0.9; 2 1 50 10 0 0 1 0.98 -2 110 1 1.1 0.9];\n\
            mpc.gen = [1 50 10 99 -99 1 100 1 100 0];\n\
            mpc.branch = [1 2 0.01 0.1 0.02 100 0 0 0 0 1 -30 30];\n\
            mpc.gencost = [2 0 0 3 0.01 20 0];\n";
        let (matpower, mut as_written) = read("two.m", case);
        gridoxide::matpower::take_from_source(&mut as_written).unwrap();
        assert_eq!(matpower.file, as_written);
        let sections = (matpower.file.costs.len(), matpower.file.angle_limits.len());
        assert_eq!(sections, (1, 1));
        assert!(matpower.file.source.is_none());
    }
}

/// A machine at 220 kV and a transformer to 110 kV with a third winding, and nothing else.
const FAULTS_RAW: &str = "0, 100.0, 33, 0, 0, 50.0
FAULTS

1,'ONE',220,3,1,1,1,1.0,0
2,'TWO',110,1,1,1,1,1.0,0
3,'THREE',10,1,1,1,1,1.0,0
0 / BUS
0 / LOAD
0 / SHUNT
1,'1',0,0,99,-99,1.0,0,100,0.01,0.2,0,0,1,1,100,100,0
0 / GENERATOR
0 / BRANCH
1,2,3,'1',1,1,1
0,0.1,100,0,0.1,100,0,0.1,100
1
1
1
0 / TRANSFORMER
Q
";

/// The sequence data beside a file are read with it, and a fault to ground has the current that they
/// give: `3 / (2 + Z0 / Z1)` of the three-phase one.
#[test]
fn a_fault_to_ground_has_the_current_of_the_sequence_data() {
    use gridoxide::model::IecNetwork;
    use gridoxide::shortcircuit::{FaultType, VoltageScaling};

    let ratio = |name: &str, seq: &str, bus: &str| {
        let dir = fresh(&format!("load-converted-seq-{name}"));
        let path = dir.join("faults.raw");
        std::fs::write(&path, FAULTS_RAW).unwrap();
        std::fs::write(dir.join("faults.seq"), seq).unwrap();
        let model = gridoxide::load::model(&[path], &ReadOptions::default()).unwrap();
        let said = |n: &gridoxide::model::Note| n.text.contains("faults.seq");
        assert!(model.notes.iter().any(said));
        let node = model
            .nodes
            .iter()
            .find(|(_, n)| n.name.as_deref() == Some(bus));
        let (node, _) = node.unwrap_or_else(|| panic!("no node {bus}"));
        let network = IecNetwork::new(&model, VoltageScaling::Maximum).unwrap();
        let current = |kind| {
            let currents = network.currents(&model, kind).unwrap();
            *currents.get(node).unwrap()
        };
        current(FaultType::SinglePhaseToGround) / current(FaultType::ThreePhase)
    };
    // The machine's zero sequence alone, a quarter of the positive one: the transformer is open.
    let machine = "0 / IC\n1,'1',0.01,0.2,,,0.01,0.2,0.0025,0.05\n0\n0\n0\n0\n";
    let open = format!("{machine}1,2,3,'1',1,1,4,0,0,0,0.1,0,0,0,0.1,0,0,0,0.1\n0\n");
    let found = ratio("machine", &open, "ONE");
    assert!((found - 3.0 / 2.25).abs() < 1e-6, "{found}");

    // Only the transformer has a way to ground, through its delta. That and the faulted winding are
    // without an impedance in the star, which is as good as earthed.
    let machine = machine.replace("0.0025,0.05", "0,999");
    let through = format!("{machine}1,2,3,'1',1,1,2,0,0,0,0.1,0,0,0,0,0,0,0,0\n0\n");
    let found = ratio("delta", &through, "TWO");
    assert!((found - 1.5).abs() < 1e-3, "{found}");
}

/// The dynamic data beside a file are read with it, and are what the reader of `.dyr` files makes of
/// them with the machine's base and resistance from the power flow data.
#[cfg(feature = "dynamics")]
#[test]
fn dynamic_data_are_those_of_the_dyr_reader() {
    use gridoxide::dynamics::dyr::{self, MachineData};
    use gridoxide::model::dynamics::GeneratorDynamics;
    use std::collections::HashMap;

    const DYR: &str = "1 'GENROU' 1 8 0.03 0.4 0.05 5 1 1.8 1.7 0.3 0.55 0.22 0.15 0 0 /
        1 'SEXS' 1 0.1 1 200 0.05 -4 5 /
        1 'TGOV1' 1 0.05 0.5 1.1 0.1 1 5 0.2 /";
    let dir = fresh("load-converted-dyr");
    let path = dir.join("faults.raw");
    std::fs::write(&path, FAULTS_RAW).unwrap();
    std::fs::write(dir.join("faults.dyr"), DYR).unwrap();
    let read = model(&[path], &ReadOptions::default()).unwrap();
    let units: Vec<_> = (read.generators.iter())
        .filter_map(|(_, g)| match &g.dynamics {
            Some(GeneratorDynamics::SynchronousMachine(unit)) => Some(unit),
            _ => None,
        })
        .collect();
    let [unit] = units[..] else {
        panic!("{units:?}");
    };

    let key = (1, "1".to_string());
    let data = MachineData {
        mbase: 100.0,
        ra: 0.01,
    };
    let (own, _) = dyr::to_units(
        &dyr::parse(DYR).unwrap(),
        &HashMap::from([(1, 0)]),
        &HashMap::from([(key, (data, 0.2))]),
    )
    .unwrap();
    assert_eq!(unit.machine, own[0].machine);
    assert_eq!(unit.avr, own[0].avr);
    assert_eq!(unit.gov, own[0].gov);
}
