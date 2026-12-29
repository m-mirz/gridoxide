//! A network read from any of the importers, and an AC power flow over it.
//!
//! What `gridox solve` and the `gridmcp` MCP server share: the format is
//! told from the path ([`detect`]), the file read into one shape
//! ([`load`]) whichever importer produced it, and solved with the outer loops
//! the settings ask for ([`Network::solve`]).

use std::path::Path;

use crate::model::{Kind, Note};
use crate::network::without_supply;
use crate::network::{Bus, Line, RegulatingMachine, TapChanger, Transformer};
use crate::powerflow::outerloop::AreaDefinition;
use crate::powerflow::{NetworkView, PowerFlowOptions, PowerFlowReport, run_power_flow};

/// The file formats [`load`] reads, each behind its importer's feature.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Cgmes,
    Ucte,
    Iidm,
    Matpower,
    /// Read by converting it to CGMES.
    Psse,
    /// Read by converting it to CGMES.
    Dgs,
    /// Read by converting it to CGMES.
    Pandapower,
}

impl Format {
    pub fn name(self) -> &'static str {
        match self {
            Format::Cgmes => "CGMES",
            Format::Ucte => "UCTE-DEF",
            Format::Iidm => "IIDM",
            Format::Matpower => "MATPOWER",
            Format::Psse => "PSS/E",
            Format::Dgs => "PowerFactory DGS",
            Format::Pandapower => "pandapower",
        }
    }
}

/// The format `path` is in, as [`load`] would read it: by extension (a
/// `.json` file, which can be pandapower's, by how it begins), and a
/// directory holding `.xml` files as a CGMES profile set. `None` for anything
/// else, and for a format this build has no importer for.
///
/// A single `.xml` file is not taken for CGMES here, though [`load`] reads
/// one as its directory's set: a directory has no other reading, a lone
/// `.xml` file has many.
pub fn detect(path: &Path) -> Option<Format> {
    if path.is_dir() {
        let has_xml = std::fs::read_dir(path).ok()?.flatten().any(|e| {
            let p = e.path();
            p.is_file() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("xml"))
        });
        return (cfg!(feature = "cgmes") && has_xml).then_some(Format::Cgmes);
    }
    of_file(path)
}

/// The format of a file by its extension, where it is not CGMES. A `.json` file is looked into: a
/// power-grid-model document has none of these formats.
fn of_file(path: &Path) -> Option<Format> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "m" if cfg!(feature = "matpower") => Some(Format::Matpower),
        "uct" | "ucte" if cfg!(feature = "ucte") => Some(Format::Ucte),
        "xiidm" if cfg!(feature = "iidm") => Some(Format::Iidm),
        "raw" | "rawx" if cfg!(feature = "import") => Some(Format::Psse),
        "dgs" if cfg!(feature = "import") => Some(Format::Dgs),
        #[cfg(feature = "import")]
        "json" if is_pandapower(path) => Some(Format::Pandapower),
        _ => None,
    }
}

/// Whether the `.json` file at `path` begins as pandapower's `to_json` writes it.
#[cfg(feature = "import")]
fn is_pandapower(path: &Path) -> bool {
    use std::io::Read;
    let mut start = Vec::new();
    let read = std::fs::File::open(path).and_then(|f| f.take(4096).read_to_end(&mut start));
    read.is_ok() && cimimport::Format::told("a.json", &start) == Some(cimimport::Format::Pandapower)
}

/// A network loaded for a balanced power flow, with the names to print.
pub struct Network {
    pub format: Format,
    pub buses: Vec<Bus>,
    /// Per bus: its nominal voltage, V. Not its [`Bus::u_rated`], the base of its per-unit values,
    /// where lines join levels like 380 and 400 kV.
    pub nominal_v: Vec<f64>,
    pub lines: Vec<Line>,
    pub transformers: Vec<Transformer>,
    pub shunts: Vec<crate::network::ShuntAdm>,
    pub tap_changers: Vec<Option<TapChanger>>,
    pub regulation: Vec<crate::powerflow::outerloop::TapRegulation>,
    /// What each area is called. Empty when the format says nothing about areas.
    pub areas: Vec<String>,
    /// Whether the file states what the areas are to export.
    pub areas_scheduled: bool,
    /// Who is in which area and moves to hold its export; `None` without areas.
    pub area_definition: Option<AreaDefinition>,
    /// How many transformer windings have a tap changer, whether or not it holds
    /// something.
    pub tap_tables: usize,
    /// Per bus: what to call it. The file's own name for it — MATPOWER bus
    /// number, UCTE node code, IIDM bus id, CGMES `TopologicalNode` name (its
    /// mRID where it has none).
    pub labels: Vec<String>,
    /// Per bus: the file's own identifier, where it differs from the label —
    /// the CGMES mRID, since names need not be unique. Otherwise the label.
    pub bus_ids: Vec<String>,
    /// Per branch, lines first and then transformers (the order
    /// [`branch_params`](crate::network::branch_flow::branch_params) uses): what to call
    /// it. The file's own id — CGMES the equipment's name, else its mRID.
    /// MATPOWER has none, so there it is `from-to` in bus numbers, with `#k`
    /// on the k-th parallel branch.
    pub branch_labels: Vec<String>,
    /// Per branch: the file's own identifier, as [`bus_ids`](Self::bus_ids) is
    /// per bus.
    pub branch_ids: Vec<String>,
    pub notes: Vec<Note>,
    pub s_base_va: f64,
    /// The regulating machines the document declared, where it declares any.
    pub machines: Vec<RegulatingMachine>,
    /// Per-bus reactive injection that is not a regulating machine's.
    pub nonregulating_q: Vec<f64>,
}

/// The outer loops and tolerances of a solve — `gridox solve`'s flags.
#[derive(Clone, Debug, PartialEq)]
pub struct SolveSettings {
    pub control_taps: bool,
    pub enforce_q_limits: bool,
    pub distribute_slack: bool,
    pub area_interchange: bool,
    pub control_remote_voltage: bool,
    pub tol: f64,
    pub max_iter: usize,
    pub max_outer: usize,
    pub max_tap_shift: i32,
}

impl Default for SolveSettings {
    fn default() -> Self {
        Self {
            control_taps: false,
            enforce_q_limits: false,
            distribute_slack: false,
            area_interchange: false,
            control_remote_voltage: false,
            tol: 1e-8,
            max_iter: 30,
            max_outer: 200,
            max_tap_shift: 3,
        }
    }
}

impl SolveSettings {
    /// Settings no network can honour.
    pub fn check(&self) -> Result<(), String> {
        if self.distribute_slack && self.area_interchange {
            return Err(
                "--distribute-slack and --area-interchange cannot both be given: area \
                        interchange subsumes distributed slack (one area with a zero target *is* \
                        distributed slack)"
                    .to_string(),
            );
        }
        Ok(())
    }
}

impl Network {
    /// The voltage a power flow found at a bus, as a share of the bus's nominal one.
    pub fn of_nominal(&self, bus: &Bus) -> f64 {
        match self.nominal_v[bus.idx] {
            nominal if nominal > 0.0 => bus.voltage_mag * (bus.u_rated / nominal),
            _ => bus.voltage_mag,
        }
    }

    /// An AC power flow with the outer loops `settings` ask for. An error only
    /// for settings the network cannot honour; a solve that does not converge
    /// is a report saying so.
    pub fn solve(&self, settings: &SolveSettings) -> Result<PowerFlowReport, String> {
        settings.check()?;
        let distribution = settings
            .distribute_slack
            .then(|| crate::powerflow::outerloop::SlackDistribution::uniform(&self.buses));
        let area_definition = match &self.area_definition {
            _ if !settings.area_interchange => None,
            Some(areas) => Some(AreaDefinition {
                max_outer_iter: settings.max_outer,
                ..areas.clone()
            }),
            None => {
                return Err(
                    "--area-interchange needs control areas, and this network states none".into(),
                );
            }
        };
        let network = NetworkView {
            lines: &self.lines,
            transformers: &self.transformers,
            shunts: &self.shunts,
            changers: &self.tap_changers,
            regulation: &self.regulation,
            machines: &self.machines,
        };
        let mut start = self.buses.clone();
        without_supply(&mut start, &network.ybus(self.buses.len()));
        Ok(run_power_flow(
            start,
            network,
            PowerFlowOptions {
                control_taps: settings.control_taps,
                control_remote_voltage: settings.control_remote_voltage,
                enforce_q_limits: settings.enforce_q_limits,
                distribute_slack: distribution,
                area_interchange: area_definition,
                tap_max_shift: settings.max_tap_shift,
                max_outer_iter: settings.max_outer,
                tol: settings.tol,
                max_iter: settings.max_iter,
                ..Default::default()
            },
        ))
    }
}

/// The network of a balanced analysis of `model`, with the names to print.
fn network(model: &crate::model::Model, format: Format) -> Result<Network, String> {
    let balanced = model.balanced().map_err(|e| e.to_string())?;
    let n = balanced.buses.len();

    let label = |id: &str, name: &Option<String>| match format {
        // Its buses are numbers.
        Format::Matpower => id.trim_start_matches("bus ").to_string(),
        _ => name.clone().unwrap_or_else(|| id.to_string()),
    };
    let mut nominal_v: Vec<f64> = balanced.buses.iter().map(|b| b.u_rated).collect();
    let (mut bus_ids, mut labels) = (vec![String::new(); n], vec![String::new(); n]);
    for ((id, node), at) in model.nodes.iter().zip(&balanced.topology.bus_of_node) {
        if let Some(at) = at.filter(|&at| bus_ids[at].is_empty()) {
            bus_ids[at] = id.to_string();
            labels[at] = label(id, &node.name);
            nominal_v[at] = node.kv * 1e3;
        }
    }
    let (mut branch_ids, mut branch_labels) = (Vec::new(), Vec::new());
    for (k, (id, winding)) in balanced.branch_ids(model).into_iter().enumerate() {
        let name = (model.lines.get(id).map(|l| &l.name))
            .or(model.transformers.get(id).map(|t| &t.name))
            .or(model.transformers3.get(id).map(|t| &t.name))
            .or(model.external_grids.get(id).map(|g| &g.name));
        let name = label(id, name.unwrap_or(&None));
        // The buses that are no node of the file: a star point, and the voltage behind an
        // external grid's impedance.
        let inner = match winding {
            Some(_) => Some((balanced.transformers[k - balanced.lines.len()].from, "star")),
            None if model.external_grids.contains(id) => Some((balanced.lines[k].from, "source")),
            None => None,
        };
        if let Some((bus, what)) = inner {
            bus_ids[bus] = format!("{id} {what}");
            labels[bus] = format!("{name} {what}");
        }
        branch_ids.push(id.to_string());
        branch_labels.push(match winding {
            Some(winding) => format!("{name} winding {}", winding + 1),
            None => name,
        });
    }
    if format == Format::Matpower {
        // Its branches have no names either, and their row says little.
        branch_labels = from_to(&balanced.lines, &balanced.transformers, &labels);
    }

    let scheduled = model.areas.iter().any(|(_, a)| a.export.is_some());
    let area_definition = match scheduled {
        true => Some(model.area_interchange().map_err(|e| e.to_string())?),
        false => None,
    };
    let tap_tables = model
        .transformers
        .iter()
        .filter(|(_, t)| t.tap.is_some())
        .count()
        + (model.transformers3.iter().map(|(_, t)| t.taps.len())).sum::<usize>();
    Ok(Network {
        format,
        nominal_v,
        buses: balanced.buses.clone(),
        lines: balanced.lines.clone(),
        transformers: balanced.transformers.clone(),
        shunts: balanced.shunts.clone(),
        tap_changers: balanced.changers.clone(),
        regulation: balanced.regulation.clone(),
        areas: model
            .areas
            .iter()
            .map(|(id, a)| label(id, &a.name))
            .collect(),
        areas_scheduled: scheduled,
        area_definition,
        tap_tables,
        labels,
        bus_ids,
        branch_labels,
        branch_ids,
        notes: [&*model.notes, &*balanced.notes].concat(),
        s_base_va: model.base_mva * 1e6,
        machines: balanced.machines.clone(),
        nonregulating_q: balanced.nonregulating_q(),
    })
}

/// `from-to` by the labels of its buses per branch, `#k` on the k-th parallel one.
fn from_to(lines: &[Line], transformers: &[Transformer], labels: &[String]) -> Vec<String> {
    let mut seen = std::collections::HashMap::new();
    let ends =
        (lines.iter().map(|l| (l.from, l.to))).chain(transformers.iter().map(|t| (t.from, t.to)));
    ends.map(|(f, t)| {
        let base = format!("{}-{}", labels[f], labels[t]);
        let k = seen.entry(base.clone()).or_insert(0usize);
        *k += 1;
        if *k == 1 { base } else { format!("{base}#{k}") }
    })
    .collect()
}

/// Reads the network at `path` into a [`Model`](crate::model::Model): a `.m`, `.uct`, `.xiidm`,
/// `.raw`, `.rawx`, `.dgs` or pandapower's `.json` file, or a directory of CGMES profiles (or one of
/// them, standing for its directory), by the buses other programs report.
pub fn open(path: &str) -> Result<(crate::model::Model, Format), String> {
    let path = Path::new(path);
    let format = match of_file(path) {
        Some(format) => format,
        None if cfg!(feature = "cgmes") => Format::Cgmes,
        None => {
            return Err(format!(
                "cannot tell what `{}` is; expected a .uct, .xiidm, .m, .raw, .rawx, .dgs, \
                 pandapower's .json, or a directory of CGMES profiles",
                path.display()
            ));
        }
    };
    let path = match format {
        Format::Cgmes if !path.is_dir() => path.parent().unwrap_or(path),
        _ => path,
    };
    let options = ReadOptions {
        buses: Buses::Reported,
        ..Default::default()
    };
    Ok((model(&[path.into()], &options)?, format))
}

/// Reads the network at `path`, as [`open`] does, for a balanced power flow.
pub fn load(path: &str) -> Result<Network, String> {
    let (mut model, format) = open(path)?;
    // A file that states no exchange at all leaves its areas to serve their own load, as far as it
    // says. Where only some of them state one, the others are free.
    let unstated = model.areas.iter().all(|(_, area)| area.export.is_none());
    if unstated {
        for id in model.areas.ids().to_vec() {
            model.areas.get_mut(&id).expect("its own id").export = Some(0.0);
        }
    }
    let mut network = network(&model, format)?;
    let taps = (model.transformers.iter())
        .filter_map(|(_, t)| t.tap.as_ref())
        .chain(model.transformers3.iter().flat_map(|(_, t)| &t.taps));
    let (enabled, disabled): (Vec<bool>, Vec<bool>) = taps
        .filter_map(|tap| tap.control.as_ref().map(|c| c.enabled()))
        .partition(|enabled| *enabled);
    let mut notes = Vec::new();
    if !enabled.is_empty() || !disabled.is_empty() {
        notes.push(Note::about(
            Kind::Counted,
            format!(
                "tap controls: {} read, {} disabled",
                enabled.len(),
                disabled.len()
            ),
        ));
    }
    if !model.areas.is_empty() {
        notes.push(Note::about(
            Kind::Counted,
            format!(
                "{} control area(s), {} node(s) in none{}",
                model.areas.len(),
                model.nodes.iter().filter(|(_, n)| n.area.is_none()).count(),
                match unstated {
                    true => "; no agreed export is stated, which is taken as 0 MW",
                    false => "",
                }
            ),
        ));
    }
    network.notes.splice(0..0, notes);
    Ok(network)
}

/// Makes `node` the angle reference, for a format that does not say who holds its voltage. Where no
/// generator at its bus holds it, one there is given the nominal voltage to hold, and where there is
/// none, an external grid is put there.
#[cfg(any(feature = "ucte", feature = "iidm"))]
pub(crate) fn hold_reference(model: &mut crate::model::Model, node: &str) {
    use crate::model::{ExternalGrid, Topology};
    let Some(kv) = model.nodes.get(node).map(|n| n.kv) else {
        return;
    };
    // A model that has no topology says why in every analysis.
    let Ok(topology) = Topology::new(model) else {
        return;
    };
    let bus = |node: &str| (model.nodes.position(node)).and_then(|at| topology.bus_of_node[at]);
    let here = bus(node);
    let at_bus = (model.generators.iter()).filter(|(_, g)| g.in_service && bus(&g.node) == here);
    let generators: Vec<(String, bool, f64)> = at_bus
        .map(|(id, g)| (id.to_string(), g.voltage.is_some(), g.p.total()))
        .collect();
    let holds = generators.iter().any(|(_, holds, _)| *holds);
    match generators.iter().max_by(|a, b| a.2.total_cmp(&b.2)) {
        Some((id, ..)) => {
            model.nodes.get_mut(node).expect("found above").reference = Some(0.0);
            if !holds {
                let g = model.generators.get_mut(id).expect("found above");
                g.voltage = Some(kv);
                model.notes.push(Note::on(
                    Kind::ReferenceVoltage,
                    id.clone(),
                    format!(
                        "generator \"{id}\" is at the angle reference and holds no voltage: it is \
                         given {kv} kV"
                    ),
                ));
            }
        }
        None => {
            (model.external_grids)
                .insert(format!("{node} reference"), ExternalGrid::ideal(node, kv));
            model.notes.push(Note::on(
                Kind::ReferenceVoltage,
                node.to_string(),
                format!(
                    "there is no generator at the angle reference: an external grid holds {kv} kV \
                     there"
                ),
            ));
        }
    }
}

/// The CGMES profile files of a directory, in the order of their names.
#[cfg(feature = "cgmes")]
fn profiles(dir: &Path) -> Result<Vec<std::path::PathBuf>, String> {
    let mut profiles: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("reading {}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "xml"))
        .collect();
    profiles.sort();
    if profiles.is_empty() {
        return Err(format!("no CGMES profile .xml files in {}", dir.display()));
    }
    Ok(profiles)
}

/// The buses other programs report: the TP's `TopologicalNode`s where there are any.
#[cfg(feature = "cgmes")]
pub fn reported_buses(ds: &crate::cgmes::CimDataset) -> crate::cgmes::CgmesTopologyMode {
    use crate::cgmes::CgmesTopologyMode;
    match (ds.by_type.get("TopologicalNode")).is_some_and(|nodes| !nodes.is_empty()) {
        true => CgmesTopologyMode::BusBranchFromTp,
        false => CgmesTopologyMode::Auto,
    }
}

/// The model of a set of CGMES profiles, with the costs and angle limits of the `.gridox.json` file
/// beside them.
#[cfg(feature = "cgmes")]
fn cgmes(
    profiles: &[std::path::PathBuf],
    options: &ReadOptions,
) -> Result<crate::model::Model, String> {
    let refs: Vec<&Path> = profiles.iter().map(|p| p.as_path()).collect();
    let ds = crate::cgmes::load_profiles(&refs).map_err(|e| e.to_string())?;
    let mut dirs: Vec<&Path> = refs.iter().filter_map(|p| p.parent()).collect();
    dirs.sort();
    dirs.dedup();
    let mut beside = match dirs[..] {
        [dir] => gridox_file(dir)?,
        _ => None,
    };
    if let (Some(file), Some(_)) = (&mut beside, &options.measurements) {
        // Those of the options replace them.
        file.measurements = Default::default();
    }
    let mut model = of_dataset(&ds, options)?;
    if let Some(file) = beside {
        crate::cgmes::model::add_gridox(&mut model, &ds, &file);
    }
    Ok(model)
}

/// The model of `ds`, with the measurements `options` name.
#[cfg(feature = "cgmes")]
fn of_dataset(
    ds: &crate::cgmes::CimDataset,
    options: &ReadOptions,
) -> Result<crate::model::Model, String> {
    let mode = match options.buses {
        Buses::Reported => reported_buses(ds),
        Buses::Switches => crate::cgmes::CgmesTopologyMode::Auto,
    };
    let mut model = crate::cgmes::model::to_model(ds, mode).map_err(|e| e.to_string())?;
    if let Some(path) = &options.measurements {
        let (file, fit) = crate::cgmes::gridox::fit(&measurements(path)?, ds);
        if fit.same_model == Some(false) {
            let path = path.display();
            (model.notes).push(Note::about(
                Kind::OtherModel,
                format!("{path} was made for another model than this one"),
            ));
        }
        crate::cgmes::measurements::add_measurements(&mut model, ds, &file.measurements)
            .map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(model)
}

/// A file of another format as a CGMES model in memory.
#[cfg(feature = "import")]
pub struct Converted {
    /// The model's objects. Their mRIDs are those `gridox import` gives.
    pub ds: crate::cgmes::CimDataset,
    /// What CGMES cannot hold, as `gridox import` writes it beside the profiles.
    pub file: crate::gridox_file::GridoxFile,
    /// What the conversion decided or left out.
    pub notes: Vec<Note>,
}

/// The files beside the one at `path` that add to it, with their contents: the sequence data (`.seq`)
/// and the dynamic data (`.dyr`) of a PSS/E case, by the same name.
#[cfg(feature = "import")]
pub fn beside(path: &Path) -> Result<Vec<(String, Vec<u8>)>, String> {
    let names = cimimport::beside(&path.to_string_lossy(), |name| Path::new(name).is_file());
    let read = |name: String| match std::fs::read(&name) {
        Ok(bytes) => Ok((name, bytes)),
        Err(e) => Err(format!("{name}: {e}")),
    };
    names.into_iter().map(read).collect()
}

/// Converts the PSS/E (`.raw`, `.rawx`), PowerFactory (`.dgs`), pandapower (`.json`), MATPOWER (`.m`)
/// or UCTE-DEF (`.uct`) file at `path` to a CGMES model, without writing one, with what is [`beside`] it.
#[cfg(feature = "import")]
pub fn converted(path: &Path) -> Result<Converted, String> {
    let of_path = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let bytes = std::fs::read(path).map_err(|e| of_path(&e))?;
    let added = beside(path)?;
    let added: Vec<_> = added.iter().map(|(n, b)| (n.as_str(), &b[..])).collect();
    let name = path.to_string_lossy();
    let read = cimimport::read_with(&name, &bytes, &added, &Default::default())
        .map_err(|e| of_path(&e))?;
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let (file, unread) =
        crate::gridox_file::GridoxFile::of_conversion(read.models, read.source, &name);
    let notes = read.notes.into_iter();
    let mut notes: Vec<Note> = notes
        .map(|text| Note::about(Kind::Conversion, text))
        .collect();
    if let Some(why) = unread {
        notes.push(Note::about(
            Kind::CostsNotRead,
            format!("the costs are not read: {why}"),
        ));
    }
    Ok(Converted {
        ds: read.ds,
        file,
        notes,
    })
}

/// What a file of measurements has: a `.gridox.json` file, or the list alone.
#[cfg(any(feature = "cgmes", feature = "matpower"))]
pub fn measurements(path: &Path) -> Result<crate::gridox_file::GridoxFile, String> {
    use crate::gridox_file::GridoxFile;
    let of_path = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let text = std::fs::read_to_string(path).map_err(|e| of_path(&e))?;
    if serde_json::from_str(&text).is_ok_and(|doc| GridoxFile::is_one(&doc)) {
        return GridoxFile::parse(&text).map_err(|e| of_path(&e));
    }
    Ok(GridoxFile {
        measurements: crate::measurement_file::parse_file(&text).map_err(|e| of_path(&e))?,
        ..Default::default()
    })
}

/// The `.gridox.json` file in a directory, if there is one.
#[cfg(feature = "cgmes")]
fn gridox_file(dir: &Path) -> Result<Option<crate::gridox_file::GridoxFile>, String> {
    use crate::gridox_file::{EXTENSION, GridoxFile};
    // A file named alone, without its directory, is in this one.
    let here = match dir.as_os_str().is_empty() {
        true => Path::new("."),
        false => dir,
    };
    let entries = std::fs::read_dir(here).map_err(|e| format!("reading {}: {e}", dir.display()))?;
    let found: Vec<_> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.to_string_lossy().ends_with(EXTENSION))
        .collect();
    let path = match found.as_slice() {
        [] => return Ok(None),
        [one] => one,
        _ => {
            return Err(format!(
                "{} {EXTENSION} files in {}: which one belongs to the model is not known",
                found.len(),
                dir.display()
            ));
        }
    };
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file = GridoxFile::parse(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Some(file))
}

/// What a CGMES model's nodes are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Buses {
    /// The EQ's `ConnectivityNode`s where it has them, joined by the switches as the SSH sets them:
    /// opening one changes the buses.
    #[default]
    Switches,
    /// The TP's `TopologicalNode`s where it has them, whatever the switches do. Those are the buses
    /// other programs report.
    Reported,
}

/// How [`model`] reads a file, where the file leaves it open.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadOptions {
    /// What a power-grid-model document's capacitances are taken at, Hz.
    pub frequency: f64,
    /// For CGMES, and what is converted to it.
    pub buses: Buses,
    /// A file of measurements for a CGMES model, a file converted to one, or a MATPOWER case: see
    /// [`measurement_file`](crate::measurement_file). A power-grid-model document has its own.
    pub measurements: Option<std::path::PathBuf>,
}

impl Default for ReadOptions {
    fn default() -> Self {
        Self {
            frequency: 50.0,
            buses: Buses::default(),
            measurements: None,
        }
    }
}

/// Reads a grid into a [`Model`](crate::model::Model): a MATPOWER case (`.m`), a UCTE-DEF (`.uct`) or
/// IIDM (`.xiidm`) file, PSS/E (`.raw`, `.rawx`) or PowerFactory (`.dgs`) data, a pandapower network or
/// a power-grid-model input document (both `.json`), or CGMES profiles, as a directory of them or file by file, with the costs,
/// angle limits and measurements of the `.gridox.json` file beside them.
pub fn model(
    paths: &[std::path::PathBuf],
    options: &ReadOptions,
) -> Result<crate::model::Model, String> {
    let [path, rest @ ..] = paths else {
        return Err("no file to read a model from".into());
    };
    let extension = |path: &Path| {
        let extension = path.extension().and_then(|e| e.to_str());
        extension.map(str::to_ascii_lowercase)
    };
    let read = || std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()));
    let of_path = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let mut model = match extension(path).as_deref() {
        #[cfg(feature = "cgmes")]
        _ if rest.is_empty() && path.is_dir() => {
            cgmes(&profiles(path)?, options).map_err(|e| of_path(&e))?
        }
        #[cfg(feature = "cgmes")]
        _ if (paths.iter()).all(|p| extension(p).as_deref() == Some("xml")) => {
            cgmes(paths, options)?
        }
        _ if !rest.is_empty() => {
            return Err("several files are one model only where all are CGMES profiles".into());
        }
        #[cfg(feature = "matpower")]
        Some("m") => {
            let mut model = crate::matpower::parse(&read()?)
                .and_then(|case| crate::matpower::to_model(&case))
                .map_err(|e| of_path(&e))?;
            if let Some(path) = &options.measurements {
                let of_path = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
                let file = measurements(path)?.measurements;
                if !file.readings.is_empty() {
                    return Err(of_path(
                        &"readings of an `analog`, which only a CGMES model has",
                    ));
                }
                crate::matpower::add_measurements(&mut model, &file.meters)
                    .map_err(|e| of_path(&e))?;
            }
            model
        }
        #[cfg(feature = "ucte")]
        Some("uct" | "ucte") => crate::ucte::read(path).map_err(|e| of_path(&e))?,
        #[cfg(feature = "iidm")]
        Some("xiidm") => crate::iidm::read(path).map_err(|e| of_path(&e))?,
        #[cfg(feature = "import")]
        _ if matches!(
            of_file(path),
            Some(Format::Psse | Format::Dgs | Format::Pandapower)
        ) =>
        {
            let Converted { ds, file, notes } = converted(path)?;
            let mut model = of_dataset(&ds, options).map_err(|e| of_path(&e))?;
            model.notes.splice(0..0, notes);
            crate::cgmes::model::add_gridox(&mut model, &ds, &file);
            model
        }
        Some("json") => {
            if options.measurements.is_some() {
                return Err(of_path(
                    &"a power-grid-model document has its own sensors, and takes no other \
                      measurements",
                ));
            }
            let input: crate::pgm::PgmInput = serde_json::from_str(&read()?)
                .map_err(|e| of_path(&format!("not a power-grid-model input: {e}")))?;
            crate::pgm::model::to_model(&input, options.frequency).map_err(|e| of_path(&e))?
        }
        _ => {
            return Err(of_path(
                &"a model is read from a MATPOWER case (.m), a UCTE-DEF (.uct) or IIDM (.xiidm) file, \
                  PSS/E (.raw, .rawx) or PowerFactory (.dgs) data, a pandapower network or a power-grid-model \
                  input (both .json) or CGMES profiles, a directory or a list of them",
            ));
        }
    };
    model.name = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    Ok(model)
}
