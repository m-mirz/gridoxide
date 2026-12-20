//! A network read from any of the importers, and an AC power flow over it.
//!
//! What `gridox solve` and the `gridmcp` MCP server share: the format is
//! told from the path ([`detect`]), the file read into one shape
//! ([`load`]) whichever importer produced it, and solved with the outer loops
//! the settings ask for ([`Network::solve`]).

use std::path::Path;

use crate::network::{build_ybus, stamp_shunts, without_supply};
use crate::outerloop::AreaDefinition;
use crate::types::{Bus, Line, RegulatingMachine, TapChanger, Transformer};
use crate::{PowerFlowOptions, PowerFlowReport, RemoteControlData, TapData};

/// The file formats [`load`] reads, each behind its importer's feature.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Cgmes,
    Ucte,
    Iidm,
    Matpower,
}

impl Format {
    pub fn name(self) -> &'static str {
        match self {
            Format::Cgmes => "CGMES",
            Format::Ucte => "UCTE-DEF",
            Format::Iidm => "IIDM",
            Format::Matpower => "MATPOWER",
        }
    }
}

/// The format `path` is in, as [`load`] would read it: by extension, and a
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
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "m" if cfg!(feature = "matpower") => Some(Format::Matpower),
        "uct" | "ucte" if cfg!(feature = "ucte") => Some(Format::Ucte),
        "xiidm" if cfg!(feature = "iidm") => Some(Format::Iidm),
        _ => None,
    }
}

/// A network loaded for a solve, whichever importer produced it.
///
/// Deliberately not `SecurityNetwork`: that one is gated behind the `rao`
/// feature and carries CRAC-shaped fields (countries, initially-open branches)
/// a power flow has no use for, and it cannot load CGMES — which is the only
/// format whose fixtures declare tap controls.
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
    pub regulation: Vec<crate::outerloop::TapRegulation>,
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
    /// [`branch_params`](crate::branch_flow::branch_params) uses): what to call
    /// it. The file's own id — CGMES the equipment's name, else its mRID.
    /// MATPOWER has none, so there it is `from-to` in bus numbers, with `#k`
    /// on the k-th parallel branch.
    pub branch_labels: Vec<String>,
    /// Per branch: the file's own identifier, as [`bus_ids`](Self::bus_ids) is
    /// per bus.
    pub branch_ids: Vec<String>,
    pub notes: Vec<String>,
    pub s_base_va: f64,
    /// The regulating machines the document declared, where it declares any.
    /// Empty for UCTE-DEF and IIDM, whose importers give no reactive capability
    /// per machine: `--dispatch` then has nothing to attribute.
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
            max_outer: 40,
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
            .then(|| crate::outerloop::SlackDistribution::uniform(&self.buses));
        let area_definition = match &self.area_definition {
            _ if !settings.area_interchange => None,
            Some(areas) => Some(AreaDefinition {
                max_outer_iter: settings.max_outer,
                ..areas.clone()
            }),
            None => {
                return Err(
                    "--area-interchange needs an area assignment, and this network states none. \
                     CGMES supplies one through ControlArea/TieFlow and UCTE through its ##Z \
                     country codes"
                        .to_string(),
                );
            }
        };
        let mut ybus = build_ybus(self.buses.len(), &self.lines, &self.transformers);
        stamp_shunts(&mut ybus, &self.shunts);
        let mut start = self.buses.clone();
        without_supply(&mut start, &ybus.finish());
        Ok(crate::run_power_flow_with_remote(
            start,
            &self.lines,
            &self.transformers,
            &self.shunts,
            TapData {
                changers: &self.tap_changers,
                regulation: &self.regulation,
            },
            RemoteControlData {
                machines: &self.machines,
            },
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
#[cfg(any(feature = "cgmes", feature = "matpower"))]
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
#[cfg(any(feature = "cgmes", feature = "matpower"))]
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

/// Areas of a format whose importer makes no [`Model`](crate::model::Model) yet. They move by their
/// buses' generation, whichever type those are: a net position is met by redispatch, and a
/// generator at a fixed output, a `PQ` bus here, is exactly the machine an operator redispatches.
#[cfg(any(feature = "ucte", feature = "iidm"))]
fn areas(
    buses: &[Bus],
    of_bus: Vec<Option<usize>>,
    names: &[String],
    targets: Vec<f64>,
) -> Option<AreaDefinition> {
    if names.is_empty() {
        return None;
    }
    let mut areas = AreaDefinition::by_generation(buses, of_bus, names.len());
    if !targets.is_empty() {
        areas.targets = targets;
    }
    Some(areas)
}

/// Reads the network at `path`: a `.m`, `.uct`, `.xiidm`, or a directory of
/// CGMES profiles (or one of them, standing for its directory).
pub fn load(path: &str) -> Result<Network, String> {
    // Only the extension-dispatched importers look at it; a cgmes-only
    // build reaches the directory branch without ever asking.
    #[cfg(any(feature = "ucte", feature = "iidm", feature = "matpower"))]
    let lower = path.to_ascii_lowercase();

    #[cfg(feature = "matpower")]
    if lower.ends_with(".m") {
        return network(
            &model(&[path.into()], &Default::default())?,
            Format::Matpower,
        );
    }

    #[cfg(feature = "ucte")]
    if lower.ends_with(".uct") || lower.ends_with(".ucte") {
        let n = crate::ucte::read(path).map_err(|e| e.to_string())?;
        // As the file switches it: branches out of operation open, closed
        // couplers' nodes one bus. A bus several nodes make up is labelled by
        // all of them and identified by its first.
        let m = n.merged();
        let (of_bus, area_names) = n.country_areas();
        // UCTE states no scheduled net position anywhere; `##Z<cc>` gives the membership and
        // nothing else.
        let area_definition = areas(&m.buses, m.first(&of_bus), &area_names, Vec::new());
        let labels: Vec<String> = m
            .members
            .iter()
            .map(|nodes| {
                nodes
                    .iter()
                    .map(|&i| n.node_codes[i].trim_end())
                    .collect::<Vec<_>>()
                    .join("+")
            })
            .collect();
        let mut regulation = n.regulation;
        for r in &mut regulation {
            r.controlled_bus = m.bus_of[r.controlled_bus];
        }
        let shunts = m.shunts(&n.shunts);
        let bus_ids = m.first(&n.node_codes);
        return Ok(Network {
            nominal_v: m.buses.iter().map(|b| b.u_rated).collect(),
            buses: m.buses,
            lines: m.lines,
            transformers: m.transformers,
            shunts,
            tap_tables: n.tap_changers.iter().flatten().count(),
            tap_changers: n.tap_changers,
            regulation,
            areas: area_names,
            areas_scheduled: false,
            area_definition,
            bus_ids,
            labels,
            branch_labels: n.branch_ids.clone(),
            branch_ids: n.branch_ids,
            format: Format::Ucte,
            notes: n.notes,
            s_base_va: n.base_mva * 1e6,
            // UCTE-DEF and IIDM state no per-machine reactive capability, so
            // there is nothing to attribute and `--dispatch` says so rather
            // than printing an empty table.
            machines: Vec::new(),
            nonregulating_q: Vec::new(),
        });
    }

    #[cfg(feature = "iidm")]
    if lower.ends_with(".xiidm") {
        let n = crate::iidm::read(path).map_err(|e| e.to_string())?;
        let mut notes = n.notes.clone();
        if n.areas.report.areas > 0 || n.areas.report.other_types > 0 {
            let r = &n.areas.report;
            notes.push(format!(
                "{} control area(s): {} of another areaType, {} without a schedule, \
                 {} unknown voltage level(s), {} contested bus(es), {} bus(es) in no area",
                r.areas,
                r.other_types,
                r.without_target.len(),
                r.unknown_voltage_levels,
                r.contested_buses,
                r.unassigned_buses
            ));
        }
        let names: Vec<String> = (n.areas.ids.iter())
            .map(|(id, name)| match name.trim() {
                "" => id.clone(),
                name => name.to_string(),
            })
            .collect();
        let of_bus = n.areas.of_bus.clone();
        return Ok(Network {
            area_definition: areas(&n.buses, of_bus, &names, n.areas.targets.clone()),
            areas_scheduled: !names.is_empty(),
            areas: names,
            nominal_v: n.buses.iter().map(|b| b.u_rated).collect(),
            buses: n.buses,
            lines: n.lines,
            transformers: n.transformers,
            shunts: n.shunts,
            tap_tables: n.tap_changers.iter().flatten().count(),
            tap_changers: n.tap_changers,
            regulation: n.regulation,
            bus_ids: n.bus_labels.clone(),
            labels: n.bus_labels,
            branch_labels: n.branch_ids.clone(),
            branch_ids: n.branch_ids,
            format: Format::Iidm,
            notes,
            s_base_va: n.base_mva * 1e6,
            // See the UCTE branch above.
            machines: Vec::new(),
            nonregulating_q: Vec::new(),
        });
    }

    #[cfg(feature = "cgmes")]
    {
        // A directory of profiles, or one profile file whose siblings are the
        // rest of the set — which is how every conformity configuration is
        // laid out, and how a user actually has them on disk.
        let dir = std::path::Path::new(path);
        let dir = if dir.is_dir() {
            dir.to_path_buf()
        } else {
            dir.parent().unwrap_or(dir).to_path_buf()
        };
        let files = profiles(&dir)?;
        let model = cgmes(
            &files,
            &ReadOptions {
                buses: Buses::Reported,
                ..Default::default()
            },
        )?;
        let files = files.len();
        let mut network = network(&model, Format::Cgmes)?;
        let taps = (model
            .transformers
            .iter()
            .filter_map(|(_, t)| t.tap.as_ref()))
        .chain(model.transformers3.iter().flat_map(|(_, t)| &t.taps));
        let (enabled, disabled): (Vec<bool>, Vec<bool>) = taps
            .filter_map(|tap| tap.control.as_ref().map(|c| c.enabled()))
            .partition(|enabled| *enabled);
        let mut notes = vec![format!(
            "{files} CGMES profile file(s); tap controls: {} read, {} disabled",
            enabled.len(),
            disabled.len()
        )];
        if !model.areas.is_empty() {
            notes.push(format!(
                "{} control area(s), {} node(s) in none",
                model.areas.len(),
                model.nodes.iter().filter(|(_, n)| n.area.is_none()).count()
            ));
        }
        network.notes.splice(0..0, notes);
        return Ok(network);
    }

    #[allow(unreachable_code)]
    Err(format!(
        "cannot tell what `{path}` is; expected a .uct, .xiidm, .m, or a directory of CGMES profiles"
    ))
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
    use crate::cgmes::CgmesTopologyMode;
    let refs: Vec<&Path> = profiles.iter().map(|p| p.as_path()).collect();
    let ds = crate::cgmes::load_profiles(&refs).map_err(|e| e.to_string())?;
    let mode = match options.buses {
        Buses::Reported => reported_buses(&ds),
        Buses::Switches => CgmesTopologyMode::Auto,
    };
    let mut model = crate::cgmes::model::to_model(&ds, mode).map_err(|e| e.to_string())?;
    let mut dirs: Vec<&Path> = refs.iter().filter_map(|p| p.parent()).collect();
    dirs.sort();
    dirs.dedup();
    let mut beside = match dirs[..] {
        [dir] => gridox_file(dir)?,
        _ => None,
    };
    if let Some(path) = &options.measurements {
        // They replace those of the file beside the profiles.
        if let Some(file) = &mut beside {
            file.measurements = Default::default();
        }
        let (file, fit) = crate::cgmes::gridox::fit(&measurements(path)?, &ds);
        if fit.same_model == Some(false) {
            let path = path.display();
            (model.notes).push(format!("{path} was made for another model than this one"));
        }
        crate::cgmes::measurements::add_measurements(&mut model, &ds, &file.measurements)
            .map_err(|e| format!("{}: {e}", path.display()))?;
    }
    if let Some(file) = beside {
        crate::cgmes::model::add_gridox(&mut model, &ds, &file);
    }
    Ok(model)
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
    /// For CGMES.
    pub buses: Buses,
    /// A file of measurements for a CGMES model or a MATPOWER case: see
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

/// Reads a grid into a [`Model`](crate::model::Model): a MATPOWER case (`.m`), a power-grid-model
/// input document (`.json`), or CGMES profiles, as a directory of them or file by file, with the
/// costs, angle limits and measurements of the `.gridox.json` file beside them.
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
                &"a model is read from a MATPOWER case (.m), a power-grid-model input (.json) or \
                  CGMES profiles, a directory or a list of them",
            ));
        }
    };
    model.name = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    Ok(model)
}
