//! UCTE-DEF, the fixed-column text format the continental European TSOs exchanged network
//! snapshots in before CGMES, as a [`Model`].
//!
//! Read are `##C` (skipped), `##N` with its `##Z<country>` sub-headers, `##L`, `##T` and `##R`. Any
//! other block is skipped with a note.
//!
//! - **Ids**: a node's is its code, a line's, transformer's or coupler's is the 19 characters its
//!   record begins with, both nodes and an order code. What a node generates and draws are
//!   `<node>_generator` and `<node>_load`.
//! - **Generation is negative** in the file, and so are its limits, which swaps the lower one and
//!   the upper one.
//! - **The nominal voltage** is the class that character 7 of the node code stands for. The voltage
//!   in the record is the one a regulating node holds, commonly 400 kV at a 380 kV node.
//! - **A transformer's `from` is the file's second node.** The file has the impedance at the first
//!   and the tap changer at the second, and [`Transformer`] has them at `to` and `from`.
//! - **Busbar couplers** (status 2, and 7 for an open one) are switches.
//! - **Countries** are the `##Z` sub-headers, for a node's [`country`](Node::country) and as control
//!   areas. The file states no schedule for them.
//! - **The angle reference** is the node of type 3. Without one it is the largest generator,
//!   preferring one that holds a voltage.
//! - **Files are Latin-1**, and columns are counted in bytes, so that an accented character in a
//!   name does not shift what follows it.

use std::collections::HashMap;
use std::path::Path;

use num_complex::Complex;

use crate::model::{
    Area, Ends, Generator, Kind, Line, Load, Model, Node, Note, Switch, TapChanger, TapControl,
    TapStep, Transformer,
};

#[derive(Debug)]
pub enum UcteError {
    Io(std::io::Error),
    /// A record referred to a node that no `##N` record defines.
    UnknownNode {
        record: String,
        node: String,
    },
    /// A node code whose voltage-level character is not one of `0`–`9`.
    BadVoltageLevel {
        node: String,
        code: char,
    },
    /// A line too short to hold even the fields that are mandatory.
    TruncatedRecord {
        block: char,
        line: usize,
    },
    /// No node at all, so there is nothing to solve.
    NoNodes,
    /// Two records with one id.
    Twice {
        id: String,
    },
    /// A data record appeared before any `##` block header, so there is no way
    /// to know what it describes.
    DataOutsideBlock {
        line: usize,
    },
}

impl std::fmt::Display for UcteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            UcteError::Io(e) => write!(f, "reading UCTE file: {e}"),
            UcteError::UnknownNode { record, node } => {
                write!(f, "record `{record}` refers to undefined node `{node}`")
            }
            UcteError::BadVoltageLevel { node, code } => {
                write!(f, "node `{node}` has unknown voltage-level code `{code}`")
            }
            UcteError::TruncatedRecord { block, line } => {
                write!(f, "##{block} record on line {line} is too short")
            }
            UcteError::Twice { id } => write!(f, "`{id}` is defined twice"),
            UcteError::NoNodes => write!(f, "file defines no nodes"),
            UcteError::DataOutsideBlock { line } => {
                write!(f, "line {line} carries data before any `##` block header")
            }
        }
    }
}

impl std::error::Error for UcteError {}

impl From<std::io::Error> for UcteError {
    fn from(e: std::io::Error) -> Self {
        UcteError::Io(e)
    }
}

// ---------------------------------------------------------------------------
// Fixed-column record access
// ---------------------------------------------------------------------------

/// One physical line, sliced by byte position.
///
/// Every accessor tolerates a short record: UCTE writers routinely omit
/// trailing fields rather than padding them, so an out-of-range slice is
/// "absent", not an error.
struct Record<'a> {
    raw: &'a [u8],
}

impl<'a> Record<'a> {
    fn new(raw: &'a [u8]) -> Self {
        Self { raw }
    }

    fn slice(&self, from: usize, to: usize) -> &'a [u8] {
        let lo = from.min(self.raw.len());
        let hi = to.min(self.raw.len());
        if lo >= hi { &[] } else { &self.raw[lo..hi] }
    }

    /// Latin-1 decode, keeping every byte as one character so that column
    /// arithmetic stays byte arithmetic.
    fn text(&self, from: usize, to: usize) -> String {
        self.slice(from, to).iter().map(|&b| b as char).collect()
    }

    fn trimmed(&self, from: usize, to: usize) -> String {
        self.text(from, to).trim().to_string()
    }

    fn number(&self, from: usize, to: usize) -> Option<f64> {
        let s = self.trimmed(from, to);
        if s.is_empty() {
            None
        } else {
            s.parse::<f64>().ok()
        }
    }

    fn integer(&self, from: usize, to: usize) -> Option<i32> {
        let s = self.trimmed(from, to);
        if s.is_empty() {
            None
        } else {
            s.parse::<i32>().ok()
        }
    }

    fn char_at(&self, i: usize) -> Option<char> {
        self.raw.get(i).map(|&b| b as char)
    }

    fn digit_at(&self, i: usize) -> Option<i32> {
        self.char_at(i)
            .and_then(|c| c.to_digit(10))
            .map(|d| d as i32)
    }

    fn is_blank(&self) -> bool {
        self.raw.iter().all(|b| b.is_ascii_whitespace())
    }
}

/// Nominal voltage in kV for a UCTE voltage-level class character.
///
/// The ordinal ordering is the format's, not a sorted one — `8` and `9` were
/// appended when 330 kV and 500 kV networks joined.
fn voltage_level_kv(code: char) -> Option<f64> {
    Some(match code {
        '0' => 750.0,
        '1' => 380.0,
        '2' => 220.0,
        '3' => 150.0,
        '4' => 120.0,
        '5' => 110.0,
        '6' => 70.0,
        '7' => 27.0,
        '8' => 330.0,
        '9' => 500.0,
        _ => return None,
    })
}

// ---------------------------------------------------------------------------
// Raw records
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct RawNode {
    code: String,
    /// The ISO code from the `##Z<cc>` sub-header this node appeared under.
    country: Option<String>,
    type_code: i32,
    voltage_reference: Option<f64>,
    active_load: Option<f64>,
    reactive_load: Option<f64>,
    active_generation: Option<f64>,
    reactive_generation: Option<f64>,
    min_p: Option<f64>,
    max_p: Option<f64>,
    min_q: Option<f64>,
    max_q: Option<f64>,
}

impl RawNode {
    /// UCTE writes generation negative; this is the physically-signed value.
    fn generation_mw(&self) -> f64 {
        -self.active_generation.unwrap_or(0.0)
    }

    fn generation_mvar(&self) -> f64 {
        -self.reactive_generation.unwrap_or(0.0)
    }

    /// Whether there is a generator here: one that holds a voltage may well feed in nothing yet.
    fn generates(&self) -> bool {
        let stated = [
            self.active_generation,
            self.reactive_generation,
            self.min_p,
            self.max_p,
            self.min_q,
            self.max_q,
        ];
        self.regulates_voltage() || stated.iter().flatten().any(|v| *v != 0.0)
    }

    fn regulates_voltage(&self) -> bool {
        // 2 = P and U constant, 3 = U and θ constant.
        self.type_code == 2 || self.type_code == 3
    }
}

#[derive(Clone, Debug)]
struct RawBranch {
    id: String,
    node1: String,
    node2: String,
    status: i32,
    r: f64,
    x: f64,
    b: f64,
    current_limit: Option<f64>,
    /// Transformer-only fields.
    transformer: Option<RawTransformerFields>,
}

#[derive(Clone, Debug)]
struct RawTransformerFields {
    rated_v1: f64,
    rated_v2: f64,
    g: f64,
}

#[derive(Clone, Debug, Default)]
struct RawRegulation {
    /// `##R` columns 20–38: voltage (ratio) regulation.
    ratio: Option<RatioRegulation>,
    /// `##R` columns 39–68: angle (phase-shifter) regulation.
    angle: Option<AngleRegulation>,
}

#[derive(Clone, Copy, Debug)]
struct RatioRegulation {
    du_percent: f64,
    n: i32,
    position: i32,
    /// `##R` columns 33–38: the voltage this regulation holds, in kV.
    /// None of the 207 `##R` records in OpenRAO's files has it.
    target_kv: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
struct AngleRegulation {
    du_percent: f64,
    theta_deg: f64,
    n: i32,
    position: i32,
    symmetrical: bool,
    /// `##R` columns 58–63: the active power this regulation holds, in MW.
    /// None of OpenRAO's files has it either.
    target_mw: Option<f64>,
}

/// A branch is in service unless the file says otherwise. 7 is an open busbar
/// coupler, 8 a real element out of operation, 9 an equivalent one.
fn status_in_service(status: i32) -> bool {
    !matches!(status, 7 | 8 | 9)
}

/// Statuses 2 and 7 mark a busbar coupler — a switch, not a branch with
/// impedance.
fn status_is_coupler(status: i32) -> bool {
    matches!(status, 2 | 7)
}

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

pub fn read(path: impl AsRef<Path>) -> Result<Model, UcteError> {
    parse(&std::fs::read(path)?)
}

pub fn parse(bytes: &[u8]) -> Result<Model, UcteError> {
    let mut notes = Vec::new();
    let (nodes, branches, regulations) = parse_records(bytes, &mut notes)?;
    to_model(nodes, branches, regulations, notes)
}

/// Which block a physical line belongs to. `None` for a block this importer
/// skips wholesale.
#[derive(Clone, Copy, PartialEq)]
enum Block {
    /// Before the first `##` header. Distinct from `Skip`, which is a block we
    /// deliberately ignore: data here is malformed, not unsupported.
    None,
    Nodes,
    Lines,
    Transformers,
    Regulations,
    Skip,
}

fn parse_records(
    bytes: &[u8],
    notes: &mut Vec<Note>,
) -> Result<(Vec<RawNode>, Vec<RawBranch>, HashMap<String, RawRegulation>), UcteError> {
    let mut nodes = Vec::new();
    let mut branches = Vec::new();
    let mut regulations: HashMap<String, RawRegulation> = HashMap::new();
    let mut block = Block::None;
    // The country in force, from the most recent `##Z<cc>` sub-header.
    let mut country: Option<String> = None;
    let mut skipped: Vec<String> = Vec::new();

    for (n, raw) in bytes.split(|&b| b == b'\n').enumerate() {
        let raw = raw.strip_suffix(b"\r").unwrap_or(raw);
        let record = Record::new(raw);
        if raw.starts_with(b"##") {
            // Longest names first: `##TT` must not be read as `##T`.
            let tag = record.text(2, raw.len());
            let tag = tag.trim_end();
            block = if tag.starts_with("TT") {
                if !skipped.contains(&"TT".to_string()) {
                    skipped.push("TT".to_string());
                }
                Block::Skip
            } else if tag.starts_with('N') || tag.starts_with('Z') {
                // `##Z<cc>` is a country sub-header *inside* the node block. It
                // carries no record of its own, so both open the same block —
                // but the two letters after the `Z` say which country every
                // node until the next such header belongs to, and that is the
                // only place a UCTE file states it.
                if let Some(code) = tag.strip_prefix('Z') {
                    let code = code.trim();
                    country = (!code.is_empty()).then(|| code.to_string());
                }
                Block::Nodes
            } else if tag.starts_with('L') {
                Block::Lines
            } else if tag.starts_with('T') {
                Block::Transformers
            } else if tag.starts_with('R') {
                Block::Regulations
            } else if tag.starts_with('C') {
                Block::Skip
            } else {
                let name = tag.split_whitespace().next().unwrap_or("").to_string();
                if !name.is_empty() && !skipped.contains(&name) {
                    skipped.push(name);
                }
                Block::Skip
            };
            continue;
        }
        if record.is_blank() {
            continue;
        }
        match block {
            Block::Nodes => {
                let mut node = parse_node(&record, n + 1)?;
                node.country = country.clone();
                nodes.push(node);
            }
            Block::Lines => branches.push(parse_line(&record, n + 1)?),
            Block::Transformers => branches.push(parse_transformer(&record, n + 1)?),
            Block::Regulations => {
                let (id, reg) = parse_regulation(&record, n + 1)?;
                regulations.insert(id, reg);
            }
            Block::Skip => {}
            Block::None => return Err(UcteError::DataOutsideBlock { line: n + 1 }),
        }
    }

    for name in skipped {
        notes.push(Note::about(
            Kind::NotRead,
            format!("skipped unsupported `##{name}` block"),
        ));
    }
    if nodes.is_empty() {
        return Err(UcteError::NoNodes);
    }
    Ok((nodes, branches, regulations))
}

fn parse_node(record: &Record<'_>, line: usize) -> Result<RawNode, UcteError> {
    if record.raw.len() < 25 {
        return Err(UcteError::TruncatedRecord { block: 'N', line });
    }
    Ok(RawNode {
        // Filled in by the caller, which is the only place that knows which
        // `##Z<cc>` sub-header this record fell under.
        country: None,
        code: code(record, 0),
        type_code: record.digit_at(24).unwrap_or(0),
        voltage_reference: record.number(26, 32),
        active_load: record.number(33, 40),
        reactive_load: record.number(41, 48),
        active_generation: record.number(49, 56),
        reactive_generation: record.number(57, 64),
        min_p: record.number(65, 72),
        max_p: record.number(73, 80),
        min_q: record.number(81, 88),
        max_q: record.number(89, 96),
    })
}

/// The node code at a column. A shorter one is padded in the file.
fn code(record: &Record<'_>, at: usize) -> String {
    record.text(at, at + 8).trim_end().to_string()
}

fn id(record: &Record<'_>) -> String {
    record.text(0, 19).trim_end().to_string()
}

fn element_id(record: &Record<'_>) -> (String, String, String) {
    (id(record), code(record, 0), code(record, 9))
}

fn parse_line(record: &Record<'_>, line: usize) -> Result<RawBranch, UcteError> {
    if record.raw.len() < 21 {
        return Err(UcteError::TruncatedRecord { block: 'L', line });
    }
    let (id, node1, node2) = element_id(record);
    Ok(RawBranch {
        id,
        node1,
        node2,
        status: record.digit_at(20).unwrap_or(0),
        r: record.number(22, 28).unwrap_or(0.0),
        x: record.number(29, 35).unwrap_or(0.0),
        // Susceptance is stated in microsiemens.
        b: record.number(36, 44).unwrap_or(0.0) * 1e-6,
        current_limit: record.number(45, 51),
        transformer: None,
    })
}

fn parse_transformer(record: &Record<'_>, line: usize) -> Result<RawBranch, UcteError> {
    if record.raw.len() < 21 {
        return Err(UcteError::TruncatedRecord { block: 'T', line });
    }
    let (id, node1, node2) = element_id(record);
    Ok(RawBranch {
        id,
        node1,
        node2,
        status: record.digit_at(20).unwrap_or(0),
        r: record.number(40, 46).unwrap_or(0.0),
        x: record.number(47, 53).unwrap_or(0.0),
        b: record.number(54, 62).unwrap_or(0.0) * 1e-6,
        current_limit: record.number(70, 76),
        transformer: Some(RawTransformerFields {
            rated_v1: record.number(22, 27).unwrap_or(0.0),
            rated_v2: record.number(28, 33).unwrap_or(0.0),
            g: record.number(63, 69).unwrap_or(0.0) * 1e-6,
        }),
    })
}

fn parse_regulation(
    record: &Record<'_>,
    line: usize,
) -> Result<(String, RawRegulation), UcteError> {
    if record.raw.len() < 19 {
        return Err(UcteError::TruncatedRecord { block: 'R', line });
    }
    let id = id(record);
    let mut reg = RawRegulation::default();

    let du = record.number(20, 25);
    let n = record.integer(26, 28);
    let np = record.integer(29, 32);
    // Columns 33–38, between the tap fields and the angle group. Skipped
    // entirely until now: `parse_regulation` read up to 32 and resumed at 39.
    let target_kv = record.number(33, 38);
    if du.is_some() || n.is_some() || np.is_some() || target_kv.is_some() {
        reg.ratio = Some(RatioRegulation {
            du_percent: du.unwrap_or(0.0),
            n: n.unwrap_or(0),
            position: np.unwrap_or(0),
            target_kv,
        });
    }

    let adu = record.number(39, 44);
    let theta = record.number(45, 50);
    let an = record.integer(51, 53);
    let anp = record.integer(54, 57);
    // Columns 58–63, between the angle tap fields and the kind. Same gap.
    let target_mw = record.number(58, 63);
    let kind = record.trimmed(64, 68);
    if adu.is_some()
        || theta.is_some()
        || an.is_some()
        || anp.is_some()
        || target_mw.is_some()
        || !kind.is_empty()
    {
        reg.angle = Some(AngleRegulation {
            du_percent: adu.unwrap_or(0.0),
            theta_deg: theta.unwrap_or(0.0),
            n: an.unwrap_or(0),
            position: anp.unwrap_or(0),
            target_mw,
            // Symmetrical unless the file says otherwise, as nearly all files have it.
            symmetrical: !kind.eq_ignore_ascii_case("ASYM"),
        });
    }

    let _ = line;
    Ok((id, reg))
}

// ---------------------------------------------------------------------------
// Tap mathematics
// ---------------------------------------------------------------------------

/// The complex multiplier a ratio (voltage) regulation applies to the side-1
/// winding voltage at tap `position`.
///
/// UCTE states the step as a percentage of the winding voltage, so position
/// `n` raises side 1 by `n·δu%`. A higher side-1 winding voltage means more
/// side-1 volts are needed per side-2 volt, which is an *increase* in the
/// from-side tap ratio — the direction is easy to invert and is pinned by
/// `a_ratio_tap_raises_the_from_side_ratio` below.
fn ratio_multiplier(reg: &RatioRegulation, position: i32) -> Complex<f64> {
    Complex::new(1.0 + position as f64 * reg.du_percent / 100.0, 0.0)
}

/// The complex multiplier an angle (phase-shifter) regulation applies at tap
/// `position`.
///
/// The regulation injects a voltage of magnitude `n·δu%` at angle `θ` relative
/// to the winding voltage, giving a boost phasor `1 + dx + j·dy`. For an
/// **asymmetrical** changer that phasor is the whole answer: it changes both
/// the magnitude and the angle of the ratio.
///
/// A **symmetrical** changer splits the injection half on each side, so the
/// magnitude cancels and only the angle survives — `|ratio| = 1` and the shift
/// is twice the half-angle. That is the case essentially every real
/// phase-shifter fixture uses, and the reason a PST can move flow without
/// moving voltage.
fn angle_multiplier(reg: &AngleRegulation, position: i32) -> Complex<f64> {
    let du = position as f64 * reg.du_percent / 100.0;
    let theta = reg.theta_deg.to_radians();
    let dx = du * theta.cos();
    let dy = du * theta.sin();
    if reg.symmetrical {
        let alpha = 2.0 * (dy / 2.0).atan2(1.0 + dx);
        Complex::from_polar(1.0, alpha)
    } else {
        Complex::new(1.0 + dx, dy)
    }
}

// ---------------------------------------------------------------------------
// The model
// ---------------------------------------------------------------------------

fn to_model(
    nodes: Vec<RawNode>,
    branches: Vec<RawBranch>,
    regulations: HashMap<String, RawRegulation>,
    notes: Vec<Note>,
) -> Result<Model, UcteError> {
    let mut model = Model::default();
    model.notes = notes;
    let mut x_nodes = 0;
    for node in &nodes {
        let id = &node.code;
        // Of the padded code, as a blank in column 7 is no class either.
        let level = id.chars().nth(6).unwrap_or(' ');
        let kv = voltage_level_kv(level).ok_or_else(|| UcteError::BadVoltageLevel {
            node: id.clone(),
            code: level,
        })?;
        x_nodes += usize::from(id.starts_with('X'));
        if let Some(country) = &node.country {
            model.areas.insert(country, Area::default());
        }
        let of = Node {
            country: node.country.clone(),
            area: node.country.clone(),
            ..Node::new(kv)
        };
        if model.nodes.insert(id, of).is_some() {
            return Err(UcteError::Twice { id: id.clone() });
        }
        let (p, q) = (
            node.active_load.unwrap_or(0.0),
            node.reactive_load.unwrap_or(0.0),
        );
        if p != 0.0 || q != 0.0 {
            (model.loads).insert(format!("{id}_load"), Load::new(id, p, q));
        }
        if node.generates() {
            let reference = node.voltage_reference.filter(|v| *v > 0.0).unwrap_or(kv);
            let negated = |limit: Option<f64>| limit.map(|limit| -limit);
            model.generators.insert(
                format!("{id}_generator"),
                Generator {
                    voltage: node.regulates_voltage().then_some(reference),
                    p_min: negated(node.min_p),
                    p_max: negated(node.max_p),
                    q_min: negated(node.min_q),
                    q_max: negated(node.max_q),
                    ..Generator::new(id, node.generation_mw(), node.generation_mvar())
                },
            );
        }
    }
    if x_nodes > 0 {
        model.notes.push(Note::about(
            Kind::XNodes,
            format!(
                "{x_nodes} X-node(s) kept as nodes: the two halves of a tie line are two lines"
            ),
        ));
    }

    let mut coupler_impedance = 0;
    for branch in &branches {
        let id = &branch.id;
        for node in [&branch.node1, &branch.node2] {
            if !model.nodes.contains(node) {
                return Err(UcteError::UnknownNode {
                    record: id.clone(),
                    node: node.clone(),
                });
            }
        }
        let in_service: Ends<2> = status_in_service(branch.status).into();
        let rating = branch.current_limit.filter(|a| *a > 0.0);
        let twice = match &branch.transformer {
            None if status_is_coupler(branch.status) => {
                coupler_impedance +=
                    usize::from(branch.r != 0.0 || branch.x != 0.0 || branch.b != 0.0);
                model
                    .switches
                    .insert(
                        id,
                        Switch {
                            name: None,
                            from: branch.node1.clone(),
                            to: branch.node2.clone(),
                            open: !status_in_service(branch.status),
                        },
                    )
                    .is_some()
            }
            None => model
                .lines
                .insert(
                    id,
                    Line {
                        in_service,
                        b: branch.b,
                        rating_a: [rating; 2],
                        ..Line::new(&branch.node1, &branch.node2, branch.r, branch.x)
                    },
                )
                .is_some(),
            Some(t) => {
                let nominal = |node: &str| model.nodes.get(node).expect("checked above").kv;
                let rated_kv = match t.rated_v1 > 0.0 && t.rated_v2 > 0.0 {
                    true => [t.rated_v2, t.rated_v1],
                    false => [nominal(&branch.node2), nominal(&branch.node1)],
                };
                let mut transformer = Transformer {
                    in_service,
                    g: t.g,
                    b: branch.b,
                    // The file states it for the side of the first node.
                    rating_a: [None, rating],
                    ..Transformer::new(&branch.node2, &branch.node1, rated_kv, branch.r, branch.x)
                };
                if let Some(regulation) = regulations.get(id) {
                    regulate(&mut transformer, id, regulation);
                }
                model.transformers.insert(id, transformer).is_some()
            }
        };
        if twice {
            return Err(UcteError::Twice { id: id.clone() });
        }
    }
    if coupler_impedance > 0 {
        model.notes.push(Note::about(
            Kind::ImpedanceUnused,
            format!(
                "{coupler_impedance} coupler(s) state an impedance, which a switch has no place for"
            ),
        ));
    }
    let mut unmatched: Vec<String> = (regulations.keys())
        .filter(|id| !model.transformers.contains(id))
        .cloned()
        .collect();
    if !unmatched.is_empty() {
        unmatched.sort();
        let text = format!("{} `##R` record(s) match no transformer", unmatched.len());
        (model.notes).push(Note::new(Kind::RecordUnused, unmatched, text));
    }

    let reference = match nodes.iter().find(|n| n.type_code == 3) {
        Some(node) => node,
        None => {
            let node = largest_generation(&nodes);
            model.notes.push(Note::on(
                Kind::ReferenceChosen,
                node.code.clone(),
                format!(
                    "the file names no angle reference; node \"{}\", of the largest generation, \
                     is taken",
                    node.code
                ),
            ));
            node
        }
    };
    crate::load::hold_reference(&mut model, &reference.code);
    Ok(model)
}

/// The node with the largest generation, of those that hold their voltage if any of them
/// generates; the first node if none does. Of equal ones the first by its code.
fn largest_generation(nodes: &[RawNode]) -> &RawNode {
    let largest = |held: bool| {
        nodes
            .iter()
            .filter(|n| n.generation_mw() > 0.0 && (n.regulates_voltage() || !held))
            .max_by(|a, b| {
                a.generation_mw()
                    .total_cmp(&b.generation_mw())
                    .then_with(|| b.code.cmp(&a.code))
            })
    };
    largest(true).or(largest(false)).unwrap_or(&nodes[0])
}

/// Gives a transformer what its `##R` record says.
///
/// The record can have a ratio and an angle regulation at once, a table over two positions, where
/// [`TapChanger`] has one. The angle is then what moves, at the position the ratio is at.
fn regulate(transformer: &mut Transformer, id: &str, regulation: &RawRegulation) {
    let step = |by: Complex<f64>| TapStep {
        ratio: by.norm(),
        angle: by.arg().to_degrees(),
        r: None,
        x: None,
    };
    let held =
        (regulation.ratio).map_or(Complex::new(1.0, 0.0), |r| ratio_multiplier(&r, r.position));
    let rated = transformer.rated_kv[0];
    let changer = |n: i32, position: i32| TapChanger {
        winding: 0,
        position: position.clamp(-n, n),
        low: -n,
        high: n,
        neutral: 0,
        step_kv: 0.0,
        table: None,
        control: None,
        on_load: true,
    };
    match (&regulation.angle, &regulation.ratio) {
        (Some(angle), _) if angle.n > 0 => {
            let at = |position| step(held * angle_multiplier(angle, position));
            transformer.tap = Some(TapChanger {
                table: Some((-angle.n..=angle.n).map(at).collect()),
                // It is in the transformer the power of which it holds, the only one the record names.
                control: angle.target_mw.map(|target| TapControl::ActivePower {
                    branch: id.to_string(),
                    end: 1,
                    target,
                    deadband: 0.0,
                    enabled: true,
                }),
                ..changer(angle.n, angle.position)
            });
        }
        (None, Some(ratio)) if ratio.n > 0 => {
            transformer.tap = Some(TapChanger {
                step_kv: rated * ratio.du_percent / 100.0,
                control: ratio.target_kv.map(|target| TapControl::Voltage {
                    node: transformer.to.clone(),
                    target,
                    deadband: 0.0,
                    enabled: true,
                }),
                ..changer(ratio.n, ratio.position)
            });
        }
        // No range to move in: where it is, for good.
        (angle, _) => {
            let fixed = step(
                held * (angle.as_ref())
                    .map_or(Complex::new(1.0, 0.0), |a| angle_multiplier(a, a.position)),
            );
            transformer.rated_kv[0] = rated * fixed.ratio;
            transformer.shift = fixed.angle;
        }
    }
}
