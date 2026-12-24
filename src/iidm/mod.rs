//! IIDM (`.xiidm`), the native format of PowSyBl's network model, as a [`Model`].
//!
//! **Any `1_*` version of the schema is read**, with the spellings of old and new ones, and elements
//! that are not known are skipped and counted in the notes: a reader of one version alone would
//! read little of what there is, and break with the next release.
//!
//! - **Nodes** are the buses of a `busBreakerTopology`, by their id, and the numbered nodes of a
//!   `nodeBreakerTopology`, as `<voltage level>_<number>`. Switches join them.
//! - **Disconnected equipment** is out of service at the node it can be connected to.
//! - **A dangling line** ends at a boundary node, which the other half of a tie line ends at too. Its
//!   id is the pairing key, or the line's own without one, and its nominal voltage that of the line.
//! - **Tap changers** act on the second side: at no load `V₂ = V₁·(U₂/U₁)·ρ·e^{jα}`.
//! - **Control areas** are the `area`s of that type, by the voltage levels they list. Their
//!   `interchangeTarget` is negative for an export.
//! - **The angle reference** is the bus with the largest generation, preferring one whose voltage is
//!   held. The file states one only in an extension, which is not read.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use quick_xml::Reader;
use quick_xml::events::Event;

use num_complex::Complex;

use crate::model::{
    Area, Ends, Generator, Kind, Line, Load, Model, Node, Note, Shunt, Switch, Table, TapChanger,
    TapControl, TapStep, TemporaryLimit, Topology, Transformer,
};

#[cfg(feature = "dynamics")]
pub mod dynamics;

#[derive(Debug)]
pub enum IidmError {
    Io(std::io::Error),
    Xml(String),
    /// An element names a voltage level the file does not declare.
    UnknownVoltageLevel {
        node: String,
        level: String,
    },
    /// Two elements of one kind with one id.
    Twice {
        id: String,
    },
    Model(crate::model::ModelError),
    /// The document contained no `voltageLevel` at all.
    NoVoltageLevels,
}

impl std::fmt::Display for IidmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            IidmError::Io(e) => write!(f, "reading IIDM file: {e}"),
            IidmError::Xml(e) => write!(f, "malformed IIDM XML: {e}"),
            IidmError::UnknownVoltageLevel { node, level } => {
                write!(
                    f,
                    "`{node}` is in voltage level `{level}`, which is not declared"
                )
            }
            IidmError::Twice { id } => write!(f, "`{id}` is defined twice"),
            IidmError::Model(e) => write!(f, "{e}"),
            IidmError::NoVoltageLevels => write!(f, "document declares no voltage levels"),
        }
    }
}

impl std::error::Error for IidmError {}

impl From<std::io::Error> for IidmError {
    fn from(e: std::io::Error) -> Self {
        IidmError::Io(e)
    }
}

impl From<quick_xml::Error> for IidmError {
    fn from(e: quick_xml::Error) -> Self {
        IidmError::Xml(e.to_string())
    }
}

// ---------------------------------------------------------------------------
// What the document has
// ---------------------------------------------------------------------------

/// Where an element is, or can be, connected.
#[derive(Clone, Debug)]
struct Terminal {
    node: String,
    /// `None` at the far end of a dangling line, which is in no voltage level.
    level: Option<String>,
    connected: bool,
}

#[derive(Clone, Debug, Default)]
struct VoltageLevel {
    kv: f64,
    v_min: Option<f64>,
    v_max: Option<f64>,
    country: Option<String>,
}

/// A line or a transformer that is being read, with its ends.
#[derive(Debug)]
struct Branch {
    id: String,
    ends: [Option<Terminal>; 2],
    of: BranchKind,
    rating_a: [Option<f64>; 2],
    temporary_a: [Vec<TemporaryLimit>; 2],
}

#[derive(Debug)]
enum BranchKind {
    /// With the shunt admittance at its first end less the one at its second.
    Line(Line, Complex<f64>),
    Transformer {
        of: Box<Transformer>,
        ratio: Option<RawTapChanger>,
        phase: Option<RawTapChanger>,
    },
}

#[derive(Clone, Debug, Default)]
struct RawTapChanger {
    low: i32,
    position: i32,
    /// From `low` upwards.
    steps: Vec<TapStep>,
    regulating: bool,
    /// `regulationMode`, of a phase tap changer: `CURRENT_LIMITER`, `ACTIVE_POWER_CONTROL` or
    /// `FIXED_TAP`. A ratio tap changer has none and holds a voltage.
    mode: Option<String>,
    /// `targetV`, kV, of a ratio tap changer, `regulationValue`, MW, of a phase tap changer.
    target: Option<f64>,
    /// `targetDeadband`, in the target's own unit.
    deadband: f64,
    on_load: bool,
}

impl RawTapChanger {
    /// What it does at its position. Where the table has no such step, nothing.
    fn now(&self) -> TapStep {
        const NOTHING: TapStep = TapStep {
            ratio: 1.0,
            angle: 0.0,
            r: None,
            x: None,
        };
        usize::try_from(self.position - self.low)
            .ok()
            .and_then(|at| self.steps.get(at).copied())
            .unwrap_or(NOTHING)
    }
}

/// A shunt, and how many of its sections are in service: their values come in an element of their
/// own.
#[derive(Debug)]
struct RawShunt {
    id: String,
    sections: f64,
    of: Shunt,
}

// ---------------------------------------------------------------------------
// Attribute helpers
// ---------------------------------------------------------------------------

/// The attributes of one element, decoded once.
struct Attrs(HashMap<String, String>);

impl Attrs {
    fn of(e: &quick_xml::events::BytesStart<'_>) -> Result<Self, IidmError> {
        let mut map = HashMap::new();
        for a in e.attributes() {
            let a = a.map_err(|e| IidmError::Xml(e.to_string()))?;
            let key = String::from_utf8_lossy(a.key.local_name().as_ref()).into_owned();
            // Decoded by hand rather than through `decode_and_unescape_value`,
            // which needs a `Decoder`. `Decoder`'s shape depends on whether
            // quick-xml's `encoding` feature is on, and cimmodel turns it on
            // — so constructing one compiles under `--features iidm` and fails
            // under `--features iidm,cgmes`. Feature unification makes that a
            // real configuration, not a hypothetical one.
            let raw = String::from_utf8_lossy(&a.value);
            let value = quick_xml::escape::unescape(&raw)
                .map_err(|e| IidmError::Xml(e.to_string()))?
                .into_owned();
            map.insert(key, value);
        }
        Ok(Self(map))
    }

    fn text(&self, key: &str) -> Option<&str> {
        self.0.get(key).map(|s| s.as_str())
    }

    fn string(&self, key: &str) -> Option<String> {
        self.0.get(key).cloned()
    }

    fn number(&self, key: &str) -> Option<f64> {
        self.0.get(key).and_then(|s| s.parse::<f64>().ok())
    }

    /// A limit. The largest number there is stands for none.
    fn limit(&self, key: &str) -> Option<f64> {
        self.number(key).filter(|v| v.abs() < f64::MAX)
    }

    fn or_zero(&self, key: &str) -> f64 {
        self.number(key).unwrap_or(0.0)
    }

    fn integer(&self, key: &str) -> Option<i32> {
        self.0.get(key).and_then(|s| s.parse::<i32>().ok())
    }

    fn flag(&self, key: &str) -> Option<bool> {
        self.0.get(key).and_then(|s| s.parse::<bool>().ok())
    }

    /// The node this terminal is at, for suffix `""`, `"1"` or `"2"`.
    ///
    /// A bus-breaker terminal that is disconnected has a `connectableBus` and no `bus`.
    fn terminal(&self, suffix: &str, level: Option<&str>) -> Option<Terminal> {
        let level = self
            .string(&format!("voltageLevelId{suffix}"))
            .or_else(|| level.map(str::to_string))?;
        let (node, connected) = if let Some(node) = self.text(&format!("node{suffix}")) {
            (format!("{level}_{node}"), true)
        } else if let Some(bus) = self.string(&format!("bus{suffix}")) {
            (bus, true)
        } else {
            (self.string(&format!("connectableBus{suffix}"))?, false)
        };
        Some(Terminal {
            node,
            level: Some(level),
            connected,
        })
    }
}

/// The boundary node a dangling line ends at. `ucteXnodeCode` is the older name of `pairingKey`.
fn boundary(attrs: &Attrs, id: &str) -> Terminal {
    let key = (attrs.string("pairingKey")).or_else(|| attrs.string("ucteXnodeCode"));
    Terminal {
        node: key.unwrap_or_else(|| id.to_string()),
        level: None,
        connected: true,
    }
}

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

pub fn read(path: impl AsRef<Path>) -> Result<Model, IidmError> {
    parse(&std::fs::read_to_string(path)?)
}

pub fn parse(text: &str) -> Result<Model, IidmError> {
    Ok(to_model(collect(text)?)?.0)
}

/// With the voltages the file records for its buses, kV by node: the state somebody solved for, which
/// is not what a generator is to hold where its reactive power is at a limit.
#[cfg(feature = "dynamics")]
fn read_solved(path: impl AsRef<Path>) -> Result<(Model, HashMap<String, f64>), IidmError> {
    to_model(collect(&std::fs::read_to_string(path)?)?)
}

/// An `area`, as the file states it.
#[derive(Clone, Debug, Default)]
struct RawArea {
    id: String,
    name: Option<String>,
    kind: String,
    /// `interchangeTarget`, MW, negative for an export.
    target: Option<f64>,
    voltage_levels: Vec<String>,
}

/// What a pass over the document collects. Its order is the model's.
#[derive(Default)]
struct Collected {
    levels: HashMap<String, VoltageLevel>,
    areas: Vec<RawArea>,
    /// The nodes declared, or named by an element, with their names and voltage levels.
    nodes: Table<(Option<String>, Option<String>)>,
    solved_kv: HashMap<String, f64>,
    switches: Vec<(String, Switch)>,
    branches: Vec<Branch>,
    generators: Vec<(String, Generator)>,
    loads: Vec<(String, Load)>,
    shunts: Vec<RawShunt>,
    /// Elements that name no node to be at.
    without_node: usize,
    /// How many generators state a capability curve.
    curves: usize,
    unknown: BTreeMap<String, usize>,

    // What is open where the pass is.
    area: Option<RawArea>,
    country: Option<String>,
    level: Option<String>,
    branch: Option<Branch>,
    /// Which side limits are of.
    limit_side: Option<usize>,
    /// Which tap changer steps are of: the phase tap changer, or the ratio tap changer.
    phase: Option<bool>,
    in_curve: bool,
    /// Converter stations have reactive limits too.
    in_generator: bool,
}

impl Collected {
    fn declare(&mut self, at: &Terminal) {
        if !self.nodes.contains(&at.node) {
            self.nodes.insert(&at.node, (None, at.level.clone()));
        }
    }

    /// Where an element with one terminal is.
    fn one_terminal(&mut self, attrs: &Attrs) -> Option<Terminal> {
        let at = attrs.terminal("", self.level.as_deref());
        match &at {
            Some(at) => self.declare(at),
            None => self.without_node += 1,
        }
        at
    }
}

fn collect(text: &str) -> Result<Collected, IidmError> {
    let mut reader = Reader::from_str(text);
    reader.config_mut().trim_text(true);
    let mut c = Collected::default();
    let mut buf = Vec::new();
    loop {
        buf.clear();
        let local = |name: &[u8]| String::from_utf8_lossy(name).into_owned();
        match reader.read_event_into(&mut buf)? {
            Event::Start(e) => c.open(&local(e.local_name().as_ref()), &Attrs::of(&e)?),
            Event::Empty(e) => {
                let name = local(e.local_name().as_ref());
                c.open(&name, &Attrs::of(&e)?);
                c.close(&name);
            }
            Event::End(e) => c.close(&local(e.local_name().as_ref())),
            Event::Eof => break,
            _ => {}
        }
    }
    Ok(c)
}

/// The side a suffixed element name refers to: `…1` → 0, `…2` → 1.
fn suffix_side(name: &str) -> Option<usize> {
    match name.chars().last() {
        Some('1') => Some(0),
        Some('2') => Some(1),
        _ => None,
    }
}

impl Collected {
    fn open(&mut self, name: &str, attrs: &Attrs) {
        match name {
            "substation" => self.country = attrs.string("country"),
            "area" => {
                self.area = Some(RawArea {
                    id: attrs.string("id").unwrap_or_default(),
                    name: attrs.string("name"),
                    kind: attrs.string("areaType").unwrap_or_default(),
                    target: attrs.number("interchangeTarget"),
                    voltage_levels: Vec::new(),
                });
            }
            "voltageLevelRef" => {
                if let (Some(area), Some(id)) = (self.area.as_mut(), attrs.string("id")) {
                    area.voltage_levels.push(id);
                }
            }
            "voltageLevel" => {
                let id = attrs.string("id").unwrap_or_default();
                let level = VoltageLevel {
                    kv: attrs.number("nominalV").unwrap_or(f64::NAN),
                    v_min: attrs.limit("lowVoltageLimit"),
                    v_max: attrs.limit("highVoltageLimit"),
                    country: self.country.clone(),
                };
                self.levels.insert(id.clone(), level);
                self.level = Some(id);
            }
            // In a node-breaker level a `bus` with `nodes` is what the switches make of them, not a
            // declaration.
            "bus" if attrs.text("nodes").is_some() => {}
            "bus" | "busbarSection" => {
                let Some(level) = self.level.clone() else {
                    return;
                };
                let id = match (attrs.text("node"), attrs.string("id")) {
                    (Some(node), _) => format!("{level}_{node}"),
                    (None, Some(id)) => id,
                    (None, None) => return,
                };
                if let Some(v) = attrs.number("v").filter(|v| *v > 0.0) {
                    self.solved_kv.insert(id.clone(), v);
                }
                // A busbar section's own id says more than the number of its node.
                let name = (attrs.string("name"))
                    .or_else(|| attrs.string("id").filter(|_| attrs.text("node").is_some()));
                self.nodes.insert(id, (name, Some(level)));
            }
            "switch" => {
                let level = self.level.clone();
                let ends = ["1", "2"].map(|end| attrs.terminal(end, level.as_deref()));
                let [Some(from), Some(to)] = ends else {
                    self.without_node += 1;
                    return;
                };
                self.declare(&from);
                self.declare(&to);
                self.switches.push((
                    attrs.string("id").unwrap_or_default(),
                    Switch {
                        name: attrs.string("name"),
                        from: from.node,
                        to: to.node,
                        open: attrs.flag("open").unwrap_or(false),
                    },
                ));
            }
            "line" => {
                let ends = ["1", "2"].map(|end| attrs.terminal(end, None));
                let of = Line {
                    g: attrs.or_zero("g1") + attrs.or_zero("g2"),
                    b: attrs.or_zero("b1") + attrs.or_zero("b2"),
                    ..Line::new("", "", attrs.or_zero("r"), attrs.or_zero("x"))
                };
                let uneven = Complex::new(
                    attrs.or_zero("g1") - attrs.or_zero("g2"),
                    attrs.or_zero("b1") - attrs.or_zero("b2"),
                );
                self.branch(attrs, ends, BranchKind::Line(of, uneven));
            }
            "twoWindingsTransformer" => {
                let ends = ["1", "2"].map(|end| attrs.terminal(end, None));
                let rated_kv = ["ratedU1", "ratedU2"].map(|u| attrs.number(u).unwrap_or(f64::NAN));
                let of = Transformer {
                    g: attrs.or_zero("g"),
                    b: attrs.or_zero("b"),
                    rated_mva: attrs.number("ratedS"),
                    ..Transformer::new("", "", rated_kv, attrs.or_zero("r"), attrs.or_zero("x"))
                };
                let of = BranchKind::Transformer {
                    of: Box::new(of),
                    ratio: None,
                    phase: None,
                };
                self.branch(attrs, ends, of);
            }
            // The boundary stays a node, with what is drawn and generated there, so the two halves of
            // a tie line meet at it by its key.
            "danglingLine" | "boundaryLine" => {
                let Some(at) = self.one_terminal(attrs) else {
                    return;
                };
                let id = attrs.string("id").unwrap_or_default();
                let boundary = boundary(attrs, &id);
                let node = boundary.node.clone();
                let of = Line {
                    g: attrs.or_zero("g"),
                    b: attrs.or_zero("b"),
                    ..Line::new("", "", attrs.or_zero("r"), attrs.or_zero("x"))
                };
                let of = BranchKind::Line(of, Complex::ZERO);
                self.branch(attrs, [Some(at), Some(boundary)], of);
                let (p, q) = (attrs.or_zero("p0"), attrs.or_zero("q0"));
                if p != 0.0 || q != 0.0 {
                    self.loads.push((id.clone(), Load::new(&node, p, q)));
                }
                let (p, q) = (
                    attrs.or_zero("generationTargetP"),
                    attrs.or_zero("generationTargetQ"),
                );
                if p != 0.0 || q != 0.0 {
                    self.generators.push((id, Generator::new(node, p, q)));
                }
            }
            // The older form has both halves inline. The newer one names two dangling lines, which are
            // there on their own.
            "tieLine" => {
                let id = attrs.string("id").unwrap_or_default();
                for half in ["1", "2"] {
                    let Some(at) = attrs.terminal(half, None) else {
                        continue;
                    };
                    let of = |value: &str| attrs.or_zero(&format!("{value}_{half}"));
                    let line = Line {
                        name: attrs.string(&format!("name_{half}")),
                        g: of("g1") + of("g2"),
                        b: of("b1") + of("b2"),
                        ..Line::new("", "", of("r"), of("x"))
                    };
                    let ends = [Some(at), Some(boundary(attrs, &id))];
                    for at in ends.iter().flatten() {
                        self.declare(at);
                    }
                    self.branches.push(Branch {
                        id: attrs
                            .string(&format!("id_{half}"))
                            .unwrap_or_else(|| format!("{id}_{half}")),
                        ends,
                        of: BranchKind::Line(line, Complex::ZERO),
                        rating_a: [None; 2],
                        temporary_a: Default::default(),
                    });
                }
            }
            "generator" => {
                self.in_generator = false;
                let Some(at) = self.one_terminal(attrs) else {
                    return;
                };
                let holds = attrs.flag("voltageRegulatorOn").unwrap_or(false);
                let target = attrs
                    .number("targetV")
                    .or(attrs.number("voltageSetpoint"))
                    .filter(|kv| holds && *kv > 0.0);
                let q = attrs
                    .number("targetQ")
                    .or(attrs.number("reactivePowerSetpoint"));
                self.generators.push((
                    attrs.string("id").unwrap_or_default(),
                    Generator {
                        name: attrs.string("name"),
                        in_service: at.connected,
                        voltage: target,
                        p_min: attrs.limit("minP"),
                        p_max: attrs.limit("maxP"),
                        ..Generator::new(at.node, attrs.or_zero("targetP"), q.unwrap_or(0.0))
                    },
                ));
                self.in_generator = true;
            }
            "load" => {
                let Some(at) = self.one_terminal(attrs) else {
                    return;
                };
                self.loads.push((
                    attrs.string("id").unwrap_or_default(),
                    Load {
                        name: attrs.string("name"),
                        in_service: at.connected,
                        ..Load::new(at.node, attrs.or_zero("p0"), attrs.or_zero("q0"))
                    },
                ));
            }
            "shunt" | "shuntCompensator" => {
                let Some(at) = self.one_terminal(attrs) else {
                    return;
                };
                // Versions 1.0 to 1.2 have the values here, the later ones in a `shuntLinearModel`.
                let sections = attrs
                    .number("sectionCount")
                    .or_else(|| attrs.number("currentSectionCount"))
                    .unwrap_or(1.0);
                self.shunts.push(RawShunt {
                    id: attrs.string("id").unwrap_or_default(),
                    sections,
                    of: Shunt {
                        name: attrs.string("name"),
                        node: at.node,
                        in_service: at.connected,
                        g: attrs.or_zero("gPerSection") * sections,
                        b: attrs.or_zero("bPerSection") * sections,
                        zero: None,
                    },
                });
            }
            "shuntLinearModel" => {
                if let Some(shunt) = self.shunts.last_mut() {
                    shunt.of.g += attrs.or_zero("gPerSection") * shunt.sections;
                    shunt.of.b += attrs.or_zero("bPerSection") * shunt.sections;
                }
            }
            "ratioTapChanger" | "phaseTapChanger" => {
                let is_phase = name == "phaseTapChanger";
                self.phase = Some(is_phase);
                let Some(BranchKind::Transformer { ratio, phase, .. }) =
                    self.branch.as_mut().map(|b| &mut b.of)
                else {
                    return;
                };
                let changer = RawTapChanger {
                    low: attrs.integer("lowTapPosition").unwrap_or(0),
                    position: attrs.integer("tapPosition").unwrap_or(0),
                    steps: Vec::new(),
                    regulating: attrs.flag("regulating").unwrap_or(false),
                    mode: attrs.string("regulationMode"),
                    target: attrs.number("targetV").or(attrs.number("regulationValue")),
                    deadband: attrs.or_zero("targetDeadband"),
                    on_load: attrs.flag("loadTapChangingCapabilities").unwrap_or(true),
                };
                *(if is_phase { phase } else { ratio }) = Some(changer);
            }
            "step" => {
                let Some(BranchKind::Transformer { ratio, phase, .. }) =
                    self.branch.as_mut().map(|b| &mut b.of)
                else {
                    return;
                };
                let changer = match self.phase {
                    Some(true) => phase.as_mut(),
                    Some(false) => ratio.as_mut(),
                    None => None,
                };
                if let Some(changer) = changer {
                    changer.steps.push(TapStep {
                        ratio: attrs.number("rho").filter(|rho| *rho > 0.0).unwrap_or(1.0),
                        angle: attrs.or_zero("alpha"),
                        r: None,
                        x: None,
                    });
                }
            }
            _ if name.starts_with("operationalLimitsGroup") => {
                // A group without a side is of an element with one terminal.
                self.limit_side = suffix_side(name).or(Some(0));
            }
            _ if name.starts_with("currentLimits") => {
                if let Some(side) = suffix_side(name) {
                    self.limit_side = Some(side);
                }
                if let (Some(side), Some(branch)) = (self.limit_side, self.branch.as_mut()) {
                    branch.rating_a[side] = attrs.limit("permanentLimit");
                }
            }
            "temporaryLimit" => {
                // One without a value is for what is above the last of them, without end.
                if let (Some(side), Some(branch), Some(amps)) =
                    (self.limit_side, self.branch.as_mut(), attrs.limit("value"))
                {
                    let duration = attrs.number("acceptableDuration");
                    branch.temporary_a[side].push(TemporaryLimit { amps, duration });
                }
            }
            "minMaxReactiveLimits" if self.in_generator => {
                if let Some((_, g)) = self.generators.last_mut() {
                    (g.q_min, g.q_max) = (attrs.limit("minQ"), attrs.limit("maxQ"));
                }
            }
            "reactiveCapabilityCurve" if self.in_generator => {
                self.in_curve = true;
                self.curves += 1;
            }
            // The widest limits of the curve's points: limits that depend on the active power have
            // no place in the model.
            "point" if self.in_curve => {
                if let Some((_, g)) = self.generators.last_mut() {
                    let widest =
                        |a: Option<f64>, b: Option<f64>, of: fn(f64, f64) -> f64| match (a, b) {
                            (Some(a), Some(b)) => Some(of(a, b)),
                            (a, b) => a.or(b),
                        };
                    g.q_min = widest(g.q_min, attrs.limit("minQ"), f64::min);
                    g.q_max = widest(g.q_max, attrs.limit("maxQ"), f64::max);
                }
            }
            // With nothing to read in themselves.
            "network"
            | "busBreakerTopology"
            | "nodeBreakerTopology"
            | "point"
            | "property"
            | "extension"
            | "minMaxReactiveLimits"
            | "reactiveCapabilityCurve"
            | "terminalRef"
            | "areaBoundary" => {}
            other => *self.unknown.entry(other.to_string()).or_insert(0) += 1,
        }
    }

    /// Begins a branch. Its limits and tap changers come as elements of their own.
    fn branch(&mut self, attrs: &Attrs, ends: [Option<Terminal>; 2], mut of: BranchKind) {
        for at in ends.iter().flatten() {
            self.declare(at);
        }
        match &mut of {
            BranchKind::Line(line, _) => line.name = attrs.string("name"),
            BranchKind::Transformer { of, .. } => of.name = attrs.string("name"),
        }
        self.branch = Some(Branch {
            id: attrs.string("id").unwrap_or_default(),
            ends,
            of,
            rating_a: [None; 2],
            temporary_a: Default::default(),
        });
    }

    fn close(&mut self, name: &str) {
        match name {
            "substation" => self.country = None,
            "area" => self.areas.extend(self.area.take()),
            "voltageLevel" => self.level = None,
            "generator" => self.in_generator = false,
            "reactiveCapabilityCurve" => self.in_curve = false,
            "line" | "twoWindingsTransformer" | "danglingLine" | "boundaryLine" => {
                self.branches.extend(self.branch.take());
                self.limit_side = None;
                self.phase = None;
            }
            "ratioTapChanger" | "phaseTapChanger" => self.phase = None,
            _ if name.starts_with("operationalLimitsGroup") => self.limit_side = None,
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// The model
// ---------------------------------------------------------------------------

fn add<T: Clone>(table: &mut Table<T>, id: &str, item: T) -> Result<(), IidmError> {
    match table.insert(id, item) {
        None => Ok(()),
        Some(_) => Err(IidmError::Twice { id: id.to_string() }),
    }
}

fn to_model(c: Collected) -> Result<(Model, HashMap<String, f64>), IidmError> {
    if c.levels.is_empty() {
        return Err(IidmError::NoVoltageLevels);
    }
    let mut model = Model::default();

    let mut area_of_level: HashMap<&str, &str> = HashMap::new();
    let (mut other_areas, mut unknown_levels) = (0, 0);
    for area in &c.areas {
        if area.kind != "ControlArea" {
            other_areas += 1;
            continue;
        }
        let of = Area {
            name: area.name.clone(),
            export: area.target.map(|import| -import),
        };
        add(&mut model.areas, &area.id, of)?;
        for level in &area.voltage_levels {
            match c.levels.contains_key(level) {
                true => {
                    area_of_level.entry(level).or_insert(&area.id);
                }
                false => unknown_levels += 1,
            }
        }
    }

    // A boundary node has the nominal voltage of the line that ends there.
    let mut boundary_kv: HashMap<&str, f64> = HashMap::new();
    for branch in &c.branches {
        if let [Some(at), Some(end)] = &branch.ends
            && end.level.is_none()
            && let Some(level) = at.level.as_ref().and_then(|level| c.levels.get(level))
        {
            boundary_kv.entry(&end.node).or_insert(level.kv);
        }
    }
    for (id, (name, level)) in c.nodes.iter() {
        let node = match level {
            None => Node::new(boundary_kv.get(id).copied().unwrap_or(f64::NAN)),
            Some(level) => {
                let of = (c.levels.get(level)).ok_or_else(|| IidmError::UnknownVoltageLevel {
                    node: id.to_string(),
                    level: level.clone(),
                })?;
                Node {
                    name: name.clone(),
                    v_min: of.v_min,
                    v_max: of.v_max,
                    country: of.country.clone(),
                    area: area_of_level.get(level.as_str()).map(|id| id.to_string()),
                    ..Node::new(of.kv)
                }
            }
        };
        model.nodes.insert(id, node);
    }

    for (id, switch) in c.switches {
        add(&mut model.switches, &id, switch)?;
    }
    for (id, generator) in c.generators {
        add(&mut model.generators, &id, generator)?;
    }
    for (id, load) in c.loads {
        add(&mut model.loads, &id, load)?;
    }
    for shunt in c.shunts {
        add(&mut model.shunts, &shunt.id, shunt.of)?;
    }

    let (mut without_node, mut current_limiters, mut unevens) = (c.without_node, 0, 0);
    for branch in c.branches {
        let [Some(from), Some(to)] = branch.ends else {
            without_node += 1;
            continue;
        };
        let in_service = Ends([from.connected, to.connected]);
        match branch.of {
            BranchKind::Line(of, uneven) => {
                let line = Line {
                    from: from.node,
                    to: to.node,
                    in_service,
                    rating_a: branch.rating_a,
                    temporary_a: branch.temporary_a,
                    ..of
                };
                match ratio_of_nominal(&model, &line, uneven) {
                    Some(transformer) => add(&mut model.transformers, &branch.id, transformer)?,
                    None => {
                        unevens += usize::from(uneven != Complex::ZERO);
                        add(&mut model.lines, &branch.id, line)?;
                    }
                }
            }
            BranchKind::Transformer { of, ratio, phase } => {
                let mut transformer = Transformer {
                    from: from.node,
                    to: to.node,
                    in_service,
                    rating_a: branch.rating_a,
                    temporary_a: branch.temporary_a,
                    ..*of
                };
                current_limiters += usize::from(phase.as_ref().is_some_and(|p| {
                    p.regulating && p.mode.as_deref() != Some("ACTIVE_POWER_CONTROL")
                }));
                taps(&mut transformer, &branch.id, ratio, phase);
                add(&mut model.transformers, &branch.id, transformer)?;
            }
        }
    }

    let mut note = |kind: Kind, count: usize, what: &str| {
        if count > 0 {
            model
                .notes
                .push(Note::about(kind, format!("{count} {what}")));
        }
    };
    note(
        Kind::NoNode,
        without_node,
        "element(s) with a terminal at no node are left out",
    );
    note(
        Kind::UnevenShunts,
        unevens,
        "line(s) have different shunt admittances at their ends: half of the sum is taken at each",
    );
    note(
        Kind::CurrentLimiter,
        current_limiters,
        "phase tap changer(s) limit a current, which the model has no control for: they stay as they are",
    );
    note(
        Kind::ReactiveCurve,
        c.curves,
        "generator(s) state reactive limits that depend on the active power: the widest are taken",
    );
    note(
        Kind::AreaLeftOut,
        other_areas,
        "area(s) are no control areas and are left out",
    );
    note(
        Kind::UnknownVoltageLevel,
        unknown_levels,
        "voltage level(s) an area lists are not in the file",
    );
    for (name, count) in &c.unknown {
        note(
            Kind::NotRead,
            *count,
            &format!("`{name}` element(s) are skipped"),
        );
    }

    let reference = largest_generation(&model)?;
    model.notes.push(Note::on(
        Kind::ReferenceChosen,
        reference.clone(),
        format!(
            "the file names no angle reference; node \"{reference}\", of the largest generation, \
             is taken"
        ),
    ));
    crate::load::hold_reference(&mut model, &reference);
    Ok((model, c.solved_kv))
}

/// The transformer that a line between two nominal voltages is, if its shunt admittances make it one.
///
/// Data in per unit has a branch between two voltage levels without stating a ratio: that is the one
/// of their nominal voltages. IIDM has no place for a ratio in a line, so powsybl's converters write
/// such a branch as the π of the transformer, with shunt admittances at its ends that a [`Line`],
/// which has half of one sum at each, cannot hold.
fn ratio_of_nominal(model: &Model, line: &Line, uneven: Complex<f64>) -> Option<Transformer> {
    let kv = [&line.from, &line.to].map(|id| model.nodes.get(id).map_or(f64::NAN, |n| n.kv));
    let ratio = kv[0] / kv[1];
    let series = Complex::new(line.r, line.x).inv();
    let mean = Complex::new(line.g, line.b) / 2.0;
    let [from, to] = [0.5, -0.5].map(|side| series + mean + uneven * side);
    if ratio == 1.0 || !((from * ratio * ratio - to).norm() < 1e-6 * series.norm()) {
        return None;
    }
    let shunt = (to - series * ratio) * 2.0;
    Some(Transformer {
        name: line.name.clone(),
        in_service: line.in_service,
        g: shunt.re,
        b: shunt.im,
        rating_a: line.rating_a,
        temporary_a: line.temporary_a.clone(),
        ..Transformer::new(&line.from, &line.to, kv, line.r / ratio, line.x / ratio)
    })
}

/// A node of the bus with the largest generation, of those with a voltage that is held if any of
/// them generates; the first node if none does.
fn largest_generation(model: &Model) -> Result<String, IidmError> {
    struct At<'a> {
        node: &'a str,
        p: f64,
        held: bool,
    }
    let topology = Topology::new(model).map_err(IidmError::Model)?;
    let mut buses: BTreeMap<usize, At> = BTreeMap::new();
    for (_, g) in model.generators.iter().filter(|(_, g)| g.in_service) {
        let node = model.nodes.position(&g.node).expect("declared above");
        let Some(bus) = topology.bus_of_node[node] else {
            continue;
        };
        let at = buses.entry(bus).or_insert(At {
            node: &g.node,
            p: 0.0,
            held: false,
        });
        at.p += g.p.total();
        if g.voltage.is_some() && !at.held {
            (at.node, at.held) = (&g.node, true);
        }
    }
    let largest = |held: bool| {
        buses
            .values()
            .filter(|at| at.p > 0.0 && (at.held || !held))
            .max_by(|a, b| a.p.total_cmp(&b.p).then_with(|| b.node.cmp(a.node)))
    };
    Ok(match largest(true).or(largest(false)) {
        Some(at) => at.node.to_string(),
        None => model.nodes.ids().first().cloned().unwrap_or_default(),
    })
}

/// Gives a transformer its tap changer.
///
/// The file can have two, a ratio and a phase tap changer, and [`TapChanger`] is one. The phase tap
/// changer is then what moves, at the position the other is at.
fn taps(
    transformer: &mut Transformer,
    id: &str,
    ratio: Option<RawTapChanger>,
    phase: Option<RawTapChanger>,
) {
    let held = match (&phase, &ratio) {
        (Some(_), Some(ratio)) => ratio.now(),
        _ => RawTapChanger::default().now(),
    };
    let is_phase = phase.is_some();
    let Some(changer) = phase.or(ratio) else {
        return;
    };
    if changer.steps.is_empty() {
        transformer.rated_kv[1] *= held.ratio;
        transformer.shift -= held.angle;
        return;
    }
    let control = changer.target.and_then(|target| match is_phase {
        // At the second side, whatever terminal the file names.
        false => Some(TapControl::Voltage {
            node: transformer.to.clone(),
            target,
            deadband: changer.deadband,
            enabled: changer.regulating,
        }),
        true if changer.mode.as_deref() == Some("ACTIVE_POWER_CONTROL") => {
            Some(TapControl::ActivePower {
                branch: id.to_string(),
                end: 1,
                target,
                deadband: changer.deadband,
                enabled: changer.regulating,
            })
        }
        true => None,
    });
    let high = changer.low + changer.steps.len() as i32 - 1;
    let steps = changer.steps.iter().map(|step| TapStep {
        ratio: held.ratio * step.ratio,
        angle: held.angle + step.angle,
        r: None,
        x: None,
    });
    transformer.tap = Some(TapChanger {
        winding: 1,
        position: changer.position.clamp(changer.low, high),
        low: changer.low,
        high,
        neutral: changer.low + changer.steps.len() as i32 / 2,
        step_kv: 0.0,
        table: Some(steps.collect()),
        control,
        on_load: changer.on_load,
    });
}
