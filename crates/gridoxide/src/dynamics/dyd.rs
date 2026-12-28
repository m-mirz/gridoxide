//! Dynawo `.dyd` / `.par` / `.crv` files.
//!
//! Dynawo reads **IIDM**, as `src/iidm/mod.rs` does, so a case of its is a
//! network, these files, and its own curves to compare with.
//!
//! # The three files
//!
//! - **`.dyd`** — the architecture. A list of `blackBoxModel` elements, each
//!   naming a Modelica `lib` to instantiate, a `parId` into a `.par` file, and
//!   optionally a `staticId` tying it to an element of the IIDM network.
//! - **`.par`** — named parameter sets. Keyword-addressed, not positional,
//!   which is what makes this format pleasant to read and unpleasant to guess
//!   at: a misremembered name is a silently absent parameter.
//! - **`.crv`** — which variables to record.
//!
//! Because the addressing is by name, the fixtures under
//! `testdata/benchmark-grids/dynawo/` are copied **verbatim** from Dynawo's
//! own repository rather than written here. The parameter names this reader
//! looks for are the ones a real case uses, and the gate proves it.
//!
//! # What maps exactly, and what does not
//!
//! `GeneratorSynchronousFourWindings*` is a field winding, one `d`-axis damper
//! and two `q`-axis dampers — six electrical-plus-rotor states, which is
//! exactly [`GenRound`](crate::dynamics::models::GenRound). Every parameter it needs is
//! read straight from the file by name, including `generator_SNom`, which is
//! the machine's MVA base.
//!
//! `...ProportionalRegulations` carries a purely proportional voltage regulator
//! and a purely proportional governor. Those are not approximations of
//! [`Sexs`](crate::dynamics::models::Sexs) and [`Tgov1`](crate::dynamics::models::Tgov1) — they are
//! different devices — so this library grew
//! [`VrProportional`](crate::dynamics::models::VrProportional) and
//! [`GoverProportional`](crate::dynamics::models::GoverProportional) to match them
//! exactly, rather than inventing time constants a Dynawo file never stated.
//!
//! `GeneratorSynchronousThreeWindings*` is a fifth-order salient-pole machine
//! and maps onto [`GenSalient`](crate::dynamics::models::GenSalient). Its parameter set
//! carries no `XpqPu` and no `Tpq0` — a salient rotor has no `q`-axis transient
//! to have a time constant for — so the reader keys on the library name rather
//! than on which parameters happen to be present.
//!
//! # The governor is on the turbine's rating
//!
//! Dynawo's governor puts out a per-unit power, and the machine reads it on its
//! own `generator_PNomTurb`. So `governor_KGover` is a gain on that rating, not
//! on `governor_PNom`, and the reader applies `k = KGover · PNomTurb / s_base`
//! for [`GoverProportional`](crate::dynamics::models::GoverProportional), which
//! wants one on the network base. `governor_PNom` only turns the limits, stated
//! in MW, into the governor's per unit: they hold `PNomTurb / PNom` times the
//! power they state. The two ratings are the same in most files.
//!
//! # Limits are carried through
//!
//! `voltageRegulator_EfdMinPu`/`MaxPu` and `governor_PMin`/`PMax` both reach
//! the models. The field-voltage pair goes through unchanged because
//! gridoxide's initialization reproduces Dynawo's `efdPu` exactly — the two
//! agree on what a per-unit field voltage is, which is what makes carrying a
//! ceiling stated in that base sound.
//!
//! # The step-up transformer is inside the machine
//!
//! A Dynawo generator carries its transformer as parameters, `generator_XTfPu`
//! and its fellows, and attaches to the high-voltage bus. Its regulator reads
//! the stator's voltage, on the other side. [`StepUp`](crate::model::dynamics::StepUp) is exactly that. A ratio
//! off nominal is not read, and reported.
//!
//! # Saturation
//!
//! Dynawo states it as `generator_md`, `mq`, `nd`, `nq`, the characteristic
//! [`saturated`](crate::dynamics::models::saturated) implements. It is *not*
//! PSS/E's `S(1.0)`/`S(1.2)` pair, which the `.dyr` reader still reports.
//!
//! # Loads
//!
//! `LoadAlphaBeta` is [`ExponentialLoad`](crate::dynamics::models::ExponentialLoad).
//! Dynawo has no low-voltage cutoff on it, so the reader puts one where it
//! decides nothing. A load with no model takes the exponents in the parameters
//! of Dynawo's network model. Every other dynamic load is reported, and its
//! static data stays in the network as a constant admittance.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use num_complex::Complex;
use quick_xml::Reader;
use quick_xml::events::Event as XmlEvent;

use crate::network::{Bus, Line, Transformer};
use crate::network::{ShuntAdm, admittance_matrix, power_injections};
use crate::powerflow::PowerFlowOptions;
use crate::powerflow::solver::SolveStatus;

use super::init::{DeviceSpec, SystemSpec, build};
use super::json::{LoadSpec, UnitSpec};
use crate::model::dynamics::{
    AvrSpec, GenRoundParams, GenRoundSaturatedParams, GenSalientParams, GenSalientSaturatedParams,
    GovSpec, Limits, MachineSpec, Saturation, StepUp,
};

/// One `blackBoxModel` entry.
#[derive(Clone, Debug, PartialEq)]
pub struct BlackBox {
    pub id: String,
    /// The Modelica library to instantiate, e.g.
    /// `GeneratorSynchronousFourWindingsProportionalRegulations`.
    pub lib: String,
    pub par_file: Option<String>,
    pub par_id: Option<String>,
    /// The IIDM element this attaches to, where there is one.
    pub static_id: Option<String>,
}

/// A parsed `.dyd`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DydDocument {
    pub models: Vec<BlackBox>,
}

/// A parsed `.par`: named sets of named values.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ParDocument {
    pub sets: HashMap<String, HashMap<String, String>>,
}

impl ParDocument {
    /// A parameter as a number, or `None` if absent or not numeric.
    pub fn number(&self, set: &str, name: &str) -> Option<f64> {
        self.sets.get(set)?.get(name)?.parse().ok()
    }
}

/// One requested curve from a `.crv`.
#[derive(Clone, Debug, PartialEq)]
pub struct Curve {
    pub model: String,
    pub variable: String,
}

/// Why a Dynawo file could not be read.
#[derive(Clone, Debug, PartialEq)]
pub enum DydError {
    Io(String),
    Xml(String),
    /// A model with no `parId`, so its parameters cannot be found.
    NoParameterSet {
        id: String,
    },
    /// A `parId` naming a set the `.par` does not contain.
    UnknownParameterSet {
        id: String,
        par_id: String,
    },
    /// A parameter the model needs, absent from its set. Named, because in a
    /// keyword-addressed format a missing name is the failure mode.
    MissingParameter {
        id: String,
        set: String,
        name: String,
    },
    /// A `staticId` with no corresponding bus index.
    UnknownStaticId {
        id: String,
        static_id: String,
    },
    /// The IIDM half of the case could not be read.
    Iidm(String),
    /// The base-case power flow did not converge, so there is no operating
    /// point to initialize from.
    PowerFlow(crate::powerflow::solver::SolveStatus),
    /// Two dynamic models attached to generators on the same bus. Their share
    /// of that bus's solved reactive power cannot be recovered from the file —
    /// only the total is a fact — so it is refused rather than guessed.
    SharedBus {
        bus: usize,
        models: Vec<String>,
    },
    /// The assembled system could not be initialized.
    Build(String),
}

impl std::fmt::Display for DydError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DydError::Io(message) | DydError::Xml(message) => write!(f, "{message}"),
            DydError::NoParameterSet { id } => write!(f, "{id} names no parId"),
            DydError::UnknownParameterSet { id, par_id } => {
                write!(
                    f,
                    "{id} names parameter set `{par_id}`, which the .par does not define"
                )
            }
            DydError::MissingParameter { id, set, name } => {
                write!(f, "{id}: parameter set `{set}` has no `{name}`")
            }
            DydError::UnknownStaticId { id, static_id } => {
                write!(
                    f,
                    "{id} attaches to static element `{static_id}`, which has no bus"
                )
            }
            DydError::Iidm(message) => write!(f, "{message}"),
            DydError::PowerFlow(status) => {
                write!(f, "the base-case power flow did not converge ({status:?})")
            }
            DydError::SharedBus { bus, models } => write!(
                f,
                "bus {bus} carries {} dynamic machines ({}); their share of its solved \
                 reactive power is not in the file, only the total is",
                models.len(),
                models.join(", ")
            ),
            DydError::Build(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for DydError {}

/// Something read but not acted on.
#[derive(Clone, Debug, PartialEq)]
pub enum DydWarning {
    /// A `lib` this reader does not implement.
    UnsupportedLib { id: String, lib: String },
    /// A machine this reader has, whose library also carries regulators it does
    /// not. The machine runs without them.
    RegulatorsIgnored { id: String, lib: String },
    /// A step-up transformer whose ratio is not its base voltages' own. Its
    /// impedance is kept.
    RatioIgnored { id: String, ratio: f64 },
    /// A field voltage stated in another per unit than the one giving nominal
    /// voltage at no load, which the regulator's gain and limits are read in.
    FieldVoltageBase { id: String, base: f64 },
    /// A limit this reader carries through but that the model does not use.
    /// Kept for anything that gains a limit the library still cannot represent.
    LimitsIgnored { id: String, detail: String },
}

impl std::fmt::Display for DydWarning {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DydWarning::UnsupportedLib { id, lib } => {
                write!(f, "{id}: `{lib}` is not implemented; skipped")
            }
            DydWarning::RegulatorsIgnored { id, lib } => write!(
                f,
                "{id}: the regulators of `{lib}` are not implemented; the machine runs with \
                 constant excitation and mechanical power"
            ),
            DydWarning::RatioIgnored { id, ratio } => write!(
                f,
                "{id}: its step-up transformer's ratio of {ratio} per unit is taken as 1"
            ),
            DydWarning::FieldVoltageBase { id, base } => write!(
                f,
                "{id}: the field voltage's base (generator_ExcitationPu = {base}) is taken as the \
                 no-load one"
            ),
            DydWarning::LimitsIgnored { id, detail } => {
                write!(f, "{id}: {detail} is not modelled and was dropped")
            }
        }
    }
}

fn attributes(e: &quick_xml::events::BytesStart<'_>) -> Result<HashMap<String, String>, DydError> {
    let mut out = HashMap::new();
    for attribute in e.attributes() {
        let attribute = attribute.map_err(|e| DydError::Xml(e.to_string()))?;
        // Dynawo namespaces its own elements (`dyn:`) but not its attributes;
        // stripping any prefix anyway costs nothing and survives a file that
        // does.
        let key = String::from_utf8_lossy(attribute.key.as_ref()).to_string();
        let key = key.rsplit(':').next().unwrap_or(&key).to_string();
        // Decoded by hand rather than through `unescape_value`, which
        // quick-xml compiles only when its `encoding` feature is *off* —
        // `decode_and_unescape_value` replaces it and wants a `Decoder` whose
        // shape depends on that same feature. `cimmodel` turns `encoding`
        // on, so feature unification makes this file compile under
        // `--features dynamics,iidm` and fail under `--features
        // dynamics,iidm,cgmes`: a configuration CI builds and no single-feature
        // step can see. `src/iidm/mod.rs`'s `Attrs::of` carries the same note and
        // the same workaround, which is the other half of this reader.
        let raw = String::from_utf8_lossy(&attribute.value);
        let value = quick_xml::escape::unescape(&raw)
            .map_err(|e| DydError::Xml(e.to_string()))?
            .into_owned();
        out.insert(key, value);
    }
    Ok(out)
}

/// Reads a `.dyd`.
pub fn read_dyd(path: impl AsRef<Path>) -> Result<DydDocument, DydError> {
    parse_dyd(&slurp(path)?)
}

/// Reads a `.par`.
pub fn read_par(path: impl AsRef<Path>) -> Result<ParDocument, DydError> {
    parse_par(&slurp(path)?)
}

/// Reads a `.crv`.
pub fn read_crv(path: impl AsRef<Path>) -> Result<Vec<Curve>, DydError> {
    parse_crv(&slurp(path)?)
}

fn slurp(path: impl AsRef<Path>) -> Result<String, DydError> {
    let path = path.as_ref();
    std::fs::read_to_string(path).map_err(|e| DydError::Io(format!("{}: {e}", path.display())))
}

/// Local name of an element, with any namespace prefix removed. Dynawo
/// namespaces its `.dyd` elements as `dyn:` and its `.par` and `.crv` elements
/// not at all, so every match here goes through this rather than through the
/// raw name.
fn local_name(name: quick_xml::name::QName<'_>) -> String {
    let raw = String::from_utf8_lossy(name.as_ref()).to_string();
    raw.rsplit(':').next().unwrap_or(&raw).to_string()
}

pub fn parse_dyd(text: &str) -> Result<DydDocument, DydError> {
    let mut reader = Reader::from_str(text);
    let mut models = Vec::new();
    loop {
        match reader.read_event() {
            Ok(XmlEvent::Empty(e)) | Ok(XmlEvent::Start(e)) => {
                if local_name(e.name()) != "blackBoxModel" {
                    continue;
                }
                let a = attributes(&e)?;
                models.push(BlackBox {
                    id: a.get("id").cloned().unwrap_or_default(),
                    lib: a.get("lib").cloned().unwrap_or_default(),
                    par_file: a.get("parFile").cloned(),
                    par_id: a.get("parId").cloned(),
                    static_id: a.get("staticId").cloned(),
                });
            }
            Ok(XmlEvent::Eof) => break,
            Ok(_) => {}
            Err(e) => return Err(DydError::Xml(e.to_string())),
        }
    }
    Ok(DydDocument { models })
}

pub fn parse_par(text: &str) -> Result<ParDocument, DydError> {
    let mut reader = Reader::from_str(text);
    let mut sets: HashMap<String, HashMap<String, String>> = HashMap::new();
    let mut current: Option<String> = None;
    loop {
        match reader.read_event() {
            Ok(XmlEvent::Start(e)) if local_name(e.name()) == "set" => {
                current = attributes(&e)?.get("id").cloned();
                if let Some(id) = &current {
                    sets.entry(id.clone()).or_default();
                }
            }
            Ok(XmlEvent::End(e)) if local_name(e.name()) == "set" => current = None,
            Ok(XmlEvent::Empty(e)) | Ok(XmlEvent::Start(e)) if local_name(e.name()) == "par" => {
                let a = attributes(&e)?;
                if let (Some(set), Some(name), Some(value)) =
                    (current.as_ref(), a.get("name"), a.get("value"))
                {
                    sets.entry(set.clone())
                        .or_default()
                        .insert(name.clone(), value.clone());
                }
            }
            Ok(XmlEvent::Eof) => break,
            Ok(_) => {}
            Err(e) => return Err(DydError::Xml(e.to_string())),
        }
    }
    Ok(ParDocument { sets })
}

pub fn parse_crv(text: &str) -> Result<Vec<Curve>, DydError> {
    let mut reader = Reader::from_str(text);
    let mut curves = Vec::new();
    loop {
        match reader.read_event() {
            Ok(XmlEvent::Empty(e)) | Ok(XmlEvent::Start(e)) if local_name(e.name()) == "curve" => {
                let a = attributes(&e)?;
                curves.push(Curve {
                    model: a.get("model").cloned().unwrap_or_default(),
                    variable: a.get("variable").cloned().unwrap_or_default(),
                });
            }
            Ok(XmlEvent::Eof) => break,
            Ok(_) => {}
            Err(e) => return Err(DydError::Xml(e.to_string())),
        }
    }
    Ok(curves)
}

/// Which Dynawo generator libraries this reader understands.
fn is_four_windings(lib: &str) -> bool {
    lib.starts_with(FOUR_WINDINGS)
}

fn is_three_windings(lib: &str) -> bool {
    lib.starts_with(THREE_WINDINGS)
}

const FOUR_WINDINGS: &str = "GeneratorSynchronousFourWindings";
const THREE_WINDINGS: &str = "GeneratorSynchronousThreeWindings";

fn is_generator(lib: &str) -> bool {
    lib.starts_with("GeneratorSynchronous")
}

/// What a generator's library names behind the machine: its regulators, or
/// nothing for a bare one.
fn regulators(lib: &str) -> &str {
    lib.strip_prefix(FOUR_WINDINGS)
        .or_else(|| lib.strip_prefix(THREE_WINDINGS))
        .unwrap_or(lib)
}

fn need(par: &ParDocument, id: &str, set: &str, name: &str) -> Result<f64, DydError> {
    par.number(set, name)
        .ok_or_else(|| DydError::MissingParameter {
            id: id.to_string(),
            set: set.to_string(),
            name: name.to_string(),
        })
}

/// Turns a `.dyd`/`.par` pair into [`UnitSpec`]s.
///
/// `bus_of` maps a `staticId` — or, for a standalone case that has none, the
/// model's own `id` — to a bus index. That correspondence is what the IIDM half
/// of a coupled case carries, and this reader does not attempt to invent it.
/// `s_base` is the network's own base, needed for the one inferred conversion
/// the module doc describes.
pub fn to_units(
    dyd: &DydDocument,
    par: &ParDocument,
    bus_of: &HashMap<String, usize>,
    s_base: f64,
) -> Result<(Vec<UnitSpec>, Vec<DydWarning>), DydError> {
    let mut warnings = Vec::new();
    let mut units = Vec::new();

    for model in &dyd.models {
        if !is_generator(&model.lib) {
            continue;
        }
        if !is_four_windings(&model.lib) && !is_three_windings(&model.lib) {
            warnings.push(DydWarning::UnsupportedLib {
                id: model.id.clone(),
                lib: model.lib.clone(),
            });
            continue;
        }
        let set = model
            .par_id
            .clone()
            .ok_or_else(|| DydError::NoParameterSet {
                id: model.id.clone(),
            })?;
        if !par.sets.contains_key(&set) {
            return Err(DydError::UnknownParameterSet {
                id: model.id.clone(),
                par_id: set,
            });
        }
        // A model attached to an IIDM network names the element it sits on; a
        // standalone case — DynaSwing's own examples are all standalone — has
        // no static half to attach to and is identified by its own id. Falling
        // back rather than refusing is what lets one reader serve both.
        let static_id = model.static_id.clone().unwrap_or_else(|| model.id.clone());
        let &bus = bus_of
            .get(&static_id)
            .ok_or_else(|| DydError::UnknownStaticId {
                id: model.id.clone(),
                static_id: static_id.clone(),
            })?;

        let g = |name: &str| need(par, &model.id, &set, name);
        // Dynawo states the machine's rating as its apparent-power nominal, and
        // puts every reactance on that base — the same convention every model
        // here already expects.
        //
        // A three-windings set carries no `XpqPu` and no `Tpq0`, because a
        // salient-pole rotor has no q-axis transient to have a time constant
        // for. That absence *is* the model, so the reader keys on the library
        // name rather than on which parameters happen to be present.
        let number = |name: &str| par.number(&set, name).unwrap_or(0.0);
        let saturation = Saturation {
            md: number("generator_md"),
            mq: number("generator_mq"),
            nd: number("generator_nd"),
            nq: number("generator_nq"),
        };
        let saturates = saturation.md != 0.0 || saturation.mq != 0.0;
        let machine = if is_three_windings(&model.lib) {
            let machine = GenSalientParams {
                h: g("generator_H")?,
                d: g("generator_DPu")?,
                ra: g("generator_RaPu")?,
                xd: g("generator_XdPu")?,
                xq: g("generator_XqPu")?,
                xdp: g("generator_XpdPu")?,
                xdpp: g("generator_XppdPu")?,
                xqpp: g("generator_XppqPu")?,
                xl: g("generator_XlPu")?,
                td0p: g("generator_Tpd0")?,
                td0pp: g("generator_Tppd0")?,
                tq0pp: g("generator_Tppq0")?,
                mbase: g("generator_SNom")?,
            };
            if saturates {
                MachineSpec::GenSalientSaturated(GenSalientSaturatedParams {
                    machine,
                    saturation,
                })
            } else {
                MachineSpec::GenSalient(machine)
            }
        } else {
            let machine = GenRoundParams {
                h: g("generator_H")?,
                d: g("generator_DPu")?,
                ra: g("generator_RaPu")?,
                xd: g("generator_XdPu")?,
                xq: g("generator_XqPu")?,
                xdp: g("generator_XpdPu")?,
                xqp: g("generator_XpqPu")?,
                xdpp: g("generator_XppdPu")?,
                xqpp: g("generator_XppqPu")?,
                xl: g("generator_XlPu")?,
                td0p: g("generator_Tpd0")?,
                tq0p: g("generator_Tpq0")?,
                td0pp: g("generator_Tppd0")?,
                tq0pp: g("generator_Tppq0")?,
                mbase: g("generator_SNom")?,
            };
            if saturates {
                MachineSpec::GenRoundSaturated(GenRoundSaturatedParams {
                    machine,
                    saturation,
                })
            } else {
                MachineSpec::GenRound(machine)
            }
        };

        // Its impedance is on the transformer's own rating and the network side's
        // base voltage; the machine wants it on the machine's.
        let (r, x) = (number("generator_RTfPu"), number("generator_XTfPu"));
        let step_up = if r > 0.0 || x > 0.0 {
            let hv = g("generator_UNomHV")? / g("generator_UBaseHV")?;
            let lv = g("generator_UNomLV")? / g("generator_UBaseLV")?;
            if (hv / lv - 1.0).abs() > 1e-9 {
                warnings.push(DydWarning::RatioIgnored {
                    id: model.id.clone(),
                    ratio: hv / lv,
                });
            }
            let k = hv * hv * g("generator_SNom")? / g("generator_SnTfo")?;
            Some(StepUp { r: r * k, x: x * k })
        } else {
            None
        };

        let (mut avr, mut gov) = (None, None);
        if !matches!(regulators(&model.lib), "" | "ProportionalRegulations") {
            warnings.push(DydWarning::RegulatorsIgnored {
                id: model.id.clone(),
                lib: model.lib.clone(),
            });
        }
        if regulators(&model.lib) == "ProportionalRegulations" {
            let base = par.number(&set, "generator_ExcitationPu");
            if let Some(base) = base.filter(|b| *b != NO_LOAD_BASE) {
                warnings.push(DydWarning::FieldVoltageBase {
                    id: model.id.clone(),
                    base,
                });
            }

            // The field-voltage ceiling is carried straight through: gridoxide's
            // own initialization reproduces Dynawo's `efdPu` exactly, so the two
            // agree on what a per-unit field voltage is. See
            // `tests/dynamics_reference_test.rs`.
            avr = Some(AvrSpec::VrProportional {
                k: g("voltageRegulator_Gain")?,
                limits: Limits {
                    min: par.number(&set, "voltageRegulator_EfdMinPu"),
                    max: par.number(&set, "voltageRegulator_EfdMaxPu"),
                },
            });

            // The governor's per unit is the turbine's: see the module doc.
            let k_gover = g("governor_KGover")?;
            let p_nom = g("governor_PNom")?;
            let p_turbine = par.number(&set, "generator_PNomTurb").unwrap_or(p_nom);
            let limit = |name| (par.number(&set, name)).map(|p| p / p_nom * p_turbine / s_base);
            gov = Some(GovSpec::GoverProportional {
                k: k_gover * p_turbine / s_base,
                limits: Limits {
                    min: limit("governor_PMin"),
                    max: limit("governor_PMax"),
                },
            });
        }

        units.push(UnitSpec {
            id: model.id.clone(),
            bus,
            p: None,
            q: None,
            machine,
            avr,
            gov,
            pss: None,
            step_up,
        });
    }

    Ok((units, warnings))
}

/// `generator_ExcitationPu` for a field voltage of one per unit giving nominal
/// voltage at no load, without saturation: the per unit used here.
const NO_LOAD_BASE: f64 = 1.0;

/// The voltage a `LoadAlphaBeta` becomes a constant impedance below, per unit.
/// Dynawo has none; a bus this low is faulted, and what its load draws is
/// nothing beside the fault.
const LOAD_CUTOFF: f64 = 1e-3;

/// The two exponents Dynawo's network model gives the loads `dyd` has no model
/// for, if the case's parameters have its set.
///
/// The set's id is stated in the `.jobs` file alone, so it is told by
/// `load_isControllable`, a parameter only the network model has. A network
/// whose loads recover with time, or are controlled, has no such exponents.
fn network_exponents(par: &ParDocument) -> Option<[f64; 2]> {
    let is = |set: &HashMap<String, String>, name: &str| {
        set.get(name).map(|v| v.trim().eq_ignore_ascii_case("true"))
    };
    let mut sets = (par.sets.iter()).filter(|(_, set)| {
        is(set, "load_isControllable") == Some(false) && is(set, "load_isRestorative") != Some(true)
    });
    let (id, _) = sets.next()?;
    // With two of them there is no telling which the network takes.
    if sets.next().is_some() {
        return None;
    }
    Some([par.number(id, "load_alpha")?, par.number(id, "load_beta")?])
}

/// The loads that follow the voltage by exponents: those with such a model in
/// `dyd`, each at the bus of the static load it names, and those with no model
/// at all where the network's parameters say how they follow it. Their terminal
/// power is the static load's.
fn to_loads(
    dyd: &DydDocument,
    par: &ParDocument,
    loads: &[StaticLoad],
) -> Result<Vec<(LoadSpec, Complex<f64>)>, DydError> {
    let mut out = Vec::new();
    for model in dyd.models.iter().filter(|m| m.lib == LOAD_ALPHA_BETA) {
        let id = model.id.clone();
        let set = (model.par_id.clone()).ok_or(DydError::NoParameterSet { id: id.clone() })?;
        if !par.sets.contains_key(&set) {
            return Err(DydError::UnknownParameterSet { id, par_id: set });
        }
        let static_id = model.static_id.as_ref().unwrap_or(&model.id);
        let Some(load) = loads.iter().find(|l| l.id == *static_id) else {
            let static_id = static_id.clone();
            return Err(DydError::UnknownStaticId { id, static_id });
        };
        let exponents = [
            need(par, &id, &set, "load_alpha")?,
            need(par, &id, &set, "load_beta")?,
        ];
        let spec = LoadSpec {
            id,
            bus: load.bus,
            p: Some(load.s.re),
            q: Some(load.s.im),
            zip: None,
            exponents: Some(exponents),
            cutoff: LOAD_CUTOFF,
        };
        out.push((spec, load.s));
    }
    if let Some(exponents) = network_exponents(par) {
        let modelled: HashSet<&String> = (dyd.models.iter())
            .map(|m| m.static_id.as_ref().unwrap_or(&m.id))
            .collect();
        for load in loads.iter().filter(|l| !modelled.contains(&l.id)) {
            let spec = LoadSpec {
                id: load.id.clone(),
                bus: load.bus,
                p: Some(load.s.re),
                q: Some(load.s.im),
                zip: None,
                exponents: Some(exponents),
                cutoff: LOAD_CUTOFF,
            };
            out.push((spec, load.s));
        }
    }
    Ok(out)
}

const LOAD_ALPHA_BETA: &str = "LoadAlphaBeta";

/// How to run a Dynawo case.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CaseOptions {
    /// Nominal frequency, Hz.
    pub f_nom: f64,
    /// Carry the rotor speed on the machines' speed-voltage terms, as Dynawo's
    /// own machines always do. See
    /// [`machine`](crate::dynamics::models::machine).
    pub speed_voltages: bool,
}

impl Default for CaseOptions {
    fn default() -> Self {
        Self {
            f_nom: 50.0,
            speed_voltages: true,
        }
    }
}

/// A load as the static network states it.
#[derive(Clone, Debug, PartialEq)]
pub struct StaticLoad {
    pub id: String,
    pub bus: usize,
    /// What it injects, per unit: negative for one that draws power.
    pub s: Complex<f64>,
}

/// The static network a Dynawo case's dynamic models attach to, in whatever
/// format it arrived — [`iidm::dynamics::load_case`](crate::iidm::dynamics::load_case)
/// fills one from an IIDM file.
pub struct StaticNetwork<'a> {
    pub buses: &'a [Bus],
    pub lines: &'a [Line],
    pub transformers: &'a [Transformer],
    pub shunts: &'a [ShuntAdm],
    pub base_mva: f64,
    /// Generator id → its bus. The `staticId` on a `blackBoxModel` names a
    /// generator, not a bus, so this is the map a dynamic model is placed by.
    pub generators: HashMap<String, usize>,
    /// Every stated load: what comes off a bus's solved injection to leave its
    /// machine's.
    pub loads: Vec<StaticLoad>,
}

/// Builds a system ready to integrate from a case's static network and its
/// `.dyd`/`.par` pair.
///
/// [`to_units`] reads the dynamic models, and the `staticId` on each
/// `blackBoxModel` is the correspondence between them and the network.
///
/// # How each machine's terminal power is recovered, exactly
///
/// A dynamic study needs each machine's *own* terminal power, and a power flow
/// produces only its bus's total. For a Dynawo case that is not a guess: the
/// IIDM states every load's `p0`/`q0`, and those are precisely what went into
/// the bus's specification, so
///
/// ```text
/// machine's injection = bus's solved injection − the loads the file states there
/// ```
///
/// is exact for both active and reactive power, at a `PV` bus as much as a `PQ`
/// one. The one case it cannot resolve is **two machines on one bus**: their
/// share of the bus's solved reactive power is genuinely not in the file, only
/// the total is, so that is refused by name rather than split by a guess. It
/// is the same position `json::resolve_split` takes, reached from the other
/// direction.
///
/// # What is not carried over
///
/// Tap changers, whose dynamics this library does not model. A case that depends
/// on one is known in advance to diverge, and the warnings say so.
pub fn case_from_network(
    network: &StaticNetwork,
    dyd: &DydDocument,
    par: &ParDocument,
    opts: CaseOptions,
) -> Result<(super::DynamicSystem, Vec<DydWarning>), DydError> {
    let (units, mut warnings) = to_units(dyd, par, &network.generators, network.base_mva)?;

    // A model attached to a static element that is not a generator is a
    // dynamic model of something this library treats as static — the case's
    // tap-changing loads, most often. Their static data is still used, so the
    // network is right; what is lost is their dynamics, and that is worth
    // saying rather than leaving to be noticed.
    for model in dyd
        .models
        .iter()
        .filter(|m| m.static_id.is_some() && !is_generator(&m.lib) && m.lib != LOAD_ALPHA_BETA)
    {
        warnings.push(DydWarning::UnsupportedLib {
            id: model.id.clone(),
            lib: model.lib.clone(),
        });
    }

    let report = crate::powerflow::run_power_flow(
        network.buses.to_vec(),
        crate::powerflow::NetworkView {
            lines: network.lines,
            transformers: network.transformers,
            shunts: network.shunts,
            ..Default::default()
        },
        PowerFlowOptions::default(),
    );
    if report.stats.status != SolveStatus::Converged {
        return Err(DydError::PowerFlow(report.stats.status));
    }
    let buses = report.buses;

    let ybus = admittance_matrix(
        buses.len(),
        network.lines,
        network.transformers,
        network.shunts,
    );
    let (p_calc, q_calc) = power_injections(&buses, &ybus);

    // Loads are stated, so they come off exactly; whatever is left at a bus is
    // its machine's.
    let mut machine_share: HashMap<usize, Complex<f64>> = HashMap::new();
    for unit in &units {
        machine_share
            .entry(unit.bus)
            .or_insert_with(|| Complex::new(p_calc[unit.bus], q_calc[unit.bus]));
    }
    for load in &network.loads {
        if let Some(share) = machine_share.get_mut(&load.bus) {
            *share -= load.s;
        }
    }

    let mut per_bus: HashMap<usize, Vec<String>> = HashMap::new();
    for unit in &units {
        per_bus.entry(unit.bus).or_default().push(unit.id.clone());
    }
    for (&bus, models) in &per_bus {
        if models.len() > 1 {
            return Err(DydError::SharedBus {
                bus,
                models: models.clone(),
            });
        }
    }

    let mut devices = Vec::with_capacity(units.len());
    for unit in units {
        let model = unit
            .clone()
            .into_model(network.base_mva, opts.f_nom, opts.speed_voltages)
            .map_err(|e| DydError::Build(e.to_string()))?;
        devices.push(DeviceSpec {
            id: unit.id.clone(),
            bus: unit.bus,
            s: machine_share[&unit.bus],
            model,
        });
    }
    for (load, s) in to_loads(dyd, par, &network.loads)? {
        let model = load.build().map_err(|e| DydError::Build(e.to_string()))?;
        devices.push(DeviceSpec {
            id: load.id,
            bus: load.bus,
            s,
            model,
        });
    }

    let system = build(SystemSpec {
        buses: &buses,
        lines: network.lines,
        transformers: network.transformers,
        shunts: network.shunts,
        devices,
        fixed_buses: Vec::new(),
    })
    .map_err(|e| DydError::Build(e.to_string()))?;

    Ok((system, warnings))
}
