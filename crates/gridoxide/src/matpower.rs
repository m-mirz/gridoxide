//! MATPOWER case import (`.m`).
//!
//! MATPOWER's case format is a MATLAB function that assigns literal matrices
//! to the fields of a struct `mpc`: `mpc.baseMVA`, `mpc.bus`, `mpc.gen` and
//! `mpc.branch` are what a power flow needs, and the only fields read here.
//! Before this module, gridoxide reached MATPOWER only through
//! `python/gridoxide/matpower.py`, which converts a case into PGM JSON. That
//! path cannot carry a MATPOWER case exactly: PGM has no slack bus, only a
//! `source` behind a short-circuit impedance, so the reference bus ends up
//! behind an impedance it does not have, off its voltage setpoint by however
//! much current it carries; and PGM's transformer `clock` holds a phase shift
//! only in multiples of 30°. Read directly, neither loss happens.
//!
//! # The problem MATPOWER solves, and so this importer
//!
//! The rules are `runpf`'s, from MATPOWER's `bustypes`, `ext2int` and
//! `makeSbus`/`makeYbus`:
//!
//! - **Isolated buses** (type 4) take no part: they, every branch touching
//!   one and every generator at one are left out of the solve. The bus stays
//!   in the bus list, as an island with no reference, which the solver
//!   reports at zero voltage.
//! - **Out-of-service** branches (`BR_STATUS = 0`) and generators
//!   (`GEN_STATUS <= 0`) are dropped.
//! - **Bus types**: a reference bus (3) or PV bus (2) keeps its type only with
//!   an online generator; without one it is solved as PQ. If no reference bus
//!   remains, the first PV bus becomes the reference, as `bustypes` does.
//! - **Injections**: every online generator adds `Pg + jQg` at its bus and
//!   every bus subtracts `Pd + jQd`. A generator on a PQ bus is therefore a
//!   fixed injection; on a PV or reference bus its `Qg` is overwritten by the
//!   solve anyway.
//! - **Setpoints**: a PV or reference bus holds the `Vg` of its generators —
//!   the last online one in file order, as `V0(gbus) = gen(on, VG)` assigns —
//!   and never the bus's own `Vm`, which MATPOWER reads only as a starting
//!   value. The reference bus holds its `Va` as the angle reference.
//! - **Branches** are MATPOWER's π-model: series `1/(r + jx)`, total charging
//!   `b` split over both ends, and on the from side an ideal transformer of
//!   complex ratio `τ·e^{jθ}` (`RATIO`, 0 meaning 1, and `ANGLE` in degrees).
//!   That is exactly [`network::branch_calc_param`](crate::network::branch_calc_param)'s
//!   two-winding model, so a branch with a ratio or a shift becomes a
//!   [`Transformer`] and the rest a [`Line`].
//! - **Shunts**: `Gs + jBs` (MW and MVAr consumed at 1 p.u.) become a shunt
//!   admittance on the bus.
//!
//! Reactive limits (`Qmax`, `Qmin`) are carried on each bus, summed over its
//! online generators, and enforced only if a caller asks for it.
//!
//! # Optimal power flow
//!
//! [`to_model`] reads what MATPOWER's `runopf` does: the
//! columns above plus `mpc.gencost`, bus voltage limits (`VMAX`, `VMIN`),
//! generator output limits (`PMAX`, `PMIN`, `QMAX`, `QMIN`), `RATE_A` as an
//! apparent-power limit at both ends (0 unlimited) and the branch
//! angle-difference limits `ANGMIN`/`ANGMAX`.
//! [`opf::from_model`](crate::opf::from_model) solves it. Costs are polynomial up
//! to quadratic or piecewise linear, one row per generator; reactive-power costs
//! are not read.
//!
//! Every value is per unit on the case's own `baseMVA`, so a mismatch
//! tolerance means the same thing it does to MATPOWER. Starting values are a
//! flat start: 1 p.u. and zero angle, except where the case fixes a setpoint.
//!
//! # What is refused
//!
//! A case file is MATLAB code, and some cases finish with code that edits the
//! matrices they just wrote — `case33bw` converts its loads from kW and its
//! impedances from ohms that way. Reading the literals and ignoring the code
//! would solve a different network without a word, so an assignment to
//! `mpc.bus`, `mpc.gen`, `mpc.branch` or `mpc.baseMVA` that is not a literal
//! is an error. So is a version-1 case, whose layout differs, and a binary
//! `.mat` file.

use std::collections::HashMap;
use std::path::Path;

use num_complex::Complex;

use crate::model::{Kind, Note};
use crate::network::ShuntAdm;
use crate::network::{Bus, BusType, Line, Transformer};

// Column indices, from MATPOWER's `idx_bus`, `idx_gen` and `idx_brch`.
const BUS_I: usize = 0;
const BUS_TYPE: usize = 1;
const PD: usize = 2;
const QD: usize = 3;
const GS: usize = 4;
const BS: usize = 5;
const VA: usize = 8;
const BASE_KV: usize = 9;
const BUS_COLUMNS: usize = 10;
const VMAX: usize = 11;
const VMIN: usize = 12;

const GEN_BUS: usize = 0;
const PG: usize = 1;
const QG: usize = 2;
const QMAX: usize = 3;
const QMIN: usize = 4;
const VG: usize = 5;
const GEN_STATUS: usize = 7;
const GEN_COLUMNS: usize = 8;
const PMAX: usize = 8;
const PMIN: usize = 9;

const F_BUS: usize = 0;
const T_BUS: usize = 1;
const BR_R: usize = 2;
const BR_X: usize = 3;
const BR_B: usize = 4;
const TAP: usize = 8;
const SHIFT: usize = 9;
const BR_STATUS: usize = 10;
const BRANCH_COLUMNS: usize = 11;
const RATE_A: usize = 5;
const ANGMIN: usize = 11;
const ANGMAX: usize = 12;

// From MATPOWER's `idx_cost`.
const MODEL: usize = 0;
const NCOST: usize = 3;
const COST: usize = 4;
const PW_LINEAR: f64 = 1.0;
const POLYNOMIAL: f64 = 2.0;

const PQ: f64 = 1.0;
const PV: f64 = 2.0;
const REF: f64 = 3.0;
const NONE: f64 = 4.0;

#[derive(Debug)]
pub enum MatpowerError {
    Io(std::io::Error),
    /// Text that is not what a MATPOWER case can contain at that point.
    Parse {
        line: usize,
        message: String,
    },
    /// One of the four fields a power flow needs was never assigned.
    Missing(&'static str),
    /// A row with fewer columns than the format requires.
    ShortRow {
        matrix: &'static str,
        row: usize,
        columns: usize,
        required: usize,
    },
    /// A generator or branch naming a bus the bus matrix does not define.
    UnknownBus {
        matrix: &'static str,
        row: usize,
        bus: f64,
    },
    /// Something the file says that this importer will not read rather than
    /// read wrongly — see the module documentation.
    Unsupported(String),
    /// A measurement [`add_measurements`] cannot place on the case.
    Measurement(String),
}

impl std::fmt::Display for MatpowerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MatpowerError::Io(e) => write!(f, "{e}"),
            MatpowerError::Parse { line, message } => write!(f, "line {line}: {message}"),
            MatpowerError::Missing(field) => write!(f, "the case never assigns mpc.{field}"),
            MatpowerError::ShortRow {
                matrix,
                row,
                columns,
                required,
            } => write!(
                f,
                "mpc.{matrix} row {row} has {columns} columns, at least {required} are required"
            ),
            MatpowerError::UnknownBus { matrix, row, bus } => {
                write!(
                    f,
                    "mpc.{matrix} row {row} names bus {bus}, which mpc.bus does not define"
                )
            }
            MatpowerError::Unsupported(what) => write!(f, "{what}"),
            MatpowerError::Measurement(what) => write!(f, "{what}"),
        }
    }
}

impl std::error::Error for MatpowerError {}

impl From<std::io::Error> for MatpowerError {
    fn from(e: std::io::Error) -> Self {
        MatpowerError::Io(e)
    }
}

/// The matrices of a case, as written. Rows keep every column the file gave.
#[derive(Clone, Debug, Default)]
pub struct MatpowerCase {
    pub base_mva: f64,
    pub bus: Vec<Vec<f64>>,
    pub gens: Vec<Vec<f64>>,
    pub branch: Vec<Vec<f64>>,
    /// `mpc.gencost`, if the case has one; only an OPF reads it.
    pub gencost: Option<Vec<Vec<f64>>>,
}

/// A case converted for the solver, per unit on [`base_mva`](Self::base_mva).
#[derive(Clone, Debug)]
pub struct MatpowerNetwork {
    /// One per row of `mpc.bus`, in file order, isolated buses included.
    pub buses: Vec<Bus>,
    pub lines: Vec<Line>,
    pub transformers: Vec<Transformer>,
    pub shunts: Vec<ShuntAdm>,
    pub base_mva: f64,
    /// Bus index → MATPOWER bus number (`BUS_I`).
    pub bus_numbers: Vec<u64>,
    /// Flat branch index (lines first, then transformers) → 0-based row of
    /// `mpc.branch`. Out-of-service branches have no index.
    pub branch_rows: Vec<usize>,
    /// Bus index → per-unit active generation of its online generators, kept
    /// apart from the net injection [`Bus::p_spec`] folds it into.
    pub generation: Vec<f64>,
    /// What the conversion decided on the case's behalf.
    pub notes: Vec<Note>,
}

/// Reads a MATPOWER `.m` case into the solver's model.
pub fn read(path: impl AsRef<Path>) -> Result<MatpowerNetwork, MatpowerError> {
    let path = path.as_ref();
    if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("mat"))
    {
        return Err(MatpowerError::Unsupported(format!(
            "{} is a binary .mat file; only the .m text format is read",
            path.display()
        )));
    }
    let text = std::fs::read_to_string(path)?;
    to_network(&parse(&text)?)
}

/// Parses the text of a MATPOWER `.m` case.
pub fn parse(text: &str) -> Result<MatpowerCase, MatpowerError> {
    let code = strip_comments(text);
    let mut case = MatpowerCase::default();
    let (mut base_mva, mut bus, mut gens, mut branch, mut gencost) = (None, None, None, None, None);

    let bytes = code.as_bytes();
    let mut i = 0;
    while let Some(found) = code[i..].find("mpc.") {
        let start = i + found;
        i = start + 4;
        // Only where a statement begins: `xmpc.` or `a = mpc.bus(…)` is not
        // an assignment to the case.
        let before = code[..start].trim_end_matches([' ', '\t']);
        if !(before.is_empty() || before.ends_with(['\n', ';', ','])) {
            continue;
        }
        let name_end = code[i..]
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .map_or(code.len(), |n| i + n);
        let name = &code[i..name_end];
        let line = line_of(&code, start);
        let mut j = skip_blanks(bytes, name_end);
        let read = matches!(
            name,
            "bus" | "gen" | "branch" | "gencost" | "baseMVA" | "version"
        );
        if j >= bytes.len() || bytes[j] != b'=' || bytes.get(j + 1) == Some(&b'=') {
            if read {
                return Err(MatpowerError::Unsupported(format!(
                    "line {line}: mpc.{name} is modified by MATLAB code, which this importer \
                     does not run; use a case that states the matrices as plain data"
                )));
            }
            continue;
        }
        j = skip_blanks(bytes, j + 1);
        match name {
            "bus" | "gen" | "branch" | "gencost" => {
                if bytes.get(j) != Some(&b'[') {
                    return Err(MatpowerError::Unsupported(format!(
                        "line {line}: mpc.{name} is assigned an expression, not a literal \
                         matrix, and this importer does not run MATLAB code"
                    )));
                }
                let close =
                    code[j..]
                        .find(']')
                        .map(|n| j + n)
                        .ok_or_else(|| MatpowerError::Parse {
                            line,
                            message: format!("mpc.{name} has no closing ']'"),
                        })?;
                let rows = parse_matrix(&code[j + 1..close], line_of(&code, j))?;
                i = close + 1;
                match name {
                    "bus" => bus = Some(rows),
                    "gen" => gens = Some(rows),
                    "gencost" => gencost = Some(rows),
                    _ => branch = Some(rows),
                }
            }
            "baseMVA" => {
                let end = statement_end(&code, j);
                let value = code[j..end].trim();
                base_mva = Some(value.parse::<f64>().map_err(|_| {
                    MatpowerError::Unsupported(format!(
                        "line {line}: mpc.baseMVA = {value} is not a number"
                    ))
                })?);
                i = end;
            }
            "version" => {
                let end = statement_end(&code, j);
                let value = code[j..end].trim().trim_matches(['\'', '"']);
                if value != "2" {
                    return Err(MatpowerError::Unsupported(format!(
                        "line {line}: MATPOWER case format version {value}; only version 2 is read"
                    )));
                }
                i = end;
            }
            _ => {}
        }
    }

    case.base_mva = base_mva.ok_or(MatpowerError::Missing("baseMVA"))?;
    case.bus = bus.ok_or(MatpowerError::Missing("bus"))?;
    case.gens = gens.ok_or(MatpowerError::Missing("gen"))?;
    case.branch = branch.ok_or(MatpowerError::Missing("branch"))?;
    case.gencost = gencost;
    if case.base_mva.is_nan() || case.base_mva <= 0.0 {
        return Err(MatpowerError::Unsupported(format!(
            "mpc.baseMVA = {} is not positive",
            case.base_mva
        )));
    }
    check_columns("bus", &case.bus, BUS_COLUMNS)?;
    check_columns("gen", &case.gens, GEN_COLUMNS)?;
    check_columns("branch", &case.branch, BRANCH_COLUMNS)?;
    Ok(case)
}

/// Converts parsed matrices into the solver's model; see the module
/// documentation for the rules.
pub fn to_network(case: &MatpowerCase) -> Result<MatpowerNetwork, MatpowerError> {
    let base = case.base_mva;
    let n = case.bus.len();
    let mut index: HashMap<u64, usize> = HashMap::with_capacity(n);
    let mut bus_numbers = Vec::with_capacity(n);
    for (row, b) in case.bus.iter().enumerate() {
        let number = bus_number(b[BUS_I]).ok_or_else(|| MatpowerError::Parse {
            line: 0,
            message: format!("mpc.bus row {} has bus number {}", row + 1, b[BUS_I]),
        })?;
        if index.insert(number, row).is_some() {
            return Err(MatpowerError::Unsupported(format!(
                "mpc.bus defines bus {number} twice"
            )));
        }
        bus_numbers.push(number);
    }
    let resolve = |matrix: &'static str, row: usize, value: f64| {
        bus_number(value)
            .and_then(|b| index.get(&b).copied())
            .ok_or(MatpowerError::UnknownBus {
                matrix,
                row: row + 1,
                bus: value,
            })
    };
    let isolated: Vec<bool> = case.bus.iter().map(|b| b[BUS_TYPE] == NONE).collect();

    // Online generators, per bus.
    let mut gen_p = vec![0.0; n];
    let mut gen_q = vec![0.0; n];
    let mut q_max = vec![0.0; n];
    let mut q_min = vec![0.0; n];
    let mut vg: Vec<Option<f64>> = vec![None; n];
    for (row, g) in case.gens.iter().enumerate() {
        let at = resolve("gen", row, g[GEN_BUS])?;
        if g[GEN_STATUS] <= 0.0 || isolated[at] {
            continue;
        }
        gen_p[at] += g[PG];
        gen_q[at] += g[QG];
        q_max[at] += g[QMAX];
        q_min[at] += g[QMIN];
        vg[at] = Some(g[VG]);
    }

    let mut notes = Vec::new();
    let mut types: Vec<BusType> = case
        .bus
        .iter()
        .zip(&vg)
        .map(|(b, vg)| match (b[BUS_TYPE], vg) {
            (t, Some(_)) if t == REF => BusType::Slack,
            (t, Some(_)) if t == PV => BusType::PV,
            _ => BusType::PQ,
        })
        .collect();
    let demoted = case
        .bus
        .iter()
        .zip(&vg)
        .filter(|(b, vg)| (b[BUS_TYPE] == PV || b[BUS_TYPE] == REF) && vg.is_none())
        .count();
    if demoted > 0 {
        notes.push(Note::about(
            Kind::BusType,
            format!("{demoted} PV or reference bus(es) without an online generator solved as PQ"),
        ));
    }
    if !types.contains(&BusType::Slack)
        && let Some(first_pv) = types.iter().position(|t| *t == BusType::PV)
    {
        types[first_pv] = BusType::Slack;
        notes.push(Note::on(
            Kind::ReferenceChosen,
            format!("bus {}", bus_numbers[first_pv]),
            format!(
                "no reference bus with an online generator; bus {} (the first PV bus) is the \
                 reference",
                bus_numbers[first_pv]
            ),
        ));
    }
    let unknown_types = case
        .bus
        .iter()
        .filter(|b| ![PQ, PV, REF, NONE].contains(&b[BUS_TYPE]))
        .count();
    if unknown_types > 0 {
        notes.push(Note::about(
            Kind::BusType,
            format!("{unknown_types} bus(es) of an unknown type solved as PQ"),
        ));
    }

    let mut buses = Vec::with_capacity(n);
    let mut shunts = Vec::new();
    let mut generation = vec![0.0; n];
    for (i, b) in case.bus.iter().enumerate() {
        let bus_type = types[i];
        let regulated = bus_type != BusType::PQ;
        let (p, q) = if isolated[i] {
            (0.0, 0.0)
        } else {
            ((gen_p[i] - b[PD]) / base, (gen_q[i] - b[QD]) / base)
        };
        generation[i] = gen_p[i].max(0.0) / base;
        let mut bus = Bus {
            idx: i,
            bus_type,
            voltage_mag: if regulated { vg[i].unwrap_or(1.0) } else { 1.0 },
            voltage_ang: if bus_type == BusType::Slack {
                b[VA].to_radians()
            } else {
                0.0
            },
            p_spec: p,
            q_spec: q,
            q_min: if regulated {
                q_min[i] / base
            } else {
                f64::NEG_INFINITY
            },
            q_max: if regulated {
                q_max[i] / base
            } else {
                f64::INFINITY
            },
            u_rated: b[BASE_KV] * 1e3,
            zip_terms: Vec::new(),
        };
        // `QMAX`/`QMIN` bound each generator's own output, as MATPOWER's
        // `enforce_q_lims` reads them; the bus's demand is the rest of its net
        // injection.
        if regulated && !isolated[i] {
            bus.limit_net_of(-b[QD] / base);
        }
        buses.push(bus);
        if !isolated[i] && (b[GS] != 0.0 || b[BS] != 0.0) {
            shunts.push(ShuntAdm {
                at: i,
                y: Complex::new(b[GS], b[BS]) / base,
            });
        }
    }

    let mut lines = Vec::new();
    let mut transformers = Vec::new();
    let mut line_rows = Vec::new();
    let mut transformer_rows = Vec::new();
    for (row, br) in case.branch.iter().enumerate() {
        let from = resolve("branch", row, br[F_BUS])?;
        let to = resolve("branch", row, br[T_BUS])?;
        if br[BR_STATUS] == 0.0 || isolated[from] || isolated[to] {
            continue;
        }
        let (r, x, b) = (br[BR_R], br[BR_X], br[BR_B]);
        if br[TAP] == 0.0 && br[SHIFT] == 0.0 {
            lines.push(Line {
                from,
                to,
                r,
                x,
                b_shunt: b,
                g_shunt: 0.0,
            });
            line_rows.push(row);
        } else {
            let ratio = if br[TAP] == 0.0 { 1.0 } else { br[TAP] };
            transformers.push(Transformer {
                from,
                to,
                from_status: 1,
                to_status: 1,
                y_series: Complex::new(1.0, 0.0) / Complex::new(r, x),
                y_shunt: Complex::new(0.0, b),
                tap: Complex::from_polar(ratio, br[SHIFT].to_radians()),
            });
            transformer_rows.push(row);
        }
    }
    let isolated_count = isolated.iter().filter(|&&i| i).count();
    if isolated_count > 0 {
        notes.push(Note::about(
            Kind::Disconnected,
            format!(
                "{isolated_count} isolated bus(es) left out of the solve, with their branches and \
                 generators"
            ),
        ));
    }

    let mut branch_rows = line_rows;
    branch_rows.extend(transformer_rows);
    Ok(MatpowerNetwork {
        buses,
        lines,
        transformers,
        shunts,
        base_mva: base,
        bus_numbers,
        branch_rows,
        generation,
        notes,
    })
}

/// The case as a [`Model`](crate::model::Model): everything the file says about buses, generators,
/// branches and costs, isolated and out-of-service ones included.
///
/// - **Ids** are the matrix and the bus number or the 1-based row: `bus 7`, `load 7`, `shunt 7`,
///   `gen 3`, `branch 3`.
/// - **Physical units** need a nominal voltage: a bus with `BASE_KV` 0, which some cases have, is
///   taken to be at 1 kV, and its set-points and limits then read as per unit.
/// - **Branches** with a ratio or a shift, or between buses of different nominal voltage, are
///   transformers, the others lines.
/// - **Generators** hold their `VG` at a PV or reference bus; at a PQ bus they feed in `QG`, as
///   `runpf` has it.
/// - **Costs** that cannot be read leave the generator without one, with a note, since only an
///   optimal power flow needs them.
pub fn to_model(case: &MatpowerCase) -> Result<crate::model::Model, MatpowerError> {
    use crate::model::{Generator, Load, Model, Node, Shunt};

    let mut model = Model::new(case.base_mva);
    let base = case.base_mva;
    let limit = |row: &[f64], column: usize| row.get(column).copied().filter(|v| v.is_finite());

    let mut without_kv = 0;
    let mut held = std::collections::HashSet::new();
    for (row, b) in case.bus.iter().enumerate() {
        let number = bus_number(b[BUS_I]).ok_or_else(|| MatpowerError::Parse {
            line: 0,
            message: format!("mpc.bus row {} has bus number {}", row + 1, b[BUS_I]),
        })?;
        let kv = if b[BASE_KV] > 0.0 {
            b[BASE_KV]
        } else {
            without_kv += 1;
            1.0
        };
        let id = format!("bus {number}");
        let node = Node {
            v_min: limit(b, VMIN).map(|v| v * kv),
            v_max: limit(b, VMAX).map(|v| v * kv),
            reference: (b[BUS_TYPE] == REF).then_some(b[VA]),
            in_service: b[BUS_TYPE] != NONE,
            ..Node::new(kv)
        };
        if model.nodes.insert(&id, node).is_some() {
            return Err(MatpowerError::Unsupported(format!(
                "mpc.bus defines bus {number} twice"
            )));
        }
        if b[BUS_TYPE] == PV || b[BUS_TYPE] == REF {
            held.insert(number);
        }
        if b[PD] != 0.0 || b[QD] != 0.0 {
            model
                .loads
                .insert(format!("load {number}"), Load::new(&id, b[PD], b[QD]));
        }
        if b[GS] != 0.0 || b[BS] != 0.0 {
            model.shunts.insert(
                format!("shunt {number}"),
                Shunt {
                    name: None,
                    node: id,
                    in_service: true,
                    g: b[GS] / (kv * kv),
                    b: b[BS] / (kv * kv),
                    zero: None,
                },
            );
        }
    }
    if without_kv > 0 {
        model.notes.push(Note::about(
            Kind::DefaultNominalVoltage,
            format!("{without_kv} bus(es) without a nominal voltage taken to be at 1 kV"),
        ));
    }
    let node = |matrix: &'static str, row: usize, value: f64| {
        bus_number(value)
            .and_then(|number| {
                let id = format!("bus {number}");
                let kv = model.nodes.get(&id)?.kv;
                Some((number, id, kv))
            })
            .ok_or(MatpowerError::UnknownBus {
                matrix,
                row: row + 1,
                bus: value,
            })
    };

    let mut notes = Vec::new();
    let costs = match &case.gencost {
        None => None,
        Some(_) => active_costs(case)
            .map_err(|e| {
                notes.push(Note::about(
                    Kind::CostsNotRead,
                    format!("no costs read: {e}"),
                ))
            })
            .ok(),
    };
    let mut generators = crate::model::Table::default();
    for (row, g) in case.gens.iter().enumerate() {
        let (number, at, kv) = node("gen", row, g[GEN_BUS])?;
        let cost = costs.and_then(|costs| {
            cost_curve(&costs[row], row)
                .map_err(|e| {
                    let id = format!("gen {}", row + 1);
                    notes.push(Note::on(
                        Kind::CostsNotRead,
                        id.clone(),
                        format!("{id} has no cost: {e}"),
                    ))
                })
                .ok()
        });
        generators.insert(
            format!("gen {}", row + 1),
            Generator {
                in_service: g[GEN_STATUS] > 0.0,
                voltage: held.contains(&number).then_some(g[VG] * kv),
                voltage_node: None,
                p_min: limit(g, PMIN),
                p_max: limit(g, PMAX),
                q_min: limit(g, QMIN),
                q_max: limit(g, QMAX),
                cost,
                ..Generator::new(at, g[PG], g[QG])
            },
        );
    }

    let mut lines = crate::model::Table::default();
    let mut transformers = crate::model::Table::default();
    for (row, br) in case.branch.iter().enumerate() {
        let (_, from, kv_from) = node("branch", row, br[F_BUS])?;
        let (_, to, kv_to) = node("branch", row, br[T_BUS])?;
        let id = format!("branch {}", row + 1);
        let ohm = kv_to * kv_to / base;
        let (r, x, b) = (br[BR_R] * ohm, br[BR_X] * ohm, br[BR_B] / ohm);
        let in_service = (br[BR_STATUS] != 0.0).into();
        let rating_mva = limit(br, RATE_A).filter(|rate| *rate > 0.0);
        let (angle_min, angle_max) = angle_range(br.get(ANGMIN).copied(), br.get(ANGMAX).copied());
        if br[TAP] == 0.0 && br[SHIFT] == 0.0 && kv_from == kv_to {
            lines.insert(
                id,
                crate::model::Line {
                    in_service,
                    b,
                    rating_mva,
                    angle_min,
                    angle_max,
                    ..crate::model::Line::new(from, to, r, x)
                },
            );
        } else {
            let ratio = if br[TAP] == 0.0 { 1.0 } else { br[TAP] };
            transformers.insert(
                id,
                crate::model::Transformer {
                    in_service,
                    b,
                    shift: br[SHIFT],
                    rating_mva,
                    angle_min,
                    angle_max,
                    ..crate::model::Transformer::new(from, to, [kv_from * ratio, kv_to], r, x)
                },
            );
        }
    }
    model.generators = generators;
    model.lines = lines;
    model.transformers = transformers;
    model.notes.extend(notes);
    Ok(model)
}

/// A bus number as MATPOWER writes it: a positive whole number.
fn bus_number(value: f64) -> Option<u64> {
    (value >= 1.0 && value.fract() == 0.0 && value < u64::MAX as f64).then_some(value as u64)
}

fn check_columns(
    matrix: &'static str,
    rows: &[Vec<f64>],
    required: usize,
) -> Result<(), MatpowerError> {
    match rows.iter().position(|r| r.len() < required) {
        Some(row) => Err(MatpowerError::ShortRow {
            matrix,
            row: row + 1,
            columns: rows[row].len(),
            required,
        }),
        None => Ok(()),
    }
}

/// The text with every `%` comment removed and every `...` continuation
/// joined, line structure otherwise kept so positions still map to lines.
fn strip_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for line in text.lines() {
        let mut quoted = false;
        let mut end = line.len();
        for (k, c) in line.char_indices() {
            match c {
                '\'' => quoted = !quoted,
                '%' if !quoted => {
                    end = k;
                    break;
                }
                _ => {}
            }
        }
        let code = &line[..end];
        match code.find("...") {
            // A continuation: the next line carries on this one, and the rest
            // of this one is a comment. A vertical tab stands in for the line
            // break — blank to the tokenizer, still a line to `line_of`.
            Some(dots) => {
                out.push_str(&code[..dots]);
                out.push(CONTINUED);
            }
            None => {
                out.push_str(code);
                out.push('\n');
            }
        }
    }
    out
}

/// The line break of a `...` continuation, after [`strip_comments`].
const CONTINUED: char = '\x0b';

/// Rows of a matrix literal: separated by `;` or a newline, columns by
/// blanks or commas.
fn parse_matrix(body: &str, first_line: usize) -> Result<Vec<Vec<f64>>, MatpowerError> {
    let mut rows = Vec::new();
    let mut line = first_line;
    for (k, chunk) in body.split('\n').enumerate() {
        if k > 0 {
            line += 1;
        }
        let continued = chunk.matches(CONTINUED).count();
        for row in chunk.split(';') {
            let values = row
                .split(|c: char| c.is_whitespace() || c == ',')
                .filter(|t| !t.is_empty())
                .map(|t| {
                    t.parse::<f64>().map_err(|_| MatpowerError::Parse {
                        line,
                        message: format!("`{t}` is not a number"),
                    })
                })
                .collect::<Result<Vec<f64>, _>>()?;
            if !values.is_empty() {
                rows.push(values);
            }
        }
        line += continued;
    }
    Ok(rows)
}

fn skip_blanks(bytes: &[u8], mut j: usize) -> usize {
    while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
        j += 1;
    }
    j
}

/// Where the statement starting at `j` ends: its `;` or the end of its line.
fn statement_end(code: &str, j: usize) -> usize {
    code[j..].find([';', '\n']).map_or(code.len(), |n| j + n)
}

fn line_of(code: &str, pos: usize) -> usize {
    code[..pos].matches(['\n', CONTINUED]).count() + 1
}

/// Adds a file's meters to a model made by [`to_model`].
///
/// Refused: a meter placed by CGMES `node` or `terminal`; at a bus or a branch row the case does not
/// have; on a row whose `from_bus` or `to_bus` is not what the file says. A refusal leaves the model
/// as it was.
pub fn add_measurements(
    model: &mut crate::model::Model,
    file: &[crate::measurement_file::FileMeasurement],
) -> Result<(), MatpowerError> {
    use crate::measurement_file::{Kind, Place, insert};
    use crate::model::{MeasuredAt, Measurement, Reading};

    let mut added = Vec::with_capacity(file.len());
    for (k, m) in file.iter().enumerate() {
        let refuse = |what: String| MatpowerError::Measurement(format!("measurement {k}: {what}"));
        let kind = m.kind.name();
        let (at, name) = match &m.at {
            Place::Bus(number) => {
                let id = format!("bus {number}");
                if !model.nodes.contains(&id) {
                    return Err(refuse(format!("mpc.bus has no bus {number}")));
                }
                (MeasuredAt::Bus(id.clone()), format!("{kind} {id}"))
            }
            Place::BranchRow {
                row,
                from_bus,
                to_bus,
            } => {
                let id = format!("branch {}", row + 1);
                let line = model.lines.get(&id).map(|l| (&l.from, &l.to));
                let ends = line.or_else(|| model.transformers.get(&id).map(|t| (&t.from, &t.to)));
                let Some((from, to)) = ends else {
                    let rows = model.lines.len() + model.transformers.len();
                    return Err(refuse(format!(
                        "branch row {row}, but mpc.branch has {rows} rows"
                    )));
                };
                for (end, said, is) in [("from_bus", from_bus, from), ("to_bus", to_bus, to)] {
                    if let Some(bus) = said
                        && bus_of_id(is) != Some(*bus)
                    {
                        return Err(refuse(format!(
                            "says branch row {row} has {end} {bus}, but the case's does not"
                        )));
                    }
                }
                let end = usize::from(matches!(m.kind, Kind::PTo | Kind::QTo));
                (
                    MeasuredAt::Branch {
                        id: id.clone(),
                        end,
                    },
                    format!("{kind} {id}"),
                )
            }
            Place::Node(id) | Place::Terminal(id) => {
                return Err(refuse(format!(
                    "placed on the CGMES mRID {id}; a MATPOWER case takes bus and branch_row"
                )));
            }
        };
        let value = Reading::One(m.value);
        let measurement = match (m.kind, at) {
            (Kind::Vm, MeasuredAt::Bus(id)) => {
                let kv = model.nodes.get(&id).expect("looked up above").kv;
                Measurement::voltage(id, m.value * kv, m.sigma * kv)
            }
            (Kind::PInj | Kind::PFrom | Kind::PTo, at) => {
                Measurement::power(at, Some(value), None, m.sigma)
            }
            (Kind::QInj | Kind::QFrom | Kind::QTo, at) => {
                Measurement::power(at, None, Some(value), m.sigma)
            }
            _ => {
                return Err(refuse(format!(
                    "{kind} is a CGMES meter; a MATPOWER case has no nodes or terminals"
                )));
            }
        };
        added.push((name, measurement));
    }
    for (id, m) in added {
        insert(&mut model.measurements, id, m);
    }
    Ok(())
}

/// The number of the bus that [`to_model`] made the node `id` of.
pub fn bus_of_id(id: &str) -> Option<u64> {
    id.strip_prefix("bus ")?.parse().ok()
}

/// A branch row's `ANGMIN` and `ANGMAX`, degrees, where they limit: a side that is 0 or at ±360
/// degrees or beyond does not, as `makeAang` reads it.
fn angle_range(min: Option<f64>, max: Option<f64>) -> (Option<f64>, Option<f64>) {
    (
        min.filter(|a| *a != 0.0 && *a > -360.0),
        max.filter(|a| *a != 0.0 && *a < 360.0),
    )
}

/// Moves what an OPF reads out of the `source` section of a converted case's `.gridox.json` file
/// into its own: `gencost` to [`costs`](crate::gridox_file::GridoxFile::costs), `ANGMIN` and
/// `ANGMAX` to [`angle_limits`](crate::gridox_file::GridoxFile::angle_limits). The other fields of
/// those rows, and a file of another format, stay as they are.
///
/// Costs move together or not at all: a grid priced in part has another optimum, and nothing to say
/// so. An error is why they did not. The angle limits have moved all the same.
#[cfg(feature = "opf")]
pub fn take_from_source(file: &mut crate::gridox_file::GridoxFile) -> Result<(), MatpowerError> {
    use crate::gridox_file::{BranchAngleLimit, MachineCost, Source, check_curve};

    let Some(source) = file.source.as_mut().filter(|s| s.format == "matpower") else {
        return Ok(());
    };
    for record in source.records.iter_mut().filter(|r| r.table == "branch") {
        let [branch] = &record.objects[..] else {
            continue;
        };
        let given = |name: &str| record.fields.get(name).and_then(number);
        let (min, max) = match angle_range(given("ANGMIN"), given("ANGMAX")) {
            (None, None) => continue,
            (Some(min), Some(max)) if min > max => continue,
            (min, max) if record.reversed => (max.map(|a| -a), min.map(|a| -a)),
            range => range,
        };
        file.angle_limits.push(BranchAngleLimit {
            branch: branch.clone(),
            min,
            max,
        });
        record.fields.remove("ANGMIN");
        record.fields.remove("ANGMAX");
    }

    let costs = |source: &Source| {
        let rows = source.records.iter().filter(|r| r.table == "gencost");
        rows.enumerate()
            .map(|(k, record)| {
                let [machine] = &record.objects[..] else {
                    return Err(MatpowerError::Unsupported(
                        "mpc.gencost has another number of rows than one or two per generator"
                            .into(),
                    ));
                };
                let of = |name: &str| record.fields.get(name).and_then(number);
                let mut row: Vec<f64> = ["MODEL", "STARTUP", "SHUTDOWN", "NCOST"]
                    .into_iter()
                    .map_while(of)
                    .collect();
                if let Some(serde_json::Value::Array(cost)) = record.fields.get("COST") {
                    row.extend(cost.iter().map_while(number));
                }
                check_columns("gencost", std::slice::from_ref(&row), COST)?;
                let cost = cost_curve(&row, k)?;
                check_curve(&cost).map_err(|e| {
                    MatpowerError::Unsupported(format!("mpc.gencost row {}: {e}", k + 1))
                })?;
                Ok(MachineCost {
                    machine: machine.clone(),
                    cost,
                })
            })
            .collect::<Result<Vec<_>, _>>()
    };
    let costs = costs(source);
    if let Ok(costs) = &costs
        && !costs.is_empty()
    {
        file.costs.extend(costs.iter().cloned());
        // MATPOWER's costs are in dollars.
        file.currency = Some("USD".into());
        for record in source.records.iter_mut().filter(|r| r.table == "gencost") {
            for name in ["MODEL", "NCOST", "COST"] {
                record.fields.remove(name);
            }
            // Of starting and stopping, only what costs anything.
            record.fields.retain(|_, v| number(v) != Some(0.0));
        }
    }
    source.records.retain(|r| !r.fields.is_empty());
    if source.records.is_empty() {
        file.source = None;
    }
    costs.map(|_| ())
}

/// A field of a source record as a number; those JSON has not are text.
#[cfg(feature = "opf")]
fn number(value: &serde_json::Value) -> Option<f64> {
    value.as_f64().or_else(|| value.as_str()?.parse().ok())
}

/// `mpc.gencost`, its rows checked to be one active-power cost per generator.
fn active_costs(case: &MatpowerCase) -> Result<&[Vec<f64>], MatpowerError> {
    let gencost = case
        .gencost
        .as_ref()
        .ok_or(MatpowerError::Missing("gencost"))?;
    if gencost.len() != case.gens.len() {
        return Err(MatpowerError::Unsupported(format!(
            "mpc.gencost has {} rows for {} generators; only active-power costs, one row \
             per generator, are read",
            gencost.len(),
            case.gens.len()
        )));
    }
    check_columns("gencost", gencost, COST)?;
    Ok(gencost)
}

/// A `gencost` row as a cost in MW, ascending coefficients.
fn cost_curve(row: &[f64], gen_row: usize) -> Result<crate::model::cost::CostCurve, MatpowerError> {
    use crate::model::cost::CostCurve;

    let count = row[NCOST];
    let values = |n: usize| {
        row.get(COST..COST + n).ok_or(MatpowerError::ShortRow {
            matrix: "gencost",
            row: gen_row + 1,
            columns: row.len(),
            required: COST + n,
        })
    };
    if !(count >= 0.0 && count.fract() == 0.0) {
        return Err(MatpowerError::Unsupported(format!(
            "mpc.gencost row {}: NCOST = {count}",
            gen_row + 1
        )));
    }
    let count = count as usize;
    match row[MODEL] {
        m if m == POLYNOMIAL => {
            // Highest degree first in the file.
            let mut coefficients: Vec<f64> = values(count)?.iter().rev().copied().collect();
            while coefficients.len() > 3 && coefficients.last() == Some(&0.0) {
                coefficients.pop();
            }
            if coefficients.len() > 3 {
                return Err(MatpowerError::Unsupported(format!(
                    "mpc.gencost row {}: a polynomial cost of degree {}; only up to \
                     quadratic is read",
                    gen_row + 1,
                    coefficients.len() - 1
                )));
            }
            Ok(CostCurve::Polynomial { coefficients })
        }
        m if m == PW_LINEAR => Ok(CostCurve::PiecewiseLinear {
            points: values(2 * count)?
                .chunks_exact(2)
                .map(|p| (p[0], p[1]))
                .collect(),
        }),
        m => Err(MatpowerError::Unsupported(format!(
            "mpc.gencost row {}: cost model {m}; only 1 (piecewise linear) and 2 \
             (polynomial) exist",
            gen_row + 1
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CASE: &str = "function mpc = tiny
%% a three-bus case
mpc.version = '2';
mpc.baseMVA = 100;
mpc.bus = [ % bus_i type Pd Qd Gs Bs area Vm Va baseKV zone Vmax Vmin
\t1\t3\t0\t0\t0\t0\t1\t1.02\t5\t230\t1\t1.1\t0.9;
\t2\t2\t20\t10\t0\t5\t1\t1\t0\t230\t1\t1.1\t0.9;
\t3\t1\t50, 20, 1, 0, 1, 1, 0, 230, 1, 1.1, 0.9
\t4\t4\t10\t0\t0\t0\t1\t1\t0\t230\t1\t1.1\t0.9;
];
mpc.gen = [
\t1\t0\t0\t300\t-300\t1.04\t100\t1;
\t2\t40\t5\t100\t-50\t1.01\t100\t1;
\t3\t10\t2\t9\t-9\t1.05\t100\t1;
\t4\t10\t2\t9\t-9\t1.05\t100\t1;
\t2\t99\t0\t9\t-9\t1.00\t100\t0;
];
mpc.branch = [
\t1\t2\t0.01\t0.1\t0.02\t0\t0\t0\t0\t0\t1;
\t2\t3\t0.01\t0.1\t0\t0\t0\t0\t0.98\t-3\t1;
\t1\t3\t0.01\t0.1\t0\t0\t0\t0\t0\t0\t0;
\t3\t4\t0.01\t0.1\t0\t0\t0\t0\t0\t0\t1;
];
";

    #[test]
    fn reads_the_matrices_as_written() {
        let case = parse(CASE).unwrap();
        assert_eq!(case.base_mva, 100.0);
        assert_eq!(case.bus.len(), 4);
        assert_eq!(case.bus[2][..4], [3.0, 1.0, 50.0, 20.0]);
        assert_eq!(case.gens.len(), 5);
        assert_eq!(case.branch.len(), 4);
    }

    #[test]
    fn converts_by_runpfs_rules() {
        let net = to_network(&parse(CASE).unwrap()).unwrap();
        assert_eq!(net.bus_numbers, [1, 2, 3, 4]);
        let [b1, b2, b3, b4] = &net.buses[..] else {
            panic!()
        };

        // Setpoints from the generators' Vg, never the bus's Vm; the
        // reference keeps its Va.
        assert_eq!(b1.bus_type, BusType::Slack);
        assert_eq!(b1.voltage_mag, 1.04);
        assert!((b1.voltage_ang - 5f64.to_radians()).abs() < 1e-15);
        assert_eq!(b2.bus_type, BusType::PV);
        assert_eq!(b2.voltage_mag, 1.01);
        assert_eq!(b2.voltage_ang, 0.0);
        // The offline generator at bus 2 adds nothing.
        assert!((b2.p_spec - (40.0 - 20.0) / 100.0).abs() < 1e-15);
        // Its generator's limits bound its own output: the bus's net
        // injection, demand included, ranges 10 Mvar lower.
        assert!((b2.q_max - (100.0 - 10.0) / 100.0).abs() < 1e-15);
        assert!((b2.q_min - (-50.0 - 10.0) / 100.0).abs() < 1e-15);

        // A generator on a PQ bus is a fixed injection, Q included.
        assert_eq!(b3.bus_type, BusType::PQ);
        assert_eq!(b3.voltage_mag, 1.0);
        assert!((b3.p_spec - (10.0 - 50.0) / 100.0).abs() < 1e-15);
        assert!((b3.q_spec - (2.0 - 20.0) / 100.0).abs() < 1e-15);
        assert_eq!(b3.q_max, f64::INFINITY);

        // The isolated bus keeps its place and nothing else.
        assert_eq!((b4.p_spec, b4.q_spec), (0.0, 0.0));

        // Gs/Bs per unit, isolated buses excepted.
        assert_eq!(net.shunts.len(), 2);
        assert_eq!(net.shunts[0].y, Complex::new(0.0, 0.05));
        assert_eq!(net.shunts[1].y, Complex::new(0.01, 0.0));

        // Out of service and touching an isolated bus: dropped. The tapped,
        // shifted branch is a transformer with its ratio on the from side.
        assert_eq!(net.lines.len(), 1);
        assert_eq!(net.lines[0].b_shunt, 0.02);
        assert_eq!(net.transformers.len(), 1);
        let t = &net.transformers[0];
        assert!((t.tap.norm() - 0.98).abs() < 1e-15);
        assert!((t.tap.arg() - (-3f64).to_radians()).abs() < 1e-15);
        assert_eq!(net.branch_rows, [0, 1]);
    }

    #[test]
    fn a_reference_bus_without_a_generator_hands_over_to_the_first_pv_bus() {
        let text = CASE.replace(
            "\t1\t0\t0\t300\t-300\t1.04\t100\t1;",
            "\t1\t0\t0\t300\t-300\t1.04\t100\t0;",
        );
        let net = to_network(&parse(&text).unwrap()).unwrap();
        assert_eq!(net.buses[0].bus_type, BusType::PQ);
        assert_eq!(net.buses[1].bus_type, BusType::Slack);
        assert!(net.notes.iter().any(|n| n.kind == Kind::ReferenceChosen));
    }

    #[test]
    fn code_that_edits_the_matrices_is_refused() {
        let text = format!("{CASE}\nmpc.bus(:, [PD, QD]) = mpc.bus(:, [PD, QD]) / 1e3;\n");
        let err = parse(&text).unwrap_err().to_string();
        assert!(err.contains("mpc.bus is modified by MATLAB code"), "{err}");
    }

    #[test]
    fn a_continued_row_and_a_commented_bracket_are_read() {
        let text = CASE.replace(
            "\t2\t3\t0.01\t0.1\t0\t0\t0\t0\t0.98\t-3\t1;",
            "\t2\t3\t0.01\t0.1\t0\t0 ... ]\n\t0\t0\t0.98\t-3\t1; % ]",
        );
        let case = parse(&text).unwrap();
        assert_eq!(case.branch[1][TAP], 0.98);
    }

    #[test]
    fn version_one_and_mat_files_are_refused() {
        let text = CASE.replace("mpc.version = '2';", "mpc.version = '1';");
        assert!(parse(&text).unwrap_err().to_string().contains("version 1"));
        let err = read("case.mat").unwrap_err().to_string();
        assert!(err.contains(".mat"), "{err}");
    }
}
