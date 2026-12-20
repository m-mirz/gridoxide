//! The measurement file state estimation reads: one JSON list of meters, each a quantity, where
//! it sits, its value and its standard deviation.
//!
//! ```json
//! {"measurements": [
//!   {"kind": "vm",     "bus": 1,         "value": 1.06,   "sigma": 0.004},
//!   {"kind": "p_from", "branch_row": 0,  "value": 156.88, "sigma": 1.5},
//!   {"kind": "v_kv",   "node": "_3f1c…", "value": 145.2,  "sigma": 0.6},
//!   {"kind": "p_flow", "terminal": "_8a27…", "value": 156.88, "sigma": 1.5}
//! ]}
//! ```
//!
//! A bare list is read as well. A meter sits in one of two ways, never both:
//!
//! - **On a MATPOWER case**, by its own numbers: `bus` is a bus number (`BUS_I`), `branch_row`
//!   a 0-based row of `mpc.branch`, with `from_bus` and `to_bus` optionally saying which branch
//!   the row is meant to be, so a shifted row is refused rather than read. `vm`, `p_inj`, `q_inj`
//!   on a bus; `p_from`, `q_from`, `p_to`, `q_to` at one end of a branch.
//! - **On a CGMES model**, by mRID: `node` is a `TopologicalNode`, `terminal` a `Terminal`. `vm`
//!   (per unit), `v_kv`, `p_inj`, `q_inj` at a node; `p_flow`, `q_flow` at a terminal, which
//!   already says which end of its branch it is.
//!
//! - **A CGMES model's own meter**, the `Analog` of its OP profile: `analog` is its mRID, with
//!   a `value` and, optionally, a `sigma`, in the `Analog`'s own unit and sign, as a SCADA
//!   system reports it; no `kind`, which the `Analog` says. [`parse_file`] reads these;
//!   `cgmes::measurements` turns them into meters.
//!
//! Units are MATPOWER's and CGMES's: powers in MW and MVAr, an injection positive into the
//! network, a flow positive from the meter's bus into its branch; `vm` per unit; `sigma` in the
//! value's own unit. An injection is what the bus's loads, machines and sources put in, as
//! MATPOWER's `Sbus`: not its shunts, which are part of the network the estimate is fitted on. This module reads the file and checks that each meter's kind fits where it
//! sits; whether that place exists is the model's to say (`matpower::add_measurements`,
//! `cgmes::measurements::add_measurements`).

use serde_json::{Value, json};

/// What a meter reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// |V|, per unit.
    Vm,
    /// |V|, kV line to line. At a CGMES node only: a MATPOWER bus is per unit already.
    VKv,
    /// The net injection at a bus or node, MW.
    PInj,
    /// The net injection at a bus or node, MVAr.
    QInj,
    /// A MATPOWER branch's flow at its from end, MW.
    PFrom,
    /// A MATPOWER branch's flow at its from end, MVAr.
    QFrom,
    /// A MATPOWER branch's flow at its to end, MW.
    PTo,
    /// A MATPOWER branch's flow at its to end, MVAr.
    QTo,
    /// The flow at a CGMES terminal into its equipment, MW.
    PFlow,
    /// The flow at a CGMES terminal into its equipment, MVAr.
    QFlow,
}

impl Kind {
    /// The file's spellings, in the order errors list them.
    pub const NAMES: [(&'static str, Kind); 10] = [
        ("vm", Kind::Vm),
        ("v_kv", Kind::VKv),
        ("p_inj", Kind::PInj),
        ("q_inj", Kind::QInj),
        ("p_from", Kind::PFrom),
        ("q_from", Kind::QFrom),
        ("p_to", Kind::PTo),
        ("q_to", Kind::QTo),
        ("p_flow", Kind::PFlow),
        ("q_flow", Kind::QFlow),
    ];

    /// The kind spelled `name` in a file.
    pub fn from_name(name: &str) -> Option<Kind> {
        Self::NAMES
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, k)| *k)
    }

    /// How a file spells it.
    pub fn name(self) -> &'static str {
        Self::NAMES
            .iter()
            .find(|(_, k)| *k == self)
            .map(|(n, _)| *n)
            .unwrap_or("?")
    }

    /// The keys a meter of this kind may sit on.
    fn places(self) -> &'static [&'static str] {
        match self {
            Kind::Vm | Kind::PInj | Kind::QInj => &["bus", "node"],
            Kind::VKv => &["node"],
            Kind::PFrom | Kind::QFrom | Kind::PTo | Kind::QTo => &["branch_row"],
            Kind::PFlow | Kind::QFlow => &["terminal"],
        }
    }
}

/// Where a meter sits.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Place {
    /// A MATPOWER bus number.
    Bus(u64),
    /// A 0-based row of `mpc.branch`, with the buses the file says it joins, if it says.
    BranchRow {
        row: u64,
        from_bus: Option<u64>,
        to_bus: Option<u64>,
    },
    /// A CGMES `TopologicalNode` mRID.
    Node(String),
    /// A CGMES `Terminal` mRID.
    Terminal(String),
}

/// One meter as the file gives it.
#[derive(Clone, Debug, PartialEq)]
pub struct FileMeasurement {
    pub kind: Kind,
    pub at: Place,
    pub value: f64,
    pub sigma: f64,
}

/// A reading of a CGMES model's own `Analog`, in its unit and sign.
#[derive(Clone, Debug, PartialEq)]
pub struct AnalogReading {
    /// The `Analog`'s mRID.
    pub analog: String,
    pub value: f64,
    /// Its own sigma, in its unit; otherwise the meter's from the model.
    pub sigma: Option<f64>,
}

/// A measurement file: meters placed by number or mRID, and readings of a model's `Analog`s.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeasurementFile {
    pub meters: Vec<FileMeasurement>,
    pub readings: Vec<AnalogReading>,
}

impl MeasurementFile {
    /// Whether it has neither meters nor readings.
    pub fn is_empty(&self) -> bool {
        self.meters.is_empty() && self.readings.is_empty()
    }

    /// The entries of a `measurements` list that reads as this: the meters, then the readings.
    pub fn to_list(&self) -> Vec<Value> {
        let meter = |m: &FileMeasurement| {
            let mut entry = json!({"kind": m.kind.name(), "value": m.value, "sigma": m.sigma});
            match &m.at {
                Place::Bus(bus) => entry["bus"] = json!(bus),
                Place::BranchRow {
                    row,
                    from_bus,
                    to_bus,
                } => {
                    entry["branch_row"] = json!(row);
                    for (key, bus) in [("from_bus", from_bus), ("to_bus", to_bus)] {
                        if let Some(bus) = bus {
                            entry[key] = json!(bus);
                        }
                    }
                }
                Place::Node(id) => entry["node"] = json!(id),
                Place::Terminal(id) => entry["terminal"] = json!(id),
            }
            entry
        };
        let reading = |r: &AnalogReading| {
            let mut entry = json!({"analog": r.analog, "value": r.value});
            if let Some(sigma) = r.sigma {
                entry["sigma"] = json!(sigma);
            }
            entry
        };
        let meters = self.meters.iter().map(meter);
        meters.chain(self.readings.iter().map(reading)).collect()
    }
}

/// Adds a measurement under `id`, or where there is one already, under that with a number.
#[cfg(any(feature = "cgmes", feature = "matpower"))]
pub(crate) fn insert(
    table: &mut crate::model::Table<crate::model::Measurement>,
    id: String,
    m: crate::model::Measurement,
) {
    let mut free = id.clone();
    let mut number = 2;
    while table.contains(&free) {
        free = format!("{id} ({number})");
        number += 1;
    }
    table.insert(free, m);
}

/// Why a measurement file could not be read. The message names the meter by its position.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeasurementFileError(pub String);

impl std::fmt::Display for MeasurementFileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for MeasurementFileError {}

/// Reads a measurement file's text.
///
/// Refused: anything but a list or an object with a `measurements` list; an unknown kind; a
/// meter on none or on two of `bus`, `branch_row`, `node`, `terminal`, or on one its kind does
/// not sit on; a value that is not finite or a sigma that is not positive (a zero sigma would be
/// an infinite weight).
pub fn parse(text: &str) -> Result<Vec<FileMeasurement>, MeasurementFileError> {
    let file = parse_file(text)?;
    if !file.readings.is_empty() {
        return Err(MeasurementFileError(format!(
            "{} readings of an `analog`, which only a CGMES model's OP places",
            file.readings.len()
        )));
    }
    Ok(file.meters)
}

/// [`parse`], with readings of a CGMES model's `Analog`s as well.
///
/// Refused besides: a reading with a `kind` or a place, or a sigma given and not positive.
pub fn parse_file(text: &str) -> Result<MeasurementFile, MeasurementFileError> {
    let fail = |what: String| Err(MeasurementFileError(what));
    let doc: Value = match serde_json::from_str(text) {
        Ok(doc) => doc,
        Err(e) => return fail(format!("not JSON: {e}")),
    };
    let list = match &doc {
        Value::Array(list) => list,
        Value::Object(map) => match map.get("measurements").and_then(Value::as_array) {
            Some(list) => list,
            None => return fail("no `measurements` list".into()),
        },
        _ => return fail("expected an object with a `measurements` list, or a list".into()),
    };
    parse_list(list)
}

/// The entries of a `measurements` list, as [`parse_file`] reads them.
pub(crate) fn parse_list(list: &[Value]) -> Result<MeasurementFile, MeasurementFileError> {
    let mut file = MeasurementFile::default();
    for (k, m) in list.iter().enumerate() {
        let at = |what: String| MeasurementFileError(format!("measurement {k}: {what}"));
        if m.get("analog").is_some() {
            file.readings.push(read_reading(m).map_err(at)?);
        } else {
            file.meters.push(read_one(m).map_err(at)?);
        }
    }
    Ok(file)
}

fn read_reading(m: &Value) -> Result<AnalogReading, String> {
    let analog = m
        .get("analog")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or("`analog` is not an mRID")?
        .to_string();
    for key in ["kind", "bus", "branch_row", "node", "terminal"] {
        if m.get(key).is_some() {
            return Err(format!(
                "an `analog` says what it reads and where; no `{key}`"
            ));
        }
    }
    let value = m
        .get("value")
        .and_then(Value::as_f64)
        .ok_or("no number `value`")?;
    if !value.is_finite() {
        return Err(format!("value {value} is not finite"));
    }
    let sigma = match m.get("sigma") {
        None => None,
        Some(v) => {
            let sigma = v.as_f64().ok_or("`sigma` is not a number")?;
            if !(sigma.is_finite() && sigma > 0.0) {
                return Err(format!("sigma {sigma} is not positive"));
            }
            Some(sigma)
        }
    };
    Ok(AnalogReading {
        analog,
        value,
        sigma,
    })
}

fn read_one(m: &Value) -> Result<FileMeasurement, String> {
    let name = m.get("kind").and_then(Value::as_str).ok_or("no `kind`")?;
    let kind = Kind::from_name(name).ok_or_else(|| {
        let known: Vec<&str> = Kind::NAMES.iter().map(|(n, _)| *n).collect();
        format!(
            "unknown kind {name:?}, expected one of {}",
            known.join(", ")
        )
    })?;

    let given: Vec<&str> = ["bus", "branch_row", "node", "terminal"]
        .into_iter()
        .filter(|key| m.get(*key).is_some())
        .collect();
    let key = match given.as_slice() {
        [key] => *key,
        [] => {
            return Err(format!(
                "a {name} meter needs one of {}",
                kind.places().join(" or ")
            ));
        }
        _ => return Err(format!("sits on {}: one place only", given.join(" and "))),
    };
    if !kind.places().contains(&key) {
        return Err(format!(
            "a {name} meter sits on {}, not on {key}",
            kind.places().join(" or ")
        ));
    }
    let number = |key: &str| {
        m.get(key)
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("`{key}` is not a whole number"))
    };
    let text = |key: &str| {
        m.get(key)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .ok_or_else(|| format!("`{key}` is not an mRID"))
    };
    let optional = |key: &str| match m.get(key) {
        None => Ok(None),
        Some(_) => number(key).map(Some),
    };
    let at = match key {
        "bus" => Place::Bus(number("bus")?),
        "branch_row" => Place::BranchRow {
            row: number("branch_row")?,
            from_bus: optional("from_bus")?,
            to_bus: optional("to_bus")?,
        },
        "node" => Place::Node(text("node")?),
        _ => Place::Terminal(text("terminal")?),
    };

    let value = m
        .get("value")
        .and_then(Value::as_f64)
        .ok_or("no number `value`")?;
    let sigma = m
        .get("sigma")
        .and_then(Value::as_f64)
        .ok_or("no number `sigma`")?;
    if !value.is_finite() {
        return Err(format!("value {value} is not finite"));
    }
    if !(sigma.is_finite() && sigma > 0.0) {
        return Err(format!("sigma {sigma} is not positive"));
    }
    Ok(FileMeasurement {
        kind,
        at,
        value,
        sigma,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_both_kinds_of_place() {
        let list = parse(
            r#"{"measurements": [
                {"kind": "vm", "bus": 1, "value": 1.06, "sigma": 0.004},
                {"kind": "p_from", "branch_row": 0, "from_bus": 1, "to_bus": 2,
                 "value": 156.88, "sigma": 1.5},
                {"kind": "v_kv", "node": "_n", "value": 145.2, "sigma": 0.6},
                {"kind": "q_flow", "terminal": "_t", "value": -20.4, "sigma": 1.5}
            ]}"#,
        )
        .unwrap();
        assert_eq!(list[0].at, Place::Bus(1));
        assert_eq!(
            list[1].at,
            Place::BranchRow {
                row: 0,
                from_bus: Some(1),
                to_bus: Some(2)
            }
        );
        assert_eq!(list[2].kind, Kind::VKv);
        assert_eq!(list[3].at, Place::Terminal("_t".into()));
    }

    #[test]
    fn a_bare_list_is_read() {
        let list =
            parse(r#"[{"kind": "p_inj", "node": "_n", "value": 0, "sigma": 0.01}]"#).unwrap();
        assert_eq!(list.len(), 1);
    }

    #[test]
    fn refuses_a_kind_on_the_wrong_place() {
        let e = parse(r#"[{"kind": "p_flow", "bus": 1, "value": 1, "sigma": 1}]"#).unwrap_err();
        assert_eq!(
            e.0,
            "measurement 0: a p_flow meter sits on terminal, not on bus"
        );
        let e = parse(r#"[{"kind": "v_kv", "bus": 1, "value": 1, "sigma": 1}]"#).unwrap_err();
        assert!(e.0.contains("sits on node, not on bus"), "{e}");
    }

    #[test]
    fn refuses_two_places_or_none() {
        let e = parse(r#"[{"kind": "vm", "bus": 1, "node": "_n", "value": 1, "sigma": 1}]"#)
            .unwrap_err();
        assert!(e.0.contains("one place only"), "{e}");
        let e = parse(r#"[{"kind": "vm", "value": 1, "sigma": 1}]"#).unwrap_err();
        assert!(e.0.contains("needs one of bus or node"), "{e}");
    }

    #[test]
    fn refuses_a_sigma_that_is_not_positive() {
        let e = parse(r#"[{"kind": "vm", "bus": 1, "value": 1, "sigma": 0}]"#).unwrap_err();
        assert!(e.0.contains("not positive"), "{e}");
    }

    #[test]
    fn reads_an_analog_with_or_without_a_sigma() {
        let file = parse_file(
            r#"[{"analog": "_a", "value": -152.3},
                {"analog": "_b", "value": 231.0, "sigma": 0.5},
                {"kind": "vm", "bus": 1, "value": 1.0, "sigma": 0.01}]"#,
        )
        .unwrap();
        assert_eq!(file.meters.len(), 1);
        assert_eq!(
            file.readings,
            vec![
                AnalogReading {
                    analog: "_a".into(),
                    value: -152.3,
                    sigma: None
                },
                AnalogReading {
                    analog: "_b".into(),
                    value: 231.0,
                    sigma: Some(0.5)
                }
            ]
        );
        let e = parse(r#"[{"analog": "_a", "value": 1}]"#).unwrap_err();
        assert!(e.0.contains("only a CGMES model's OP places"), "{e}");
        let e = parse_file(r#"[{"analog": "_a", "kind": "p_flow", "value": 1}]"#).unwrap_err();
        assert!(e.0.contains("no `kind`"), "{e}");
        let e = parse_file(r#"[{"analog": "_a", "value": 1, "sigma": -1}]"#).unwrap_err();
        assert!(e.0.contains("not positive"), "{e}");
    }

    #[test]
    fn refuses_an_unknown_kind() {
        let e = parse(r#"[{"kind": "i_mag", "bus": 1, "value": 1, "sigma": 1}]"#).unwrap_err();
        assert!(
            e.0.starts_with("measurement 0: unknown kind \"i_mag\""),
            "{e}"
        );
    }
}
