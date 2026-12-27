//! The `.gridox.json` file: what a calculation on a CGMES model needs and CGMES has no place
//! for, beside the model and by its mRIDs.
//!
//! ```json
//! {"format": "gridox", "version": 1,
//!  "models": ["urn:uuid:0f3c…"],
//!  "currency": "EUR",
//!  "costs": [
//!    {"machine": "_3f1c…", "model": "polynomial", "coefficients": [0, 21.3, 0.011]},
//!    {"machine": "_8a27…", "model": "piecewise_linear", "points": [[0, 0], [100, 2400]]}
//!  ],
//!  "angle_limits": [{"branch": "_c91e…", "min": -30, "max": 30}],
//!  "measurements": [{"kind": "p_flow", "terminal": "_8a27…", "value": 156.9, "sigma": 1.5}],
//!  "series": [{"kind": "state", "format": "parquet", "path": "europe_day.parquet"}],
//!  "source": {"format": "matpower", "file": "case14.m", "values": {"baseMVA": 100},
//!    "records": [{"table": "gen", "key": "3", "objects": ["_8a27…"], "fields": {"RAMP_10": 50}}]}}
//! ```
//!
//! Only `format` and `version` are required; every section may be left out.
//!
//! - `models`: the mRIDs of the `FullModel`s the entries were made for.
//! - `costs`: `machine` is the mRID of a `SynchronousMachine` or an `ExternalNetworkInjection`.
//!   The curve is a `CostCurve`: MW in, currency per hour out, a polynomial's coefficients in
//!   ascending order and at most quadratic, a piecewise-linear curve's points in ascending
//!   output. `currency` is a label only.
//! - `angle_limits`: `branch` is the mRID of a line or a two-winding transformer. The angles are
//!   degrees, the voltage angle at its first terminal (`sequenceNumber` 1) less that at its
//!   second; a side left out is unlimited.
//! - `measurements`: the entries of a [measurement file](crate::measurement_file), placed by
//!   mRID only.
//! - `series`: where values over time are. Nothing here reads them.
//! - `source`: what the file the model was converted from says and CGMES cannot, uninterpreted: a
//!   [`Source`].
//!
//! A section this version does not know is kept as it is and written back, so that editing one
//! section in one program does not delete another's.
//!
//! This module reads and writes the file; `cgmes::gridox` fits it to a model.

use serde_json::{Map, Value, json};

use crate::measurement_file::{self, MeasurementFile, Place};
#[cfg(feature = "opf")]
use crate::opf::model::CostCurve;
use serde::{Deserialize, Serialize};

/// The version written, and the highest read. A new optional section does not raise it, a section
/// that comes to mean something else does.
pub const VERSION: u64 = 1;

/// What a file's name ends in.
pub const EXTENSION: &str = ".gridox.json";

/// What one unit costs.
#[cfg(feature = "opf")]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MachineCost {
    /// The mRID of the machine or external injection.
    pub machine: String,
    /// MW in, currency per hour out.
    #[serde(flatten)]
    pub cost: CostCurve,
}

/// The bounds on one branch's angle difference, degrees.
#[cfg(feature = "opf")]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BranchAngleLimit {
    pub branch: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
}

/// A dataset of values over time that belongs to the model, where it is and not what it holds:
/// its start, step and units are its own to say.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeriesLink {
    /// `state` or `measurements`.
    pub kind: String,
    /// `parquet` for a single file, `gridox-store` for a store's manifest.
    pub format: String,
    /// Relative to the file this is in and below its folder, with `/`; or an `http(s)` address.
    pub path: String,
}

impl SeriesLink {
    /// Whether following it contacts a server.
    pub fn is_remote(&self) -> bool {
        self.path.starts_with("https://") || self.path.starts_with("http://")
    }
}

/// What a model's conversion from another format left out, under the names, units and signs of that
/// format. No calculation reads it: what one needs is moved to a section of its own, as
/// [`matpower::take_from_source`](crate::matpower::take_from_source) does, and is then not here, so
/// that the two cannot come to differ.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Source {
    /// `matpower`, `psse`, `dgs`, `pandapower`, `iidm`, `ucte` or `cgmes24`: whose names and units the records have.
    pub format: String,
    /// The name of the file converted.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub file: String,
    /// What holds for the whole file and the records cannot be read without, such as `baseMVA`.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub values: Map<String, Value>,
    #[serde(default)]
    pub records: Vec<SourceRecord>,
    /// What else the section has, as it is.
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

/// Fields of one row of the source. A row may have several records.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SourceRecord {
    /// The table as the source calls it: `gencost`.
    pub table: String,
    /// The row's number from 1, or the source's own identifier.
    pub key: String,
    /// The mRIDs of what the row became; none where the model has no such object.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub objects: Vec<String>,
    /// Whether the object's terminal 1 is at the row's second side, so that a value with a
    /// direction has the other sign seen from the object.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub reversed: bool,
    /// Numbers, text and lists of numbers by column. Numbers JSON has not are text: `inf`.
    #[serde(default)]
    pub fields: Map<String, Value>,
    /// What else the record has, as it is.
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

/// A `.gridox.json` file.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GridoxFile {
    /// The `FullModel`s the entries were made for, by mRID.
    pub models: Vec<String>,
    #[cfg(feature = "opf")]
    pub currency: Option<String>,
    #[cfg(feature = "opf")]
    pub costs: Vec<MachineCost>,
    #[cfg(feature = "opf")]
    pub angle_limits: Vec<BranchAngleLimit>,
    /// Meters at nodes and terminals, and readings of the model's own `Analog`s.
    pub measurements: MeasurementFile,
    pub series: Vec<SeriesLink>,
    pub source: Option<Source>,
    /// Sections not read, as the file has them. Without the `opf` feature its sections are here.
    pub other: Map<String, Value>,
}

/// Why a file could not be read. The message names the entry by its position.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GridoxFileError(pub String);

impl std::fmt::Display for GridoxFileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GridoxFileError {}

type Fallible<T> = Result<T, GridoxFileError>;

fn fail<T>(what: impl Into<String>) -> Fallible<T> {
    Err(GridoxFileError(what.into()))
}

/// An mRID without what RDF and CGMES put before it (`#`, `_`, `urn:uuid:`), a UUID in lower
/// case: two spellings of one object are equal.
pub fn bare_mrid(id: &str) -> String {
    let id = id.trim_start_matches('#');
    let id = id.strip_prefix("urn:uuid:").unwrap_or(id);
    let id = id.strip_prefix('_').unwrap_or(id);
    let uuid = id.len() == 36
        && id.bytes().enumerate().all(|(i, b)| match i {
            8 | 13 | 18 | 23 => b == b'-',
            _ => b.is_ascii_hexdigit(),
        });
    if uuid {
        id.to_ascii_lowercase()
    } else {
        id.to_string()
    }
}

/// `key`'s list, taken out of `doc`; none if it is missing or `null`.
fn list(doc: &mut Map<String, Value>, key: &str) -> Fallible<Vec<Value>> {
    match doc.remove(key) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(list)) => Ok(list),
        Some(_) => fail(format!("`{key}` is not a list")),
    }
}

impl GridoxFile {
    /// Whether `doc` says it is such a file, whatever its version.
    pub fn is_one(doc: &Value) -> bool {
        doc.get("format").and_then(Value::as_str) == Some("gridox")
    }

    /// Reads a file's text.
    ///
    /// Refused: a document without `"format": "gridox"` or of a version above [`VERSION`]; a
    /// machine or branch listed twice; a polynomial without coefficients or above quadratic; a
    /// piecewise-linear curve with fewer than two points or with outputs that do not rise; an
    /// angle range that is empty; a meter placed by MATPOWER's numbers, or that
    /// [`measurement_file::parse_file`] refuses; a series path that leaves the file's folder; a
    /// number that is not finite. A curve that is not convex is read: whether it can be optimized
    /// is the formulation's to say (`CostCurve::is_convex`).
    pub fn parse(text: &str) -> Fallible<Self> {
        let doc: Value = match serde_json::from_str(text) {
            Ok(doc) => doc,
            Err(e) => return fail(format!("not JSON: {e}")),
        };
        if !Self::is_one(&doc) {
            return fail("no `\"format\": \"gridox\"`: not a .gridox.json file");
        }
        let Value::Object(mut doc) = doc else {
            unreachable!("it has a key")
        };
        doc.remove("format");
        match doc.remove("version").as_ref().map(Value::as_u64) {
            Some(Some(v)) if (1..=VERSION).contains(&v) => {}
            Some(Some(v)) => {
                return fail(format!("version {v}; this reads up to version {VERSION}"));
            }
            _ => return fail("`version` is not a whole number"),
        }

        let mut models = Vec::new();
        for (k, m) in list(&mut doc, "models")?.into_iter().enumerate() {
            match m {
                Value::String(id) if !id.is_empty() => models.push(id),
                _ => return fail(format!("model {k} is not an mRID")),
            }
        }
        Ok(GridoxFile {
            models,
            #[cfg(feature = "opf")]
            currency: match doc.remove("currency") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => Some(s),
                Some(_) => return fail("`currency` is not text"),
            },
            #[cfg(feature = "opf")]
            costs: read_costs(&list(&mut doc, "costs")?)?,
            #[cfg(feature = "opf")]
            angle_limits: read_angle_limits(&list(&mut doc, "angle_limits")?)?,
            measurements: read_measurements(&list(&mut doc, "measurements")?)?,
            series: read_series(&list(&mut doc, "series")?)?,
            source: match doc.remove("source") {
                None | Some(Value::Null) => None,
                Some(source) => match Source::deserialize(source) {
                    Ok(source) => Some(source),
                    Err(e) => return fail(format!("`source`: {e}")),
                },
            },
            other: doc,
        })
    }

    /// The names of the sections this version of the format does not have.
    pub fn unknown_sections(&self) -> Vec<&str> {
        self.other
            .keys()
            .map(String::as_str)
            .filter(|key| !["currency", "costs", "angle_limits"].contains(key))
            .collect()
    }

    /// The file's text, as [`parse`](Self::parse) reads it. Empty sections are left out.
    pub fn to_json(&self) -> String {
        // Section by section, so that the header comes first: a JSON map here sorts its keys.
        let mut sections: Vec<(&str, Value)> =
            vec![("format", json!("gridox")), ("version", json!(VERSION))];
        let mut add = |key, list: Value| {
            if list.as_array().is_some_and(|l| !l.is_empty()) {
                sections.push((key, list));
            }
        };
        add("models", json!(self.models));
        #[cfg(feature = "opf")]
        {
            add("costs", json!(self.costs));
            add("angle_limits", json!(self.angle_limits));
        }
        add("measurements", json!(self.measurements.to_list()));
        let series: Vec<Value> = self
            .series
            .iter()
            .map(|s| json!({"kind": s.kind, "format": s.format, "path": s.path}))
            .collect();
        add("series", json!(series));
        #[cfg(feature = "opf")]
        if let Some(currency) = &self.currency {
            sections.push(("currency", json!(currency)));
        }
        for (key, value) in &self.other {
            sections.push((key, value.clone()));
        }

        let mut text = String::from("{");
        for (k, (key, value)) in sections.iter().enumerate() {
            let value = serde_json::to_string_pretty(value).expect("JSON values");
            text += if k == 0 { "\n  " } else { ",\n  " };
            text += &format!("{}: {}", json!(key), value.replace('\n', "\n  "));
        }
        if let Some(source) = &self.source {
            text += &format!(",\n  \"source\": {}", source.to_text());
        }
        text + "\n}\n"
    }
}

#[cfg(feature = "import")]
impl Source {
    /// What the conversion of the file named `file` left out.
    fn of_conversion(data: cimimport::SourceData, file: &str) -> Self {
        let object = |fields: cimimport::source::Fields| {
            let fields = fields.into_iter();
            fields.map(|(name, v)| (name, v.to_json())).collect()
        };
        let records = data.records.into_iter().map(|r| SourceRecord {
            table: r.table,
            key: r.key,
            objects: r.objects,
            reversed: r.reversed,
            fields: object(r.fields),
            other: Map::new(),
        });
        Self {
            format: data.format,
            file: file.into(),
            records: records.collect(),
            values: object(data.values),
            other: Map::new(),
        }
    }
}

#[cfg(feature = "import")]
impl GridoxFile {
    /// What the conversion of the file named `file` to the CGMES `models` left out, with what an
    /// optimal power flow reads in sections of its own; and why no costs are among them, where the
    /// file has some that cannot be read.
    pub fn of_conversion(
        models: Vec<String>,
        source: cimimport::SourceData,
        file: &str,
    ) -> (Self, Option<String>) {
        let source = (!source.is_empty()).then(|| Source::of_conversion(source, file));
        #[allow(unused_mut)]
        let mut kept = Self {
            models,
            source,
            ..Default::default()
        };
        #[cfg(all(feature = "opf", feature = "matpower"))]
        let unread = crate::matpower::take_from_source(&mut kept).err();
        #[cfg(not(all(feature = "opf", feature = "matpower")))]
        let unread: Option<String> = None;
        (kept, unread.map(|e| e.to_string()))
    }
}

impl Source {
    /// The section's text, a record a line: a grid has tens of thousands.
    fn to_text(&self) -> String {
        let mut head = json!(self);
        let head = head.as_object_mut().expect("a struct");
        head.remove("records");
        let mut text = String::from("{");
        for (key, value) in head {
            text += &format!("\n    {}: {value},", json!(key));
        }
        text += "\n    \"records\": [";
        for (k, record) in self.records.iter().enumerate() {
            text += if k == 0 { "\n      " } else { ",\n      " };
            text += &json!(record).to_string();
        }
        text + "\n    ]\n  }"
    }
}

#[cfg(feature = "opf")]
fn read_costs(list: &[Value]) -> Fallible<Vec<MachineCost>> {
    let mut seen = std::collections::HashSet::new();
    let mut costs = Vec::new();
    for (k, entry) in list.iter().enumerate() {
        let at = |what: String| GridoxFileError(format!("cost {k}: {what}"));
        let cost = MachineCost::deserialize(entry).map_err(|e| at(e.to_string()))?;
        check_curve(&cost.cost).map_err(at)?;
        if cost.machine.is_empty() {
            return Err(at("`machine` is not an mRID".into()));
        }
        if !seen.insert(bare_mrid(&cost.machine)) {
            return Err(at(format!("machine {} is listed twice", cost.machine)));
        }
        costs.push(cost);
    }
    Ok(costs)
}

#[cfg(feature = "opf")]
fn read_angle_limits(list: &[Value]) -> Fallible<Vec<BranchAngleLimit>> {
    let mut seen = std::collections::HashSet::new();
    let mut limits = Vec::new();
    for (k, entry) in list.iter().enumerate() {
        let at = |what: String| GridoxFileError(format!("angle limit {k}: {what}"));
        let limit = BranchAngleLimit::deserialize(entry).map_err(|e| at(e.to_string()))?;
        if limit.branch.is_empty() {
            return Err(at("`branch` is not an mRID".into()));
        }
        if let (Some(min), Some(max)) = (limit.min, limit.max)
            && min > max
        {
            return Err(at(format!("min {min} is above max {max}")));
        }
        if !seen.insert(bare_mrid(&limit.branch)) {
            return Err(at(format!("branch {} is listed twice", limit.branch)));
        }
        limits.push(limit);
    }
    Ok(limits)
}

/// What of `cost` a file cannot have.
#[cfg(feature = "opf")]
pub(crate) fn check_curve(cost: &CostCurve) -> Result<(), String> {
    match cost {
        CostCurve::Polynomial { coefficients } => {
            if coefficients.is_empty() {
                return Err("no `coefficients`".into());
            }
            if coefficients.iter().any(|c| !c.is_finite()) {
                return Err("a coefficient is not finite".into());
            }
            if coefficients.iter().skip(3).any(|c| *c != 0.0) {
                return Err(format!(
                    "a polynomial of degree {}; at most quadratic is read",
                    coefficients.len() - 1
                ));
            }
        }
        CostCurve::PiecewiseLinear { points } => {
            if points.len() < 2 {
                return Err("a piecewise-linear cost needs two `points`".into());
            }
            if points.iter().any(|(p, c)| !p.is_finite() || !c.is_finite()) {
                return Err("a point is not finite".into());
            }
            if points.windows(2).any(|w| w[1].0 <= w[0].0) {
                return Err("the points' outputs do not rise".into());
            }
        }
    }
    Ok(())
}

fn read_measurements(list: &[Value]) -> Fallible<MeasurementFile> {
    for (k, entry) in list.iter().enumerate() {
        for key in ["bus", "branch_row"] {
            if entry.get(key).is_some() {
                return fail(format!(
                    "measurement {k}: placed by `{key}`; a .gridox.json names objects by mRID"
                ));
            }
        }
    }
    let file = measurement_file::parse_list(list).map_err(|e| GridoxFileError(e.0))?;
    debug_assert!(
        file.meters
            .iter()
            .all(|m| matches!(m.at, Place::Node(_) | Place::Terminal(_)))
    );
    Ok(file)
}

fn read_series(list: &[Value]) -> Fallible<Vec<SeriesLink>> {
    let mut links = Vec::new();
    for (k, entry) in list.iter().enumerate() {
        let text = |key: &str| match entry.get(key).and_then(Value::as_str) {
            Some(s) if !s.is_empty() => Ok(s.to_string()),
            _ => fail(format!("series {k}: no `{key}`")),
        };
        let link = SeriesLink {
            kind: text("kind")?,
            format: text("format")?,
            path: text("path")?,
        };
        // A colon would be a drive letter or another scheme than http.
        if !link.is_remote()
            && (link.path.starts_with('/')
                || link.path.contains(['\\', ':'])
                || link.path.split('/').any(|part| part == ".."))
        {
            return fail(format!(
                "series {k}: {:?} is neither a path below the file's folder nor a web address",
                link.path
            ));
        }
        links.push(link);
    }
    Ok(links)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file of version 1 with `sections` besides its header.
    fn file(sections: &str) -> Fallible<GridoxFile> {
        GridoxFile::parse(&format!(
            r#"{{"format": "gridox", "version": 1, {sections}}}"#
        ))
    }

    fn refused(sections: &str) -> String {
        file(sections).expect_err(sections).0
    }

    const ALL: &str = r#""models": ["urn:uuid:m"], "currency": "EUR",
        "costs": [
            {"machine": "_a", "model": "polynomial", "coefficients": [0, 21.3, 0.011]},
            {"machine": "_b", "model": "piecewise_linear", "points": [[0, 0], [100, 2400]]}
        ],
        "angle_limits": [{"branch": "_l", "min": -30}],
        "measurements": [
            {"kind": "v_kv", "node": "_n", "value": 145.2, "sigma": 0.6},
            {"kind": "q_flow", "terminal": "_t", "value": -20.4, "sigma": 1.5},
            {"analog": "_m", "value": 231.4},
            {"analog": "_o", "value": -152.3, "sigma": 2.0}
        ],
        "series": [{"kind": "state", "format": "parquet", "path": "a/day.parquet"}],
        "source": {"format": "matpower", "values": {"baseMVA": 100}, "later": 1, "records": [
            {"table": "gen", "key": "3", "objects": ["_a"], "fields": {"APF": "inf", "x": [1, 0.5]}},
            {"table": "bus", "key": "1", "reversed": true, "fields": {}, "later": 2}
        ]},
        "weather": {"wind": [1, 2]}"#;

    #[test]
    fn what_is_written_reads_the_same_unknown_sections_too() {
        let all = file(ALL).unwrap();
        assert_eq!(all.models, ["urn:uuid:m"]);
        assert_eq!(all.measurements.meters.len(), 2);
        assert_eq!(all.measurements.readings.len(), 2);
        assert_eq!(all.series[0].path, "a/day.parquet");
        assert_eq!(all.unknown_sections(), ["weather"]);
        let text = all.to_json();
        assert!(
            text.starts_with("{\n  \"format\": \"gridox\",\n  \"version\": 1,\n  \"models\""),
            "{text}"
        );
        assert_eq!(GridoxFile::parse(&text).unwrap(), all);
        let before: Value =
            serde_json::from_str(&format!(r#"{{"format": "gridox", "version": 1, {ALL}}}"#))
                .unwrap();
        let after: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(after["weather"], before["weather"]);
        assert_eq!(after["source"], before["source"]);
        assert!(
            refused(r#""source": {"records": []}"#).contains("`source`: missing field `format`")
        );
        // Without any section, the header alone.
        let empty = GridoxFile::default();
        assert_eq!(GridoxFile::parse(&empty.to_json()).unwrap(), empty);
    }

    #[test]
    fn a_file_says_what_it_is_and_a_later_version_is_refused() {
        for other in [r#"{"costs": []}"#, "[]", r#"{"format": "x", "version": 1}"#] {
            let e = GridoxFile::parse(other).unwrap_err().0;
            assert!(e.contains("not a .gridox.json"), "{other}: {e}");
        }
        let version = |v: &str| {
            GridoxFile::parse(&format!(r#"{{"format": "gridox"{v}}}"#))
                .unwrap_err()
                .0
        };
        assert!(version(r#", "version": 2"#).contains("up to version 1"));
        assert!(version("").contains("`version`"));
        assert!(version(r#", "version": "1""#).contains("`version`"));
    }

    #[test]
    fn one_object_has_several_spellings() {
        let id = "9c3b8f97-7972-477d-9dc8-87365cc0ad0e";
        for spelled in [
            id.to_string(),
            format!("_{id}"),
            format!("#_{id}"),
            format!("urn:uuid:{id}"),
            format!("_{}", id.to_uppercase()),
        ] {
            assert_eq!(bare_mrid(&spelled), id);
        }
        assert_eq!(bare_mrid("_Case14"), "Case14");
    }

    #[test]
    fn meters_are_placed_by_mrid() {
        let e = refused(r#""measurements": [{"kind": "vm", "bus": 1, "value": 1, "sigma": 1}]"#);
        assert!(e.contains("measurement 0: placed by `bus`"), "{e}");
        let e = refused(r#""measurements": [{"kind": "vm", "node": "_n", "value": 1}]"#);
        assert!(e.contains("measurement 0: no number `sigma`"), "{e}");
        assert!(refused(r#""measurements": {}"#).contains("not a list"));
    }

    #[test]
    fn a_series_stays_below_the_files_folder_or_is_a_web_address() {
        let link = |path: &str| {
            file(&format!(
                r#""series": [{{"kind": "state", "format": "parquet", "path": "{path}"}}]"#
            ))
        };
        assert!(!link("a/..b/day.parquet").unwrap().series[0].is_remote());
        assert!(link("https://example.org/day.parquet").unwrap().series[0].is_remote());
        for path in [
            "../day.parquet",
            "a/../../x",
            "/etc/x",
            "C:/x",
            "a\\\\x",
            "file:///x",
        ] {
            let e = link(path).unwrap_err().0;
            assert!(e.contains("series 0"), "{path}: {e}");
        }
        assert!(refused(r#""series": [{"kind": "state"}]"#).contains("no `format`"));
    }

    #[cfg(feature = "opf")]
    #[test]
    fn costs_are_read_by_machine() {
        let all = file(ALL).unwrap();
        assert_eq!(all.currency.as_deref(), Some("EUR"));
        assert_eq!(all.costs[0].machine, "_a");
        assert_eq!(
            all.costs[0].cost,
            CostCurve::Polynomial {
                coefficients: vec![0.0, 21.3, 0.011]
            }
        );
        assert_eq!(
            all.costs[1].cost,
            CostCurve::PiecewiseLinear {
                points: vec![(0.0, 0.0), (100.0, 2400.0)]
            }
        );
        assert_eq!(
            (all.angle_limits[0].min, all.angle_limits[0].max),
            (Some(-30.0), None)
        );
        // Limits without costs are a file too.
        let limits = file(r#""angle_limits": [{"branch": "_l", "max": 30}]"#).unwrap();
        assert!(limits.costs.is_empty() && limits.angle_limits.len() == 1);
    }

    #[cfg(feature = "opf")]
    #[test]
    fn what_cannot_be_used_is_refused_by_position() {
        for (entry, said) in [
            (
                r#"{"machine": "_a", "model": "cubic"}"#,
                "cost 0: unknown variant",
            ),
            (
                r#"{"model": "polynomial", "coefficients": [1]}"#,
                "missing field `machine`",
            ),
            (
                r#"{"machine": "_a", "model": "polynomial", "coefficients": []}"#,
                "no `coefficients`",
            ),
            (
                r#"{"machine": "_a", "model": "polynomial", "coefficients": [0, 1, 1, 1]}"#,
                "degree 3",
            ),
            (
                r#"{"machine": "_a", "model": "piecewise_linear", "points": [[0, 0]]}"#,
                "two `points`",
            ),
            (
                r#"{"machine": "_a", "model": "piecewise_linear", "points": [[5, 0], [5, 1]]}"#,
                "do not rise",
            ),
            (
                r#"{"machine": "_a", "model": "polynomial", "coefficients": [1]},
                   {"machine": "a", "model": "polynomial", "coefficients": [2]}"#,
                "cost 1: machine a is listed twice",
            ),
        ] {
            let error = refused(&format!(r#""costs": [{entry}]"#));
            assert!(error.contains(said), "{entry}: {error}");
        }
        let e = refused(r#""angle_limits": [{"branch": "_l", "min": 1, "max": 0}]"#);
        assert!(e.contains("angle limit 0: min 1 is above"), "{e}");
    }
}
