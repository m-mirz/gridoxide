//! The cost file an OPF on a CGMES model reads: what the units cost, which CGMES has no place
//! for (CGMES 3.0's `GeneratingUnit.variableCost` is one number), and the limits on angle
//! differences, which it has none for either.
//!
//! ```json
//! {"currency": "EUR",
//!  "costs": [
//!    {"machine": "_3f1c…", "model": "polynomial", "coefficients": [0, 21.3, 0.011]},
//!    {"machine": "_8a27…", "model": "piecewise_linear", "points": [[0, 0], [100, 2400]]}
//!  ],
//!  "angle_limits": [
//!    {"branch": "_c91e…", "min": -30, "max": 30}
//!  ]}
//! ```
//!
//! - `machine` is the mRID of a `SynchronousMachine` or an `ExternalNetworkInjection`.
//! - The curve is a [`CostCurve`]: MW in, currency per hour out, a polynomial's coefficients in
//!   ascending order and at most quadratic, a piecewise-linear curve's points in ascending output.
//! - `branch` is the mRID of a line or a two-winding transformer. The angles are degrees, the
//!   voltage angle at its first terminal (`sequenceNumber` 1) less that at its second; a side
//!   left out is unlimited.
//! - `currency` is a label only.
//!
//! This module reads and writes the file; whether a machine or branch is in the model is
//! `cgmes::opf`'s to say. `matpower::cost_file` makes one from a MATPOWER case.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::model::CostCurve;

/// What one unit costs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MachineCost {
    /// The mRID of the machine or external injection.
    pub machine: String,
    /// MW in, currency per hour out.
    #[serde(flatten)]
    pub cost: CostCurve,
}

/// The bounds on one branch's angle difference, degrees.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BranchAngleLimit {
    pub branch: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
}

/// A cost file.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct CostFile {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub currency: Option<String>,
    pub costs: Vec<MachineCost>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub angle_limits: Vec<BranchAngleLimit>,
}

/// Why a cost file could not be read. The message names the entry by its position.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CostFileError(pub String);

impl std::fmt::Display for CostFileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CostFileError {}

impl CostFile {
    /// Reads a cost file's text.
    ///
    /// Refused: anything but an object with a `costs` list; a machine or branch listed twice; a
    /// polynomial without coefficients or above quadratic; a piecewise-linear curve with fewer
    /// than two points or with outputs that do not rise; an angle range that is empty; a number
    /// that is not finite. A curve that is not convex is read: whether it can be optimized is
    /// the formulation's to say ([`CostCurve::is_convex`]).
    pub fn parse(text: &str) -> Result<Self, CostFileError> {
        let fail = |what: String| Err(CostFileError(what));
        let doc: Value = match serde_json::from_str(text) {
            Ok(doc) => doc,
            Err(e) => return fail(format!("not JSON: {e}")),
        };
        let Some(costs) = doc.get("costs").and_then(Value::as_array) else {
            return fail("expected an object with a `costs` list".into());
        };
        let currency = match doc.get("currency") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.clone()),
            Some(_) => return fail("`currency` is not text".into()),
        };
        let angles = match doc.get("angle_limits") {
            None | Some(Value::Null) => &[][..],
            Some(Value::Array(list)) => list,
            Some(_) => return fail("`angle_limits` is not a list".into()),
        };

        let mut file = CostFile {
            currency,
            ..Default::default()
        };
        let mut seen = std::collections::HashSet::new();
        for (k, entry) in costs.iter().enumerate() {
            let at = |what: String| CostFileError(format!("cost {k}: {what}"));
            let cost = MachineCost::deserialize(entry).map_err(|e| at(e.to_string()))?;
            check_curve(&cost.cost).map_err(at)?;
            if cost.machine.is_empty() {
                return Err(at("`machine` is not an mRID".into()));
            }
            if !seen.insert(cost.machine.clone()) {
                return Err(at(format!("machine {} is listed twice", cost.machine)));
            }
            file.costs.push(cost);
        }
        seen.clear();
        for (k, entry) in angles.iter().enumerate() {
            let at = |what: String| CostFileError(format!("angle limit {k}: {what}"));
            let limit = BranchAngleLimit::deserialize(entry).map_err(|e| at(e.to_string()))?;
            if limit.branch.is_empty() {
                return Err(at("`branch` is not an mRID".into()));
            }
            if let (Some(min), Some(max)) = (limit.min, limit.max)
                && min > max
            {
                return Err(at(format!("min {min} is above max {max}")));
            }
            if !seen.insert(limit.branch.clone()) {
                return Err(at(format!("branch {} is listed twice", limit.branch)));
            }
            file.angle_limits.push(limit);
        }
        Ok(file)
    }

    /// The file's text, as [`parse`](Self::parse) reads it.
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("a cost file has only text keys")
    }
}

fn check_curve(cost: &CostCurve) -> Result<(), String> {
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

#[cfg(test)]
mod tests {
    use super::*;

    const FILE: &str = r#"{"currency": "EUR",
        "costs": [
            {"machine": "_a", "model": "polynomial", "coefficients": [0, 21.3, 0.011]},
            {"machine": "_b", "model": "piecewise_linear", "points": [[0, 0], [100, 2400]]}
        ],
        "angle_limits": [{"branch": "_l", "min": -30}]}"#;

    #[test]
    fn reads_and_writes_the_same_file() {
        let file = CostFile::parse(FILE).unwrap();
        assert_eq!(file.currency.as_deref(), Some("EUR"));
        assert_eq!(file.costs[0].machine, "_a");
        assert_eq!(
            file.costs[0].cost,
            CostCurve::Polynomial {
                coefficients: vec![0.0, 21.3, 0.011]
            }
        );
        assert_eq!(
            file.costs[1].cost,
            CostCurve::PiecewiseLinear {
                points: vec![(0.0, 0.0), (100.0, 2400.0)]
            }
        );
        assert_eq!(
            (file.angle_limits[0].min, file.angle_limits[0].max),
            (Some(-30.0), None)
        );
        assert_eq!(CostFile::parse(&file.to_json()).unwrap(), file);
    }

    #[test]
    fn what_cannot_be_used_is_refused_by_position() {
        let costs = |entry: &str| {
            CostFile::parse(&format!(r#"{{"costs": [{entry}]}}"#))
                .unwrap_err()
                .0
        };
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
                   {"machine": "_a", "model": "polynomial", "coefficients": [2]}"#,
                "cost 1: machine _a is listed twice",
            ),
        ] {
            let error = costs(entry);
            assert!(error.contains(said), "{entry}: {error}");
        }
        assert!(CostFile::parse("[]").unwrap_err().0.contains("`costs`"));
        let e = CostFile::parse(
            r#"{"costs": [], "angle_limits": [{"branch": "_l", "min": 1, "max": 0}]}"#,
        );
        assert!(e.unwrap_err().0.contains("angle limit 0: min 1 is above"));
    }
}
