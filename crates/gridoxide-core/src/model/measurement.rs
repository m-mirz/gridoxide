//! What is measured in a grid: the readings a state estimation is fitted to.

use serde::{Deserialize, Serialize};

/// A value of the three phases together, or of phases a, b and c, of which some may be missing.
///
/// A power is the total or that of each phase. A voltage is line to line, or of each phase to earth.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Reading {
    One(f64),
    Phases([Option<f64>; 3]),
}

impl From<f64> for Reading {
    fn from(value: f64) -> Self {
        Reading::One(value)
    }
}

impl From<[f64; 3]> for Reading {
    fn from(values: [f64; 3]) -> Self {
        Reading::Phases(values.map(Some))
    }
}

/// Where a meter is.
///
/// A branch is a line, a transformer of two or three windings, or a switch, and its `end` is counted
/// from 0: at 0 a line's `from`, or a three-winding transformer's first node.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum MeasuredAt {
    /// A node. Its power is what is connected at the node itself.
    Node(String),
    /// Everything that closed switches join to this node.
    Bus(String),
    Branch {
        id: String,
        end: usize,
    },
    Load(String),
    Generator(String),
    ExternalGrid(String),
    Shunt(String),
    Converter(String),
}

/// What one meter reads: a voltage, a current, or a power, each with how far to trust it.
///
/// The direction of a power is that of what is measured: a load, a shunt or a converter draws it, a
/// generator or an external grid feeds it in, a branch takes it from the node at its end, and at a
/// node or a bus it is what the loads, generators, converters and external grids there feed in
/// together. Shunts are part of the grid, not of that.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Measurement {
    pub name: Option<String>,
    pub at: MeasuredAt,
    /// kV.
    pub voltage: Option<Reading>,
    /// A, into a branch at its end. Only one with an angle can be used.
    pub current: Option<Reading>,
    /// Of the voltage or the current, degrees.
    pub angle: Option<Reading>,
    /// Whether a current's angle is how far it lags the voltage at the same place, as a meter of the
    /// power factor gives it, and not on the scale of the voltages' angles.
    #[serde(default)]
    pub lag: bool,
    /// MW.
    pub p: Option<Reading>,
    /// MVAr.
    pub q: Option<Reading>,
    /// The standard deviation of the voltage, the current or the power, in its unit. One value for
    /// readings by phase is that of each phase.
    pub sigma: Reading,
    /// Of `q`, where it is not that of `p`.
    pub sigma_q: Option<Reading>,
    /// Degrees. For a voltage, where it is left out, the angle is as certain as the magnitude.
    pub sigma_angle: Option<f64>,
}

impl Measurement {
    fn new(at: MeasuredAt, sigma: impl Into<Reading>) -> Self {
        Self {
            name: None,
            at,
            voltage: None,
            current: None,
            angle: None,
            lag: false,
            p: None,
            q: None,
            sigma: sigma.into(),
            sigma_q: None,
            sigma_angle: None,
        }
    }

    /// The voltage of a node, kV.
    pub fn voltage(
        node: impl Into<String>,
        kv: impl Into<Reading>,
        sigma: impl Into<Reading>,
    ) -> Self {
        Self {
            voltage: Some(kv.into()),
            ..Self::new(MeasuredAt::Node(node.into()), sigma)
        }
    }

    /// Active and reactive power, MW and MVAr. Either may be `None`.
    pub fn power(
        at: MeasuredAt,
        p: Option<Reading>,
        q: Option<Reading>,
        sigma: impl Into<Reading>,
    ) -> Self {
        Self {
            p,
            q,
            ..Self::new(at, sigma)
        }
    }

    /// The current into a branch at one end, A, its angle in degrees.
    pub fn current(
        branch: impl Into<String>,
        end: usize,
        current: impl Into<Reading>,
        angle: impl Into<Reading>,
        sigma: impl Into<Reading>,
        sigma_angle: f64,
    ) -> Self {
        let at = MeasuredAt::Branch {
            id: branch.into(),
            end,
        };
        Self {
            current: Some(current.into()),
            angle: Some(angle.into()),
            sigma_angle: Some(sigma_angle),
            ..Self::new(at, sigma)
        }
    }
}
