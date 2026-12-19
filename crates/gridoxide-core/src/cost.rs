//! What a generator's output costs.

use serde::{Deserialize, Serialize};

/// How a generator's cost varies with its active-power output.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "model", rename_all = "snake_case")]
pub enum CostCurve {
    /// `coefficients[k]` multiplies `p^k` — **ascending** order, so index is
    /// degree.
    ///
    /// MATPOWER stores these highest-degree first; the converter reverses them
    /// on the way in. Ascending is self-describing, and the reversal is the
    /// single most likely thing to get backwards, so it lives in one place
    /// with a test rather than at every point of use.
    Polynomial { coefficients: Vec<f64> },
    /// Breakpoints as `(output, cost)` pairs, in ascending output order.
    PiecewiseLinear { points: Vec<(f64, f64)> },
}

impl CostCurve {
    /// Cost of producing `p`, in the curve's own units.
    ///
    /// Outside a piecewise curve's breakpoints the nearest segment is
    /// extended rather than the value clamped: a clamp would make the curve
    /// flat there, which reads to an optimizer as free production beyond the
    /// last breakpoint.
    pub fn evaluate(&self, p: f64) -> f64 {
        match self {
            Self::Polynomial { coefficients } => {
                // Horner, from the highest degree down.
                coefficients.iter().rev().fold(0.0, |acc, c| acc * p + c)
            }
            Self::PiecewiseLinear { points } => match points.len() {
                0 => 0.0,
                1 => points[0].1,
                _ => {
                    let segment = points
                        .windows(2)
                        .find(|w| p <= w[1].0)
                        .unwrap_or_else(|| &points[points.len() - 2..]);
                    let ((x0, y0), (x1, y1)) = (segment[0], segment[1]);
                    if x1 == x0 {
                        y0
                    } else {
                        y0 + (y1 - y0) * (p - x0) / (x1 - x0)
                    }
                }
            },
        }
    }

    /// Marginal cost — `d(cost)/dp` — at `p`.
    ///
    /// This is the quantity a locational marginal price is compared against,
    /// so it is worth having directly rather than differencing `evaluate`.
    pub fn marginal(&self, p: f64) -> f64 {
        match self {
            Self::Polynomial { coefficients } => coefficients
                .iter()
                .enumerate()
                .skip(1)
                .map(|(k, c)| c * (k as f64) * p.powi(k as i32 - 1))
                .sum(),
            Self::PiecewiseLinear { points } => {
                if points.len() < 2 {
                    return 0.0;
                }
                let segment = points
                    .windows(2)
                    .find(|w| p <= w[1].0)
                    .unwrap_or_else(|| &points[points.len() - 2..]);
                let ((x0, y0), (x1, y1)) = (segment[0], segment[1]);
                if x1 == x0 { 0.0 } else { (y1 - y0) / (x1 - x0) }
            }
        }
    }

    /// Rewrites the curve so its argument is per-unit on `base_mva` rather
    /// than MW, leaving the cost itself in dollars per hour.
    ///
    /// With `p_mw = base · p_pu`, the term `c_k · p_mw^k` becomes
    /// `c_k · base^k · p_pu^k`, so **coefficient `k` scales by `base^k`** —
    /// the constant is untouched, the linear term scales once, the quadratic
    /// twice. Getting this wrong produces a cost that is off by orders of
    /// magnitude on the quadratic term alone while still looking like a cost,
    /// which is why it is a method with a test rather than an expression
    /// inlined into the objective assembly.
    pub fn to_per_unit(&self, base_mva: f64) -> Self {
        match self {
            Self::Polynomial { coefficients } => Self::Polynomial {
                coefficients: coefficients
                    .iter()
                    .enumerate()
                    .map(|(k, c)| c * base_mva.powi(k as i32))
                    .collect(),
            },
            Self::PiecewiseLinear { points } => Self::PiecewiseLinear {
                points: points.iter().map(|&(x, y)| (x / base_mva, y)).collect(),
            },
        }
    }

    /// Whether the curve is convex, which decides whether the OPF built on it
    /// is.
    ///
    /// A quadratic is convex when its leading coefficient is non-negative; a
    /// piecewise-linear curve when its segment slopes are non-decreasing. A
    /// non-convex curve is not an error here — it is data — but it does mean
    /// a solution can no longer be proven optimal, so the formulation should refuse it rather than return a
    /// number nobody can certify.
    pub fn is_convex(&self) -> bool {
        match self {
            Self::Polynomial { coefficients } => match coefficients.len() {
                0..=2 => true,
                3 => coefficients[2] >= 0.0,
                // A cubic or higher is not convex over an unbounded domain
                // whatever its coefficients, and MATPOWER's own OPF rejects
                // them for the same reason.
                _ => false,
            },
            Self::PiecewiseLinear { points } => points
                .windows(3)
                .all(|w| slope(w[0], w[1]) <= slope(w[1], w[2]) + 1e-12),
        }
    }
}

fn slope(a: (f64, f64), b: (f64, f64)) -> f64 {
    if b.0 == a.0 {
        0.0
    } else {
        (b.1 - a.1) / (b.0 - a.0)
    }
}
