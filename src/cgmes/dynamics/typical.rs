//! Typical machines, for a model without dynamic data.
//!
//! The values are those of the IEEE Reliability Test System 1996, table 15, "System Dynamic Data"
//! (C. Grigg et al., *IEEE Transactions on Power Systems* 14(3), 1999), which gives a classical
//! machine, a transient reactance and an inertia for each of its units and calls them typical of
//! the type and size. It states no damping, so none is assumed.
//!
//! The table has the reactance on the unit's MVA and the inertia, MJ, per MW of its size. A model
//! here has both on the MVA, so the inertia is converted by the table's own ratio of the two.

use crate::dynamics::models::machine::GenClsParams;

use super::Element;

/// A row of the table: X'd on the MVA base, H in MJ/MW, MW, MVA.
struct Row(f64, f64, f64, f64);

const HYDRO: Row = Row(0.28, 3.5, 50.0, 53.0);
const NUCLEAR: Row = Row(0.40, 5.0, 400.0, 471.0);
const STEAM: Row = Row(0.30, 3.0, 350.0, 412.0);

impl Row {
    /// Seconds on the MVA base.
    fn h(&self) -> f64 {
        self.1 * self.2 / self.3
    }
}

/// The classical machine typical of `sm`, of a generating unit of the class `unit`, and what it
/// is, in words; none without a `ratedS`.
///
/// A transient reactance the model states for short circuits (`satDirectTransX`) is kept.
pub(super) fn machine(sm: &Element, unit: &str) -> Option<(GenClsParams, String)> {
    let mbase = sm
        .get_f64("RotatingMachine.ratedS")
        .filter(|s| s.is_finite() && *s > 0.0)?;
    let (kind, row) = match unit {
        "HydroGeneratingUnit" => ("hydro unit", HYDRO),
        "NuclearGeneratingUnit" => ("nuclear unit", NUCLEAR),
        "ThermalGeneratingUnit" => ("steam unit", STEAM),
        // A condenser, or a unit of no stated kind.
        _ => ("steam unit, its kind not being stated", STEAM),
    };
    let stated = sm
        .get_f64("SynchronousMachine.satDirectTransX")
        .filter(|x| x.is_finite() && *x > 0.0);
    let (h, xdp) = (row.h(), stated.unwrap_or(row.0));
    let of = if stated.is_some() {
        " of the model"
    } else {
        ""
    };
    Some((
        GenClsParams {
            h,
            d: 0.0,
            ra: 0.0,
            xdp,
            mbase,
        },
        format!("as a typical {kind}: H {h:.2} s, X'd {xdp:.2}{of}"),
    ))
}
