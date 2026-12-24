//! The kinds of equipment in a [`Model`](super::Model).
//!
//! Powers are in MW and MVAr, voltages in kV line to line, impedances in ohm and admittances in
//! siemens per phase, angles in degrees. A limit that is `None` does not limit.

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::dynamics::{EnergySource, GeneratorDynamics};
use crate::model::cost::CostCurve;
use crate::network::ZipKind;

/// A three-phase power, as its total or phase by phase.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Power {
    /// The total of the three phases, a third in each.
    Balanced(f64),
    /// Phases a, b and c.
    Phases([f64; 3]),
}

impl Power {
    pub fn total(&self) -> f64 {
        match self {
            Power::Balanced(p) => *p,
            Power::Phases(p) => p.iter().sum(),
        }
    }

    pub fn phases(&self) -> [f64; 3] {
        match self {
            Power::Balanced(p) => [p / 3.0; 3],
            Power::Phases(p) => *p,
        }
    }
}

impl Default for Power {
    fn default() -> Self {
        Power::Balanced(0.0)
    }
}

impl From<f64> for Power {
    fn from(p: f64) -> Self {
        Power::Balanced(p)
    }
}

impl From<[f64; 3]> for Power {
    fn from(p: [f64; 3]) -> Self {
        Power::Phases(p)
    }
}

/// Whether each end of a branch is connected. In a document, one `true` or `false` where all ends
/// agree, else one per end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ends<const N: usize>(pub [bool; N]);

impl<const N: usize> Default for Ends<N> {
    fn default() -> Self {
        Ends([true; N])
    }
}

impl<const N: usize> From<bool> for Ends<N> {
    fn from(all: bool) -> Self {
        Ends([all; N])
    }
}

impl<const N: usize> Serialize for Ends<N> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        if self.0.iter().all(|&e| e == self.0[0]) {
            s.serialize_bool(self.0[0])
        } else {
            self.0.as_slice().serialize(s)
        }
    }
}

impl<'de, const N: usize> Deserialize<'de> for Ends<N> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged, expecting = "expected true or false, or one of them per end")]
        enum Raw {
            All(bool),
            Each(Vec<bool>),
        }
        match Raw::deserialize(d)? {
            Raw::All(all) => Ok(all.into()),
            Raw::Each(each) => each.try_into().map(Ends).map_err(|each: Vec<bool>| {
                serde::de::Error::custom(format!("{} ends given, there are {N}", each.len()))
            }),
        }
    }
}

fn yes() -> bool {
    true
}

/// A place equipment connects to. Nodes joined by closed switches are one bus.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Node {
    pub name: Option<String>,
    /// Nominal voltage, kV.
    pub kv: f64,
    /// Voltage limits, kV.
    pub v_min: Option<f64>,
    pub v_max: Option<f64>,
    /// The angle held here, degrees, where this node is the angle reference. It is one while a
    /// generator in service holds its voltage, or is at it and holds another node's.
    pub reference: Option<f64>,
    /// The [`Area`] it is in, by id. A node where areas meet may be in none.
    pub area: Option<String>,
    /// The country it is in, as an ISO 3166 code.
    pub country: Option<String>,
    /// Out of service, the node and what is connected to it take no part.
    #[serde(default = "yes")]
    pub in_service: bool,
}

impl Node {
    pub fn new(kv: f64) -> Self {
        Self {
            name: None,
            kv,
            v_min: None,
            v_max: None,
            reference: None,
            area: None,
            country: None,
            in_service: true,
        }
    }
}

/// A control area: the nodes that name it, and what it has agreed to export.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Area {
    pub name: Option<String>,
    /// The active power that is to leave it, MW, negative for an import. It stays a plan unless an
    /// analysis is asked to hold it: see [`Model::area_interchange`](super::Model::area_interchange).
    pub export: Option<f64>,
}

/// A connection between two nodes without impedance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Switch {
    pub name: Option<String>,
    pub from: String,
    pub to: String,
    #[serde(default)]
    pub open: bool,
}

/// A branch's series and total shunt values in the zero sequence.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ZeroSequence {
    pub r: f64,
    pub x: f64,
    #[serde(default)]
    pub g: f64,
    #[serde(default)]
    pub b: f64,
}

/// A current above the permanent limit that a branch may carry for a while.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemporaryLimit {
    /// A.
    pub amps: f64,
    /// Seconds. `None` where it is not said.
    pub duration: Option<f64>,
}

/// A line or cable: a series impedance, with half of its shunt admittance at each end.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Line {
    pub name: Option<String>,
    pub from: String,
    pub to: String,
    #[serde(default)]
    pub in_service: Ends<2>,
    /// Ohm.
    pub r: f64,
    pub x: f64,
    /// The whole line's shunt admittance, siemens.
    #[serde(default)]
    pub g: f64,
    #[serde(default)]
    pub b: f64,
    pub zero: Option<ZeroSequence>,
    /// The conductor's temperature at the end of a short circuit, °C. Its resistance then is what the
    /// smallest short-circuit current meets. `None`: as at 20 °C.
    pub end_temperature: Option<f64>,
    /// Apparent power allowed at either end, MVA.
    pub rating_mva: Option<f64>,
    /// Current allowed at each end for good, A. Where `rating_mva` is given too, both hold.
    #[serde(default)]
    pub rating_a: [Option<f64>; 2],
    /// What may flow at each end for a while.
    #[serde(default)]
    pub temporary_a: [Vec<TemporaryLimit>; 2],
    /// Limits on the angle at `from` less the one at `to`, degrees.
    pub angle_min: Option<f64>,
    pub angle_max: Option<f64>,
}

/// How a transformer winding is connected, which decides the paths of the zero sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Winding {
    Wye,
    WyeGrounded,
    Delta,
    Zigzag,
    ZigzagGrounded,
}

impl Winding {
    /// The code [`network::transformer_seq_params`](crate::network::transformer_seq_params) takes.
    pub(crate) fn code(self) -> u8 {
        use crate::network::{DELTA, WYE, WYE_N, ZIGZAG, ZIGZAG_N};
        match self {
            Winding::Wye => WYE,
            Winding::WyeGrounded => WYE_N,
            Winding::Delta => DELTA,
            Winding::Zigzag => ZIGZAG,
            Winding::ZigzagGrounded => ZIGZAG_N,
        }
    }
}

/// What a tap changer does at one position.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TapStep {
    /// The winding's voltage over its rated one.
    pub ratio: f64,
    /// How far the winding's voltage is turned ahead, degrees.
    #[serde(default)]
    pub angle: f64,
    /// The resistance and the reactance at this position, ohm, instead of the transformer's `r` and
    /// `x`; of three windings, instead of those of the winding the changer is on.
    pub r: Option<f64>,
    pub x: Option<f64>,
}

/// What a tap changer moves to hold. Its position stays where it is unless an analysis is asked to
/// move it: see [`PowerFlowOptions::control_taps`](crate::powerflow::PowerFlowOptions::control_taps).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "holds", rename_all = "snake_case", deny_unknown_fields)]
pub enum TapControl {
    /// The voltage of a node, kV, which need not be one of the transformer's.
    Voltage {
        node: String,
        target: f64,
        /// How wide the band around the target is that is good enough: half of it to each side.
        deadband: f64,
        #[serde(default = "yes")]
        enabled: bool,
    },
    /// The active power into a line or transformer, MW.
    ActivePower {
        branch: String,
        /// The end it is measured at: 0 is `from`, 1 is `to`; of three windings, which one.
        end: usize,
        target: f64,
        deadband: f64,
        #[serde(default = "yes")]
        enabled: bool,
    },
}

impl TapControl {
    pub fn enabled(&self) -> bool {
        match self {
            TapControl::Voltage { enabled, .. } | TapControl::ActivePower { enabled, .. } => {
                *enabled
            }
        }
    }
}

/// Changes a winding's voltage, in equal steps or as a table says.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TapChanger {
    /// The winding it is on: 0 is `from`, 1 is `to`. Of three windings, which one, from 0.
    pub winding: usize,
    pub position: i32,
    pub low: i32,
    pub high: i32,
    /// The position at which the winding has its rated voltage.
    pub neutral: i32,
    /// What a step adds to the winding's voltage, kV.
    #[serde(default)]
    pub step_kv: f64,
    /// Each position from `low` to `high`, where the steps are not equal or turn the voltage.
    /// `step_kv` is not read then.
    pub table: Option<Vec<TapStep>>,
    pub control: Option<TapControl>,
    /// Whether it moves under load, which a short circuit's correction factor depends on.
    #[serde(default)]
    pub on_load: bool,
}

impl TapChanger {
    /// The lowest and the highest position.
    pub fn range(&self) -> (i32, i32) {
        (self.low.min(self.high), self.low.max(self.high))
    }

    /// What it does at a position, or at the nearest one it has, to a winding of this rated
    /// voltage. `None` where the table does not have one step per position.
    pub fn step(&self, position: i32, rated_kv: f64) -> Option<TapStep> {
        let (low, high) = self.range();
        let position = position.clamp(low, high);
        match &self.table {
            None => Some(TapStep {
                ratio: 1.0 + f64::from(position - self.neutral) * self.step_kv / rated_kv,
                angle: 0.0,
                r: None,
                x: None,
            }),
            Some(table) if table.len() as i64 == i64::from(high) - i64::from(low) + 1 => {
                Some(table[(position - low) as usize])
            }
            Some(_) => None,
        }
    }
}

/// A two-winding transformer: an ideal one at `from`, then the impedance, with half of the shunt
/// admittance at each of its ends.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Transformer {
    pub name: Option<String>,
    pub from: String,
    pub to: String,
    #[serde(default)]
    pub in_service: Ends<2>,
    /// The windings' rated voltages, kV.
    pub rated_kv: [f64; 2],
    /// Ohm, seen from the `to` side.
    pub r: f64,
    pub x: f64,
    /// Siemens, seen from the `to` side.
    #[serde(default)]
    pub g: f64,
    #[serde(default)]
    pub b: f64,
    /// How far the voltage at `from` leads the one at `to`, degrees.
    #[serde(default)]
    pub shift: f64,
    /// Hours of the vector group that `shift` leaves out, each 30° that `from` leads. Data for balanced
    /// analyses often leaves them out, as they turn a whole voltage level alike, and so a balanced
    /// power flow does too. The phases of an unbalanced one do not come out right without them.
    #[serde(default)]
    pub clock: i32,
    pub tap: Option<TapChanger>,
    pub windings: Option<[Winding; 2]>,
    /// Resistance and reactance in the zero sequence, ohm, seen from the `to` side. `None`: as in the
    /// positive one.
    pub zero: Option<[f64; 2]>,
    /// Resistance and reactance between each winding's neutral and earth, ohm, where it is grounded.
    #[serde(default)]
    pub neutral: [[f64; 2]; 2],
    pub rated_mva: Option<f64>,
    /// Whether it and the generator at its lower voltage are one power station unit, which a short
    /// circuit corrects together.
    #[serde(default)]
    pub generator_unit: bool,
    /// Apparent power allowed at either end, MVA.
    pub rating_mva: Option<f64>,
    /// Current allowed at each end for good, A. Where `rating_mva` is given too, both hold.
    #[serde(default)]
    pub rating_a: [Option<f64>; 2],
    /// What may flow at each end for a while.
    #[serde(default)]
    pub temporary_a: [Vec<TemporaryLimit>; 2],
    /// Limits on the angle at `from` less the one at `to`, degrees.
    pub angle_min: Option<f64>,
    pub angle_max: Option<f64>,
}

/// A three-winding transformer, as a star: an impedance from each winding to a common point, with
/// half of the winding's shunt admittance at each of its ends, then an ideal transformer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Transformer3 {
    pub name: Option<String>,
    pub nodes: [String; 3],
    #[serde(default)]
    pub in_service: Ends<3>,
    /// The windings' rated voltages, kV.
    pub rated_kv: [f64; 3],
    /// Ohm, each seen from its own winding. One of them may be negative.
    pub r: [f64; 3],
    pub x: [f64; 3],
    /// Siemens, each seen from its own winding.
    #[serde(default)]
    pub g: [f64; 3],
    #[serde(default)]
    pub b: [f64; 3],
    /// How far the first winding's voltage leads the second's and the third's, degrees.
    #[serde(default)]
    pub shift: [f64; 2],
    /// Hours of the vector group that `shift` leaves out: see [`Transformer::clock`].
    #[serde(default)]
    pub clock: [i32; 2],
    /// At most one per winding.
    #[serde(default)]
    pub taps: Vec<TapChanger>,
    pub windings: Option<[Winding; 3]>,
    /// Resistance and reactance of each winding in the zero sequence, ohm, seen from that winding.
    /// `None`: as in the positive one.
    pub zero: Option<[[f64; 2]; 3]>,
    /// Resistance and reactance between each winding's neutral and earth, ohm, where it is grounded.
    #[serde(default)]
    pub neutral: [[f64; 2]; 3],
    #[serde(default)]
    pub rated_mva: [Option<f64>; 3],
    /// Current allowed at each winding for good, A.
    #[serde(default)]
    pub rating_a: [Option<f64>; 3],
    /// What may flow at each end for a while.
    #[serde(default)]
    pub temporary_a: [Vec<TemporaryLimit>; 3],
}

fn constant_power() -> ZipKind {
    ZipKind::ConstPower
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Load {
    pub name: Option<String>,
    pub node: String,
    #[serde(default = "yes")]
    pub in_service: bool,
    /// What it draws, MW and MVAr.
    #[serde(default)]
    pub p: Power,
    #[serde(default)]
    pub q: Power,
    /// What stays constant when the voltage is not nominal.
    #[serde(default = "constant_power")]
    pub kind: ZipKind,
    /// What it feeds into a short circuit, as a motor does. `None`: nothing.
    pub infeed: Option<Infeed>,
    /// The exponents by which its active and reactive power follow the voltage in a simulation over
    /// time, from the power and the voltage at the start. `None`: 2, a constant admittance.
    #[serde(default)]
    pub exponents: Option<[f64; 2]>,
}

/// What a machine, or the grid beyond the model, feeds into a short circuit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Infeed {
    SynchronousMachine {
        rated_mva: f64,
        /// The saturated subtransient reactance, per unit of its rating.
        x: f64,
        /// Armature resistance, ohm. `None`: the share of the reactance the standard gives.
        r: Option<f64>,
        /// `None`: its node's nominal voltage.
        rated_kv: Option<f64>,
        power_factor: Option<f64>,
        /// How far above its rated voltage it runs for good, %.
        #[serde(default)]
        voltage_range: f64,
        /// Resistance and reactance in the negative sequence, per unit. `None`: as in the positive one.
        negative: Option<[f64; 2]>,
        /// Resistance and reactance in the zero sequence, per unit. `None`: its star point is not
        /// earthed.
        zero: Option<[f64; 2]>,
        /// Resistance and reactance between its star point and earth, ohm.
        #[serde(default)]
        neutral: [f64; 2],
    },
    AsynchronousMachine {
        rated_mva: f64,
        /// `None`: its node's nominal voltage.
        rated_kv: Option<f64>,
        /// The current with a locked rotor over the rated one.
        locked_rotor_current: Option<f64>,
        /// Resistance over reactance with a locked rotor.
        r_over_x: Option<f64>,
        /// Mechanical power, MW.
        rated_mw: Option<f64>,
        pole_pairs: Option<f64>,
    },
    /// A grid, by the current it feeds into a short circuit at its node.
    Network {
        max: Option<InfeedLevel>,
        /// For the smallest short-circuit currents. `None`: `max`.
        min: Option<InfeedLevel>,
        /// The voltage factor `max` was found with. `None`: 1.1.
        voltage_factor: Option<f64>,
    },
    /// A source behind this resistance and reactance, ohm.
    Impedance {
        positive: [f64; 2],
        /// `None`: as in the positive one.
        negative: Option<[f64; 2]>,
        /// `None`: no path to earth.
        zero: Option<[f64; 2]>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InfeedLevel {
    /// The initial symmetrical short-circuit current, A.
    pub current: f64,
    pub r_over_x: Option<f64>,
    /// `None`: no path to earth.
    pub z0_over_z1: Option<f64>,
    pub r0_over_x0: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Generator {
    pub name: Option<String>,
    pub node: String,
    #[serde(default = "yes")]
    pub in_service: bool,
    /// What it feeds in, MW and MVAr.
    #[serde(default)]
    pub p: Power,
    #[serde(default)]
    pub q: Power,
    /// The voltage it holds, kV, with the reactive power that takes. `None`: it feeds in `q`.
    pub voltage: Option<f64>,
    /// The node whose voltage it holds, where that is not its own.
    pub voltage_node: Option<String>,
    pub p_min: Option<f64>,
    pub p_max: Option<f64>,
    /// Whether it takes up a share of an imbalance, by its `p_max`.
    #[serde(default = "yes")]
    pub participates: bool,
    pub q_min: Option<f64>,
    pub q_max: Option<f64>,
    /// Cost per hour over the output in MW.
    pub cost: Option<CostCurve>,
    /// What stays constant when the voltage is not nominal.
    #[serde(default = "constant_power")]
    pub kind: ZipKind,
    /// What it feeds into a short circuit. `None`: not known, so nothing, which the result says.
    pub infeed: Option<Infeed>,
    #[serde(default)]
    pub rated_mva: Option<f64>,
    #[serde(default)]
    pub source: Option<EnergySource>,
    /// The transient reactance of a synchronous machine, per unit of `rated_mva`. Only for one
    /// without [`dynamics`](Self::dynamics), which is then a typical one but for this.
    #[serde(default)]
    pub x_transient: Option<f64>,
    /// What it does in a simulation over time. `None`: not known.
    #[serde(default)]
    pub dynamics: Option<GeneratorDynamics>,
}

/// The grid beyond the model: a fixed voltage, behind an impedance where its short-circuit power is
/// given.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExternalGrid {
    pub name: Option<String>,
    pub node: String,
    #[serde(default = "yes")]
    pub in_service: bool,
    /// kV.
    pub voltage: f64,
    /// Degrees.
    #[serde(default)]
    pub angle: f64,
    /// MVA. `None`: the voltage is held at the node itself.
    pub short_circuit_mva: Option<f64>,
    /// Resistance over reactance of the impedance.
    #[serde(default = "tenth")]
    pub r_over_x: f64,
    /// The zero sequence's impedance over the positive sequence's.
    #[serde(default = "one")]
    pub z0_over_z1: f64,
}

fn tenth() -> f64 {
    0.1
}

fn one() -> f64 {
    1.0
}

/// An admittance to ground.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shunt {
    pub name: Option<String>,
    pub node: String,
    #[serde(default = "yes")]
    pub in_service: bool,
    /// Siemens.
    #[serde(default)]
    pub g: f64,
    #[serde(default)]
    pub b: f64,
    /// Conductance and susceptance in the zero sequence.
    pub zero: Option<[f64; 2]>,
}

/// A place DC equipment connects to: one pole, or the neutral between two.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DcNode {
    pub name: Option<String>,
    /// The resistance of its connection to earth, ohm. 0 is a solid one, `None` is none.
    pub ground: Option<f64>,
}

/// A DC line, cable or smoothing reactor, by its resistance. One without is a closed DC switch.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DcLine {
    pub name: Option<String>,
    pub from: String,
    pub to: String,
    #[serde(default = "yes")]
    pub in_service: bool,
    /// Ohm.
    pub r: f64,
}

/// What a converter holds with the power it moves between the AC and the DC side.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "holds", rename_all = "snake_case", deny_unknown_fields)]
pub enum ConverterControl {
    /// The voltage between its DC nodes, kV. A DC grid needs one that does.
    DcVoltage { target: f64 },
    /// Its DC current, A, positive where it feeds the DC side.
    DcCurrent { target: f64 },
    /// The active power it draws from its AC node, MW, negative where it feeds in there.
    Power { target: f64 },
}

/// A converter between an AC node and two DC nodes.
///
/// Its losses are `loss_idle + loss_linear·I + loss_quadratic·I²`, in MW, with the DC current in kA.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Converter {
    pub name: Option<String>,
    /// Its AC node.
    pub node: String,
    /// The positive one, then the one its current returns from.
    pub dc_nodes: [String; 2],
    #[serde(default = "yes")]
    pub in_service: bool,
    pub control: ConverterControl,
    /// The reactive power it draws from its AC node, MVAr.
    #[serde(default)]
    pub q: f64,
    /// The AC voltage it holds, kV, with the reactive power that takes. `None`: it draws `q`.
    pub voltage: Option<f64>,
    /// The node whose voltage it holds, where that is not its own.
    pub voltage_node: Option<String>,
    /// Limits on `q` where it holds a voltage.
    pub q_min: Option<f64>,
    pub q_max: Option<f64>,
    /// Whether the AC voltage commutates its valves. It draws no `q` then while it has no current.
    #[serde(default)]
    pub line_commutated: bool,
    #[serde(default)]
    pub loss_idle: f64,
    #[serde(default)]
    pub loss_linear: f64,
    #[serde(default)]
    pub loss_quadratic: f64,
}
