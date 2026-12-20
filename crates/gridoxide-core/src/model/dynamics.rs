//! What a generator or a load is in a simulation of the grid over time: the data. The equations are
//! in the `dynamics` module of the `gridoxide` crate.

use serde::{Deserialize, Serialize};

/// What a generator does when the voltage or the frequency at its node changes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GeneratorDynamics {
    SynchronousMachine(Box<UnitDynamics>),
    /// The grid beyond the model: its node's voltage stays as it is, in magnitude, angle and
    /// frequency.
    InfiniteBus,
    /// What is behind a converter: a current that follows the angle of its voltage. It has no rotor
    /// to swing, and as an admittance a source would grow with the square of the voltage.
    ConstantCurrent,
    /// What feeds in reactive power as a capacitor does.
    ConstantAdmittance,
}

/// A synchronous machine with its controls. Without one, what it controls is constant.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnitDynamics {
    pub machine: MachineSpec,
    /// What sets its field voltage.
    #[serde(default)]
    pub avr: Option<AvrSpec>,
    /// What sets its mechanical power, per unit on the model's `base_mva`.
    #[serde(default)]
    pub gov: Option<GovSpec>,
    #[serde(default)]
    pub pss: Option<PssSpec>,
    /// The transformer between the machine and its node, where the model does not have it.
    #[serde(default)]
    pub step_up: Option<StepUp>,
}

/// What drives a generator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnergySource {
    Hydro,
    Nuclear,
    Thermal,
    Wind,
    Solar,
}

/// A limit on a state or an output. `None` on either side means unbounded.
///
/// Held as `Option<f64>` rather than `±∞` because these come from and go back
/// to JSON, which has no infinity — `null` is the natural spelling of "no
/// limit" and survives a round trip, where `f64::INFINITY` does not.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Limits {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
}

impl Limits {
    pub const NONE: Limits = Limits {
        min: None,
        max: None,
    };

    pub fn new(min: f64, max: f64) -> Self {
        Self {
            min: Some(min),
            max: Some(max),
        }
    }

    pub fn lower(&self) -> f64 {
        self.min.unwrap_or(f64::NEG_INFINITY)
    }

    pub fn upper(&self) -> f64 {
        self.max.unwrap_or(f64::INFINITY)
    }

    pub fn is_bounded(&self) -> bool {
        self.min.is_some() || self.max.is_some()
    }
}

/// The classical machine's parameters as a data file states them: on the machine's own MVA
/// rating, which is not the network's.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenClsParams {
    /// Inertia constant, seconds, on `mbase`.
    pub h: f64,
    /// Damping coefficient, per unit on `mbase`. Often zero.
    pub d: f64,
    /// Armature resistance, per unit on `mbase`. Often zero.
    pub ra: f64,
    /// Transient reactance `x'_d`, per unit on `mbase`.
    pub xdp: f64,
    /// The machine's own MVA rating, in the same units as the network's
    /// `s_base`.
    pub mbase: f64,
}

/// The fourth-order machine's parameters, on the machine's own MVA rating.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenTransientParams {
    pub h: f64,
    pub d: f64,
    pub ra: f64,
    /// Synchronous reactances.
    pub xd: f64,
    pub xq: f64,
    /// Transient reactances. Must be strictly below the synchronous ones — a
    /// machine whose transient reactance exceeds its synchronous one has a
    /// negative field time constant in disguise.
    pub xdp: f64,
    pub xqp: f64,
    /// Open-circuit transient time constants, seconds.
    pub td0p: f64,
    pub tq0p: f64,
    pub mbase: f64,
}

/// The sixth-order machine's parameters, on the machine's own MVA rating.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenRoundParams {
    pub h: f64,
    pub d: f64,
    pub ra: f64,
    pub xd: f64,
    pub xq: f64,
    pub xdp: f64,
    pub xqp: f64,
    /// Subtransient reactances. Below the transient ones, and both above the
    /// leakage reactance — the ordering `x_l < x'' < x' < x` is what makes the
    /// interpolation coefficients lie in `[0, 1]`, and a set that violates it
    /// is not a machine.
    pub xdpp: f64,
    pub xqpp: f64,
    /// Stator leakage reactance.
    pub xl: f64,
    pub td0p: f64,
    pub tq0p: f64,
    /// Open-circuit subtransient time constants, seconds. Short — tens of
    /// milliseconds — which is what makes this model stiff and what the
    /// integrator's backward-Euler damping was put in for.
    pub td0pp: f64,
    pub tq0pp: f64,
    pub mbase: f64,
}

/// The fifth-order machine's parameters, on the machine's own MVA rating.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenSalientParams {
    pub h: f64,
    pub d: f64,
    pub ra: f64,
    pub xd: f64,
    pub xq: f64,
    pub xdp: f64,
    pub xdpp: f64,
    /// The single `q`-axis subtransient reactance. There is no `x'_q`.
    pub xqpp: f64,
    pub xl: f64,
    pub td0p: f64,
    pub td0pp: f64,
    /// The single `q`-axis open-circuit time constant.
    pub tq0pp: f64,
    pub mbase: f64,
}

/// A saturation characteristic as Dynawo states it: each axis's magnetizing
/// reactance falls by `1 + m·ψ^n` at an air-gap flux of `ψ` per unit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Saturation {
    pub md: f64,
    pub mq: f64,
    pub nd: f64,
    pub nq: f64,
}

/// A round-rotor machine with saturation, on the machine's own MVA rating.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenRoundSaturatedParams {
    #[serde(flatten)]
    pub machine: GenRoundParams,
    #[serde(flatten)]
    pub saturation: Saturation,
}

/// A salient-pole machine with saturation, on the machine's own MVA rating.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenSalientSaturatedParams {
    #[serde(flatten)]
    pub machine: GenSalientParams,
    #[serde(flatten)]
    pub saturation: Saturation,
}

/// The machine models, tagged by `"model"`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "model", rename_all = "snake_case")]
pub enum MachineSpec {
    GenCls(GenClsParams),
    GenTransient(GenTransientParams),
    GenRound(GenRoundParams),
    /// Fifth order: a salient-pole machine, with one `q`-axis damper.
    GenSalient(GenSalientParams),
    /// The two above with a saturation characteristic.
    GenRoundSaturated(GenRoundSaturatedParams),
    GenSalientSaturated(GenSalientSaturatedParams),
}

/// SEXS's parameters. Per unit on the machine's own base, and
/// dimensionless besides the time constants, so nothing here needs converting.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SexsParams {
    /// Regulator gain. Large — 100 to 400 is ordinary.
    pub k: f64,
    /// Lead time constant, seconds. Zero is allowed (no lead).
    pub ta: f64,
    /// Lag time constant, seconds.
    pub tb: f64,
    /// Exciter time constant, seconds.
    pub te: f64,
    /// Field-voltage ceiling and floor. Unbounded when absent.
    #[serde(default)]
    pub limits: Limits,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "model", rename_all = "snake_case")]
pub enum AvrSpec {
    Sexs(SexsParams),
    /// A pure gain, with no dynamics — what Dynawo's `VRProportional` is.
    VrProportional {
        k: f64,
        #[serde(default)]
        limits: Limits,
    },
}

/// TGOV1's parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tgov1Params {
    /// Droop, per unit. `0.05` is the usual setting.
    pub r: f64,
    /// Governor time constant, seconds.
    pub t1: f64,
    /// Turbine lead, seconds.
    pub t2: f64,
    /// Turbine lag, seconds.
    pub t3: f64,
    /// Turbine damping, per unit. Often zero.
    pub dt: f64,
    /// Valve position limits, per unit on the network base. Unbounded when
    /// absent.
    #[serde(default)]
    pub limits: Limits,
    /// Valve **rate** limits, per unit per second — how fast it may travel,
    /// closing (`min`, negative) and opening (`max`). Unbounded when absent.
    #[serde(default)]
    pub rate: Limits,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "model", rename_all = "snake_case")]
pub enum GovSpec {
    Tgov1(Tgov1Params),
    /// A pure gain, `K = 1/R`, on the **network** base — what Dynawo's
    /// `GoverProportional` is.
    GoverProportional {
        k: f64,
        #[serde(default)]
        limits: Limits,
    },
}

/// STAB1's parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stab1Params {
    /// Stabilizer gain.
    pub k: f64,
    /// Washout time constant, seconds. Long compared with the oscillation —
    /// 5 to 10 s is usual — so that it removes the steady component without
    /// distorting the swing.
    pub tw: f64,
    pub t1: f64,
    pub t2: f64,
    pub t3: f64,
    pub t4: f64,
    /// Output limits on `v_s`. Unbounded when absent.
    #[serde(default)]
    pub limits: Limits,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "model", rename_all = "snake_case")]
pub enum PssSpec {
    Stab1(Stab1Params),
}

/// A machine's step-up transformer: its series impedance, per unit on the
/// machine's own MVA rating, at nominal ratio.
///
/// It adds to the machine's stator resistance and reactances, and puts the
/// voltage the exciter reads on the machine's side of it.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
pub struct StepUp {
    #[serde(default)]
    pub r: f64,
    pub x: f64,
}
