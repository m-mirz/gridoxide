//! What a reader or an analysis decided on the model's behalf: what it left out, took for granted,
//! kept as stated, did not use, or found past a limit. Each note says what kind it is, the
//! elements it is about, and in its text what it did.

use std::fmt;

use serde::Serialize;

/// One note: its kind, the ids of the elements it is about (none where it is about the whole),
/// and what it says.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Note {
    pub kind: Kind,
    pub ids: Vec<String>,
    pub text: String,
}

impl Note {
    pub fn new(kind: Kind, ids: Vec<String>, text: impl Into<String>) -> Self {
        Self {
            kind,
            ids,
            text: text.into(),
        }
    }

    /// A note on one element.
    pub fn on(kind: Kind, id: impl Into<String>, text: impl Into<String>) -> Self {
        Self::new(kind, vec![id.into()], text)
    }

    /// A note on the whole, or on what it does not name.
    pub fn about(kind: Kind, text: impl Into<String>) -> Self {
        Self::new(kind, Vec::new(), text)
    }

    pub fn group(&self) -> Group {
        self.kind.group()
    }
}

impl fmt::Display for Note {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

/// A fieldless variant's name in snake case, as serde names it: `"past_reactive_limit"` for
/// `PastReactiveLimit`.
fn name(variant: impl fmt::Debug, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    for (i, c) in format!("{variant:?}").chars().enumerate() {
        if c.is_ascii_uppercase() && i > 0 {
            f.write_str("_")?;
        }
        write!(f, "{}", c.to_ascii_lowercase())?;
    }
    Ok(())
}

impl fmt::Display for Group {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        name(self, f)
    }
}

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        name(self, f)
    }
}

/// What a note says was done.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Group {
    /// Elements left out of the model or the network.
    LeftOut,
    /// A value or a choice taken for want of one stated.
    Assumed,
    /// Elements kept at what they state rather than doing what they are to.
    Held,
    /// Input that names nothing in the model, or that could not be read.
    Unused,
    /// A result past a limit, or short of a target.
    PastLimit,
    /// What was read, said for the record.
    Read,
}

/// Each kind of note gridoxide gives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    // Left out.
    /// Elements with a terminal at no node.
    NoNode,
    /// Elements of a class not read yet, or of an unknown one.
    NotRead,
    /// Areas left out.
    AreaLeftOut,
    /// Nodes whose nominal voltage nothing tells, out of service.
    NoNominalVoltage,
    /// Equivalent injections where merged models meet, out of service.
    BoundaryInjection,
    /// Buses cut off from the angle reference, left out of the solve.
    Disconnected,
    /// A converter that does not run, as nothing holds its DC voltage.
    ConverterIdle,
    /// Contingencies an optimization of remedial actions cannot take.
    ContingencyLeftOut,
    /// Limits it cannot check.
    LimitLeftOut,
    /// Remedial actions it cannot offer.
    ActionLeftOut,

    // Assumed.
    /// The angle reference chosen, as none is named or none holds its voltage.
    ReferenceChosen,
    /// A voltage given to what is at the angle reference, which nothing held.
    ReferenceVoltage,
    /// An angle reference no generator in service holds the voltage of.
    ReferenceUnheld,
    /// Machines holding different voltages at one node: one taken.
    VoltageTargets,
    /// A node in two areas, counted to one.
    AreaJoined,
    /// Parts of the grid in several areas by their tie flows, counted to the first.
    AreasContested,
    /// The angle reference in no area, taking up what the areas leave.
    ReferenceInNoArea,
    /// The area with the angle reference, whose export follows from the others'.
    AreaFollows,
    /// Lines joining buses of different nominal voltages, on one per-unit base.
    VoltageBases,
    /// A converter at a node without supply, its DC side solved as if it had one.
    ConverterUnsupplied,
    /// Tap changers read at their normal step.
    NormalStep,
    /// Machines whose limits are taken otherwise than stated.
    MachineLimits,
    /// Generators without reactive limits, unlimited there.
    NoReactiveLimits,
    /// Generators whose reactive limits depend on the active power: the widest taken.
    ReactiveCurve,
    /// Motors without a rated power, feeding nothing into a short circuit.
    NoRatedPower,
    /// Machines whose sequence impedances are not in the unit the format has them in, or do not
    /// tell it.
    SequenceUnits,
    /// Buses without voltage limits, held within the defaults.
    DefaultVoltageLimits,
    /// Buses without a nominal voltage, taken at one.
    DefaultNominalVoltage,
    /// Buses of a type held otherwise than stated.
    BusType,
    /// Lines with different shunt admittances at their ends, averaged.
    UnevenShunts,
    /// X-nodes kept as nodes.
    XNodes,
    /// A machine's dynamic data simplified.
    DynamicsSimplified,
    /// A generator without dynamic data, taken as a typical machine.
    TypicalMachine,
    /// A generator at an infinite bus, which does not swing.
    NoSwing,
    /// What a node feeds in beside its generators, taken as a constant current.
    ConstantCurrent,
    /// What the conversion of a file to CGMES decided, or had no place for.
    Conversion,

    // Held.
    /// Generators or converters feeding in their stated reactive power rather than holding a
    /// voltage.
    StatedReactive,
    /// Tap changers staying at their position.
    TapStays,
    /// A converter keeping its stated power.
    ConverterStated,
    /// Generators without a cost keeping their active power.
    NoCost,
    /// Buses no machine is connected to, their voltages held.
    VoltagesHeld,
    /// Phase tap changers limiting a current, which stay as they are.
    CurrentLimiter,

    // Unused.
    /// A cost for a generator the model does not have.
    CostUnused,
    /// Angle limits for a branch the model does not have.
    AngleLimitsUnused,
    /// A measurement, or a meter, the model has no place for.
    MeasurementUnused,
    /// A machine's dynamic data not used.
    DynamicsUnused,
    /// Voltage limits not taken.
    VoltageLimitsUnused,
    /// Tie flows at nothing that says where an area ends.
    TieFlowUnused,
    /// An impedance a switch has no place for.
    ImpedanceUnused,
    /// Costs not read.
    CostsNotRead,
    /// A file made for another model than the one it is read with.
    OtherModel,
    /// Voltage levels an area lists that are not in the file.
    UnknownVoltageLevel,
    /// Records of a file that match nothing in the model.
    RecordUnused,

    // Past a limit.
    /// A generator past a reactive limit.
    PastReactiveLimit,
    /// A generator past an active limit.
    PastActiveLimit,
    /// An area short of its export.
    ExportNotHeld,
    /// The controls of a power flow were not settled when it stopped solving again for them.
    ControlsNotSettled,

    // Read.
    /// What was read, counted.
    Counted,
}

impl Kind {
    pub fn group(self) -> Group {
        use Kind::*;
        match self {
            NoNode | NotRead | AreaLeftOut | NoNominalVoltage | BoundaryInjection
            | Disconnected | ConverterIdle | ContingencyLeftOut | LimitLeftOut | ActionLeftOut => {
                Group::LeftOut
            }
            ReferenceChosen
            | ReferenceVoltage
            | ReferenceUnheld
            | VoltageTargets
            | AreaJoined
            | AreasContested
            | ReferenceInNoArea
            | AreaFollows
            | VoltageBases
            | ConverterUnsupplied
            | NormalStep
            | MachineLimits
            | NoReactiveLimits
            | ReactiveCurve
            | NoRatedPower
            | SequenceUnits
            | DefaultVoltageLimits
            | DefaultNominalVoltage
            | BusType
            | UnevenShunts
            | XNodes
            | DynamicsSimplified
            | TypicalMachine
            | NoSwing
            | ConstantCurrent
            | Conversion => Group::Assumed,
            StatedReactive | TapStays | ConverterStated | NoCost | VoltagesHeld
            | CurrentLimiter => Group::Held,
            CostUnused | AngleLimitsUnused | MeasurementUnused | DynamicsUnused
            | VoltageLimitsUnused | TieFlowUnused | ImpedanceUnused | CostsNotRead
            | UnknownVoltageLevel | RecordUnused | OtherModel => Group::Unused,
            PastReactiveLimit | PastActiveLimit | ExportNotHeld | ControlsNotSettled => {
                Group::PastLimit
            }
            Counted => Group::Read,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_and_groups_are_named_as_serialised() {
        assert_eq!(Kind::PastReactiveLimit.to_string(), "past_reactive_limit");
        assert_eq!(Group::PastLimit.to_string(), "past_limit");
        let note = Note::on(Kind::TapStays, "t", "it stays");
        let json = serde_json::to_value(&note).unwrap();
        assert_eq!(json["kind"], "tap_stays");
        for kind in [
            Kind::NoNode,
            Kind::CostUnused,
            Kind::Counted,
            Kind::ReferenceInNoArea,
        ] {
            assert_eq!(serde_json::to_value(kind).unwrap(), kind.to_string());
        }
        assert_eq!(
            (note.to_string(), note.group()),
            ("it stays".into(), Group::Held)
        );
    }
}
