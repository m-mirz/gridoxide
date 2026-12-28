//! A security analysis of a CGMES model: the contingencies of a Contingency (CO) dataset for
//! [`Model::security_analysis`](crate::model::Model::security_analysis), and its result as a
//! `SecurityAnalysisResult` (SAR) dataset. See `docs/src/cgmes/security_analysis.md`.
//!
//! Choices the SAR profile leaves open:
//!
//! - Results are the violations, a violating terminal's per limit exceeded, plus the base case of
//!   each terminal a contingency violates.
//! - A contingency that does not converge has no result, as the profile has no place for it.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::error::Error;

use cimmodel::convert::{dataset_to_json, dataset_to_xml_for_profile};

use super::limits::current_limits;
use super::{CimDataset, GetI64, by_type, equipment_terminals, get};
use crate::model::{BranchEnd, Contingency, SecurityAnalysis, Table};

const SAR_TEMPLATE: &str = include_str!("sar_template.xml");
const TEMPLATE_HEADER: &str = "urn:uuid:00000000-0000-0000-0000-000000000000";
const TEMPLATE_CONTINGENCY_RESULT: &str = "_00000000-0000-0000-0000-000000000002";
const TEMPLATE_BASE_RESULT: &str = "_00000000-0000-0000-0000-000000000003";
const TEMPLATE_APPLIED: &str = "_00000000-0000-0000-0000-000000000004";

/// The terminal at each end of each branch, as [`to_model`](super::model::to_model) counts them: a
/// two-winding transformer's end 1 is its second. An equipment with other than a branch's terminals
/// may be in it too.
pub fn branch_terminals(ds: &CimDataset) -> HashMap<BranchEnd, &str> {
    let at = |branch: &str, end| BranchEnd {
        branch: branch.to_string(),
        end,
    };
    let mut windings: HashMap<&str, Vec<(i64, &str)>> = HashMap::new();
    for id in by_type(ds, "PowerTransformerEnd") {
        if let Some(end) = get(ds, id, "PowerTransformerEnd")
            && let Some(of) = end.get_ref("PowerTransformerEnd.PowerTransformer")
            && let Some(terminal) = end.get_ref("TransformerEnd.Terminal")
        {
            let number = end.get_i64("TransformerEnd.endNumber").unwrap_or(0);
            windings.entry(of).or_default().push((number, terminal));
        }
    }
    let mut found = HashMap::new();
    for (equipment, terminals) in equipment_terminals(ds) {
        if !windings.contains_key(equipment) {
            let ends = terminals.into_iter().enumerate();
            found.extend(ends.map(|(end, terminal)| (at(equipment, end), terminal)));
        }
    }
    for (transformer, mut ends) in windings {
        ends.sort();
        if ends.len() == 2 {
            ends.reverse();
        }
        for (end, (_, terminal)) in ends.into_iter().enumerate() {
            found.insert(at(transformer, end), terminal);
        }
    }
    found
}

/// Every contingency in `ds`, a decoded CO dataset, by mRID in its order, for
/// [`Model::security_analysis`](crate::model::Model::security_analysis). An element with a `contingentStatus` other than
/// `outOfService` is an error: it would need equipment put back, which this does not do.
pub fn read_contingencies(ds: &CimDataset) -> Result<Table<Contingency>, String> {
    let mut equipment: HashMap<&str, Vec<String>> = HashMap::new();
    for mrid in ds
        .by_type
        .get("nc:ContingencyEquipment")
        .into_iter()
        .flatten()
    {
        let element = &ds.entries[mrid];
        let status = element
            .get_ref("ContingencyEquipment.contingentStatus")
            .or_else(|| element.get_str("ContingencyEquipment.contingentStatus"))
            .unwrap_or("");
        if !status.ends_with("outOfService") {
            return Err(format!(
                "{mrid}: contingentStatus '{status}' is not outOfService"
            ));
        }
        if let (Some(contingency), Some(target)) = (
            element.get_ref("ContingencyElement.Contingency"),
            element.get_ref("ContingencyEquipment.Equipment"),
        ) {
            equipment
                .entry(contingency)
                .or_default()
                .push(target.to_string());
        }
    }
    let mut found = std::collections::BTreeMap::new();
    for class in [
        "nc:OrdinaryContingency",
        "nc:ExceptionalContingency",
        "nc:OutOfRangeContingency",
    ] {
        for mrid in ds.by_type.get(class).into_iter().flatten() {
            let mut out = equipment.remove(mrid.as_str()).unwrap_or_default();
            out.sort();
            let name = ds.entries[mrid].get_str("IdentifiedObject.name");
            let name = name.map(str::to_string);
            found.insert(mrid, Contingency { name, out });
        }
    }
    let mut contingencies = Table::default();
    for (mrid, contingency) in found {
        contingencies.insert(mrid, contingency);
    }
    Ok(contingencies)
}

/// The model's scenario: its state's, as files of an IGM may carry their own.
pub fn scenario_time(ds: &CimDataset) -> Result<String, String> {
    let headers = ds.by_type.get("FullModel").into_iter().flatten();
    let mut times = headers.filter_map(|mrid| {
        let header = &ds.entries[mrid];
        let profiles = header.get("Model.profile")?;
        let state = match profiles {
            cimmodel::FieldValue::Text(p) | cimmodel::FieldValue::Resource(p) => {
                p.contains("StateVariables")
            }
            cimmodel::FieldValue::TextList(p) | cimmodel::FieldValue::ResourceList(p) => {
                p.iter().any(|p| p.contains("StateVariables"))
            }
        };
        state.then(|| header.get_str("Model.scenarioTime").map(str::to_string))?
    });
    let time = times.next().ok_or("the model has no state (SV) header")?;
    Ok(time)
}

/// What a SAR's `dcat:Dataset` header says that the analysis cannot.
#[derive(Clone, Debug)]
pub struct SarHeader {
    pub title: String,
    pub description: String,
    /// A party in the reference data.
    pub publisher: String,
    /// The model collection the dataset is a version of.
    pub is_version_of: String,
    pub rights_holder: String,
    /// `prov:generatedAtTime`.
    pub generated_at: String,
}

/// A name-based identifier, in the form of a UUID: the same name gives the same one, so the same
/// analysis gives the same dataset. FNV-1a over 128 bits; nothing relies on its strength.
fn identifier(name: &str) -> String {
    let mut hash: u128 = 0x6c62272e07bb014262b821756295c58d;
    for byte in name.bytes() {
        hash ^= u128::from(byte);
        hash = hash.wrapping_mul(0x0000000001000000000000000000013b);
    }
    let hash = (hash & !(0xf_u128 << 76)) | (0x8_u128 << 76);
    let hash = (hash & !(0x3_u128 << 62)) | (0x2_u128 << 62);
    let hex = format!("{hash:032x}");
    format!(
        "{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    )
}

fn number(value: f64) -> serde_json::Value {
    serde_json::Value::String(format!("{value:.4}"))
}

/// `analysis` as a dataset of the `SecurityAnalysisResult` profile. It is of a model made from
/// `grid`, and of the contingencies of `contingencies`, a decoded CO dataset, which the result says
/// it requires.
pub fn to_sar(
    analysis: &SecurityAnalysis,
    grid: &CimDataset,
    contingencies: &CimDataset,
    header: &SarHeader,
) -> Result<String, Box<dyn Error>> {
    use serde_json::{Value, json};

    let mut dataset = CimDataset::decode_str(SAR_TEMPLATE)?;
    let template = dataset_to_json(&dataset);
    let header_class = dataset.entries[TEMPLATE_HEADER].class();
    let contingency_class = dataset.entries[TEMPLATE_CONTINGENCY_RESULT].class();
    let base_class = dataset.entries[TEMPLATE_BASE_RESULT].class();
    let applied_class = dataset.entries[TEMPLATE_APPLIED].class();

    let scenario_time = scenario_time(grid)?;
    let terminals = branch_terminals(grid);
    let terminal = |at: &BranchEnd| -> Result<&str, String> {
        let found = terminals.get(at).copied();
        found.ok_or_else(|| format!("the grid has no terminal {} of {}", at.end, at.branch))
    };
    let limits = current_limits(grid);
    let mut requires: Vec<&String> = contingencies
        .by_type
        .get("nc:Dataset")
        .into_iter()
        .flatten()
        .collect();
    requires.sort();

    let id = identifier(&format!(
        "dataset/{}/{}/{}",
        header.title, scenario_time, header.generated_at
    ));
    let mut own = template[TEMPLATE_HEADER].clone();
    let map = own.as_object_mut().expect("an element's JSON is an object");
    for (key, value) in [
        ("id", json!(format!("urn:uuid:{id}"))),
        ("identifier", json!(id)),
        ("title", json!(header.title)),
        ("description", json!(header.description)),
        (
            "versionNotes",
            json!(format!(
                "Violations of current limits, and the base case of the terminals they are \
                 on. Imbalance: {}.",
                analysis.sharing.name()
            )),
        ),
        ("publisher", json!(header.publisher)),
        ("isVersionOf", json!(header.is_version_of)),
        ("rightsHolder", json!(header.rights_holder)),
        ("generatedAtTime", json!(header.generated_at)),
        ("startDate", json!(scenario_time)),
        ("endDate", json!(scenario_time)),
        ("requires", json!(requires)),
    ] {
        map.insert(key.to_string(), value);
    }
    dataset.set(
        format!("urn:uuid:{id}"),
        dataset.element_from_json(header_class, &own)?,
    );

    // A result, under an identifier of what it is about; one after remedial actions, with
    // a RemedialActionApplied for each of them.
    let mut add = |contingency: Option<&str>,
                   applied: &[String],
                   terminal: &str,
                   limit: Option<&str>,
                   mut fields: Value|
     -> Result<(), Box<dyn Error>> {
        let about = format!(
            "{}/{terminal}/{}{}",
            contingency.unwrap_or(""),
            limit.unwrap_or(""),
            if applied.is_empty() {
                String::new()
            } else {
                format!("/after/{}", applied.join("+"))
            }
        );
        let key = format!("_{}", identifier(&about));
        let map = fields.as_object_mut().expect("built as an object");
        map.insert("id".to_string(), json!(key));
        map.insert("PowerFlowResult.ACDCTerminal".to_string(), json!(terminal));
        map.insert("PowerFlowResult.atTime".to_string(), json!(scenario_time));
        if let Some(contingency) = contingency {
            map.insert(
                "ContingencyPowerFlowResult.Contingency".to_string(),
                json!(contingency),
            );
        }
        if let Some(limit) = limit {
            map.insert("PowerFlowResult.OperationalLimit".to_string(), json!(limit));
        }
        let class = if contingency.is_some() {
            contingency_class
        } else {
            base_class
        };
        let element = dataset.element_from_json(class, &fields)?;
        dataset.set(key.clone(), element);
        for action in applied {
            let id = identifier(&format!("{about}/applied/{action}"));
            let fields = json!({
                "_type": "nc:RemedialActionApplied", "id": format!("_{id}"),
                "RemedialActionApplied.mRID": id,
                "RemedialActionApplied.PowerFlowResult": key,
                "RemedialActionApplied.RemedialAction": action,
            });
            let element = dataset.element_from_json(applied_class, &fields)?;
            dataset.set(format!("_{id}"), element);
        }
        Ok(())
    };

    let mut violated_in_base = HashSet::new();
    let mut ends = BTreeSet::new();
    for violation in &analysis.violations {
        ends.insert(&violation.at);
        if violation.contingency.is_none() {
            violated_in_base.insert(&violation.at);
        }
        let terminal = terminal(&violation.at)?;
        let limit = limits
            .iter()
            .find(|l| l.terminal == terminal && l.kind == violation.limit)
            .ok_or_else(|| {
                format!(
                    "the grid has no limit of {:?} at {terminal}",
                    violation.limit
                )
            })?;
        add(
            violation.contingency.as_deref(),
            &violation.applied,
            terminal,
            Some(limit.mrid),
            json!({
                "_type": if violation.contingency.is_some() {
                    "nc:ContingencyPowerFlowResult"
                } else {
                    "nc:BaseCasePowerFlowResult"
                },
                "PowerFlowResult.isViolation": "true",
                "PowerFlowResult.value": number(violation.percent()),
                "PowerFlowResult.absoluteValue": number(violation.flow.amps),
                "PowerFlowResult.valueA": number(violation.flow.amps),
                "PowerFlowResult.valueW": number(violation.flow.p),
                "PowerFlowResult.valueVAR": number(violation.flow.q),
            }),
        )?;
    }
    for at in ends.difference(&violated_in_base.into_iter().collect()) {
        let Some(flow) = analysis.base_flows.get(at) else {
            continue;
        };
        add(
            None,
            &[],
            terminal(at)?,
            None,
            json!({
                "_type": "nc:BaseCasePowerFlowResult",
                "PowerFlowResult.isViolation": "false",
                "PowerFlowResult.valueA": number(flow.amps),
                "PowerFlowResult.valueW": number(flow.p),
                "PowerFlowResult.valueVAR": number(flow.q),
            }),
        )?;
    }

    for mrid in [
        TEMPLATE_HEADER,
        TEMPLATE_CONTINGENCY_RESULT,
        TEMPLATE_BASE_RESULT,
        TEMPLATE_APPLIED,
    ] {
        dataset.remove(mrid);
    }
    dataset_to_xml_for_profile(&dataset, "SAR")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_identifier_is_of_its_name_and_in_a_uuids_form() {
        let id = identifier("a");
        assert_eq!(id, identifier("a"));
        assert_ne!(id, identifier("b"));
        assert_eq!(id.len(), 36);
        assert_eq!(id.as_bytes()[14], b'8');
    }

    #[test]
    fn the_template_decodes_to_what_to_sar_removes() {
        let dataset = CimDataset::decode_str(SAR_TEMPLATE).expect("the template decodes");
        for mrid in [
            TEMPLATE_HEADER,
            TEMPLATE_CONTINGENCY_RESULT,
            TEMPLATE_BASE_RESULT,
            TEMPLATE_APPLIED,
        ] {
            assert!(dataset.entries.contains_key(mrid), "{mrid}");
        }
    }
}
