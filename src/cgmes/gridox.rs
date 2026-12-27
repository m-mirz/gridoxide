//! A [`GridoxFile`] fitted to a CGMES model: its mRIDs spelled as the model spells them, and
//! what of it the model does not have.

use std::collections::HashSet;

use crate::gridox_file::{GridoxFile, bare_mrid};
use crate::measurement_file::Place;

use super::{CimDataset, by_type};

/// How a file fits a model.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GridoxFit {
    /// Whether one of the `FullModel`s the file names is loaded, or superseded by one that is.
    /// `None` where the file names none or the model has no header, so that nothing can be said.
    /// Not a reason to refuse the file: a model exported anew has a new header, and its objects
    /// keep their mRIDs.
    pub same_model: Option<bool>,
    /// Entries whose object is not in the model: the section, and the mRID as the file has it.
    pub missing: Vec<(&'static str, String)>,
}

/// `file` with each mRID as `ds` spells it, and how it fits. An entry without an object is left
/// as it is.
pub fn fit(file: &GridoxFile, ds: &CimDataset) -> (GridoxFile, GridoxFit) {
    let mut file = file.clone();
    let mut fit = GridoxFit {
        same_model: same_model(&file.models, ds),
        ..Default::default()
    };
    let mut place = |section: &'static str, id: &mut String| match spelling(id, ds) {
        Some(known) => *id = known,
        None => fit.missing.push((section, id.clone())),
    };
    #[cfg(feature = "opf")]
    {
        for c in &mut file.costs {
            place("costs", &mut c.machine);
        }
        for l in &mut file.angle_limits {
            place("angle_limits", &mut l.branch);
        }
    }
    for m in &mut file.measurements.meters {
        if let Place::Node(id) | Place::Terminal(id) = &mut m.at {
            place("measurements", id);
        }
    }
    for r in &mut file.measurements.readings {
        place("measurements", &mut r.analog);
    }
    // Nothing reads these, so one without an object is no loss.
    for record in file.source.iter_mut().flat_map(|s| &mut s.records) {
        for id in &mut record.objects {
            if let Some(known) = spelling(id, ds) {
                *id = known;
            }
        }
    }
    (file, fit)
}

/// The key `ds` has the object `id` under.
fn spelling(id: &str, ds: &CimDataset) -> Option<String> {
    if ds.entries.contains_key(id) {
        return Some(id.to_string());
    }
    let bare = bare_mrid(id);
    [format!("_{bare}"), format!("urn:uuid:{bare}"), bare]
        .into_iter()
        .find(|known| ds.entries.contains_key(known))
}

fn same_model(models: &[String], ds: &CimDataset) -> Option<bool> {
    let headers = by_type(ds, "FullModel");
    if models.is_empty() || headers.is_empty() {
        return None;
    }
    let loaded: HashSet<String> = headers
        .iter()
        .flat_map(|id| {
            let superseded = ds
                .entries
                .get(id)
                .map_or(&[][..], |h| h.get_refs("Model.Supersedes"));
            std::iter::once(id).chain(superseded)
        })
        .map(|id| bare_mrid(id))
        .collect();
    Some(models.iter().any(|m| loaded.contains(&bare_mrid(m))))
}

#[cfg(test)]
mod tests {
    use super::*;

    const NODE: &str = "9c3b8f97-7972-477d-9dc8-87365cc0ad0e";

    fn model() -> CimDataset {
        CimDataset::decode_str(&format!(
            r##"<?xml version="1.0" encoding="UTF-8"?>
<rdf:RDF xmlns:cim="http://iec.ch/TC57/CIM100#"
    xmlns:md="http://iec.ch/TC57/61970-552/ModelDescription/1#"
    xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <md:FullModel rdf:about="urn:uuid:00000000-0000-4000-8000-000000000002">
    <md:Model.Supersedes rdf:resource="urn:uuid:00000000-0000-4000-8000-000000000001"/>
  </md:FullModel>
  <cim:TopologicalNode rdf:ID="_{NODE}"/>
</rdf:RDF>"##
        ))
        .unwrap()
    }

    fn file(model: &str, node: &str) -> GridoxFile {
        GridoxFile::parse(&format!(
            r#"{{"format": "gridox", "version": 1, "models": [{model}], "measurements": [
                {{"kind": "vm", "node": "{node}", "value": 1, "sigma": 0.01}}]}}"#
        ))
        .unwrap()
    }

    #[test]
    fn an_object_is_found_however_it_is_spelled() {
        let ds = model();
        let upper = NODE.to_uppercase();
        for spelled in [
            format!("_{NODE}"),
            format!("#_{NODE}"),
            format!("urn:uuid:{upper}"),
        ] {
            let (fitted, report) = fit(&file("", &spelled), &ds);
            assert_eq!(
                fitted.measurements.meters[0].at,
                Place::Node(format!("_{NODE}"))
            );
            assert_eq!(report, GridoxFit::default(), "{spelled}");
        }
        let (kept, report) = fit(&file("", "_elsewhere"), &ds);
        assert_eq!(kept, file("", "_elsewhere"));
        assert_eq!(report.missing, [("measurements", "_elsewhere".to_string())]);
    }

    #[test]
    fn a_model_is_known_by_its_header_or_the_one_it_supersedes() {
        let ds = model();
        let same = |k: u8| {
            let id = format!("\"_00000000-0000-4000-8000-00000000000{k}\"");
            fit(&file(&id, NODE), &ds).1.same_model
        };
        assert_eq!(same(2), Some(true));
        assert_eq!(same(1), Some(true));
        assert_eq!(same(3), Some(false));
        assert_eq!(fit(&file("", NODE), &ds).1.same_model, None);
    }
}
