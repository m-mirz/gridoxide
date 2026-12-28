//! Gates for `src/dynamics/dyd.rs`: Dynawo's `.dyd`/`.par`/`.crv`.
//!
//! The fixtures under `testdata/benchmark-grids/dynawo/` are copied
//! **verbatim** from Dynawo's own repository — see that repository's
//! `PROVENANCE.md`. That is
//! the point of this suite. A `.par` is addressed by parameter *name*, so the
//! only real risk is looking up a name that no real file uses, and a
//! hand-written fixture would agree with whatever the reader happened to
//! expect. These do not.

use std::collections::HashMap;

use gridoxide::dynamics::dyd::{self, DydError, DydWarning};
use gridoxide::model::dynamics::{AvrSpec, GovSpec, MachineSpec, StepUp};

const DIR: &str = "../../testdata/benchmark-grids/dynawo/ieee14_fault";

fn documents() -> (dyd::DydDocument, dyd::ParDocument) {
    (
        dyd::read_dyd(format!("{DIR}/IEEE14.dyd")).expect("parses the .dyd"),
        dyd::read_par(format!("{DIR}/IEEE14.par")).expect("parses the .par"),
    )
}

/// Every generator's `staticId` mapped to a bus index, which is what the IIDM
/// half of a real case would supply.
fn bus_of(dyd: &dyd::DydDocument) -> HashMap<String, usize> {
    dyd.models
        .iter()
        .filter(|m| m.lib.starts_with("GeneratorSynchronous"))
        .enumerate()
        .filter_map(|(i, m)| m.static_id.clone().map(|s| (s, i)))
        .collect()
}

/// The architecture file yields the models, their libraries and their
/// references.
#[test]
fn the_architecture_file_yields_its_models() {
    let (dyd, _) = documents();
    assert_eq!(
        dyd.models.len(),
        18,
        "the vendored case has eighteen black boxes"
    );

    let generators: Vec<_> = dyd
        .models
        .iter()
        .filter(|m| m.lib.starts_with("GeneratorSynchronous"))
        .collect();
    assert_eq!(generators.len(), 5);

    let g1 = generators
        .iter()
        .find(|m| m.id == "GEN____1_SM")
        .expect("GEN____1_SM is present");
    assert_eq!(
        g1.lib,
        "GeneratorSynchronousFourWindingsProportionalRegulations"
    );
    assert_eq!(g1.par_id.as_deref(), Some("Generator1"));
    assert_eq!(g1.par_file.as_deref(), Some("IEEE14.par"));
    assert_eq!(
        g1.static_id.as_deref(),
        Some("_GEN____1_SM"),
        "the staticId is what ties a dynamic model to the IIDM network"
    );

    // Loads share one parameter set between many models, which is the whole
    // reason parId is separate from id.
    let loads: Vec<_> = dyd
        .models
        .iter()
        .filter(|m| m.lib.starts_with("Load"))
        .collect();
    assert!(loads.len() > 5);
    assert!(loads.iter().all(|m| m.par_id.is_some()));
}

/// The parameter sets are found by name, and carry the names this reader looks
/// for.
#[test]
fn the_parameter_file_carries_the_expected_names() {
    let (_, par) = documents();
    assert!(par.sets.contains_key("Generator1"));

    // Spot-check against the file's own literal values. If Dynawo ever renames
    // one of these, this fails here rather than as a machine that silently
    // initializes with a zero reactance.
    for (name, expected) in [
        ("generator_H", 5.4),
        ("generator_RaPu", 0.0028),
        ("generator_XdPu", 2.22),
        ("generator_XpdPu", 0.384),
        ("generator_XppdPu", 0.264),
        ("generator_XqPu", 2.22),
        ("generator_XpqPu", 0.393),
        ("generator_XppqPu", 0.262),
        ("generator_XlPu", 0.202),
        ("generator_Tpd0", 8.094),
        ("generator_Tppd0", 0.08),
        ("generator_Tpq0", 1.572),
        ("generator_Tppq0", 0.084),
        ("generator_SNom", 1211.0),
        ("voltageRegulator_Gain", 20.0),
        ("governor_KGover", 5.0),
        ("governor_PNom", 1090.0),
    ] {
        let got = par
            .number("Generator1", name)
            .unwrap_or_else(|| panic!("Generator1 has no `{name}`"));
        assert_eq!(got, expected, "{name}");
    }
}

/// A four-windings generator maps onto the sixth-order machine, parameter for
/// parameter, with `generator_SNom` as its MVA base.
#[test]
fn a_four_windings_generator_maps_onto_the_subtransient_machine() {
    let (dyd, par) = documents();
    let (units, _) = dyd::to_units(&dyd, &par, &bus_of(&dyd), 100.0).expect("converts");

    let g1 = units
        .iter()
        .find(|u| u.id == "GEN____1_SM")
        .expect("mapped");
    match g1.machine {
        MachineSpec::GenRoundSaturated(p) => {
            let p = p.machine;
            assert_eq!(p.h, 5.4);
            assert_eq!(p.d, 0.0);
            assert_eq!(p.ra, 0.0028);
            assert_eq!(p.xd, 2.22);
            assert_eq!(p.xq, 2.22);
            assert_eq!(p.xdp, 0.384);
            assert_eq!(p.xqp, 0.393);
            assert_eq!(p.xdpp, 0.264);
            assert_eq!(
                p.xqpp, 0.262,
                "unlike GENROU, Dynawo states the two separately"
            );
            assert_eq!(p.xl, 0.202);
            assert_eq!(p.td0p, 8.094);
            assert_eq!(p.tq0pp, 0.084);
            assert_eq!(p.mbase, 1211.0, "SNom is the machine's own base");
        }
        ref other => panic!("expected a subtransient machine, got {other:?}"),
    }

    // The parameters really do satisfy the ordering the model requires, which
    // is a check on the mapping as much as on the data: swapping a transient
    // and a subtransient reactance would break it.
    let params = match g1.machine {
        MachineSpec::GenRoundSaturated(p) => p.machine,
        _ => unreachable!(),
    };
    assert!(params.xl < params.xdpp);
    assert!(params.xdpp < params.xdp);
    assert!(params.xdp < params.xd);
    assert!(params.xl < params.xqpp);
    assert!(params.xqpp < params.xqp);
    assert!(params.xqp < params.xq);
}

/// Dynawo's proportional regulators map onto this library's proportional
/// regulators exactly, rather than onto lagged ones with invented time
/// constants.
///
/// The governor's gain is the one quantity converted rather than read:
/// `KGover` is on the turbine's own rating, and `GoverProportional` wants a
/// gain on the network base.
#[test]
fn proportional_regulators_map_exactly() {
    let (dyd, par) = documents();
    let (units, _) = dyd::to_units(&dyd, &par, &bus_of(&dyd), 100.0).unwrap();
    let g1 = units.iter().find(|u| u.id == "GEN____1_SM").unwrap();

    match g1.avr {
        Some(AvrSpec::VrProportional { k, limits }) => {
            assert_eq!(k, 20.0);
            // Carried straight through: gridoxide's own initialization
            // reproduces Dynawo's `efdPu` exactly, so the two agree on what a
            // per-unit field voltage is.
            assert_eq!(limits.min, Some(-5.0));
            assert_eq!(limits.max, Some(5.0));
        }
        ref other => panic!("expected a proportional regulator, got {other:?}"),
    }
    match g1.gov {
        Some(GovSpec::GoverProportional { k, limits }) => {
            // 5 × 1090 / 100.
            assert!((k - 54.5).abs() < 1e-9, "governor gain was {k}");
            // Stated in MW, so divided by the network base.
            assert_eq!(limits.min, Some(0.0));
            assert!((limits.max.unwrap() - 10.9).abs() < 1e-9);
        }
        ref other => panic!("expected a proportional governor, got {other:?}"),
    }
}

/// Every generator in the case maps: three four-windings onto the sixth-order
/// machine, two three-windings onto the fifth-order one.
///
/// A three-windings parameter set carries no `XpqPu` and no `Tpq0`, because a
/// salient-pole rotor has no `q`-axis transient to have a time constant for.
/// The reader keys on the **library name** rather than on which parameters
/// happen to be present, which is the difference between reading a model and
/// guessing one from its data.
#[test]
fn both_generator_libraries_map() {
    let (dyd, par) = documents();
    let (units, warnings) = dyd::to_units(&dyd, &par, &bus_of(&dyd), 100.0).unwrap();

    assert_eq!(units.len(), 5, "all five generators should map now");
    assert_eq!(
        warnings
            .iter()
            .filter(|w| matches!(w, DydWarning::UnsupportedLib { .. }))
            .count(),
        0,
        "nothing in this case is unsupported any more"
    );

    let round = units
        .iter()
        .filter(|u| matches!(u.machine, MachineSpec::GenRoundSaturated(_)))
        .count();
    let salient = units
        .iter()
        .filter(|u| {
            matches!(
                u.machine,
                MachineSpec::GenSalient(_) | MachineSpec::GenSalientSaturated(_)
            )
        })
        .count();
    assert_eq!((round, salient), (3, 2));

    // The fifth-order machine's own values, from the file.
    let g6 = units
        .iter()
        .find(|u| u.id == "GEN____6_SM")
        .expect("mapped");
    match g6.machine {
        MachineSpec::GenSalientSaturated(p) => {
            let p = p.machine;
            assert_eq!(p.h, 4.975);
            assert_eq!(p.ra, 0.004);
            assert_eq!(p.xd, 0.75);
            assert_eq!(p.xdp, 0.225);
            assert_eq!(p.xdpp, 0.154);
            assert_eq!(p.xq, 0.45);
            assert_eq!(p.xqpp, 0.2, "the one q-axis reactance there is");
            assert_eq!(p.xl, 0.102);
            assert_eq!(p.td0p, 3.0);
            assert_eq!(p.td0pp, 0.04);
            assert_eq!(p.tq0pp, 0.04, "the one q-axis time constant there is");
            assert_eq!(p.mbase, 80.0);
        }
        ref other => panic!("expected a salient-pole machine, got {other:?}"),
    }
}

/// Saturation, the step-up transformer and the limits all reach the models: the
/// case states nothing about its generators that is dropped.
#[test]
fn saturation_step_up_and_limits_are_read() {
    let (dyd, par) = documents();
    let (units, warnings) = dyd::to_units(&dyd, &par, &bus_of(&dyd), 100.0).unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");

    let unit = |id: &str| units.iter().find(|u| u.id == id).expect("mapped");
    match unit("GEN____1_SM").machine {
        MachineSpec::GenRoundSaturated(p) => {
            let s = p.saturation;
            assert_eq!((s.md, s.mq, s.nd, s.nq), (0.215, 0.215, 6.995, 6.995));
            assert_eq!(p.machine.xd, 2.22, "the step-up is stated apart");
        }
        ref other => panic!("expected a saturating machine, got {other:?}"),
    }
    // Generator 8 states `md = 0`, and 6 has no transformer.
    assert!(matches!(
        unit("GEN____8_SM").machine,
        MachineSpec::GenSalient(_)
    ));
    assert_eq!(unit("GEN____1_SM").step_up, Some(StepUp { r: 0.0, x: 0.1 }));
    assert_eq!(unit("GEN____6_SM").step_up, None);
}

/// A step-up whose ratio is off nominal, or a field voltage in another per unit,
/// is said rather than silently read as the usual one.
#[test]
fn what_is_not_read_of_a_generator_is_reported() {
    let (dyd, mut par) = documents();
    let set = par.sets.get_mut("Generator1").unwrap();
    set.insert("generator_UNomHV".into(), "72.45".into());
    set.insert("generator_ExcitationPu".into(), "2".into());
    let (_, warnings) = dyd::to_units(&dyd, &par, &bus_of(&dyd), 100.0).unwrap();
    assert_eq!(warnings.len(), 2, "{warnings:?}");
    assert!(warnings.iter().any(
        |w| matches!(w, DydWarning::RatioIgnored { ratio, .. } if (ratio - 1.05).abs() < 1e-12)
    ));
    assert!(
        warnings
            .iter()
            .any(|w| matches!(w, DydWarning::FieldVoltageBase { base, .. } if *base == 2.0))
    );
}

/// A machine whose regulators are not implemented runs bare, and that is said.
#[test]
fn regulators_that_are_not_read_are_reported() {
    let (mut dyd, par) = documents();
    let lib = "GeneratorSynchronousFourWindingsTGov1SexsPss2a";
    let model = (dyd.models.iter_mut())
        .find(|m| m.id == "GEN____1_SM")
        .unwrap();
    model.lib = lib.into();
    let (units, warnings) = dyd::to_units(&dyd, &par, &bus_of(&dyd), 100.0).unwrap();

    let unit = units.iter().find(|u| u.id == "GEN____1_SM").unwrap();
    assert!(unit.avr.is_none() && unit.gov.is_none() && unit.pss.is_none());
    let expected = DydWarning::RegulatorsIgnored {
        id: "GEN____1_SM".into(),
        lib: lib.into(),
    };
    assert_eq!(warnings, [expected]);
}

/// A `staticId` with no bus is refused by name — the reader does not invent the
/// correspondence the IIDM half of the case carries.
#[test]
fn an_unmapped_static_id_is_refused() {
    let (dyd, par) = documents();
    let mut partial = bus_of(&dyd);
    partial.remove("_GEN____1_SM");
    let err = dyd::to_units(&dyd, &par, &partial, 100.0).expect_err("must refuse");
    assert!(
        matches!(err, DydError::UnknownStaticId { ref static_id, .. } if static_id == "_GEN____1_SM"),
        "got {err}"
    );
}

/// A missing parameter is named, since in a keyword-addressed format that is
/// the failure mode a wrong lookup produces.
#[test]
fn a_missing_parameter_is_named() {
    let (dyd, mut par) = documents();
    par.sets
        .get_mut("Generator1")
        .unwrap()
        .remove("generator_XppqPu");
    let err = dyd::to_units(&dyd, &par, &bus_of(&dyd), 100.0).expect_err("must refuse");
    assert!(
        matches!(err, DydError::MissingParameter { ref name, .. } if name == "generator_XppqPu"),
        "got {err}"
    );
}

/// The curve file says what a run should record.
#[test]
fn the_curve_file_yields_its_requests() {
    let curves = dyd::read_crv(format!("{DIR}/IEEE14.crv")).expect("parses");
    assert!(!curves.is_empty());
    assert!(
        curves
            .iter()
            .any(|c| c.model == "NETWORK" && c.variable.ends_with("_Upu")),
        "the case asks for bus voltages"
    );
    assert!(curves.iter().any(|c| c.variable == "generator_omegaPu"));
    assert!(
        curves
            .iter()
            .any(|c| c.variable == "voltageRegulator_EfdPu"),
        "and for what a machine's controls do"
    );
    assert!(
        curves
            .iter()
            .all(|c| !c.model.is_empty() && !c.variable.is_empty()),
        "every request should carry both halves"
    );
}

/// A whole Dynawo case — the IIDM network and the `.dyd`/`.par` pair — loads in
/// one call and initializes to an equilibrium.
///
/// This is what the two halves were always for. `src/iidm/` reads the static
/// network, the reader above reads the dynamic models, and the `staticId` on
/// each `blackBoxModel` is the correspondence between them.
#[test]
fn a_whole_case_loads_from_its_two_halves() {
    let (system, warnings) = gridoxide::iidm::dynamics::load_case(
        format!("{DIR}/IEEE14.iidm"),
        format!("{DIR}/IEEE14.dyd"),
        format!("{DIR}/IEEE14.par"),
        Default::default(),
    )
    .expect("the case loads");

    assert_eq!(system.n_bus(), 14);
    // Three sixth-order machines and two fifth-order ones. The proportional
    // regulators contribute no states at all, which is what they are.
    assert_eq!(system.n_states(), 3 * 6 + 2 * 5);

    // The invariant, on somebody else's data and somebody else's network.
    assert!(
        system.max_derivative() < 1e-11,
        "a case assembled from two files must still initialize to an equilibrium, \
         drift {:e}",
        system.max_derivative()
    );
    assert!(system.network_residual_norm() < 1e-11);

    assert!(warnings.is_empty(), "{warnings:?}");
}

/// What it cannot model, it names: here a load behind a tap changer, which is
/// then a constant impedance like any other load without a model.
#[test]
fn a_model_that_is_not_there_is_named() {
    let text = std::fs::read_to_string(format!("{DIR}/IEEE14.dyd")).unwrap();
    let text = text.replacen("LoadAlphaBeta", "LoadOneTransformerTapChanger", 1);
    let dyd =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("a_model_that_is_not_there.dyd");
    std::fs::write(&dyd, text).unwrap();
    let (system, warnings) = gridoxide::iidm::dynamics::load_case(
        format!("{DIR}/IEEE14.iidm"),
        &dyd,
        format!("{DIR}/IEEE14.par"),
        Default::default(),
    )
    .expect("the case loads");
    assert!(
        matches!(&warnings[..], [DydWarning::UnsupportedLib { lib, .. }] if lib.contains("TapChanger")),
        "{warnings:?}"
    );
    assert!(system.max_derivative() < 1e-11);
}

/// Each machine's terminal power is recovered exactly, not apportioned.
///
/// A power flow gives a bus's total; a dynamic study needs the machine's own.
/// For a Dynawo case that is not a guess — the IIDM states every load's `p0`
/// and `q0`, and those are precisely what went into the bus's specification, so
/// subtracting them leaves the machine's share exactly, at a `PV` bus as much
/// as a `PQ` one.
///
/// The check is the equilibrium itself: a wrong split is silent everywhere else
/// (see `dynamics::json`), but here it would have to be *consistent*
/// with a network the file also fixes, and it is not free to be.
#[test]
fn a_machine_sharing_its_bus_with_a_load_still_initializes() {
    let (system, _) = gridoxide::iidm::dynamics::load_case(
        format!("{DIR}/IEEE14.iidm"),
        format!("{DIR}/IEEE14.dyd"),
        format!("{DIR}/IEEE14.par"),
        Default::default(),
    )
    .unwrap();

    // Bus 5 carries generator 1; the case puts load on several machine buses,
    // so at least one machine is sharing.
    let network = gridoxide::iidm::read(format!("{DIR}/IEEE14.iidm")).unwrap();
    let shared = (network.loads.iter())
        .filter(|(_, load)| (network.generators.iter()).any(|(_, g)| g.node == load.node))
        .count();
    assert!(
        shared > 0,
        "the case should have at least one machine sharing a bus with a load"
    );

    assert!(system.max_derivative() < 1e-11);
}
