//! Numbered buses and branches in per unit, as the solvers take them: the [`Bus`] and branch
//! types, the admittance matrix, islands, transformer models and injections, with branch flows
//! ([`branch_flow`]) and what merges buses into one ([`topology`]).

pub mod branch_flow;
mod document;
mod injection;
mod islands;
pub mod topology;
mod transformer;
mod types;
mod ybus;

pub use document::NetworkData;
pub use injection::*;
pub use islands::*;
pub use transformer::*;
pub use types::*;
pub use ybus::*;

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex;

    /// Nameplate numbers shared by the `transformer_seq_params` cases below,
    /// picked so `y_shunt` is nonzero (the magnetizing branch is the only
    /// zero-sequence path a YN winding has when the far side is not delta,
    /// so a zero one would hide the difference between the arms).
    fn seq_fixture() -> (Complex<f64>, Complex<f64>, Complex<f64>) {
        let y_series = Complex::new(2.0, -6.0);
        let y_shunt = Complex::new(1e-4, -5e-4);
        let tap = Complex::from_polar(1.05, std::f64::consts::PI / 6.0);
        (y_series, y_shunt, tap)
    }

    fn seq_params_for(winding_from: u8, winding_to: u8, clock: i32) -> [Complex<f64>; 4] {
        let (y_series, y_shunt, tap) = seq_fixture();
        let (y0, _, _) = transformer_seq_params(
            y_series,
            y_shunt,
            tap,
            1,
            1,
            winding_from,
            winding_to,
            2e7,
            0.05,
            1e6,
            clock,
            TransformerEarth::default(),
        );
        y0
    }

    /// YNd is the pair 11 of power-grid-model's 15 short-circuit fixtures use,
    /// and the one the old two-arm implementation panicked on. Its
    /// zero-sequence branch is a one-port term on the *from* side: the
    /// magnetizing branch in parallel with the series impedance (the delta on
    /// the far side gives zero-sequence current a circulating path), scaled by
    /// `1/k²`.
    #[test]
    fn ynd_gets_a_from_side_zero_sequence_path() {
        let (y_series, y_shunt, tap) = seq_fixture();
        let k = tap.norm();
        let y0 = seq_params_for(WYE_N, DELTA, 1);

        let expected_yff = (y_shunt + y_series) / (k * k);
        assert!(
            (y0[0] - expected_yff).norm() < 1e-15,
            "yff = {}, want {expected_yff}",
            y0[0]
        );
        // A delta winding has no zero-sequence path of its own, so the to side
        // carries only the artificial low-susceptance term.
        let low = -1e-8 * 2e7 / 1e6 / 0.05;
        assert!(
            (y0[3] - Complex::new(0.0, low)).norm() < 1e-18,
            "ytt = {}",
            y0[3]
        );
        // A one-port term couples nothing across the branch.
        assert_eq!(y0[1], Complex::new(0.0, 0.0));
        assert_eq!(y0[2], Complex::new(0.0, 0.0));
    }

    /// Dyn is YNd's mirror, and was the one arm the old implementation had.
    /// Pinning both together is what shows the generalization did not quietly
    /// transpose the sides.
    #[test]
    fn dyn_is_the_mirror_of_ynd() {
        let (y_series, y_shunt, _) = seq_fixture();
        let y0 = seq_params_for(DELTA, WYE_N, 5);

        // The `*yn` arm carries no `1/k²` — the to side is the per-unit base.
        assert!(
            (y0[3] - (y_shunt + y_series)).norm() < 1e-15,
            "ytt = {}",
            y0[3]
        );
        let low = -1e-8 * 2e7 / 1e6 / 0.05;
        assert!(
            (y0[0] - Complex::new(0.0, low)).norm() < 1e-18,
            "yff = {}",
            y0[0]
        );
    }

    /// The reverse-connected clock positions flip the zero-sequence tap by
    /// 180°, which the two-port YNyn arm is the only one to see.
    #[test]
    fn ynyn_flips_the_zero_sequence_tap_when_reverse_connected() {
        let straight = seq_params_for(WYE_N, WYE_N, 0);
        let reversed = seq_params_for(WYE_N, WYE_N, 6);

        // yff/ytt are magnitude-only and so unmoved; the coupling terms carry
        // the flip, and a 180° rotation is exactly a sign change.
        assert!((straight[0] - reversed[0]).norm() < 1e-15);
        assert!((straight[3] - reversed[3]).norm() < 1e-15);
        assert!(
            (straight[1] + reversed[1]).norm() < 1e-15,
            "{} vs {}",
            straight[1],
            reversed[1]
        );
        assert!(
            (straight[2] + reversed[2]).norm() < 1e-15,
            "{} vs {}",
            straight[2],
            reversed[2]
        );
        // Both sides are wye_n, so neither picks up a low-susceptance term.
        assert!(straight[1].norm() > 0.0);
    }

    /// A winding pair with no zero-sequence path at either end must not come
    /// back all-zero: an all-zero row is a singular matrix, not an answer.
    /// Both sides get the artificial low susceptance instead.
    #[test]
    fn a_pair_with_no_zero_sequence_path_is_not_left_floating() {
        let y0 = seq_params_for(WYE, DELTA, 1);
        let low = -1e-8 * 2e7 / 1e6 / 0.05;
        assert!(
            (y0[0] - Complex::new(0.0, low)).norm() < 1e-18,
            "yff = {}",
            y0[0]
        );
        assert!(
            (y0[3] - Complex::new(0.0, low)).norm() < 1e-18,
            "ytt = {}",
            y0[3]
        );
    }

    /// A zigzag_n winding's zero-sequence impedance is taken as 10% of its
    /// positive-sequence value, so its admittance is 10x — and it always has a
    /// path of its own, so it never picks up the low-susceptance term.
    #[test]
    fn zigzag_n_carries_ten_times_the_series_admittance() {
        let (y_series, _, _) = seq_fixture();
        let y0 = seq_params_for(WYE, ZIGZAG_N, 1);
        assert!((y0[3] - y_series * 10.0).norm() < 1e-15, "ytt = {}", y0[3]);
    }

    /// An out-of-service terminal contributes nothing at all — not even the
    /// low-susceptance term, which exists to ground a *connected* winding.
    #[test]
    fn an_open_terminal_contributes_no_zero_sequence_term() {
        let (y_series, y_shunt, tap) = seq_fixture();
        let (y0, _, _) = transformer_seq_params(
            y_series,
            y_shunt,
            tap,
            1,
            0,
            WYE_N,
            DELTA,
            2e7,
            0.05,
            1e6,
            1,
            TransformerEarth::default(),
        );
        assert_eq!(y0[3], Complex::new(0.0, 0.0));
    }

    fn bus_at(idx: usize, bus_type: BusType, voltage_mag: f64) -> Bus {
        Bus {
            idx,
            bus_type,
            voltage_mag,
            voltage_ang: 0.0,
            p_spec: 0.0,
            q_spec: 0.0,
            q_min: 0.0,
            q_max: 0.0,
            u_rated: 0.0,
            zip_terms: Vec::new(),
        }
    }

    /// A de-energized bus is `Slack` at `V = 0` — a placeholder, not a
    /// reference. Counting one as a reference leaves a component nominally
    /// solvable with nothing to solve against, and the neighbouring `PQ` bus
    /// gets an identically zero angle row: `H_ii = −Q_i − V_i²B_ii`, whose
    /// terms cancel exactly when the only neighbour sits at zero volts.
    ///
    /// Grids whose switches stay branches have such pairs: Svedala and
    /// SmallGrid were singular for it.
    #[test]
    fn a_de_energized_placeholder_is_not_a_reference_bus() {
        let buses = vec![
            bus_at(0, BusType::Slack, 0.0), // de-energized placeholder
            bus_at(1, BusType::PQ, 1.0),
            bus_at(2, BusType::Slack, 1.05), // a real reference
            bus_at(3, BusType::PQ, 1.0),
        ];
        let components = vec![vec![0, 1], vec![2, 3]];
        let classified = classify(&buses, &components);

        assert!(
            matches!(classified[0].verdict, Verdict::NoReferenceBus),
            "a component whose only slack sits at V = 0 has no reference"
        );
        assert!(classified[0].slack_indices.is_empty());
        assert!(matches!(classified[1].verdict, Verdict::Solvable));
        assert_eq!(classified[1].slack_indices, vec![2]);

        // ...and the unreferenced one is then pinned, so its PQ bus stops
        // being an unknown at all.
        let mut buses = buses;
        mark_unreferenced_islands(&mut buses, &classified);
        assert_eq!(buses[1].bus_type, BusType::Slack);
        assert_eq!(buses[1].voltage_mag, 0.0);
        assert_eq!(
            buses[3].bus_type,
            BusType::PQ,
            "the referenced island is untouched"
        );
    }

    /// A real reference alongside a placeholder still counts: the component is
    /// solvable, and only the placeholder is disregarded.
    #[test]
    fn a_real_reference_beside_a_placeholder_still_counts() {
        let buses = vec![
            bus_at(0, BusType::Slack, 0.0),
            bus_at(1, BusType::Slack, 1.05),
            bus_at(2, BusType::PQ, 1.0),
        ];
        let classified = classify(&buses, &[vec![0, 1, 2]]);
        assert!(matches!(classified[0].verdict, Verdict::Solvable));
        assert_eq!(classified[0].slack_indices, vec![1]);
    }

    /// A transformer whose nameplate ratio differs from its nodes' rating
    /// ratio has a real off-nominal ratio, even at nominal tap.
    ///
    /// This is the case that went wrong: the old formula computed
    /// `(u1 + delta)/u1`, which cancels the nameplate against itself and never
    /// looks at the node ratings, so a 10750/420 unit on a 10500 V node came out
    /// as 1:1. Twenty of `vision-validation-network`'s twenty-two transformers
    /// are exactly that, and the resulting node voltages were 10.7 V out against
    /// a 0.5 V tolerance.
    #[test]
    fn tap_ratio_accounts_for_nameplate_versus_node_rating() {
        // Nominal tap: pos == nom, so the tap contributes nothing and the whole
        // ratio comes from nameplate against rating.
        let k = transformer_tap(10750.0, 420.0, 0, 3, 5, 1, 3, 250.0, 0, 10500.0, 420.0);
        assert!(
            (k.norm() - 10750.0 / 10500.0).abs() < 1e-12,
            "expected the 2.4% off-nominal ratio, got {}",
            k.norm()
        );
    }

    /// The reassuring half: when nameplate and rating agree, nominal tap really
    /// is 1:1, so the fix does not disturb the ordinary case.
    #[test]
    fn a_matched_transformer_at_nominal_tap_is_unity() {
        let k = transformer_tap(
            110000.0, 10500.0, 0, 0, -12, 12, 0, 1320.0, 0, 110000.0, 10500.0,
        );
        assert!((k.norm() - 1.0).abs() < 1e-12, "got {}", k.norm());
    }

    /// The tap itself still moves the ratio, on whichever side it sits.
    #[test]
    fn the_tap_position_shifts_the_tapped_side() {
        // tap_side 0: -3 steps of 1320 V off a 110 kV winding.
        let k = transformer_tap(
            110000.0, 10500.0, 0, -3, -12, 12, 0, 1320.0, 0, 110000.0, 10500.0,
        );
        assert!(
            (k.norm() - (110000.0 - 3960.0) / 110000.0).abs() < 1e-12,
            "got {}",
            k.norm()
        );

        // tap_side 1 moves u2 instead, which inverts the direction.
        let k = transformer_tap(
            110000.0, 10500.0, 1, -3, -12, 12, 0, 100.0, 0, 110000.0, 10500.0,
        );
        assert!(
            (k.norm() - 10500.0 / (10500.0 - 300.0)).abs() < 1e-12,
            "got {}",
            k.norm()
        );
    }

    /// `clock` is a vector-group phase shift of 30 degrees per unit, and must
    /// survive the ratio change untouched.
    #[test]
    fn the_clock_still_sets_the_phase() {
        let k = transformer_tap(10750.0, 420.0, 0, 3, 5, 1, 3, 250.0, 5, 10500.0, 420.0);
        assert!(
            (k.arg() - 5.0 * std::f64::consts::PI / 6.0).abs() < 1e-12,
            "got {}",
            k.arg()
        );
    }

    #[test]
    fn connected_components_single_cluster() {
        // 0-1-2 all tied together by ordinary series branches.
        let mut y = YBus::new(3);
        y.add(0, 1, Complex::new(1.0, -2.0));
        y.add(1, 0, Complex::new(1.0, -2.0));
        y.add(1, 2, Complex::new(1.0, -2.0));
        y.add(2, 1, Complex::new(1.0, -2.0));
        let ybus = y.finish();
        let components = connected_components(&ybus);
        assert_eq!(components, vec![vec![0, 1, 2]]);
    }

    #[test]
    fn connected_components_multiple_clusters() {
        // {0,1} tied together, {2} a singleton (shunt-only diagonal entry,
        // no off-diagonal edge — must not be treated as connected to
        // anything), {3,4} tied together.
        let mut y = YBus::new(5);
        y.add(0, 1, Complex::new(1.0, -2.0));
        y.add(1, 0, Complex::new(1.0, -2.0));
        y.add(2, 2, Complex::new(0.0, 1e-6)); // pure shunt, no branch
        y.add(3, 4, Complex::new(1.0, -2.0));
        y.add(4, 3, Complex::new(1.0, -2.0));
        let ybus = y.finish();
        let components = connected_components(&ybus);
        assert_eq!(components, vec![vec![0, 1], vec![2], vec![3, 4]]);
    }

    #[test]
    fn connected_components_bus_with_no_ybus_entries_at_all() {
        // A bus that never got any `y.add(i, ...)` call at all (not even a
        // self-shunt) must still surface as its own singleton, not panic.
        let mut y = YBus::new(2);
        y.add(0, 0, Complex::new(0.0, 1e-6));
        let ybus = y.finish();
        let components = connected_components(&ybus);
        assert_eq!(components, vec![vec![0], vec![1]]);
    }

    fn test_bus(idx: usize, bus_type: BusType) -> Bus {
        Bus {
            idx,
            bus_type,
            voltage_mag: 1.0,
            voltage_ang: 0.0,
            p_spec: 0.3,
            q_spec: 0.1,
            q_min: -f64::INFINITY,
            q_max: f64::INFINITY,
            u_rated: 0.0,
            zip_terms: Vec::new(),
        }
    }

    #[test]
    fn classify_exactly_one_slack_is_solvable() {
        let buses = vec![test_bus(0, BusType::Slack), test_bus(1, BusType::PQ)];
        let classified = classify(&buses, &[vec![0, 1]]);
        assert_eq!(classified.len(), 1);
        assert!(matches!(classified[0].verdict, Verdict::Solvable));
        assert_eq!(classified[0].slack_indices, vec![0]);
    }

    #[test]
    fn classify_zero_slack_is_no_reference_bus() {
        let buses = vec![test_bus(0, BusType::PQ), test_bus(1, BusType::PV)];
        let classified = classify(&buses, &[vec![0, 1]]);
        assert!(matches!(classified[0].verdict, Verdict::NoReferenceBus));
        assert!(classified[0].slack_indices.is_empty());
    }

    #[test]
    fn classify_two_slack_is_ambiguous() {
        let buses = vec![test_bus(0, BusType::Slack), test_bus(1, BusType::Slack)];
        let classified = classify(&buses, &[vec![0, 1]]);
        assert!(matches!(
            classified[0].verdict,
            Verdict::AmbiguousReferenceBus
        ));
        assert_eq!(classified[0].slack_indices, vec![0, 1]);
    }

    #[test]
    fn mark_unreferenced_islands_zeroes_no_reference_component_only() {
        let mut buses = vec![
            test_bus(0, BusType::PQ),    // component 0: no slack
            test_bus(1, BusType::PV),    // component 0: no slack
            test_bus(2, BusType::Slack), // component 1: solvable, untouched
            test_bus(3, BusType::PQ),    // component 1: solvable, untouched
        ];
        let components = vec![vec![0, 1], vec![2, 3]];
        let classified = classify(&buses, &components);
        mark_unreferenced_islands(&mut buses, &classified);

        for &i in &[0, 1] {
            assert_eq!(buses[i].bus_type, BusType::Slack);
            assert_eq!(buses[i].voltage_mag, 0.0);
            assert_eq!(buses[i].voltage_ang, 0.0);
            assert_eq!(buses[i].p_spec, 0.0);
            assert_eq!(buses[i].q_spec, 0.0);
        }
        // Component 1 (already solvable) must be untouched.
        assert_eq!(buses[2].bus_type, BusType::Slack);
        assert_eq!(buses[3].bus_type, BusType::PQ);
        assert_eq!(buses[3].p_spec, 0.3);
        assert_eq!(buses[3].q_spec, 0.1);
    }

    #[test]
    fn mark_unreferenced_islands_leaves_ambiguous_component_untouched() {
        let mut buses = vec![
            test_bus(0, BusType::Slack),
            test_bus(1, BusType::Slack),
            test_bus(2, BusType::PQ),
        ];
        let components = vec![vec![0, 1, 2]];
        let classified = classify(&buses, &components);
        mark_unreferenced_islands(&mut buses, &classified);
        // Ambiguous components aren't mutated at all — bus 2 keeps its
        // original PQ spec rather than being zeroed like a NoReferenceBus one.
        assert_eq!(buses[2].bus_type, BusType::PQ);
        assert_eq!(buses[2].p_spec, 0.3);
    }
}
