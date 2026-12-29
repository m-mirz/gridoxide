//! A cascade on a real grid, held against what its rounds say of each other.

use std::collections::BTreeSet;

use gridoxide::model::{BranchEnd, CascadeEnd, CascadeOptions, Limit, Model};

const PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/benchmark-grids/matpower/case1354pegase.m"
);

fn load_of(model: &Model) -> f64 {
    let loads = model.loads.iter().filter(|(_, l)| l.in_service);
    loads.map(|(_, l)| l.p.total().max(0.0)).sum()
}

#[test]
fn each_round_trips_what_the_one_before_overloads() {
    let (model, _) = gridoxide::load::open(PATH).unwrap();
    let options = CascadeOptions {
        trip_at: 100.0,
        ..Default::default()
    };
    let limits = model.branch_limits();
    let mva = |at: &BranchEnd| {
        limits.get(at)?.iter().find_map(|l| match l {
            Limit::Power(mva) => Some(*mva),
            _ => None,
        })
    };
    let mut cascade = model.cascade(&["branch 858".into()], options).unwrap();
    // Past their rating before the outage: these may trip, but only if they rise.
    let mut over: BTreeSet<String> = BTreeSet::new();
    for (at, flow) in cascade.base().end_flows(&model) {
        if mva(&at).is_some_and(|mva| flow.p.hypot(flow.q) > mva) {
            over.insert(at.branch);
        }
    }

    let (mut rounds, mut shed) = (0, 0.0);
    let mut out = BTreeSet::from(["branch 858".to_string()]);
    let mut expected: BTreeSet<String> = BTreeSet::new();
    while let Some(round) = cascade.next() {
        let round = round.unwrap();
        let tripped: BTreeSet<_> = round.tripped.iter().map(|t| t.at.branch.clone()).collect();
        assert!(expected.is_subset(&tripped), "{expected:?} {tripped:?}");
        assert!(tripped.is_subset(&(&expected | &over)));
        out.extend(tripped);
        // No load is lost to the count.
        shed += round.shed;
        let all = round.served + round.dark + shed;
        assert!((all - load_of(&model)).abs() < 1e-6, "{all}");
        assert!((load_of(cascade.model()) - round.served - round.dark).abs() < 1e-6);
        // What is out carries nothing.
        let flows = round.flow.end_flows(cascade.model());
        for (at, flow) in &flows {
            assert!(!out.contains(&at.branch) || flow.p == 0.0, "{at:?}");
        }
        let past = flows
            .iter()
            .filter(|(at, f)| mva(at).is_some_and(|mva| f.p.hypot(f.q) > mva));
        expected = past.map(|(at, _)| at.branch.clone()).collect();
        expected = &expected - &over;
        rounds += 1;
    }
    assert_eq!(cascade.end(), Some(&CascadeEnd::Settled));
    assert_eq!(expected, BTreeSet::new());
    assert_eq!((rounds, out.len()), (5, 14));
}
