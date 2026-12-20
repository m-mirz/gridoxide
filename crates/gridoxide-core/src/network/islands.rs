//! The islands of a network, and which of them have a supply.

use num_complex::Complex;

use super::{Bus, BusType, Line, Transformer, YBusSparse};

/// Groups buses into connected components via the Y-bus's actual admittance
/// graph — two buses are in the same component iff there's a path of
/// nonzero off-diagonal Y-bus entries between them (`row(i)`'s own diagonal
/// self-entry, `j == i`, is skipped, since it's a shunt term, not a branch
/// to another bus). Each returned `Vec<usize>` is one component's member
/// bus indices, sorted ascending; components are returned in ascending
/// order of their first (lowest-index) member.
///
/// Generic over the *finished* Y-bus rather than any particular input
/// format's own `Line`/`Transformer`/branch-status representation, so it
/// applies uniformly to native JSON, PGM-JSON, and CGMES input with no
/// format-specific code — see `classify`/`mark_unreferenced_islands` for
/// what this partition is used for.
pub fn connected_components(ybus: &YBusSparse) -> Vec<Vec<usize>> {
    let n = ybus.n();
    let mut visited = vec![false; n];
    let mut components = Vec::new();
    for start in 0..n {
        if visited[start] {
            continue;
        }
        let mut members = Vec::new();
        let mut stack = vec![start];
        visited[start] = true;
        while let Some(i) = stack.pop() {
            members.push(i);
            for &(j, y) in ybus.row(i) {
                // A structurally-present but numerically *zero* entry does not
                // connect anything. `build_ybus` stamps one for every
                // transformer regardless of terminal status, and
                // `build_ybus_with_outages` does the same deliberately, so
                // ignoring the value here would call an out-of-service branch a
                // connection — and leave the bus behind it with an all-zero
                // Jacobian row inside somebody else's island.
                if j != i && y != Complex::new(0.0, 0.0) && !visited[j] {
                    visited[j] = true;
                    stack.push(j);
                }
            }
        }
        members.sort_unstable();
        components.push(members);
    }
    components
}

/// A single connected component's slack-bus classification, computed once
/// up front and trusted unconditionally thereafter — see
/// `mark_unreferenced_islands`'s doc comment for why an `AmbiguousReferenceBus`
/// verdict is never later overwritten by a numerically-convergent-looking
/// post-hoc mismatch check. `pub(crate)`, not part of the public API: it's
/// an intermediate value `lib.rs`'s orchestration passes to
/// `solver::finish_island_reports`, not something downstream users are
/// meant to construct or match on directly — they get `solver::IslandReport`
/// instead.
pub(crate) enum Verdict {
    NoReferenceBus,
    AmbiguousReferenceBus,
    Solvable,
}

pub(crate) struct Classified {
    pub(crate) bus_indices: Vec<usize>,
    /// The `Slack` bus(es) found in this component, captured *before*
    /// `mark_unreferenced_islands` runs: empty for `NoReferenceBus`, exactly
    /// one for `Solvable`, two-or-more for `AmbiguousReferenceBus`.
    pub(crate) slack_indices: Vec<usize>,
    pub(crate) verdict: Verdict,
}

/// Classifies each connected component (from `connected_components`) by how
/// many `Slack` buses it already contains. Exactly one is the normal,
/// solvable case; the other two counts are the situations
/// `mark_unreferenced_islands`/`solver::finish_island_reports` need to
/// handle specially.
pub(crate) fn classify(buses: &[Bus], components: &[Vec<usize>]) -> Vec<Classified> {
    components
        .iter()
        .map(|members| {
            // A de-energized bus is `Slack` at `V = 0` — a placeholder, not a
            // reference (see `mark_unreferenced_islands`). Counting one as a
            // reference leaves the component "solvable" with nothing to solve
            // against, and a neighbouring `PQ` bus then gets an identically
            // zero angle equation: `H_ii = −Q_i − V_i²B_ii`, whose two terms
            // cancel exactly when the only neighbour sits at zero volts. That
            // is a structurally singular row. A grid whose switches stay
            // branches has such pairs, a dead node behind a live one.
            let slack_indices: Vec<usize> = members
                .iter()
                .copied()
                .filter(|&i| buses[i].bus_type == BusType::Slack && buses[i].voltage_mag != 0.0)
                .collect();
            let verdict = match slack_indices.len() {
                0 => Verdict::NoReferenceBus,
                1 => Verdict::Solvable,
                _ => Verdict::AmbiguousReferenceBus,
            };
            Classified {
                bus_indices: members.clone(),
                slack_indices,
                verdict,
            }
        })
        .collect()
}

/// For every component with no `Slack` bus of its own, pins every member
/// bus to a fixed, zero-injection placeholder (`V = 0`, no P/Q) rather than
/// solving it as an ordinary PQ region. Deliberately does **not** auto-promote
/// any PV/PQ bus in such a component to `Slack`: there is no principled way
/// to fabricate a reference voltage/angle for a genuinely sourceless
/// island, and every unit/sign-convention bug this project has actually
/// fixed got fixed by matching verified physical or reference-implementation
/// behavior, never by guessing — inventing a slack here would repeat that
/// same mistake class.
///
/// `AmbiguousReferenceBus` components are deliberately left untouched here
/// (not mutated at all): their non-slack buses stay fully live in the
/// shared Newton-Raphson system, since there's no safe placeholder value for
/// them either. See `solver::IslandStatus::AmbiguousReferenceBus`'s doc
/// comment for the resulting caveat.
pub(crate) fn mark_unreferenced_islands(buses: &mut [Bus], classified: &[Classified]) {
    for c in classified {
        if matches!(c.verdict, Verdict::NoReferenceBus) {
            for &i in &c.bus_indices {
                buses[i].bus_type = BusType::Slack;
                buses[i].voltage_mag = 0.0;
                buses[i].voltage_ang = 0.0;
                buses[i].p_spec = 0.0;
                buses[i].q_spec = 0.0;
            }
        }
    }
}

/// Takes the buses no reference supplies out of the solve.
///
/// The solvers do so too, but only after the starting voltages are found, by one linear solve of
/// the whole grid. A single bus without supply makes that singular, and Newton's method then starts
/// from a flat profile, from which a large grid may not converge.
pub fn without_supply(buses: &mut [Bus], ybus: &YBusSparse) {
    let classified = classify(buses, &connected_components(ybus));
    mark_unreferenced_islands(buses, &classified);
}

/// How many components the branch list forms, counting a branch as connecting
/// exactly when [`build_ybus`](super::build_ybus) would give it a structural off-diagonal entry.
///
/// Deliberately mirrors what [`connected_components`] sees rather than what is
/// physically connected: a half-open transformer counts here, because it
/// counts there too. That makes the comparison between an intact count and an
/// outaged one a sound test of "did this outage split anything", which is what
/// [`build_ybus_with_outages`](super::build_ybus_with_outages)'s fast path needs.
pub fn structural_component_count(
    n: usize,
    lines: &[Line],
    transformers: &[Transformer],
    outaged: &[bool],
) -> usize {
    let out = |idx: usize| outaged.get(idx).copied().unwrap_or(false);
    let mut uf = crate::network::topology::UnionFind::new(n);
    for (i, ln) in lines.iter().enumerate() {
        if !out(i) && ln.from != ln.to {
            uf.union(ln.from, ln.to);
        }
    }
    for (j, t) in transformers.iter().enumerate() {
        if !out(lines.len() + j) && t.from != t.to {
            uf.union(t.from, t.to);
        }
    }
    let mut roots: Vec<usize> = (0..n).map(|i| uf.find(i)).collect();
    roots.sort_unstable();
    roots.dedup();
    roots.len()
}
