//! Switches that a bus-branch importer has to list among its branches.
//!
//! UCTE writes a busbar coupler as a `##L` record (status 2, or 7 when open),
//! and a CRAC names it by that record's id, as it names a line. To be switched
//! by the same machinery as a line, it keeps a slot in the flat branch list.
//! What it must not keep is a branch's equations: a coupler has no impedance,
//! and a stiff stand-in for zero puts a 1e-6 p.u. reactance in the Y-bus, which
//! is both an approximation and a conditioning risk.
//!
//! [`merge_switch_branches`] gives the network a solve sees for one switch
//! state: the two buses of every closed switch merged into one, as the TP path
//! of a CGMES model and PowSyBl merge a closed switch. The switch keeps its
//! slot, made inert, so every flat branch index anyone holds stays valid; an
//! open switch is an outage like any other and is left as it is.

use crate::network::ShuntAdm;
use crate::topology::reduction::OPEN_BRANCH_Z;
use crate::types::{Bus, BusType, Line, Transformer};

/// A network with its closed switches merged, and how to translate to it.
#[derive(Clone, Debug)]
pub struct SwitchMerge {
    pub buses: Vec<Bus>,
    pub lines: Vec<Line>,
    pub transformers: Vec<Transformer>,
    /// Original bus → merged bus.
    pub bus_of: Vec<usize>,
    /// Merged bus → its original buses, in index order.
    pub members: Vec<Vec<usize>>,
}

impl SwitchMerge {
    /// Shunts on the merged buses.
    pub fn shunts(&self, shunts: &[ShuntAdm]) -> Vec<ShuntAdm> {
        shunts
            .iter()
            .map(|s| ShuntAdm {
                at: self.bus_of.get(s.at).copied().unwrap_or(s.at),
                y: s.y,
            })
            .collect()
    }

    /// A per-bus quantity that adds up (generation, a weight), on the merged
    /// buses. Anything not one per original bus is returned as it is.
    pub fn sum(&self, values: &[f64]) -> Vec<f64> {
        if values.len() != self.bus_of.len() {
            return values.to_vec();
        }
        self.members
            .iter()
            .map(|m| m.iter().map(|&i| values[i]).sum())
            .collect()
    }

    /// A per-bus label (an id, a country), on the merged buses: the first
    /// member's. Anything not one per original bus is returned as it is.
    pub fn first<T: Clone>(&self, values: &[T]) -> Vec<T> {
        if values.len() != self.bus_of.len() {
            return values.to_vec();
        }
        self.members.iter().map(|m| values[m[0]].clone()).collect()
    }

    /// Solved merged buses back on the original ones: each original bus
    /// takes its merged bus's voltage, its own type and its own schedule.
    pub fn unmerge(&self, original: &[Bus], solved: &[Bus]) -> Vec<Bus> {
        original
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let s = &solved[self.bus_of[i]];
                Bus {
                    voltage_mag: s.voltage_mag,
                    voltage_ang: s.voltage_ang,
                    ..b.clone()
                }
            })
            .collect()
    }
}

/// The network a solve sees with the switches among `switches` (flat branch
/// indices, lines first) that `open` leaves closed merged.
///
/// A merged bus is a slack if any member is, else `PV` if any member is, and
/// holds that member's voltage; schedules and reactive limits of the
/// voltage-holding members add up. Every branch keeps its index: a closed
/// switch becomes an inert loop on its merged bus, and an open one, being in
/// `open`, is the outage it already was.
pub fn merge_switch_branches(
    buses: &[Bus],
    lines: &[Line],
    transformers: &[Transformer],
    switches: &[usize],
    open: &[usize],
) -> SwitchMerge {
    let n = buses.len();
    let n_lines = lines.len();
    let ends = |k: usize| -> Option<(usize, usize)> {
        if k < n_lines {
            lines.get(k).map(|l| (l.from, l.to))
        } else {
            transformers.get(k - n_lines).map(|t| (t.from, t.to))
        }
    };
    let closed: Vec<usize> = switches
        .iter()
        .copied()
        .filter(|k| !open.contains(k))
        .collect();

    let mut root: Vec<usize> = (0..n).collect();
    fn find(root: &mut [usize], mut i: usize) -> usize {
        while root[i] != i {
            root[i] = root[root[i]];
            i = root[i];
        }
        i
    }
    for &k in &closed {
        if let Some((a, b)) = ends(k) {
            let (ra, rb) = (find(&mut root, a), find(&mut root, b));
            // The lower index wins, so a merged bus is numbered by its first
            // member and the order of buses is kept.
            let (keep, gone) = if ra < rb { (ra, rb) } else { (rb, ra) };
            root[gone] = keep;
        }
    }
    let mut bus_of = vec![0usize; n];
    let mut members: Vec<Vec<usize>> = Vec::new();
    let mut index_of_root = vec![usize::MAX; n];
    for i in 0..n {
        let r = find(&mut root, i);
        if index_of_root[r] == usize::MAX {
            index_of_root[r] = members.len();
            members.push(Vec::new());
        }
        bus_of[i] = index_of_root[r];
        members[bus_of[i]].push(i);
    }

    let merged: Vec<Bus> = members
        .iter()
        .enumerate()
        .map(|(idx, m)| merge_buses(idx, m.iter().map(|&i| &buses[i])))
        .collect();

    let mut lines = lines.to_vec();
    for l in &mut lines {
        l.from = bus_of[l.from];
        l.to = bus_of[l.to];
    }
    let mut transformers = transformers.to_vec();
    for t in &mut transformers {
        t.from = bus_of[t.from];
        t.to = bus_of[t.to];
    }
    for &k in &closed {
        if k < n_lines {
            let l = &mut lines[k];
            l.r = OPEN_BRANCH_Z;
            l.x = OPEN_BRANCH_Z;
            l.b_shunt = 0.0;
            l.g_shunt = 0.0;
        } else if let Some(t) = transformers.get_mut(k - n_lines) {
            t.from_status = 0;
            t.to_status = 0;
        }
    }
    SwitchMerge {
        buses: merged,
        lines,
        transformers,
        bus_of,
        members,
    }
}

fn merge_buses<'a>(idx: usize, members: impl Iterator<Item = &'a Bus>) -> Bus {
    let members: Vec<&Bus> = members.collect();
    let holding = |b: &Bus| b.bus_type != BusType::PQ;
    let lead = members
        .iter()
        .find(|b| b.bus_type == BusType::Slack)
        .or_else(|| members.iter().find(|b| holding(b)))
        .unwrap_or(&members[0]);
    let mut bus = (*lead).clone();
    bus.idx = idx;
    bus.p_spec = members.iter().map(|b| b.p_spec).sum();
    bus.q_spec = members.iter().map(|b| b.q_spec).sum();
    if members.len() > 1 && lead.bus_type != BusType::PQ {
        // Each holding member's bound is on its own net injection already
        // (`Bus::limit_net_of`); the rest add their fixed injection to the
        // merged bus's net, so to its bound.
        let fixed: f64 = members
            .iter()
            .filter(|b| !holding(b))
            .map(|b| b.q_spec)
            .sum();
        bus.q_min = members
            .iter()
            .filter(|b| holding(b))
            .map(|b| b.q_min)
            .sum::<f64>()
            + fixed;
        bus.q_max = members
            .iter()
            .filter(|b| holding(b))
            .map(|b| b.q_max)
            .sum::<f64>()
            + fixed;
    }
    bus.zip_terms = members
        .iter()
        .flat_map(|b| b.zip_terms.iter().cloned())
        .collect();
    bus
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex;

    fn bus(idx: usize, bus_type: BusType, p: f64) -> Bus {
        Bus {
            idx,
            bus_type,
            voltage_mag: 1.0 + idx as f64 / 100.0,
            voltage_ang: 0.0,
            p_spec: p,
            q_spec: 0.0,
            q_min: -1.0,
            q_max: 1.0,
            u_rated: 400e3,
            zip_terms: Vec::new(),
        }
    }

    fn line(from: usize, to: usize, x: f64) -> Line {
        Line {
            from,
            to,
            r: 0.0,
            x,
            b_shunt: 0.0,
            g_shunt: 0.0,
        }
    }

    /// A load on the other side of a closed switch joins the bus the machine
    /// holds, and the machine has to cover it: the merged bound shifts by it.
    #[test]
    fn a_load_merged_in_shifts_the_bound() {
        let mut buses = vec![
            bus(0, BusType::Slack, 0.0),
            bus(1, BusType::PQ, -1.0),
            bus(2, BusType::PV, 2.0),
        ];
        buses[1].q_spec = -0.25;
        let lines = vec![line(0, 1, 0.1), line(1, 2, 1e-6)];
        let m = merge_switch_branches(&buses, &lines, &[], &[1], &[]);
        let b = &m.buses[1];
        assert_eq!(b.bus_type, BusType::PV);
        assert_eq!((b.q_min, b.q_max), (-1.25, 0.75));
    }

    #[test]
    fn a_closed_switch_merges_its_buses_and_keeps_its_slot() {
        // 0 —line— 1 —switch— 2 —line— 3, and an open switch 3—0.
        let buses = vec![
            bus(0, BusType::Slack, 0.0),
            bus(1, BusType::PQ, -1.0),
            bus(2, BusType::PV, 2.0),
            bus(3, BusType::PQ, -1.0),
        ];
        let lines = vec![
            line(0, 1, 0.1),
            line(1, 2, 1e-6),
            line(2, 3, 0.1),
            line(3, 0, 0.0),
        ];
        let m = merge_switch_branches(&buses, &lines, &[], &[1, 3], &[3]);
        assert_eq!(m.bus_of, [0, 1, 1, 2]);
        assert_eq!(m.members, [vec![0], vec![1, 2], vec![3]]);
        assert_eq!(m.lines.len(), 4, "every branch keeps its index");
        // The merged bus holds the PV member's voltage and both schedules.
        let b = &m.buses[1];
        assert_eq!(b.bus_type, BusType::PV);
        assert_eq!(b.voltage_mag, 1.02);
        assert_eq!(b.p_spec, 1.0);
        assert_eq!(
            (b.q_min, b.q_max),
            (-1.0, 1.0),
            "one voltage-holding member"
        );
        // The closed switch is an inert loop; the open one is left to `open`.
        assert_eq!((m.lines[1].from, m.lines[1].to), (1, 1));
        assert_eq!(m.lines[1].x, OPEN_BRANCH_Z);
        assert_eq!((m.lines[3].from, m.lines[3].to), (2, 0));
        assert_eq!(m.lines[3].x, 0.0);

        let shunts = m.shunts(&[ShuntAdm {
            at: 2,
            y: Complex::new(0.0, 1.0),
        }]);
        assert_eq!(shunts[0].at, 1);
        assert_eq!(m.sum(&[1.0, 2.0, 3.0, 4.0]), [1.0, 5.0, 4.0]);
        assert_eq!(m.first(&["a", "b", "c", "d"]), ["a", "b", "d"]);
        let solved = m.unmerge(&buses, &m.buses);
        assert_eq!(solved[2].voltage_mag, 1.02);
        assert_eq!(solved[1].voltage_mag, 1.02);
        assert_eq!(solved[1].bus_type, BusType::PQ, "each keeps its own type");
    }

    #[test]
    fn opening_every_switch_merges_nothing() {
        let buses = vec![bus(0, BusType::Slack, 0.0), bus(1, BusType::PQ, -1.0)];
        let lines = vec![line(0, 1, 0.0)];
        let m = merge_switch_branches(&buses, &lines, &[], &[0], &[0]);
        assert_eq!(m.bus_of, [0, 1]);
        assert_eq!(m.lines[0].x, 0.0);
    }
}
