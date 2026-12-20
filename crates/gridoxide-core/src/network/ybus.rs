//! The admittance matrix: building it from branches and shunts, one phase or three.

use num_complex::Complex;

use super::{Line, Transformer, Transformer3PhSeq, transformer3ph_blocks};
use gridoxide_sparse::sparse;

/// A lumped shunt admittance to be added to the Y-bus diagonal at bus `at`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShuntAdm {
    pub at: usize,
    pub y: Complex<f64>,
}

/// A three-phase shunt admittance, given as positive- and zero-sequence values.
pub struct ShuntAdm3Ph {
    pub at: usize,
    pub y1: Complex<f64>,
    pub y0: Complex<f64>,
}

/// Converts sequence-domain admittance (y1, y0) to the 3×3 phase-domain shunt
/// tensor: diagonal `(2·y1+y0)/3`, off-diagonal `(y0−y1)/3`.
pub(crate) fn seq_to_phase_shunt(y1: Complex<f64>, y0: Complex<f64>) -> [[Complex<f64>; 3]; 3] {
    let d = (y0 + 2.0 * y1) / 3.0;
    let o = (y0 - y1) / 3.0;
    let mut m = [[o; 3]; 3];
    for i in 0..3 {
        m[i][i] = d;
    }
    m
}

/// A mutable Y-bus under construction: a COO (triplet) accumulator. Entries
/// at the same `(row, col)` are summed once finalized via `finish()` — this
/// gives the same accumulation semantics as the old dense `ybus[(i,j)] +=
/// val`, including for parallel branches between the same two buses (e.g.
/// `symmetric/distribution-case`'s two parallel transformers).
pub struct YBus {
    n: usize,
    entries: Vec<(usize, usize, Complex<f64>)>,
}

impl YBus {
    pub fn new(n: usize) -> Self {
        Self {
            n,
            entries: Vec::new(),
        }
    }

    pub fn add(&mut self, i: usize, j: usize, val: Complex<f64>) {
        self.entries.push((i, j, val));
    }

    /// The raw, unconsolidated COO triplets, for callers that need to modify
    /// the matrix *by column* before solving.
    ///
    /// [`finish`](Self::finish) is the normal exit and gives a row-major
    /// structure ([`YBusSparse::row`]) that cannot serve a column-wise
    /// rewrite. `shortcircuit` needs exactly that: a bolted fault zeroes the
    /// faulted bus's whole column, which is a filter over these triplets.
    ///
    /// **Zeroing a column means removing its entries, not adding a
    /// compensating one.** Duplicate `(row, col)` triplets are *summed*, both
    /// here in `finish` and in `sparse::solve_complex`'s own
    /// `try_new_from_triplets`, so an added negative would cancel only the
    /// entries it was computed against and silently leave anything else.
    pub fn into_entries(self) -> Vec<(usize, usize, Complex<f64>)> {
        self.entries
    }

    /// Consolidates the accumulated triplets into the frozen, sparse form
    /// used for the actual power-flow solve. Call once all `build_ybus*`/
    /// `stamp_*` contributions have been added.
    pub fn finish(self) -> YBusSparse {
        // Consolidate duplicate (i, j) entries and group by row, giving each
        // row's actual admittance neighbors (including its own diagonal) —
        // used by `linear_initial_guess` and `build_jacobian` to walk only
        // real neighbors instead of every other bus.
        let mut merged: std::collections::HashMap<(usize, usize), Complex<f64>> =
            std::collections::HashMap::new();
        for &(i, j, v) in &self.entries {
            *merged.entry((i, j)).or_insert(Complex::new(0.0, 0.0)) += v;
        }
        let mut adjacency: Vec<Vec<(usize, Complex<f64>)>> = vec![Vec::new(); self.n];
        for (&(i, j), &v) in &merged {
            adjacency[i].push((j, v));
        }
        for row in &mut adjacency {
            row.sort_unstable_by_key(|&(j, _)| j);
        }
        let matrix = sparse::SparseMatrix::build(self.n, &self.entries)
            .expect("Y-bus triplet set should always form a valid sparse matrix");
        YBusSparse {
            n: self.n,
            adjacency,
            matrix,
        }
    }
}

/// A finalized, frozen Y-bus: consolidated per-row admittance neighbors (for
/// sparse-aware assembly of the linear initial guess and the Jacobian) plus
/// a ready-to-use sparse matrix (for `power_injections`'s mat-vec, needed
/// every Newton-Raphson iteration). Built once via `YBus::finish`.
#[derive(Clone)]
pub struct YBusSparse {
    n: usize,
    adjacency: Vec<Vec<(usize, Complex<f64>)>>,
    matrix: sparse::SparseMatrix,
}

impl YBusSparse {
    pub fn n(&self) -> usize {
        self.n
    }

    /// The `(col, value)` pairs for row `i`'s actual admittance neighbors
    /// (including the diagonal), sorted by column index.
    pub fn row(&self, i: usize) -> &[(usize, Complex<f64>)] {
        &self.adjacency[i]
    }

    /// The value at `(i, j)`, or zero if there's no entry there.
    pub fn get(&self, i: usize, j: usize) -> Complex<f64> {
        self.adjacency[i]
            .binary_search_by_key(&j, |&(col, _)| col)
            .map(|idx| self.adjacency[i][idx].1)
            .unwrap_or(Complex::new(0.0, 0.0))
    }

    pub fn mul_vec(&self, v: &[Complex<f64>]) -> Vec<Complex<f64>> {
        self.matrix.mul_vec(v)
    }

    /// Whether both have entries at the same places, whatever their values.
    pub fn same_pattern(&self, other: &Self) -> bool {
        let mut rows = self.adjacency.iter().zip(&other.adjacency);
        self.n == other.n && rows.all(|(a, b)| a.iter().map(|e| e.0).eq(b.iter().map(|e| e.0)))
    }

    /// Sets the stored admittance at `(i, j)`, returning the old one; `None`,
    /// changing nothing, if the pattern stores no entry there. The sparsity
    /// pattern never changes, so what was analyzed against it stays valid.
    pub fn set(&mut self, i: usize, j: usize, y: Complex<f64>) -> Option<Complex<f64>> {
        let at = self.adjacency[i]
            .binary_search_by_key(&j, |&(col, _)| col)
            .ok()?;
        self.matrix.set(i, j, y)?;
        Some(std::mem::replace(&mut self.adjacency[i][at].1, y))
    }
}

/// What one branch adds to the Y-bus, as `(i, j, y)` triplets: the stamp
/// [`build_ybus`] gives it, so an outage can be applied to a finished Y-bus
/// as the difference, by the same π-model and tap rules.
pub fn branch_stamp(lines: &[Line], transformers: &[Transformer], branch: usize) -> YBus {
    let n = 0;
    if branch < lines.len() {
        build_ybus(n, std::slice::from_ref(&lines[branch]), &[])
    } else {
        build_ybus(
            n,
            &[],
            std::slice::from_ref(&transformers[branch - lines.len()]),
        )
    }
}

/// Builds a Y-bus with the branches flagged in `outaged` taken out of service,
/// **keeping their structural entries** so the sparsity pattern is identical to
/// the intact network's.
///
/// `outaged` is indexed by the crate's flat branch index — lines first, then
/// transformers, the same space `branch_flow::branch_params` uses — and may be
/// shorter than the branch list, in which case the missing tail is in service.
///
/// The preserved zeros are the whole point. `jacobian::JacobianPattern`
/// derives its pattern from `YBusSparse::row`, and `YBus::finish` keeps every
/// `(i, j)` that was ever added regardless of value, so a contingency built
/// this way factorizes against the *base* symbolic factorization — no
/// re-analysis, which is most of what an N-1 sweep would otherwise pay per
/// scenario. It is also exactly how gridoxide already represents an open
/// transformer terminal: `branch_calc_param` returns zeros for a `(1,0)`
/// status and `stamp_transformers` stamps them anyway.
///
/// **This is only safe when the outage does not disconnect anything.**
/// `network::connected_components` walks the same structural entries and
/// cannot see that a zero-valued one carries nothing, so an outage that splits
/// the network would be classified as still-connected and its now-referenceless
/// buses would come back as a singular solve rather than an honest
/// `NoReferenceBus`. Callers must check first —
/// [`structural_component_count`](super::structural_component_count) is the cheap test, and
/// `batch::BatchSolver::solve_contingencies` uses it to fall back to a full
/// rebuild for the scenarios that need one.
pub fn build_ybus_with_outages(
    n: usize,
    lines: &[Line],
    transformers: &[Transformer],
    outaged: &[bool],
) -> YBus {
    let out = |idx: usize| outaged.get(idx).copied().unwrap_or(false);

    // Stamp the in-service network through the ordinary builder, so the
    // π-model, tap and open-terminal rules stay defined in exactly one place.
    let in_service_lines: Vec<Line> = lines
        .iter()
        .enumerate()
        .filter(|(i, _)| !out(*i))
        .map(|(_, l)| l.clone())
        .collect();
    let in_service_transformers: Vec<Transformer> = transformers
        .iter()
        .enumerate()
        .filter(|(j, _)| !out(lines.len() + j))
        .map(|(_, t)| t.clone())
        .collect();
    let mut y = build_ybus(n, &in_service_lines, &in_service_transformers);

    // Then re-add what the outaged branches *would* have touched, at zero.
    let zero = Complex::new(0.0, 0.0);
    let mut stamp_pattern = |from: usize, to: usize| {
        y.add(from, from, zero);
        if from != to {
            y.add(from, to, zero);
            y.add(to, from, zero);
            y.add(to, to, zero);
        }
    };
    for (i, ln) in lines.iter().enumerate() {
        if out(i) {
            stamp_pattern(ln.from, ln.to);
        }
    }
    for (j, t) in transformers.iter().enumerate() {
        if out(lines.len() + j) {
            stamp_pattern(t.from, t.to);
        }
    }
    y
}

pub fn build_ybus(n: usize, lines: &[Line], transformers: &[Transformer]) -> YBus {
    let mut y = YBus::new(n);
    for ln in lines {
        // Self-loop: pure shunt element (no series branch).
        if ln.from == ln.to {
            y.add(ln.from, ln.from, Complex::new(ln.g_shunt, ln.b_shunt));
            continue;
        }
        let z = Complex::new(ln.r, ln.x);
        // series admittance
        let y_line = Complex::new(1.0, 0.0) / z;
        // split shunt admittance (conductance + susceptance) equally to both ends of line
        let y_shunt_half = Complex::new(ln.g_shunt / 2.0, ln.b_shunt / 2.0);
        // diagonal elements
        y.add(ln.from, ln.from, y_line + y_shunt_half);
        y.add(ln.to, ln.to, y_line + y_shunt_half);
        // off-diagonal elements
        y.add(ln.from, ln.to, -y_line);
        y.add(ln.to, ln.from, -y_line);
    }
    stamp_transformers(&mut y, transformers);
    y
}

/// The effective shunt admittance seen at a half-open transformer's
/// connected end: `y_shunt/2 + 1/(1/y_series + 2/y_shunt)`. Mathematically,
/// this expression's limit as `y_shunt → 0` is exactly `0` (with no
/// magnetizing branch at all, opening one end truly isolates the connected
/// side — there's no other path for current to flow), but literal complex
/// division by `y_shunt = 0+0j` hits a `0/0` pattern and evaluates to `NaN`
/// instead of that limit. `y_shunt == 0` exactly is common in practice
/// (magnetizing admittance is often left unspecified/zero, e.g. in real
/// CGMES transformer data far more often than gridoxide's own PGM test
/// fixtures happen to combine with a half-open status), so this needs an
/// explicit guard, not just trusting the formula.
pub fn half_open_branch_shunt(y_series: Complex<f64>, y_shunt: Complex<f64>) -> Complex<f64> {
    if y_shunt == Complex::new(0.0, 0.0) {
        return Complex::new(0.0, 0.0);
    }
    let one = Complex::new(1.0, 0.0);
    y_shunt * 0.5 + one / (one / y_series + Complex::new(2.0, 0.0) / y_shunt)
}

/// Computes the four branch admittance entries `[yff, yft, ytf, ytt]` for a
/// two-winding transformer branch. Implements PGM's π-equivalent model:
/// `y_shunt` is split equally between both terminals. The complex tap ratio
/// `tap = k·exp(jθ)` carries both the off-nominal magnitude `k` and the
/// vector-group phase shift `θ`.
///
/// Status rules (mirrors PGM's `calc_param_y_sym`):
///   (1,1): yff = (y_s+y_sh/2)/k², ytt = y_s+y_sh/2,
///          yft = -y_s/conj(a), ytf = -y_s/a
///   (1,0)/(0,1): effective shunt = y_sh/2 + 1/(1/y_s + 2/y_sh) at connected end
///   (0,0): all zero
pub fn branch_calc_param(
    y_series: Complex<f64>,
    y_shunt: Complex<f64>,
    tap: Complex<f64>,
    from_status: u8,
    to_status: u8,
) -> [Complex<f64>; 4] {
    let zero = Complex::new(0.0, 0.0);
    let k = tap.norm();
    match (from_status, to_status) {
        (1, 1) => {
            let y_diag = y_series + y_shunt * 0.5;
            [
                y_diag / (k * k),
                -y_series / tap.conj(),
                -y_series / tap,
                y_diag,
            ]
        }
        (1, 0) => {
            let branch_shunt = half_open_branch_shunt(y_series, y_shunt);
            [branch_shunt / (k * k), zero, zero, zero]
        }
        (0, 1) => {
            let branch_shunt = half_open_branch_shunt(y_series, y_shunt);
            [zero, zero, zero, branch_shunt]
        }
        _ => [zero, zero, zero, zero],
    }
}

/// Stamps two-winding transformer contributions into an existing Y-bus, via
/// `branch_calc_param` for the per-branch [yff, yft, ytf, ytt] entries.
fn stamp_transformers(ybus: &mut YBus, transformers: &[Transformer]) {
    for t in transformers {
        let [yff, yft, ytf, ytt] =
            branch_calc_param(t.y_series, t.y_shunt, t.tap, t.from_status, t.to_status);
        ybus.add(t.from, t.from, yff);
        ybus.add(t.from, t.to, yft);
        ybus.add(t.to, t.from, ytf);
        ybus.add(t.to, t.to, ytt);
    }
}

/// Stamps asymmetric transformer contributions into a 3N×3N phase-domain Y-bus.
pub fn stamp_transformers_3ph(ybus: &mut YBus, transformers: &[Transformer3PhSeq]) {
    for t in transformers {
        let blocks = transformer3ph_blocks(t);
        let ends = [
            (t.from, t.from),
            (t.from, t.to),
            (t.to, t.from),
            (t.to, t.to),
        ];
        for (block, (bi, bj)) in blocks.iter().zip(ends) {
            for p in 0..3 {
                for q in 0..3 {
                    ybus.add(3 * bi + p, 3 * bj + q, block[p][q]);
                }
            }
        }
    }
}

/// The finished admittance matrix of `n` buses with these branches and shunts.
pub fn admittance_matrix(
    n: usize,
    lines: &[Line],
    transformers: &[Transformer],
    shunts: &[ShuntAdm],
) -> YBusSparse {
    let mut ybus = build_ybus(n, lines, transformers);
    stamp_shunts(&mut ybus, shunts);
    ybus.finish()
}

/// Adds a set of lumped shunt admittances to the Y-bus diagonal.
pub fn stamp_shunts(ybus: &mut YBus, shunts: &[ShuntAdm]) {
    for s in shunts {
        ybus.add(s.at, s.at, s.y);
    }
}

/// Adds a set of three-phase shunt admittances to the phase-domain Y-bus diagonal blocks.
pub fn stamp_shunts_3ph(ybus: &mut YBus, shunts: &[ShuntAdm3Ph]) {
    for s in shunts {
        let m = seq_to_phase_shunt(s.y1, s.y0);
        for p in 0..3 {
            for q in 0..3 {
                ybus.add(3 * s.at + p, 3 * s.at + q, m[p][q]);
            }
        }
    }
}
