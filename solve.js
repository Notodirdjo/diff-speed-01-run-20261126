// Fast drop-in for makefun-diff 1.0.0 (make.fun's own line diff, MIT, derived from
// jsdiff 9.0.0). run(input) returns exactly makefun-diff's patch of { old, new },
// as one JSON string — the same answer on every case — with far less CPU time.
//
// The reference spends its time in Myers's search building a linked component
// object per path per diagonal (millions of allocations). This keeps the same
// search, the same tie-break and the same guards, but stores only the furthest
// x reached on each diagonal per depth in Int32Array rows, and rebuilds the
// script by walking that trace backwards (snake lengths come from the trace,
// never from re-matching lines).
//
// The search is banded: the true path's diagonal k = x - y stays near the net
// drift N - M (measured: within ~50 of [min(0, N-M), max(0, N-M)] over 24
// generated cases), so the band is that interval widened by MARGIN on each
// side. If the band ever proves too narrow (search fails, depth cap hit, or
// the rebuilt path comes near a band edge) the entry falls back to the full
// unbanded search, which is the reference's search exactly.

/** The patch's first word. */
const FORMAT = 'makefun-diff/1';

/** The kept lines a hunk shows before and after each change run. */
const CONTEXT = 3;

const KEEP = '=';
const DELETE = '-';
const INSERT = '+';

/** Band margin around the net drift, in diagonals. */
const MARGIN = 128;
/** How close to a band edge a rebuilt path may come before the full search reruns. */
const EDGE_GUARD = 16;
/** Banded search stops here and falls back to the full search. */
const DEPTH_CAP = 12000;

/** A text's lines, each with its "\n" (the last one without, when the text does not end in one). */
function tokenize(text) {
  const parts = text.split('\n');
  const lines = [];
  const last = parts.length - 1;
  for (let i = 0; i < last; i++) lines.push(parts[i] + '\n');
  if (parts[last] !== '') lines.push(parts[last]);
  return lines;
}

/**
 * Myers's greedy search on a[0..n), b[0..m), with the reference's rules.
 * Returns { d, vs, klo, khi } where vs[depth] is an Int32Array holding, for
 * each diagonal k of that row, the x reached after the snake, stored as x + 1
 * (0 means no path), or null when the end is not reached within dCap.
 * Every row carries one zero padding slot on each side, so a predecessor just
 * outside the row reads as "no path" with no bounds check in the hot loop.
 */
function myers(a, b, n, m, klo, khi, dCap) {
  const vs = [];
  // Depth 0: the path at (0, 0), then its snake.
  let x = 0;
  let y = 0;
  while (x < n && y < m && a[x] === b[y]) { x++; y++; }
  const v0 = new Int32Array(3);
  v0[1] = x + 1;
  vs.push(v0);
  if (x === n && y === m) return { d: 0, vs, klo, khi };
  for (let d = 1; d <= dCap; d++) {
    // This row's k interval, within [klo, khi], parity-matched to d; same for d - 1.
    let lo = -d > klo ? -d : klo;
    let hi = d < khi ? d : khi;
    if (((lo - d) & 1) !== 0) lo++;
    if (((hi - d) & 1) !== 0) hi--;
    let plo = -(d - 1) > klo ? -(d - 1) : klo;
    let phi = d - 1 < khi ? d - 1 : khi;
    if (((plo - (d - 1)) & 1) !== 0) plo++;
    if (((phi - (d - 1)) & 1) !== 0) phi--;
    const vPrev = vs[d - 1];
    const len = ((hi - lo) >> 1) + 1;
    const vd = new Int32Array(len + 2);
    // Predecessor slots in the previous row, offset by j: diagonal k - 1 sits
    // at j + offDel, diagonal k + 1 at j + offIns, both + 1 for the padding.
    const offDel = (lo - plo - 1) >> 1;
    const offIns = (lo - plo + 1) >> 1;
    for (let j = 0; j < len; j++) {
      const k = lo + (j << 1);
      const sDel = vPrev[j + offDel + 1];
      const sIns = vPrev[j + offIns + 1];
      // The reference's guards, in x/y terms: a deletion needs an old line
      // left (xDel < n); an insertion needs a new line left (yIns < m).
      // Stored values hold x + 1, so delX (the x after a deletion) is sDel
      // itself and insX (the x an insertion keeps) is sIns - 1.
      const canRemove = sDel !== 0 && sDel - 1 < n;
      const canAdd = sIns !== 0 && sIns - 1 - (k + 1) < m;
      if (!canRemove && !canAdd) continue;
      // The reference's tie-break: the deletion when both reach one point.
      const delX = canRemove ? sDel : -1;
      const insX = canAdd ? sIns - 1 : -1;
      let xx = delX >= insX ? delX : insX;
      let yy = xx - k;
      while (xx < n && yy < m && a[xx] === b[yy]) { xx++; yy++; }
      vd[j + 1] = xx + 1;
      if (xx === n && yy === m) {
        vs.push(vd);
        return { d, vs, klo, khi };
      }
    }
    vs.push(vd);
  }
  return null;
}

/**
 * Rebuild the edit script from a finished search. Returns the runs in order
 * plus the k range the path covers (for the band edge guard).
 */
function backtrack(vs, klo, khi, a, b, n, m, dFinal) {
  const ops = [];
  let kMin = 0;
  let kMax = 0;
  const push = (kind, count) => {
    if (count <= 0) return;
    const last = ops[ops.length - 1];
    if (last !== undefined && last.kind === kind) last.count += count;
    else ops.push({ kind, count });
  };
  let x = n;
  let y = m;
  for (let d = dFinal; d >= 1; d--) {
    const k = x - y;
    if (k < kMin) kMin = k;
    if (k > kMax) kMax = k;
    // The previous row's k interval, parity-matched to d - 1.
    let plo = -(d - 1) > klo ? -(d - 1) : klo;
    if (((plo - (d - 1)) & 1) !== 0) plo++;
    const vPrev = vs[d - 1];
    const kd = k - 1;
    const ki = k + 1;
    const sDel = vPrev[((kd - plo) >> 1) + 1];
    const sIns = vPrev[((ki - plo) >> 1) + 1];
    const canRemove = sDel !== 0 && sDel - 1 < n;
    const canAdd = sIns !== 0 && sIns - 1 - ki < m;
    const delX = canRemove ? sDel : -1;
    const insX = canAdd ? sIns - 1 : -1;
    let xe;
    let ye;
    let isDel;
    if (delX >= insX) { isDel = true; xe = delX; ye = xe - k; }
    else { isDel = false; xe = insX; ye = xe - k; }
    // The d-th snake ran from the edit point (xe, ye) to (x, y).
    push(KEEP, x - xe);
    if (isDel) { push(DELETE, 1); x = xe - 1; y = ye; }
    else { push(INSERT, 1); x = xe; y = ye - 1; }
  }
  // The initial snake, from (0, 0) to where the first edit began.
  push(KEEP, x);
  ops.reverse();
  return { runs: ops, kMin, kMax };
}

/** The runs of the edit script of a into b (both trimmed slices). */
function solveMiddle(a, b) {
  const n = a.length;
  const m = b.length;
  const finalK = n - m;
  const klo = (finalK < 0 ? finalK : 0) - MARGIN;
  const khi = (finalK > 0 ? finalK : 0) + MARGIN;
  const cap = n + m < DEPTH_CAP ? n + m : DEPTH_CAP;
  let res = myers(a, b, n, m, klo, khi, cap);
  let runs;
  let kMin;
  let kMax;
  if (res !== null) {
    const bt = backtrack(res.vs, res.klo, res.khi, a, b, n, m, res.d);
    runs = bt.runs;
    kMin = bt.kMin;
    kMax = bt.kMax;
    // The band may have cut the true path off: a rebuilt path that comes
    // near an edge is not trusted, so the full search reruns it.
    if (kMin <= klo + EDGE_GUARD || kMax >= khi - EDGE_GUARD) res = null;
  }
  if (res === null) {
    const full = myers(a, b, n, m, -(n + m), n + m, n + m);
    if (full === null) throw new Error('diff: the search ended without reaching both ends');
    const bt = backtrack(full.vs, full.klo, full.khi, a, b, n, m, full.d);
    runs = bt.runs;
  }
  return runs;
}

/** A line as the patch writes it: its op, the line, a newline, and "%" on a line of its own when it had none. */
function written(op, line) {
  return line.endsWith('\n') ? op + line : op + line + '\n%\n';
}

/** make.fun's own patch of input.old into input.new. */
function diffPatch(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const a = tokenize(input.old);
  const b = tokenize(input.new);
  const n = a.length;
  const m = b.length;
  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && a[prefix] === b[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && a[n - 1 - suffix] === b[m - 1 - suffix]) suffix++;
  const n2 = n - prefix - suffix;
  const m2 = m - prefix - suffix;
  let runs;
  if (n2 === 0 && m2 === 0) runs = [];
  else if (n2 === 0) runs = [{ kind: INSERT, count: m2 }];
  else if (m2 === 0) runs = [{ kind: DELETE, count: n2 }];
  else runs = solveMiddle(a.slice(prefix, n - suffix), b.slice(prefix, m - suffix));
  if (prefix > 0) runs.unshift({ kind: KEEP, count: prefix });
  if (suffix > 0) runs.push({ kind: KEEP, count: suffix });

  // The change runs: each a stretch of deletions and insertions between two kept lines, at old line o and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (const r of runs) {
    if (r.kind === KEEP) {
      o += r.count;
      p += r.count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (r.kind === DELETE) {
      c.dels += r.count;
      o += r.count;
      deleted += r.count;
    } else {
      c.ins += r.count;
      p += r.count;
      inserted += r.count;
    }
  }

  // The hunks: change runs at most 2 * CONTEXT kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 2 * CONTEXT) h.push(c);
    else hunks.push([c]);
  }
  const out = [FORMAT + ' old=' + n + ' new=' + m + ' hunks=' + hunks.length + ' deleted=' + deleted + ' inserted=' + inserted + '\n'];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = first.o - CONTEXT > 0 ? first.o - CONTEXT : 0;
    const newStart = first.p - (first.o - oldStart);
    const after = n - (last.o + last.dels) < CONTEXT ? n - (last.o + last.dels) : CONTEXT;
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push('@ ' + (oldStart + 1) + ' ' + (oldEnd - oldStart) + ' ' + (newStart + 1) + ' ' + (newEnd - newStart) + '\n');
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) out.push(written(KEEP, a[at]));
      for (let i = 0; i < c.dels; i++) out.push(written(DELETE, a[c.o + i]));
      for (let i = 0; i < c.ins; i++) out.push(written(INSERT, b[c.p + i]));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push(written(KEEP, a[at]));
  }
  return out.join('');
}

/** makefun-diff 1.0.0's answer for one case's input. */
export function run(input) {
  return diffPatch(input);
}
