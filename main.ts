// Nonogram solver, four engines:
//   A1: exact line solving (DP over block placements) + constraint
//       propagation + depth-first search, branching on a cell of the
//       line with the fewest unknowns;
//   A2: the same propagation and search, branching by completion counts
//       (fewest-completions line, most-even split, majority value first),
//       with line totals kept in a cache that only recounts dirty lines;
//   BP: loopy belief propagation over the line factors (each line's
//       exact counting DP, weighted by the perpendicular lines'
//       messages) gives a marginal for every cell; a depth-first search
//       branches on the most confident unknown cell, trying its
//       majority value first, re-running BP (warm-started from the
//       parent's messages) at every node;
//   B:  row-by-row construction over exact per-column automata with
//       feasibility/completion tables, memoised failed states and
//       jittered restarts.
// Propagation is incremental: a child node cascades only from the
// branched cell's row and column (the parent grid was at a fixpoint, so
// the fixpoint reached is the same as a full re-propagation), and line
// solving computes forced cells from feasible block placements via a
// difference array.
//
// Why BP is the large-puzzle engine: these puzzles are planted random
// grids at the phase transition (density ~0.5), where plain line
// propagation fixes almost nothing and per-line completion counts are
// nearly uninformative about a cell's true value (~54% majority
// accuracy measured). BP's joint marginals are far sharper (~97%
// argmax accuracy at the root on a 65x65 test draw), and on the
// solution path almost every confident pick is either right or killed
// at once by propagation, so the search dives almost straight to the
// solution (a few hundred nodes where the counting search needs
// hundreds of thousands).
//
// Deterministic by construction: no clock, no true randomness (only a
// fixed-seed LCG in engine B), fixed orders everywhere, and all
// searches bounded by node budgets (work, not time), so two runs on
// the same input write byte-identical output.
//
// Budgeting: puzzles are solved smallest first and each solution is
// written as soon as it is found; every puzzle gets a well-formed
// answer file before any solving starts, so the whole set is always
// answered in format.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------------------
// Puzzle reading
// ---------------------------------------------------------------------------

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Exact line solving.
//
// For one line (cells + clue) compute, for every unknown cell, whether some
// completion consistent with the known cells fills it and whether some
// completion leaves it empty. A cell that only one way works is forced; a
// cell that works neither way (or a line with no completion at all) is a
// contradiction. Method: prefix/suffix dynamic programming over block
// placements. pref[i][j]: cells [0, i) can be tiled by blocks [0, j).
// suff[i][j]: cells [i, n) can be tiled by blocks [j, m).
// Returns null on contradiction, else an Int8Array of forced values
// (UNKNOWN where both ways work).
// ---------------------------------------------------------------------------

function solveLine(cells, clue) {
  const n = cells.length;
  const m = clue.length;
  const emptyPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (cells[i] === EMPTY ? 1 : 0);
  const noEmpty = (s, e) => emptyPref[e] - emptyPref[s] === 0;

  const W = m + 1;
  const pref = new Uint8Array((n + 1) * W);
  const suff = new Uint8Array((n + 1) * W);
  pref[0] = 1;
  for (let i = 1; i <= n; i++) {
    const ci = cells[i - 1];
    for (let j = 0; j <= m; j++) {
      let ok = 0;
      if (ci !== FILLED && pref[(i - 1) * W + j]) ok = 1;
      if (!ok && j > 0) {
        const s = i - clue[j - 1];
        if (s >= 0 && noEmpty(s, i)) {
          if (s === 0) {
            if (j === 1) ok = 1;
          } else if (cells[s - 1] !== FILLED && pref[(s - 1) * W + (j - 1)]) ok = 1;
        }
      }
      pref[i * W + j] = ok;
    }
  }
  suff[n * W + m] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const ci = cells[i];
    for (let j = m; j >= 0; j--) {
      let ok = 0;
      if (ci !== FILLED && suff[(i + 1) * W + j]) ok = 1;
      if (!ok && j < m) {
        const e = i + clue[j];
        if (e <= n && noEmpty(i, e)) {
          if (e === n) {
            if (j === m - 1) ok = 1;
          } else if (cells[e] !== FILLED && suff[(e + 1) * W + (j + 1)]) ok = 1;
        }
      }
      suff[i * W + j] = ok;
    }
  }
  if (!pref[n * W + m]) return null;

  // Filled coverage over all feasible block placements, via a difference
  // array: O(placements + n) instead of O(n * placements) per cell.
  const diff = new Int32Array(n + 1);
  for (let j = 0; j < m; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= n; s++) {
      const e = s + len;
      if (!noEmpty(s, e)) continue;
      const leftOk = s === 0 ? j === 0 : cells[s - 1] !== FILLED && pref[(s - 1) * W + j] === 1;
      if (!leftOk) continue;
      const rightOk = e === n ? j === m - 1 : cells[e] !== FILLED && suff[(e + 1) * W + (j + 1)] === 1;
      if (!rightOk) continue;
      diff[s]++;
      diff[e]--;
    }
  }
  const forced = new Int8Array(n);
  let cover = 0;
  for (let p = 0; p < n; p++) {
    cover += diff[p];
    if (cells[p] !== UNKNOWN) continue;
    const canFilled = cover > 0;
    let canEmpty = false;
    for (let j = 0; j <= m; j++) {
      if (pref[p * W + j] && suff[(p + 1) * W + j]) {
        canEmpty = true;
        break;
      }
    }
    if (!canFilled && !canEmpty) return null;
    if (canFilled && !canEmpty) forced[p] = FILLED;
    else if (canEmpty && !canFilled) forced[p] = EMPTY;
  }
  return forced;
}

// ---------------------------------------------------------------------------
// Propagation: apply solveLine to rows/columns until a fixed point.
// Lines are processed from a dirty queue; returns 'solved' | 'stuck' |
// 'contradiction' and mutates grid.
// ---------------------------------------------------------------------------

function propagateEx(puzzle, grid, seedRows, seedCols, assigned) {
  const { width, height, rows, cols } = puzzle;
  const rowLine = new Int8Array(width);
  const colLine = new Int8Array(height);
  const dirtyRows = new Set(seedRows === null ? Array.from({ length: height }, (_, i) => i) : seedRows);
  const dirtyCols = new Set(seedCols === null ? Array.from({ length: width }, (_, i) => i) : seedCols);
  let unknown = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;

  while (dirtyRows.size > 0 || dirtyCols.size > 0) {
    while (dirtyRows.size > 0) {
      const y = dirtyRows.values().next().value;
      dirtyRows.delete(y);
      for (let x = 0; x < width; x++) rowLine[x] = grid[y * width + x];
      const forced = solveLine(rowLine, rows[y]);
      if (forced === null) return { state: 'contradiction', unknown };
      for (let x = 0; x < width; x++) {
        if (forced[x] !== UNKNOWN && grid[y * width + x] === UNKNOWN) {
          grid[y * width + x] = forced[x];
          if (assigned !== null) assigned.push(y * width + x);
          unknown--;
          dirtyCols.add(x);
        }
      }
    }
    while (dirtyCols.size > 0) {
      const x = dirtyCols.values().next().value;
      dirtyCols.delete(x);
      for (let y = 0; y < height; y++) colLine[y] = grid[y * width + x];
      const forced = solveLine(colLine, cols[x]);
      if (forced === null) return { state: 'contradiction', unknown };
      for (let y = 0; y < height; y++) {
        if (forced[y] !== UNKNOWN && grid[y * width + x] === UNKNOWN) {
          grid[y * width + x] = forced[y];
          if (assigned !== null) assigned.push(y * width + x);
          unknown--;
          dirtyRows.add(y);
        }
      }
    }
  }
  return { state: unknown === 0 ? 'solved' : 'stuck', unknown };
}

function propagate(puzzle, grid) {
  return propagateEx(puzzle, grid, null, null, null).state;
}

// ---------------------------------------------------------------------------
// Line analysis for branching: count a line's completions (capped) and, for
// every cell, in how many completions it is filled / left empty. Same DP
// shape as solveLine, with counts instead of booleans.
// ---------------------------------------------------------------------------

const COUNT_CAP = 1e9;

function analyzeLine(cells, clue) {
  const n = cells.length;
  const m = clue.length;
  const emptyPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (cells[i] === EMPTY ? 1 : 0);
  const noEmpty = (s, e) => emptyPref[e] - emptyPref[s] === 0;

  const W = m + 1;
  const pref = new Float64Array((n + 1) * W);
  const suff = new Float64Array((n + 1) * W);
  pref[0] = 1;
  for (let i = 1; i <= n; i++) {
    const ci = cells[i - 1];
    for (let j = 0; j <= m; j++) {
      let ways = 0;
      if (ci !== FILLED) ways += pref[(i - 1) * W + j];
      if (j > 0) {
        const s = i - clue[j - 1];
        if (s >= 0 && noEmpty(s, i)) {
          if (s === 0) {
            if (j === 1) ways += 1;
          } else if (cells[s - 1] !== FILLED) ways += pref[(s - 1) * W + (j - 1)];
        }
      }
      pref[i * W + j] = Math.min(ways, COUNT_CAP);
    }
  }
  suff[n * W + m] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const ci = cells[i];
    for (let j = m; j >= 0; j--) {
      let ways = 0;
      if (ci !== FILLED) ways += suff[(i + 1) * W + j];
      if (j < m) {
        const e = i + clue[j];
        if (e <= n && noEmpty(i, e)) {
          if (e === n) {
            if (j === m - 1) ways += 1;
          } else if (cells[e] !== FILLED) ways += suff[(e + 1) * W + (j + 1)];
        }
      }
      suff[i * W + j] = Math.min(ways, COUNT_CAP);
    }
  }
  const total = pref[n * W + m];
  if (total === 0) return null;

  // filledWays[p]: completions where p is filled. Each feasible placement
  // of block j at [s, e) contributes prefWays(left) * suffWays(right) to its
  // whole range; a difference array keeps this O(placements + n).
  const diff = new Float64Array(n + 1);
  for (let j = 0; j < m; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= n; s++) {
      const e = s + len;
      if (!noEmpty(s, e)) continue;
      const left = s === 0 ? (j === 0 ? 1 : 0) : cells[s - 1] !== FILLED ? pref[(s - 1) * W + j] : 0;
      if (left === 0) continue;
      const right = e === n ? (j === m - 1 ? 1 : 0) : cells[e] !== FILLED ? suff[(e + 1) * W + (j + 1)] : 0;
      if (right === 0) continue;
      const w = Math.min(left * right, COUNT_CAP);
      diff[s] += w;
      diff[e] -= w;
    }
  }
  const filledWays = new Float64Array(n);
  let acc = 0;
  for (let p = 0; p < n; p++) {
    acc += diff[p];
    filledWays[p] = Math.min(acc, COUNT_CAP);
  }
  // emptyWays[p]: completions where p is a gap = sum over j of
  // pref[p][j] * suff[p + 1][j].
  const emptyWays = new Float64Array(n);
  for (let p = 0; p < n; p++) {
    let w = 0;
    for (let j = 0; j <= m; j++) w += pref[p * W + j] * suff[(p + 1) * W + j];
    emptyWays[p] = Math.min(w, COUNT_CAP);
  }
  return { total, filledWays, emptyWays };
}

// Completion count of one line only (the pref/suff counting DP of
// analyzeLine, without the per-cell split tables): the cheap half of the
// analysis, used to keep a per-line total cache for branching.
function countLine(cells, clue) {
  const n = cells.length;
  const m = clue.length;
  const emptyPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (cells[i] === EMPTY ? 1 : 0);
  const noEmpty = (s, e) => emptyPref[e] - emptyPref[s] === 0;
  const W = m + 1;
  const pref = new Float64Array((n + 1) * W);
  const suff = new Float64Array((n + 1) * W);
  pref[0] = 1;
  for (let i = 1; i <= n; i++) {
    const ci = cells[i - 1];
    for (let j = 0; j <= m; j++) {
      let ways = 0;
      if (ci !== FILLED) ways += pref[(i - 1) * W + j];
      if (j > 0) {
        const s = i - clue[j - 1];
        if (s >= 0 && noEmpty(s, i)) {
          if (s === 0) {
            if (j === 1) ways += 1;
          } else if (cells[s - 1] !== FILLED) ways += pref[(s - 1) * W + (j - 1)];
        }
      }
      pref[i * W + j] = Math.min(ways, COUNT_CAP);
    }
  }
  suff[n * W + m] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const ci = cells[i];
    for (let j = m; j >= 0; j--) {
      let ways = 0;
      if (ci !== FILLED) ways += suff[(i + 1) * W + j];
      if (j < m) {
        const e = i + clue[j];
        if (e <= n && noEmpty(i, e)) {
          if (e === n) {
            if (j === m - 1) ways += 1;
          } else if (cells[e] !== FILLED) ways += suff[(e + 1) * W + (j + 1)];
        }
      }
      suff[i * W + j] = Math.min(ways, COUNT_CAP);
    }
  }
  return pref[n * W + m];
}

// Per-line completion-total cache for the counting search. A line's total
// depends only on its own cells, so a cached total stays valid until a
// cell of that line changes; the search marks exactly those lines dirty.
function freshLineCache(puzzle) {
  return {
    rowTotal: new Float64Array(puzzle.height).fill(-1),
    colTotal: new Float64Array(puzzle.width).fill(-1),
    rowDirty: new Uint8Array(puzzle.height).fill(1),
    colDirty: new Uint8Array(puzzle.width).fill(1),
  };
}

function copyLineCache(cache) {
  return {
    rowTotal: cache.rowTotal.slice(),
    colTotal: cache.colTotal.slice(),
    rowDirty: cache.rowDirty.slice(),
    colDirty: cache.colDirty.slice(),
  };
}

// The counting branch rule, except line totals come from a cache and only dirty
// lines are recounted; the full split analysis runs on the winning line
// alone.
function pickBranchCached(puzzle, grid, cache) {
  const { width, height, rows, cols } = puzzle;
  const line = new Int8Array(Math.max(width, height));
  let bestIsRow = true;
  let bestIndex = -1;
  let bestTotal = Infinity;
  for (let y = 0; y < height; y++) {
    let hasUnknown = false;
    for (let x = 0; x < width; x++) if (grid[y * width + x] === UNKNOWN) { hasUnknown = true; break; }
    if (!hasUnknown) continue;
    if (cache.rowDirty[y]) {
      for (let x = 0; x < width; x++) line[x] = grid[y * width + x];
      cache.rowTotal[y] = countLine(line.subarray(0, width), rows[y]);
      cache.rowDirty[y] = 0;
    }
    const t = cache.rowTotal[y];
    if (t >= 2 && t < bestTotal) {
      bestTotal = t;
      bestIsRow = true;
      bestIndex = y;
    }
  }
  for (let x = 0; x < width; x++) {
    let hasUnknown = false;
    for (let y = 0; y < height; y++) if (grid[y * width + x] === UNKNOWN) { hasUnknown = true; break; }
    if (!hasUnknown) continue;
    if (cache.colDirty[x]) {
      for (let y = 0; y < height; y++) line[y] = grid[y * width + x];
      cache.colTotal[x] = countLine(line.subarray(0, height), cols[x]);
      cache.colDirty[x] = 0;
    }
    const t = cache.colTotal[x];
    if (t >= 2 && t < bestTotal) {
      bestTotal = t;
      bestIsRow = false;
      bestIndex = x;
    }
  }
  if (bestIndex < 0) return null;
  const len = bestIsRow ? width : height;
  for (let k = 0; k < len; k++) line[k] = bestIsRow ? grid[bestIndex * width + k] : grid[k * width + bestIndex];
  const a = analyzeLine(line.subarray(0, len), bestIsRow ? rows[bestIndex] : cols[bestIndex]);
  if (a === null) return null;
  let cellPos = -1;
  let cellMin = -1;
  for (let k = 0; k < len; k++) {
    const idx = bestIsRow ? bestIndex * width + k : k * width + bestIndex;
    if (grid[idx] !== UNKNOWN) continue;
    const mn = Math.min(a.filledWays[k], a.emptyWays[k]);
    if (mn > cellMin) {
      cellMin = mn;
      cellPos = k;
    }
  }
  if (cellPos < 0) return null;
  return {
    cell: bestIsRow ? bestIndex * width + cellPos : cellPos * width + bestIndex,
    filledFirst: a.filledWays[cellPos] >= a.emptyWays[cellPos],
  };
}

// ---------------------------------------------------------------------------
// Search: propagate, then branch on a cell of the line with the fewest
// completions left, at the cell whose completions split most evenly, trying
// the majority value first. budget.nodes is spent one per branch node;
// running out returns null (treated by the caller like an unsolved puzzle,
// never a wrong answer: only fully assigned grids come back as solutions).
// ---------------------------------------------------------------------------

// The simple branching rule: an unknown cell of the line with the fewest
// unknowns left, filled first. Cheap and, on some puzzles, lucky.
function pickBranchCell(puzzle, grid) {
  const { width, height } = puzzle;
  let best = -1;
  let bestUnknowns = Infinity;
  for (let y = 0; y < height; y++) {
    let u = 0;
    let first = -1;
    for (let x = 0; x < width; x++) {
      if (grid[y * width + x] === UNKNOWN) {
        u++;
        if (first < 0) first = y * width + x;
      }
    }
    if (u > 0 && u < bestUnknowns) {
      bestUnknowns = u;
      best = first;
    }
  }
  for (let x = 0; x < width; x++) {
    let u = 0;
    let first = -1;
    for (let y = 0; y < height; y++) {
      if (grid[y * width + x] === UNKNOWN) {
        u++;
        if (first < 0) first = y * width + x;
      }
    }
    if (u > 0 && u < bestUnknowns) {
      bestUnknowns = u;
      best = first;
    }
  }
  return best < 0 ? null : { cell: best, filledFirst: true };
}

// Search over an already-propagated grid: branch on one cell, then let
// propagation cascade only from that cell's row and column (the parent
// grid was at a fixpoint, so no other line can gain forced cells). The
// fixpoint reached is the same as a full re-propagation; the tree is the
// same as the naive search's, at a fraction of the per-node cost.
function searchProp(puzzle, grid, unknown, budget, useCounting, cache) {
  if (unknown === 0) return grid;
  if (budget.nodes <= 0) return null;
  const { width } = puzzle;
  const branch = useCounting ? pickBranchCached(puzzle, grid, cache) : pickBranchCell(puzzle, grid);
  if (branch === null) return null;
  const order = branch.filledFirst ? [FILLED, EMPTY] : [EMPTY, FILLED];
  const by = Math.floor(branch.cell / width);
  const bx = branch.cell % width;
  for (const value of order) {
    if (budget.nodes <= 0) return null;
    budget.nodes--;
    const next = grid.slice();
    next[branch.cell] = value;
    const assigned = [];
    const res = propagateEx(puzzle, next, [by], [bx], assigned);
    if (res.state === 'contradiction') continue;
    if (res.state === 'solved') return next;
    let childCache = cache;
    if (useCounting) {
      childCache = copyLineCache(cache);
      childCache.rowDirty[by] = 1;
      childCache.colDirty[bx] = 1;
      for (const cellIdx of assigned) {
        childCache.rowDirty[Math.floor(cellIdx / width)] = 1;
        childCache.colDirty[cellIdx % width] = 1;
      }
    }
    const solved = searchProp(puzzle, next, res.unknown, budget, useCounting, childCache);
    if (solved !== null) return solved;
  }
  return null;
}

// Engine A: try the simple branching rule, then the counting one, each
// with its own node cap on a fresh grid. Returns the solution, or the
// first attempt's propagated partial grid as the fallback answer.
function solvePuzzle(puzzle, capsA) {
  let partial = null;
  for (const [useCounting, cap] of [
    [false, capsA.simple],
    [true, capsA.counting],
  ]) {
    if (cap <= 0) continue;
    const grid = new Int8Array(puzzle.width * puzzle.height);
    const root = propagateEx(puzzle, grid, null, null, null);
    if (root.state === 'contradiction') return { solved: null, grid };
    if (root.state === 'solved') return { solved: grid, grid };
    const budget = { nodes: cap };
    const cache = useCounting ? freshLineCache(puzzle) : null;
    const solved = searchProp(puzzle, grid, root.unknown, budget, useCounting, cache);
    if (solved !== null) return { solved, grid };
    if (partial === null) partial = grid;
  }
  if (partial === null) {
    partial = new Int8Array(puzzle.width * puzzle.height);
    propagate(puzzle, partial);
  }
  return { solved: null, grid: partial };
}

// ---------------------------------------------------------------------------
// Engine B: row-by-row construction. Rows are assigned top to bottom; each
// column is tracked by an exact automaton state for the assigned prefix,
// with a feasibility table (can this column still be completed in exactly
// k more cells?) and a completion-count table (for value ordering). Row
// strings are generated cell by cell, pruning any cell that kills its
// column. Failed column-state signatures at a row are memoised, and the
// search restarts with jittered value orders (fixed-seed LCG, so the run
// stays deterministic) when an attempt's node cap runs out.
// ---------------------------------------------------------------------------

function buildAutomaton(clue, maxLen) {
  const m = clue.length;
  const maxRun = m ? Math.max(...clue) : 0;
  const stride = maxRun + 2;
  const S = (m + 1) * stride;
  const trans = new Int32Array(S * 2).fill(-1);
  const accept = new Uint8Array(S);
  const id = (j, r) => j * stride + r;
  for (let j = 0; j <= m; j++) {
    for (let r = 0; r <= maxRun + 1; r++) {
      const st = id(j, r);
      if (r === 0) {
        trans[st * 2] = st;
        if (j < m) trans[st * 2 + 1] = id(j, 1);
        if (j === m) accept[st] = 1;
      } else {
        if (j >= m || r > clue[j]) continue;
        if (r < clue[j]) trans[st * 2 + 1] = id(j, r + 1);
        if (r === clue[j]) {
          trans[st * 2] = id(j + 1, 0);
          if (j === m - 1) accept[st] = 1;
        }
      }
    }
  }
  const feas = new Uint8Array(S * (maxLen + 1));
  const ways = new Float64Array(S * (maxLen + 1));
  for (let s = 0; s < S; s++) {
    feas[s * (maxLen + 1)] = accept[s];
    ways[s * (maxLen + 1)] = accept[s];
  }
  for (let k = 1; k <= maxLen; k++) {
    for (let s = 0; s < S; s++) {
      const t0 = trans[s * 2];
      const t1 = trans[s * 2 + 1];
      let f = 0;
      let w = 0;
      if (t0 >= 0) {
        f = f || feas[t0 * (maxLen + 1) + k - 1];
        w += ways[t0 * (maxLen + 1) + k - 1];
      }
      if (t1 >= 0) {
        f = f || feas[t1 * (maxLen + 1) + k - 1];
        w += ways[t1 * (maxLen + 1) + k - 1];
      }
      feas[s * (maxLen + 1) + k] = f ? 1 : 0;
      ways[s * (maxLen + 1) + k] = Math.min(w, 1e9);
    }
  }
  return { trans, accept, feas, ways, start: id(0, 0) };
}

function makeLcg(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

// Returns a 0/1 grid (1 = filled) or null. All budgets are node counts.
function solveRowWise(puzzle, nodeBudget, attemptCap) {
  const { width: W, height: H, rows, cols } = puzzle;
  const colAuto = cols.map((c) => buildAutomaton(c, H));
  const rowAuto = rows.map((c) => buildAutomaton(c, W));
  const grid = new Int8Array(W * H);
  const colState = new Int32Array(W);
  const failed = new Set();
  let nodes = nodeBudget;
  let attemptLeft = 0;
  let aborted = false;
  let rnd = makeLcg(1);

  function* genRow(y, x, rowSt) {
    if (x === W) {
      if (rowAuto[y].accept[rowSt] === 1) yield true;
      return;
    }
    const auto = rowAuto[y];
    const cellsLeft = W - x - 1;
    const rowsLeft = H - y - 1;
    const ca = colAuto[x];
    const cand = [];
    for (const v of [1, 0]) {
      const nrs = auto.trans[rowSt * 2 + v];
      if (nrs < 0) continue;
      const rw = auto.ways[nrs * (W + 1) + cellsLeft];
      if (rw === 0) continue;
      const ncs = ca.trans[colState[x] * 2 + v];
      if (ncs < 0) continue;
      const cw = ca.ways[ncs * (H + 1) + rowsLeft];
      if (cw === 0) continue;
      cand.push({ v, nrs, ncs, key: rw * cw * (1 + 2 * rnd()) });
    }
    cand.sort((a, b) => b.key - a.key);
    for (const { v, nrs, ncs } of cand) {
      if (nodes <= 0 || attemptLeft <= 0) {
        aborted = true;
        return;
      }
      nodes--;
      attemptLeft--;
      const prev = colState[x];
      colState[x] = ncs;
      grid[y * W + x] = v;
      yield* genRow(y, x + 1, nrs);
      colState[x] = prev;
    }
  }

  // No snapshot restores: genRow's own unwinding restores colState exactly.
  // Restoring from outside would desync the suspended generator frames.
  function solveFrom(y) {
    if (y === H) return true;
    const key = y + '|' + colState.join(',');
    if (failed.has(key)) return false;
    for (const _ of genRow(y, 0, rowAuto[y].start)) {
      if (solveFrom(y + 1)) return true;
      if (nodes <= 0 || attemptLeft <= 0) {
        aborted = true;
        return false;
      }
    }
    if (!aborted) failed.add(key);
    return false;
  }

  for (let attempt = 0; nodes > 0; attempt++) {
    rnd = makeLcg(0x2545f491 + Math.imul(attempt, 0x9e3779b9));
    attemptLeft = Math.min(attemptCap, nodes);
    aborted = false;
    for (let x = 0; x < W; x++) colState[x] = colAuto[x].start;
    if (solveFrom(0)) return grid;
    if (!aborted) break; // whole tree explored: no solution exists
  }
  return null;
}


// ---------------------------------------------------------------------------
// Engine BP: loopy belief propagation + confident-cell search.
//
// analyzeFast is the counting DP of analyzeLine with per-cell weights:
// completions of a line are weighted by the product of their cells'
// weights (wf for filled, we for empty), and the returned messages are,
// for each cell, the total weight of the line's completions with that
// cell filled / left empty, excluding the cell's own weight (the cavity
// message of the line factor). Block weights are direct products (the
// blocks are short at these densities); messages are clamped to a
// bounded ratio in runBPf, which keeps every weight inside Float64
// range without scaling tables.
// ---------------------------------------------------------------------------

// Fast weighted line analysis (no scaling; messages are clamped upstream so
// weights stay in [0.004, 2] and Float64 range suffices). blockW per
// (block, start) is computed once and shared by pref/suff/filled passes.
const analyzeScratch = new Map();
function analyzeFast(cells, clue, wf, we) {
  const n = cells.length, m = clue.length;
  const key = n + ':' + m;
  let sc = analyzeScratch.get(key);
  if (sc === undefined) {
    sc = {
      WF: new Float64Array(n), WE: new Float64Array(n),
      bw: new Float64Array(m * n),
      pref: new Float64Array((n + 1) * (m + 1)),
      suff: new Float64Array((n + 1) * (m + 1)),
      diff: new Float64Array(n + 1),
      msgF: new Float64Array(n), msgE: new Float64Array(n),
    };
    analyzeScratch.set(key, sc);
  }
  const { WF, WE, bw, pref, suff, diff, msgF, msgE } = sc;
  for (let i = 0; i < n; i++) {
    if (cells[i] === FILLED) { WF[i] = wf[i]; WE[i] = 0; }
    else if (cells[i] === EMPTY) { WF[i] = 0; WE[i] = we[i]; }
    else { WF[i] = wf[i]; WE[i] = we[i]; }
  }
  for (let j = 0; j < m; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= n; s++) {
      let p = 1;
      for (let k = s; k < s + len; k++) { p *= WF[k]; if (p === 0) break; }
      bw[j * n + s] = p;
    }
  }
  const W = m + 1;
  pref.fill(0);
  suff.fill(0);
  pref[0] = 1;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= m; j++) {
      let ways = 0;
      if (WE[i - 1] > 0) ways += pref[(i - 1) * W + j] * WE[i - 1];
      if (j > 0) {
        const s = i - clue[j - 1];
        if (s >= 0) {
          const b = bw[(j - 1) * n + s];
          if (b > 0) {
            if (s === 0) { if (j === 1) ways += b; }
            else if (WE[s - 1] > 0) ways += pref[(s - 1) * W + (j - 1)] * WE[s - 1] * b;
          }
        }
      }
      pref[i * W + j] = ways;
    }
  }
  suff[n * W + m] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m; j >= 0; j--) {
      let ways = 0;
      if (WE[i] > 0) ways += suff[(i + 1) * W + j] * WE[i];
      if (j < m) {
        const e = i + clue[j];
        if (e <= n) {
          const b = bw[j * n + i];
          if (b > 0) {
            if (e === n) { if (j === m - 1) ways += b; }
            else if (WE[e] > 0) ways += suff[(e + 1) * W + (j + 1)] * WE[e] * b;
          }
        }
      }
      suff[i * W + j] = ways;
    }
  }
  const total = pref[n * W + m];
  if (!(total > 0) || !Number.isFinite(total)) return null;
  diff.fill(0);
  for (let j = 0; j < m; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= n; s++) {
      const e = s + len;
      const b = bw[j * n + s];
      if (b <= 0) continue;
      const left = s === 0 ? (j === 0 ? 1 : 0) : WE[s - 1] > 0 ? pref[(s - 1) * W + j] * WE[s - 1] : 0;
      if (left <= 0) continue;
      const right = e === n ? (j === m - 1 ? 1 : 0) : WE[e] > 0 ? suff[(e + 1) * W + (j + 1)] * WE[e] : 0;
      if (right <= 0) continue;
      const w = left * right * b;
      diff[s] += w; diff[e] -= w;
    }
  }
  let acc = 0;
  for (let p = 0; p < n; p++) {
    acc += diff[p];
    msgF[p] = cells[p] === EMPTY ? 0 : wf[p] > 0 ? acc / wf[p] : 0;
    let ew = 0;
    for (let j = 0; j <= m; j++) ew += pref[p * W + j] * suff[(p + 1) * W + j];
    msgE[p] = cells[p] === FILLED ? 0 : ew;
  }
  return { total, msgF, msgE };
}

function runBPf(puzzle, cells, msgs, iters) {
  const { width: W, height: H, rows, cols } = puzzle;
  const { rMF, rME, cMF, cME } = msgs;
  const CLAMP = 0.002;
  const lineBuf = new Int8Array(Math.max(W, H));
  const wfB = new Float64Array(Math.max(W, H)), weB = new Float64Array(Math.max(W, H));
  const belief = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const f = rMF[i] * cMF[i], e = rME[i] * cME[i];
    belief[i] = f / (f + e);
  }
  for (let it = 0; it < iters; it++) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) { lineBuf[x] = cells[y * W + x]; wfB[x] = cMF[y * W + x]; weB[x] = cME[y * W + x]; }
      const a = analyzeFast(lineBuf.subarray(0, W), rows[y], wfB.subarray(0, W), weB.subarray(0, W));
      if (a === null) return null;
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        const nf = Math.sqrt(Math.max(a.msgF[x], 1e-300) * rMF[i]);
        const ne = Math.sqrt(Math.max(a.msgE[x], 1e-300) * rME[i]);
        let pf = nf / (nf + ne);
        if (!Number.isFinite(pf)) pf = 0.5;
        pf = Math.min(1 - CLAMP, Math.max(CLAMP, pf));
        rMF[i] = pf * 2; rME[i] = (1 - pf) * 2;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) { lineBuf[y] = cells[y * W + x]; wfB[y] = rMF[y * W + x]; weB[y] = rME[y * W + x]; }
      const a = analyzeFast(lineBuf.subarray(0, H), cols[x], wfB.subarray(0, H), weB.subarray(0, H));
      if (a === null) return null;
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        const mf = Math.sqrt(Math.max(a.msgF[y], 1e-300) * cMF[i]);
        const me = Math.sqrt(Math.max(a.msgE[y], 1e-300) * cME[i]);
        let pf = mf / (mf + me);
        if (!Number.isFinite(pf)) pf = 0.5;
        pf = Math.min(1 - CLAMP, Math.max(CLAMP, pf));
        cMF[i] = pf * 2; cME[i] = (1 - pf) * 2;
      }
    }
    let maxDelta = 0;
    for (let i = 0; i < W * H; i++) {
      const f = rMF[i] * cMF[i], e = rME[i] * cME[i];
      const b = f / (f + e);
      maxDelta = Math.max(maxDelta, Math.abs(b - belief[i]));
      belief[i] = b;
    }
    if (maxDelta < 0.005) break;
  }
  return belief;
}

function freshMsgs(n) {
  return { rMF: new Float64Array(n).fill(1), rME: new Float64Array(n).fill(1), cMF: new Float64Array(n).fill(1), cME: new Float64Array(n).fill(1) };
}
function copyMsgs(m) {
  return { rMF: m.rMF.slice(), rME: m.rME.slice(), cMF: m.cMF.slice(), cME: m.cME.slice() };
}

// BP-guided search: at each node, run BP on the current grid, branch on
// the unknown cell whose marginal is farthest from 1/2, and try its
// majority value first. budget.nodes is spent one per child tried.
function recBP(puzzle, grid, msgs, budget, isRoot) {
  if (budget.nodes <= 0) return null;
  const belief = runBPf(puzzle, grid, msgs, isRoot ? 30 : 6);
  if (belief === null) return null;
  let cell = -1;
  let bestConf = -1;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const c = Math.abs(belief[i] - 0.5);
    if (c > bestConf) {
      bestConf = c;
      cell = i;
    }
  }
  if (cell < 0) return grid;
  const first = belief[cell] >= 0.5 ? FILLED : EMPTY;
  const order = [first, first === FILLED ? EMPTY : FILLED];
  const W = puzzle.width;
  const by = (cell / W) | 0;
  const bx = cell % W;
  for (const value of order) {
    if (budget.nodes <= 0) return null;
    budget.nodes--;
    const next = grid.slice();
    next[cell] = value;
    const res = propagateEx(puzzle, next, [by], [bx], null);
    if (res.state === 'contradiction') continue;
    if (res.state === 'solved') return next;
    const solved = recBP(puzzle, next, copyMsgs(msgs), budget, false);
    if (solved !== null) return solved;
  }
  return null;
}

function solveBP(puzzle, nodeCap) {
  if (nodeCap <= 0) return null;
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const root = propagateEx(puzzle, grid, null, null, null);
  if (root.state === 'contradiction') return null;
  if (root.state === 'solved') return grid;
  const budget = { nodes: nodeCap };
  return recBP(puzzle, grid, freshMsgs(puzzle.width * puzzle.height), budget, true);
}

// ---------------------------------------------------------------------------
// Main: answer every instance. Placeholder (all-empty)
// answers go out first, then puzzles are solved smallest first and
// overwritten as each solution lands. Engine order per size tier:
// small puzzles go to engine A (instant there), then BP, then B;
// mid and large puzzles go to BP first (it is the only engine that
// cracks them), then A, then B (large puzzles skip B: it has never
// cracked one and its budget is worth more as BP nodes). All caps are
// node budgets, sized so the whole set's worst case stays bounded.
// ---------------------------------------------------------------------------

function capsFor(area) {
  if (area <= 1000) return { a: { simple: 8000, counting: 8000 }, bp: 200, b: 2000000, bAttempt: 150000, bpFirst: false };
  if (area <= 2500) return { a: { simple: 8000, counting: 1500 }, bp: 450, b: 300000, bAttempt: 150000, bpFirst: true };
  return { a: { simple: 300, counting: 200 }, bp: 800, b: 0, bAttempt: 0, bpFirst: true };
}

// ---------------------------------------------------------------------------
// Pass-2 engines (round 4): ICM line sweeps on the min-flip objective,
// core extraction + exact counting search, and line branching with
// k-best BP-ranked patterns. All deterministic: fixed seeds, fixed
// orders, work-counted budgets only.
// ---------------------------------------------------------------------------

const MCI = 1e9;

function analyzeMin2(bits, clue) {
  const n = bits.length, m = clue.length;
  const W = m + 1;
  const pref = new Float64Array((n + 1) * W).fill(MCI);
  const suff = new Float64Array((n + 1) * W).fill(MCI);
  // block cost: zeros inside [s, s+len)
  const zeroPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) zeroPref[i + 1] = zeroPref[i] + (bits[i] === 0 ? 1 : 0);
  const blockCost = (s, len) => zeroPref[s + len] - zeroPref[s];
  const cE = (i) => bits[i]; // cost of cell i being empty = flip if filled
  pref[0] = 0;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= m; j++) {
      let best = MCI;
      const pe = pref[(i - 1) * W + j];
      if (pe < MCI) best = Math.min(best, pe + cE(i - 1));
      if (j > 0) {
        const s = i - clue[j - 1];
        if (s >= 0) {
          const bc = blockCost(s, clue[j - 1]);
          if (s === 0) { if (j === 1) best = Math.min(best, bc); }
          else { const pp = pref[(s - 1) * W + (j - 1)]; if (pp < MCI) best = Math.min(best, pp + cE(s - 1) + bc); }
        }
      }
      pref[i * W + j] = best;
    }
  }
  suff[n * W + m] = 0;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m; j >= 0; j--) {
      let best = MCI;
      const se = suff[(i + 1) * W + j];
      if (se < MCI) best = Math.min(best, se + cE(i));
      if (j < m) {
        const e = i + clue[j];
        if (e <= n) {
          const bc = blockCost(i, clue[j]);
          if (e === n) { if (j === m - 1) best = Math.min(best, bc); }
          else { const ss = suff[(e + 1) * W + (j + 1)]; if (ss < MCI) best = Math.min(best, ss + cE(e) + bc); }
        }
      }
      suff[i * W + j] = best;
    }
  }
  const cost = pref[n * W + m];
  const costF = new Float64Array(n).fill(MCI);
  const costE = new Float64Array(n);
  // costF needs the MIN over covering placements, not the sum: recompute directly.
  for (let p = 0; p < n; p++) {
    let best = MCI;
    for (let j = 0; j < m; j++) {
      const len = clue[j];
      for (let s = Math.max(0, p - len + 1); s <= p && s + len <= n; s++) {
        const e = s + len;
        const bc = blockCost(s, len);
        let left;
        if (s === 0) left = j === 0 ? 0 : MCI;
        else { const pp = pref[(s - 1) * W + j]; left = pp >= MCI ? MCI : pp + cE(s - 1); }
        if (left >= MCI) continue;
        let right;
        if (e === n) right = j === m - 1 ? 0 : MCI;
        else { const ss = suff[(e + 1) * W + (j + 1)]; right = ss >= MCI ? MCI : ss + cE(e); }
        if (right >= MCI) continue;
        const w = left + bc + right;
        if (w < best) best = w;
      }
    }
    costF[p] = best;
    let be = MCI;
    for (let j = 0; j <= m; j++) {
      const a = pref[p * W + j], b = suff[(p + 1) * W + j];
      if (a < MCI && b < MCI) be = Math.min(be, a + b);
    }
    costE[p] = be >= MCI ? MCI : be + bits[p]; // + own flip cost if currently filled
  }
  return { cost, costF, costE };
}

function bestPattern(clue, w0, w1, n) {
  const m = clue.length;
  const Wd = m + 1;
  const pref = new Float64Array((n + 1) * Wd).fill(Infinity);
  const choice = new Int8Array((n + 1) * Wd);
  const bstart = new Int16Array((n + 1) * Wd);
  const w1pref = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) w1pref[i + 1] = w1pref[i] + w1[i];
  pref[0] = 0;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= m; j++) {
      let best = Infinity, ch = 0, bs = -1;
      const pe = pref[(i - 1) * Wd + j];
      if (pe < Infinity) { const c = pe + w0[i - 1]; if (c < best) { best = c; ch = 1; } }
      if (j > 0) {
        const len = clue[j - 1];
        const s = i - len;
        if (s >= 0) {
          const bw = w1pref[i] - w1pref[s];
          if (s === 0) { if (j === 1 && bw < best) { best = bw; ch = 2; bs = 0; } }
          else {
            const pp = pref[(s - 1) * Wd + (j - 1)];
            if (pp < Infinity) { const c = pp + w0[s - 1] + bw; if (c < best) { best = c; ch = 2; bs = s; } }
          }
        }
      }
      pref[i * Wd + j] = best; choice[i * Wd + j] = ch; bstart[i * Wd + j] = bs;
    }
  }
  if (!Number.isFinite(pref[n * Wd + m])) return null;
  const pat = new Int8Array(n);
  let i = n, j = m;
  while (i > 0) {
    const ch = choice[i * Wd + j];
    if (ch === 1) { pat[i - 1] = 0; i--; }
    else if (ch === 2) {
      const s = bstart[i * Wd + j];
      for (let k = s; k < i; k++) pat[k] = 1;
      if (s > 0) { pat[s - 1] = 0; i = s - 1; } else i = 0;
      j--;
    } else return null;
  }
  return pat;
}

// One ICM run from the BP argmax seed; returns its best state.
function icmRunV7(puzzle, ctx, maxSweeps, seed, plateauLimit) {
  const { width: W, height: H, rows, cols } = puzzle;
  const N = W * H;
  const { fixed, belief } = ctx;
  const rng = makeLcg(seed);
  const A = new Int8Array(N);
  for (let i = 0; i < N; i++) {
    if (ctx.grid0[i] === FILLED) A[i] = 1;
    else if (ctx.grid0[i] === EMPTY) A[i] = 0;
    else A[i] = belief[i] >= 0.5 ? 1 : 0;
  }
  const BIG = 1e7;
  const lineBits = new Int8Array(Math.max(W, H));
  let rowT = new Array(H), colT = new Array(W);
  let C = 0;
  const buildRow = (y) => { for (let x = 0; x < W; x++) lineBits[x] = A[y * W + x]; return analyzeMin2(lineBits.subarray(0, W), rows[y]); };
  const buildCol = (x) => { for (let y = 0; y < H; y++) lineBits[y] = A[y * W + x]; return analyzeMin2(lineBits.subarray(0, H), cols[x]); };
  const buildAll = () => {
    C = 0;
    for (let y = 0; y < H; y++) { rowT[y] = buildRow(y); C += rowT[y].cost; }
    for (let x = 0; x < W; x++) { colT[x] = buildCol(x); C += colT[x].cost; }
  };
  buildAll();
  let bestC = C, bestA = A.slice();
  let plateau = 0;
  const w0 = new Float64Array(Math.max(W, H)), w1 = new Float64Array(Math.max(W, H));
  const halfSweep = (isRowPass) => {
    const snapshot = A.slice();
    const lines = isRowPass ? H : W;
    for (let li = 0; li < lines; li++) {
      const len = isRowPass ? W : H;
      const clue = isRowPass ? rows[li] : cols[li];
      for (let k = 0; k < len; k++) {
        const idx = isRowPass ? li * W + k : k * W + li;
        const perp = isRowPass ? colT[k] : rowT[k];
        let a = perp.costE[li], b = perp.costF[li];
        if (a >= MCI) a = BIG; if (b >= MCI) b = BIG;
        if (fixed[idx]) { if (A[idx] === 1) { a = BIG; b = 0; } else { a = 0; b = BIG; } }
        w0[k] = a; w1[k] = b;
      }
      const pat = bestPattern(clue, w0, w1, len);
      if (pat === null) continue;
      for (let k = 0; k < len; k++) {
        const idx = isRowPass ? li * W + k : k * W + li;
        A[idx] = pat[k];
      }
    }
    const prevC = C;
    buildAll();
    if (C > prevC) { A.set(snapshot); buildAll(); return false; }
    return C < prevC;
  };
  let sweepsUsed = 0;
  for (let sweep = 1; sweep <= maxSweeps; sweep++) {
    sweepsUsed = sweep;
    if (C === 0) break;
    halfSweep(true); halfSweep(false);
    if (C < bestC) { bestC = C; bestA = A.slice(); plateau = 0; }
    else plateau++;
    if (plateau >= plateauLimit) {
      A.set(bestA);
      buildAll();
      const brokenRows = [], brokenCols = [];
      for (let y = 0; y < H; y++) if (rowT[y].cost > 0) brokenRows.push(y);
      for (let x = 0; x < W; x++) if (colT[x].cost > 0) brokenCols.push(x);
      const flips = 6 + ((rng() * 10) | 0);
      for (let f = 0; f < flips; f++) {
        if (rng() < 0.5 && brokenRows.length) {
          const y = brokenRows[(rng() * brokenRows.length) | 0];
          const x = (rng() * W) | 0;
          if (!fixed[y * W + x]) A[y * W + x] = 1 - A[y * W + x];
        } else if (brokenCols.length) {
          const x = brokenCols[(rng() * brokenCols.length) | 0];
          const y = (rng() * H) | 0;
          if (!fixed[y * W + x]) A[y * W + x] = 1 - A[y * W + x];
        }
      }
      buildAll();
      plateau = 0;
    }
  }
  A.set(bestA);
  buildAll();
  return { A: bestA, C: bestC, rowT, colT, sweepsUsed };
}


const NEG = -1e18;
// k-best patterns of a line by weight: w0[k]/w1[k] per position.
// Returns array of Int8Array patterns (0/1), best first.
function kBestPatterns(cells, clue, w0, w1, K) {
  const n = cells.length, m = clue.length;
  const Wd = m + 1;
  // lists[i][j] = array of {s: score, pi: prev i, pj: prev j, pk: prev entry idx, kind, bs}
  const lists = new Array((n + 1) * Wd);
  for (let i = 0; i < lists.length; i++) lists[i] = null;
  lists[0] = [{ s: 0, pi: -1, pj: -1, pk: -1, kind: 0, bs: -1 }];
  const w1pref = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) w1pref[i + 1] = w1pref[i] + w1[i];
  // empty-prefix feasibility: cell k can be empty if cells[k] !== FILLED (weight NEG handles)
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= m; j++) {
      const cand = [];
      const prevE = lists[(i - 1) * Wd + j];
      if (prevE !== null && w0[i - 1] > NEG / 2) {
        for (let t = 0; t < prevE.length; t++) cand.push({ s: prevE[t].s + w0[i - 1], pi: i - 1, pj: j, pk: t, kind: 1, bs: -1 });
      }
      if (j > 0) {
        const len = clue[j - 1];
        const s0 = i - len;
        if (s0 >= 0) {
          // block [s0, i): no EMPTY cells inside
          let okBlock = true;
          for (let k = s0; k < i; k++) if (cells[k] === EMPTY || w1[k] <= NEG / 2) { okBlock = false; break; }
          if (okBlock) {
            const bw = w1pref[i] - w1pref[s0];
            if (s0 === 0) {
              if (j === 1) {
                const prevB = lists[0];
                if (prevB !== null) for (let t = 0; t < prevB.length; t++) cand.push({ s: prevB[t].s + bw, pi: 0, pj: 0, pk: t, kind: 2, bs: 0 });
              }
            } else if (w0[s0 - 1] > NEG / 2) {
              const prevB = lists[(s0 - 1) * Wd + (j - 1)];
              if (prevB !== null) for (let t = 0; t < prevB.length; t++) cand.push({ s: prevB[t].s + w0[s0 - 1] + bw, pi: s0 - 1, pj: j - 1, pk: t, kind: 2, bs: s0 });
            }
          }
        }
      }
      if (cand.length > 0) {
        cand.sort((a, b) => b.s - a.s);
        lists[i * Wd + j] = cand.slice(0, K);
      }
    }
  }
  const fin = lists[n * Wd + m];
  if (fin === null) return [];
  const out = [];
  for (let t = 0; t < fin.length; t++) {
    const pat = new Int8Array(n);
    let i = n, j = m, pk = t;
    let guard = 0;
    while (i > 0 && guard++ < 10000) {
      const e = lists[i * Wd + j][pk];
      if (e.kind === 1) { pat[i - 1] = 0; i = e.pi; j = e.pj; pk = e.pk; }
      else if (e.kind === 2) {
        for (let k = e.bs; k < i; k++) pat[k] = 1;
        if (e.bs > 0) { pat[e.bs - 1] = 0; }
        i = e.pi; j = e.pj; pk = e.pk;
      } else break;
    }
    out.push(pat);
  }
  return out;
}

function solveLineBP(puzzle, nodeBudget, K, warmIters) {
  const stats = { maxDepth: 0, nodesUsed: 0 };
  const { width: W, height: H, rows, cols } = puzzle;
  const grid = new Int8Array(W * H);
  const root = propagateEx(puzzle, grid, null, null, null);
  if (root.state === 'contradiction') return null;
  if (root.state === 'solved') return grid;
  const budget = { nodes: nodeBudget };
  const lineBuf = new Int8Array(Math.max(W, H));

  function rec(g, msgs, depth) {
    if (budget.nodes <= 0) return null;
    const belief = runBPf(puzzle, g, msgs, depth === 0 ? 30 : warmIters);
    if (belief === null) return null;
    let bestIsRow = true, bestIndex = -1, bestScore = -Infinity;
    for (let y = 0; y < H; y++) {
      let s = 0, cnt = 0;
      for (let x = 0; x < W; x++) { const idx = y * W + x; if (g[idx] === UNKNOWN) { s += Math.abs(belief[idx] - 0.5); cnt++; } }
      if (cnt > 0) { const sc = s / cnt; if (sc > bestScore) { bestScore = sc; bestIsRow = true; bestIndex = y; } }
    }
    for (let x = 0; x < W; x++) {
      let s = 0, cnt = 0;
      for (let y = 0; y < H; y++) { const idx = y * W + x; if (g[idx] === UNKNOWN) { s += Math.abs(belief[idx] - 0.5); cnt++; } }
      if (cnt > 0) { const sc = s / cnt; if (sc > bestScore) { bestScore = sc; bestIsRow = false; bestIndex = x; } }
    }
    if (bestIndex < 0) return null;
    stats.maxDepth = Math.max(stats.maxDepth, depth);
    const len = bestIsRow ? W : H;
    const clue = bestIsRow ? rows[bestIndex] : cols[bestIndex];
    const cells = new Int8Array(len);
    const w0 = new Float64Array(len), w1 = new Float64Array(len);
    for (let k = 0; k < len; k++) {
      const idx = bestIsRow ? bestIndex * W + k : k * W + bestIndex;
      cells[k] = g[idx];
      const b = Math.min(0.998, Math.max(0.002, belief[idx]));
      w1[k] = Math.log(b); w0[k] = Math.log(1 - b);
      if (cells[k] === FILLED) w0[k] = NEG;
      if (cells[k] === EMPTY) w1[k] = NEG;
    }
    const pats = kBestPatterns(cells, clue, w0, w1, K);
    for (const pat of pats) {
      if (budget.nodes <= 0) return null;
      budget.nodes--;
      const next = g.slice();
      for (let k = 0; k < len; k++) {
        const idx = bestIsRow ? bestIndex * W + k : k * W + bestIndex;
        next[idx] = pat[k] === 1 ? FILLED : EMPTY;
      }
      const res = bestIsRow
        ? propagateEx(puzzle, next, [bestIndex], null, null)
        : propagateEx(puzzle, next, null, [bestIndex], null);
      if (res.state === 'contradiction') continue;
      if (res.state === 'solved') return next;
      const solved = rec(next, copyMsgs(msgs), depth + 1);
      if (solved !== null) return solved;
    }
    return null;
  }
  const sol = rec(grid, freshMsgs(W * H), 0);
  stats.nodesUsed = nodeBudget - budget.nodes;
  return { grid: sol, nodesUsed: stats.nodesUsed };
}


function verifyGrid(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const runsOf = (get, n) => { const r = []; let cur = 0; for (let i = 0; i < n; i++) { if (get(i) === FILLED) cur++; else if (cur) { r.push(cur); cur = 0; } } if (cur) r.push(cur); return r; };
  const eq = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!eq(runsOf((x) => grid[y * W + x], W), rows[y])) return false;
  for (let x = 0; x < W; x++) if (!eq(runsOf((y) => grid[y * W + x], H), cols[x])) return false;
  return true;
}

// Core extraction: free the cells of ICM's broken lines, fix everything
// else at the ICM state's values, and solve the residual exactly.
// Contradiction rounds expand the core by the 250 least BP-confident
// remaining cells. Total counting-DFS budget is shared across rounds.
function coreSolveV7(puzzle, ctx, st, dfsBudgetTotal) {
  const { width: W, height: H } = puzzle;
  const N = W * H;
  const inCore = new Uint8Array(N);
  let coreSize = 0;
  const addCell = (i) => { if (!inCore[i] && !ctx.fixed[i]) { inCore[i] = 1; coreSize++; } };
  for (let y = 0; y < H; y++) if (st.rowT[y].cost > 0) for (let x = 0; x < W; x++) addCell(y * W + x);
  for (let x = 0; x < W; x++) if (st.colT[x].cost > 0) for (let y = 0; y < H; y++) addCell(y * W + x);
  const cand = [];
  for (let i = 0; i < N; i++) if (!inCore[i] && !ctx.fixed[i]) cand.push(i);
  cand.sort((a, b) => Math.abs(ctx.belief[a] - 0.5) - Math.abs(ctx.belief[b] - 0.5));
  let candPtr = 0;
  let dfsLeft = dfsBudgetTotal;
  for (let round = 0; round < 4; round++) {
    const grid = new Int8Array(N);
    for (let i = 0; i < N; i++) grid[i] = inCore[i] ? UNKNOWN : (st.A[i] === 1 ? FILLED : EMPTY);
    const root = propagateEx(puzzle, grid, null, null, null);
    if (root.state === 'solved') return grid;
    if (root.state !== 'contradiction' && dfsLeft > 0) {
      const budget = { nodes: dfsLeft };
      const cache = freshLineCache(puzzle);
      const solved = searchProp(puzzle, grid, root.unknown, budget, true, cache);
      dfsLeft = budget.nodes;
      if (solved !== null) return solved;
      if (dfsLeft <= 0) return null; // budget spent proving/failing this core
    }
    let added = 0;
    while (candPtr < cand.length && added < 250) { addCell(cand[candPtr++]); added++; }
    if (added === 0) break;
  }
  return null;
}

// Pass 2 for one puzzle. U is the shared unit budget ({ left }); charges
// are padded work estimates, so real time stays below the nominal cap.
function pass2Solve(puzzle, U) {
  const { width: W, height: H } = puzzle;
  const N = W * H;
  const w = Math.max(1, Math.round((W * H) / 2000));
  if (U.left < 40) return null;
  const grid0 = new Int8Array(N);
  const root0 = propagateEx(puzzle, grid0, null, null, null);
  if (root0.state === 'solved') return grid0;
  if (root0.state === 'contradiction') return null;
  const fixed = new Uint8Array(N);
  for (let i = 0; i < N; i++) fixed[i] = grid0[i] !== UNKNOWN ? 1 : 0;
  const belief = runBPf(puzzle, grid0, freshMsgs(N), 30);
  U.left -= 10 * w;
  if (belief === null) return null;
  const ctx = { grid0, fixed, belief };
  // Stage 1: ICM sweeps.
  let st = null;
  const icmSweeps = Math.min(25, Math.floor(U.left / (2 * w)));
  if (icmSweeps >= 8) {
    st = icmRunV7(puzzle, ctx, icmSweeps, 777, 6);
    U.left -= (2 * st.sweepsUsed + 2) * w;
    if (st.C === 0) {
      const grid = new Int8Array(N);
      for (let i = 0; i < N; i++) grid[i] = st.A[i] === 1 ? FILLED : EMPTY;
      if (verifyGrid(puzzle, grid)) return grid;
    }
  }
  // Stage 2: line branching, moderate cap.
  const l1Cap = Math.min(200, Math.floor(U.left / w));
  if (l1Cap >= 40) {
    const r = solveLineBP(puzzle, l1Cap, 16, 4);
    U.left -= r.nodesUsed * w;
    if (r.grid !== null && verifyGrid(puzzle, r.grid)) return r.grid;
  }
  // Stage 3: core extraction on the ICM state.
  if (st !== null && U.left >= 15 * w) {
    U.left -= 15 * w;
    const solved = coreSolveV7(puzzle, ctx, st, 30000);
    if (solved !== null && verifyGrid(puzzle, solved)) return solved;
  }
  // Stage 4: line branching, large cap from whatever budget remains.
  const l2Cap = Math.min(800, Math.floor(U.left / w));
  if (l2Cap >= 80) {
    const r = solveLineBP(puzzle, l2Cap, 16, 4);
    U.left -= r.nodesUsed * w;
    if (r.grid !== null && verifyGrid(puzzle, r.grid)) return r.grid;
  }
  return null;
}

const ids = readdirSync(INPUT_DIR).sort();
const entries = [];
for (const id of ids) {
  const puzzle = readPuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  entries.push({ id, puzzle });
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  const blank = new Int8Array(puzzle.width * puzzle.height).fill(EMPTY);
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, blank));
}

entries.sort((a, b) => {
  const d = a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height;
  return d !== 0 ? d : a.id < b.id ? -1 : 1;
});

const unsolved = [];
for (const { id, puzzle } of entries) {
  const caps = capsFor(puzzle.width * puzzle.height);
  let solvedGrid = null;
  let partial = null;
  if (caps.bpFirst) {
    solvedGrid = solveBP(puzzle, caps.bp);
  }
  if (solvedGrid === null) {
    const { solved, grid } = solvePuzzle(puzzle, caps.a);
    solvedGrid = solved;
    partial = grid;
  }
  if (solvedGrid === null && !caps.bpFirst) {
    solvedGrid = solveBP(puzzle, caps.bp);
  }
  if (solvedGrid === null && caps.b > 0) {
    // Engine B speaks 0/1 (1 = filled); gridText only distinguishes FILLED.
    solvedGrid = solveRowWise(puzzle, caps.b, caps.bAttempt);
  }
  if (solvedGrid !== null) {
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, solvedGrid));
    continue;
  }
  unsolved.push({ id, puzzle });
  // Nothing cracked it: keep engine A's propagated partial grid
  // (unknowns as '.'), which is well-formed and worth no points.
  if (partial === null) {
    partial = new Int8Array(puzzle.width * puzzle.height);
    propagate(puzzle, partial);
  }
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, partial));
}

// ---------------------------------------------------------------------------
// Pass 2: puzzles pass 1 could not crack get the round-4 pipeline
// (ICM -> line branching -> core extraction -> line branching), under a
// shared padded-work budget so the whole set stays inside the time
// limit. A puzzle's file is only overwritten with a verified solution.
// ---------------------------------------------------------------------------
const pass2Budget = { left: 900 };
for (const { id, puzzle } of unsolved) {
  const solvedGrid = pass2Solve(puzzle, pass2Budget);
  if (solvedGrid !== null) {
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, solvedGrid));
  }
}
