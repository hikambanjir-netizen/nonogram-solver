// LineLogic — a nonogram solver for make.fun's nonogram-solver-01-run-20261202.
// One run answers a whole set: read /input/<id>/puzzle.txt, write
// /output/<id>/solution.txt ('#' filled, '.' empty, one line per row).
// Method: exact line solving by dynamic programming over block placements,
// propagated to a fixed point, then backtracking search that branches on the
// placements of the most constrained line. Backtracking is incremental: a
// trail records every cell set, so undo touches only the cells that changed
// and propagation re-solves only the lines they belong to. Deterministic:
// the search is budgeted by counted work only, never by the wall clock, so
// two runs write the same bytes. No network, no model calls, no files
// outside the repo.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

type Clues = number[][];

interface Puzzle {
  width: number;
  height: number;
  rows: Clues;
  cols: Clues;
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clueOf = (line: string | undefined): number[] => {
    const t = (line ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: Clues = [];
  for (let r = 0; r < height!; r++) rows.push(clueOf(lines[1 + r]));
  const cols: Clues = [];
  for (let c = 0; c < width!; c++) cols.push(clueOf(lines[1 + height! + c]));
  return { width: width!, height: height!, rows, cols };
}

const ENUM_LIMIT = 2048;

class Solver {
  width: number;
  height: number;
  rows: Clues;
  cols: Clues;
  grid: Int8Array;
  work: number;
  workLimit: number;
  nodes: number;
  // Trail of flat offsets set (UNKNOWN -> known), in order, for undo.
  trail: number[];
  rowDirty: Uint8Array;
  colDirty: Uint8Array;
  // Last computed placement count per line (Infinity = not yet solved).
  rowCount: Float64Array;
  colCount: Float64Array;
  // Precomputed flat offsets of each row / column.
  rowIdx: number[][];
  colIdx: number[][];
  // Reusable scratch, sized for the longest line.
  g: Uint8Array;
  s: Uint8Array;
  cnt: Float64Array;
  canEmpty: Uint8Array;
  canFill: Uint8Array;
  fillBlocked: Int32Array;
  beEmpty: Uint8Array;
  beFilled: Uint8Array;
  forced: Array<[number, number]>;
  maxK: number;
  maxLen: number;
  // Stats for the stderr summary.
  placeBranches: number;
  cellBranches: number;
  worstBranch: number;
  maxDepth: number;

  constructor(puzzle: Puzzle, workLimit: number) {
    this.width = puzzle.width;
    this.height = puzzle.height;
    this.rows = puzzle.rows;
    this.cols = puzzle.cols;
    this.grid = new Int8Array(puzzle.width * puzzle.height).fill(UNKNOWN);
    this.work = 0;
    this.workLimit = workLimit;
    this.nodes = 0;
    this.trail = [];
    this.rowDirty = new Uint8Array(puzzle.height).fill(1);
    this.colDirty = new Uint8Array(puzzle.width).fill(1);
    this.rowCount = new Float64Array(puzzle.height).fill(Infinity);
    this.colCount = new Float64Array(puzzle.width).fill(Infinity);
    this.rowIdx = [];
    for (let r = 0; r < puzzle.height; r++) {
      const idx: number[] = [];
      for (let c = 0; c < puzzle.width; c++) idx.push(r * puzzle.width + c);
      this.rowIdx.push(idx);
    }
    this.colIdx = [];
    for (let c = 0; c < puzzle.width; c++) {
      const idx: number[] = [];
      for (let r = 0; r < puzzle.height; r++) idx.push(r * puzzle.width + c);
      this.colIdx.push(idx);
    }
    this.maxLen = Math.max(puzzle.width, puzzle.height);
    this.maxK = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) this.maxK = Math.max(this.maxK, c.length);
    const size = (this.maxLen + 1) * (this.maxK + 1);
    this.g = new Uint8Array(size);
    this.s = new Uint8Array(size);
    this.cnt = new Float64Array(size);
    this.canEmpty = new Uint8Array(this.maxLen);
    this.canFill = new Uint8Array(this.maxLen);
    this.fillBlocked = new Int32Array(this.maxLen + 1);
    this.beEmpty = new Uint8Array(this.maxLen);
    this.beFilled = new Uint8Array(this.maxLen);
    this.forced = [];
    this.placeBranches = 0;
    this.cellBranches = 0;
    this.worstBranch = 0;
    this.maxDepth = 0;
  }

  setCell(off: number, v: number): void {
    this.grid[off] = v;
    this.trail.push(off);
    this.colDirty[off % this.width] = 1;
    this.rowDirty[Math.floor(off / this.width)] = 1;
  }

  // Set a cell forced by solving one of its lines: only the crossing line
  // can gain anything from it, so only that line is marked dirty. (The
  // line it came from is already solved to its fixed point for this grid.)
  applyForced(off: number, v: number, isRow: boolean): void {
    this.grid[off] = v;
    this.trail.push(off);
    if (isRow) this.colDirty[off % this.width] = 1;
    else this.rowDirty[Math.floor(off / this.width)] = 1;
  }

  undoTo(mark: number): void {
    for (let i = this.trail.length - 1; i >= mark; i--) {
      const off = this.trail[i]!;
      this.grid[off] = UNKNOWN;
      this.colDirty[off % this.width] = 1;
      this.rowDirty[Math.floor(off / this.width)] = 1;
    }
    this.trail.length = mark;
  }

  // Solve one line exactly. Returns -1 on contradiction, else 0/1 for
  // whether cells were forced. Appends newly forced [offset, value] pairs
  // to `forced` and the capped placement count to `placements`.
  solveLine(isRow: boolean, i: number, forced: Array<[number, number]>, out: { placements: number }): number {
    const n = isRow ? this.width : this.height;
    const clue = isRow ? this.rows[i]! : this.cols[i]!;
    const index = isRow ? this.rowIdx[i]! : this.colIdx[i]!;
    const k = clue.length;
    const w = this.maxK + 1;
    const g = this.g;
    const s = this.s;
    const cnt = this.cnt;
    const canEmpty = this.canEmpty;
    const canFill = this.canFill;
    const fillBlocked = this.fillBlocked;
    this.work += n * (k + 1);

    for (let p = 0; p < n; p++) {
      const v = this.grid[index[p]!];
      canEmpty[p] = v !== FILLED ? 1 : 0;
      canFill[p] = v !== EMPTY ? 1 : 0;
      fillBlocked[p + 1] = fillBlocked[p]! + (canFill[p] ? 0 : 1);
    }
    const blockFits = (start: number, len: number): boolean =>
      fillBlocked[start + len]! - fillBlocked[start]! === 0;

    // G[i][j]: first j blocks fit in cells [0, i).
    g.fill(0, 0, (n + 1) * w);
    g[0] = 1;
    for (let i2 = 1; i2 <= n; i2++) {
      g[i2 * w] = canEmpty[i2 - 1]! ? g[(i2 - 1) * w]! : 0;
    }
    for (let j = 1; j <= k; j++) {
      const b = clue[j - 1]!;
      for (let i2 = 1; i2 <= n; i2++) {
        let v = 0;
        if (canEmpty[i2 - 1]! && g[(i2 - 1) * w + j]) v = 1;
        if (!v && i2 >= b && blockFits(i2 - b, b)) {
          if (i2 - b === 0) {
            if (j === 1) v = 1;
          } else if (canEmpty[i2 - b - 1]! && g[(i2 - b - 1) * w + (j - 1)]) {
            v = 1;
          }
        }
        g[i2 * w + j] = v;
      }
    }
    if (!g[n * w + k]) return -1;

    // S[i][j]: blocks j..k-1 fit in cells [i, n).
    s.fill(0, 0, (n + 1) * w);
    s[n * w + k] = 1;
    for (let i2 = n - 1; i2 >= 0; i2--) {
      s[i2 * w + k] = canEmpty[i2]! ? s[(i2 + 1) * w + k]! : 0;
    }
    for (let j = k - 1; j >= 0; j--) {
      const b = clue[j]!;
      for (let i2 = n - 1; i2 >= 0; i2--) {
        let v = 0;
        if (canEmpty[i2]! && s[(i2 + 1) * w + j]) v = 1;
        if (!v && i2 + b <= n && blockFits(i2, b)) {
          if (i2 + b === n) {
            if (j === k - 1) v = 1;
          } else if (canEmpty[i2 + b]! && s[(i2 + b + 1) * w + (j + 1)]) {
            v = 1;
          }
        }
        s[i2 * w + j] = v;
      }
    }

    // Placement count, capped, for the branching heuristic.
    const CAP = 1e9;
    cnt.fill(0, 0, (n + 1) * w);
    cnt[0] = 1;
    for (let i2 = 1; i2 <= n; i2++) {
      cnt[i2 * w] = canEmpty[i2 - 1]! ? cnt[(i2 - 1) * w]! : 0;
    }
    for (let j = 1; j <= k; j++) {
      const b = clue[j - 1]!;
      for (let i2 = 1; i2 <= n; i2++) {
        let v = 0;
        if (canEmpty[i2 - 1]!) v += cnt[(i2 - 1) * w + j]!;
        if (i2 >= b && blockFits(i2 - b, b)) {
          if (i2 - b === 0) {
            if (j === 1) v += 1;
          } else if (canEmpty[i2 - b - 1]!) {
            v += cnt[(i2 - b - 1) * w + (j - 1)]!;
          }
        }
        cnt[i2 * w + j] = v > CAP ? CAP : v;
      }
    }
    out.placements = cnt[n * w + k]!;

    // Per-cell forced values.
    const beEmpty = this.beEmpty;
    const beFilled = this.beFilled;
    beEmpty.fill(0, 0, n);
    beFilled.fill(0, 0, n);
    for (let p = 0; p < n; p++) {
      for (let j = 0; j <= k; j++) {
        if (g[p * w + j] && s[(p + 1) * w + j]) {
          beEmpty[p] = 1;
          break;
        }
      }
    }
    for (let j = 0; j < k; j++) {
      const b = clue[j]!;
      for (let st = 0; st + b <= n; st++) {
        if (!blockFits(st, b)) continue;
        // The prefix (first j blocks) must fit strictly before the
        // separator cell st-1, so the separator is genuinely empty: using
        // G[st][j] here would let the last prefix block end on st-1 and
        // merge with this block, which is not a placement at all.
        if (st === 0) {
          if (j !== 0) continue;
        } else {
          if (!canEmpty[st - 1]) continue;
          if (!g[(st - 1) * w + j]) continue;
        }
        const after = st + b;
        const ok = after === n ? j === k - 1 : canEmpty[after]! && s[(after + 1) * w + (j + 1)]!;
        if (!ok) continue;
        for (let p = st; p < after; p++) beFilled[p] = 1;
      }
    }
    let changed = 0;
    for (let p = 0; p < n; p++) {
      const off = index[p]!;
      const cur = this.grid[off]!;
      if (!beEmpty[p] && !beFilled[p]) return -1;
      if (cur === UNKNOWN) {
        if (beFilled[p] && !beEmpty[p]) {
          forced.push([off, FILLED]);
          changed = 1;
        } else if (beEmpty[p] && !beFilled[p]) {
          forced.push([off, EMPTY]);
          changed = 1;
        }
      } else if (cur === FILLED && !beFilled[p]) {
        return -1;
      } else if (cur === EMPTY && !beEmpty[p]) {
        return -1;
      }
    }
    return changed;
  }

  // Propagate every dirty line to a fixed point. Returns 'solved' |
  // 'stuck' | 'contradiction'. Every line solved here leaves a current
  // placement count in rowCount / colCount.
  propagate(): string {
    const out = { placements: 0 };
    for (;;) {
      let anyDirty = false;
      for (let r = 0; r < this.height; r++) {
        if (!this.rowDirty[r]) continue;
        this.rowDirty[r] = 0;
        anyDirty = true;
        this.forced.length = 0;
        const rc = this.solveLine(true, r, this.forced, out);
        if (rc < 0) return 'contradiction';
        this.rowCount[r] = out.placements;
        for (const [off, v] of this.forced) {
          if (this.grid[off]! !== UNKNOWN) continue;
          this.applyForced(off, v, true);
        }
      }
      for (let c = 0; c < this.width; c++) {
        if (!this.colDirty[c]) continue;
        this.colDirty[c] = 0;
        anyDirty = true;
        this.forced.length = 0;
        const rc = this.solveLine(false, c, this.forced, out);
        if (rc < 0) return 'contradiction';
        this.colCount[c] = out.placements;
        for (const [off, v] of this.forced) {
          if (this.grid[off]! !== UNKNOWN) continue;
          this.applyForced(off, v, false);
        }
      }
      if (!anyDirty) break;
      let stillDirty = false;
      for (let r = 0; r < this.height; r++) if (this.rowDirty[r]) stillDirty = true;
      for (let c = 0; c < this.width; c++) if (this.colDirty[c]) stillDirty = true;
      if (!stillDirty) break;
    }
    for (let i = 0; i < this.grid.length; i++) {
      if (this.grid[i] === UNKNOWN) return 'stuck';
    }
    return 'solved';
  }

  // Enumerate every consistent placement of a line, in deterministic
  // left-to-right order. Each placement is a list of [offset, value]
  // assignments for the line's cells.
  enumeratePlacements(isRow: boolean, i: number, cap: number): Array<Array<[number, number]>> {
    const n = isRow ? this.width : this.height;
    const clue = isRow ? this.rows[i]! : this.cols[i]!;
    const index = isRow ? this.rowIdx[i]! : this.colIdx[i]!;
    const k = clue.length;
    const w = this.maxK + 1;
    const s = this.s;
    const canEmpty = this.canEmpty;
    const canFill = this.canFill;
    const fillBlocked = this.fillBlocked;
    for (let p = 0; p < n; p++) {
      const v = this.grid[index[p]!];
      canEmpty[p] = v !== FILLED ? 1 : 0;
      canFill[p] = v !== EMPTY ? 1 : 0;
      fillBlocked[p + 1] = fillBlocked[p]! + (canFill[p] ? 0 : 1);
    }
    const blockFits = (start: number, len: number): boolean =>
      fillBlocked[start + len]! - fillBlocked[start]! === 0;
    s.fill(0, 0, (n + 1) * w);
    s[n * w + k] = 1;
    for (let i2 = n - 1; i2 >= 0; i2--) s[i2 * w + k] = canEmpty[i2]! ? s[(i2 + 1) * w + k]! : 0;
    for (let j = k - 1; j >= 0; j--) {
      const b = clue[j]!;
      for (let i2 = n - 1; i2 >= 0; i2--) {
        let v = 0;
        if (canEmpty[i2]! && s[(i2 + 1) * w + j]) v = 1;
        if (!v && i2 + b <= n && blockFits(i2, b)) {
          if (i2 + b === n) {
            if (j === k - 1) v = 1;
          } else if (canEmpty[i2 + b]! && s[(i2 + b + 1) * w + (j + 1)]) {
            v = 1;
          }
        }
        s[i2 * w + j] = v;
      }
    }
    const results: Array<Array<[number, number]>> = [];
    const assign: Array<[number, number]> = [];
    const rec = (j: number, minStart: number): void => {
      if (results.length >= cap) return;
      if (j === k) {
        for (let p = minStart; p < n; p++) {
          if (!canEmpty[p]) return;
          assign.push([index[p]!, EMPTY]);
        }
        results.push(assign.slice());
        assign.length -= n - minStart;
        return;
      }
      const b = clue[j]!;
      let rest = 0;
      for (let t = j + 1; t < k; t++) rest += clue[t]! + 1;
      for (let st = minStart; st + b + rest <= n; st++) {
        if (!blockFits(st, b)) continue;
        if (st > 0 && !canEmpty[st - 1]) continue;
        const after = st + b;
        const suffixOk =
          after === n ? j === k - 1 : canEmpty[after]! && s[(after + 1) * w + (j + 1)]!;
        if (!suffixOk) continue;
        const mark = assign.length;
        for (let p = minStart; p < st; p++) assign.push([index[p]!, EMPTY]);
        for (let p = st; p < after; p++) assign.push([index[p]!, FILLED]);
        rec(j + 1, after + 1);
        assign.length = mark;
        if (results.length >= cap) return;
      }
    };
    rec(0, 0);
    this.work += results.length * n;
    // Order placements by the urgency of the lines they fill: a placement
    // that fills cells in lines still needing many fills is more likely
    // to be the right one. (Order only; every placement listed is a
    // consistent one.) Branching on a row, urgency runs over columns;
    // branching on a column, over rows.
    const lineUrgency = new Float64Array(isRow ? this.width : this.height);
    if (isRow) {
      for (let c = 0; c < this.width; c++) {
        let need = 0;
        for (const b of this.cols[c]!) need += b;
        let filled = 0;
        let unknown = 0;
        for (let r = 0; r < this.height; r++) {
          const v = this.grid[r * this.width + c]!;
          if (v === FILLED) filled++;
          else if (v === UNKNOWN) unknown++;
        }
        lineUrgency[c] = unknown > 0 ? (need - filled) / unknown : 0;
      }
    } else {
      for (let r = 0; r < this.height; r++) {
        let need = 0;
        for (const b of this.rows[r]!) need += b;
        let filled = 0;
        let unknown = 0;
        for (let c = 0; c < this.width; c++) {
          const v = this.grid[r * this.width + c]!;
          if (v === FILLED) filled++;
          else if (v === UNKNOWN) unknown++;
        }
        lineUrgency[r] = unknown > 0 ? (need - filled) / unknown : 0;
      }
    }
    const scoreOf = (placement: Array<[number, number]>): number => {
      let s = 0;
      for (const [off, v] of placement) {
        if (v === FILLED) {
          s += isRow ? lineUrgency[off % this.width]! : lineUrgency[Math.floor(off / this.width)]!;
        }
      }
      return s;
    };
    results.sort((a, b) => scoreOf(b) - scoreOf(a));
    return results;
  }

  // Probing: try every unknown cell both ways with line solving. A value
  // that contradicts is ruled out, so the other value is forced. Repeat
  // passes until one forces nothing. Stops early when a pass costs far
  // more work per forced cell than it is worth (a probe-resistant puzzle),
  // and never beyond its work cap. Deductions it makes are recorded on the
  // trail, so a caller that backtracks undoes them.
  // Before a full pass, probe a sample of the most constrained cells: a
  // puzzle whose tightest cells yield nothing is probe-resistant, and a
  // full pass over thousands of cells would burn the budget for nothing.
  probe(): string {
    const startWork = this.work;
    // The probe earns its keep on medium puzzles; on large ones it is
    // capped hard, because a full pass over thousands of cells burns the
    // budget for almost nothing (the kit's reference probe agrees).
    const cells = this.width * this.height;
    const probeCap = Math.min(
      this.workLimit - this.work,
      cells <= 2600 ? 100_000_000 : 2_000_000,
    );
    if (probeCap <= 0) return 'stuck';
    // Sample: the most constrained unknown cells, in two slices of 128.
    // A puzzle whose tightest cells yield nothing is probe-resistant, and
    // a full pass over thousands of cells would burn the budget for nothing.
    const ordered = this.probeOrder(Infinity);
    if (ordered.length === 0) return 'solved';
    for (let sample = 0; sample < 2; sample++) {
      const slice = ordered.slice(sample * 128, sample * 128 + 128);
      if (slice.length === 0) break;
      const forced = this.probeCells(slice, startWork, probeCap);
      if (forced === 'solved' || forced === 'contradiction') return forced;
      if (forced > 0) break;
      if (sample === 1) return 'stuck';
    }
    for (;;) {
      if (this.work - startWork > probeCap) return 'stuck';
      const cells = this.probeOrder(Infinity);
      if (cells.length === 0) return 'solved';
      const forcedThisPass = this.probeCells(cells, startWork, probeCap);
      if (forcedThisPass === 'solved' || forcedThisPass === 'contradiction') {
        return forcedThisPass;
      }
      if (forcedThisPass === 0) {
        return 'stuck';
      }
      // No per-cell cost cutoff: on a medium puzzle a slow pass can still
      // cascade (later passes forced more than early ones on practice
      // i005), and the probe cap bounds the total. The sample gate above
      // is what keeps probe-resistant puzzles cheap.
    }
  }

  probePassStart: number = 0;

  // The unknown cells, most constrained first (by the placement count of
  // their tightest line), up to `limit` of them.
  probeOrder(limit: number): number[] {
    const cells: number[] = [];
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) cells.push(i);
    const tightness = (off: number): number => {
      const r = Math.floor(off / this.width);
      const c = off % this.width;
      return Math.min(this.rowCount[r]!, this.colCount[c]!);
    };
    cells.sort((a, b) => tightness(a) - tightness(b));
    return cells.slice(0, limit);
  }

  // Probe a list of cells (both values each). Returns the number of cells
  // forced, or 'solved' / 'contradiction'. Stops early when the probe cap
  // is reached (returns the count so far as a number).
  probeCells(cells: number[], startWork: number, probeCap: number): number | string {
    this.probePassStart = this.work;
    let forced = 0;
    for (const off of cells) {
      if (this.grid[off] !== UNKNOWN) continue;
      if (this.work - startWork > probeCap) return forced;
      for (const v of [FILLED, EMPTY]) {
        const mark = this.trail.length;
        this.setCell(off, v);
        const state = this.propagate();
        if (state === 'contradiction') {
          this.undoTo(mark);
          const other = v === FILLED ? EMPTY : FILLED;
          this.setCell(off, other);
          const state2 = this.propagate();
          if (state2 === 'contradiction') return 'contradiction';
          if (state2 === 'solved') return 'solved';
          forced++;
          break;
        }
        if (state === 'solved') return 'solved';
        this.undoTo(mark);
      }
    }
    return forced;
  }

  // Backtracking search with propagation. Returns true when solved.
  search(depth: number): boolean {
    this.nodes++;
    if (depth > this.maxDepth) this.maxDepth = depth;
    if (this.work > this.workLimit) return false;
    const mark = this.trail.length;
    let state = this.propagate();
    if (state === 'solved') return true;
    if (state === 'contradiction' || this.work > this.workLimit) {
      this.undoTo(mark);
      return false;
    }
    // Probe once at the root: it collapses puzzles that line solving
    // leaves nearly finished, and is skipped quickly when it does not.
    if (depth === 0) {
      const ps = this.probe();
      if (ps === 'solved') return true;
      if (ps === 'contradiction') {
        this.undoTo(mark);
        return false;
      }
      state = this.propagate();
      if (state === 'solved') return true;
      if (state === 'contradiction' || this.work > this.workLimit) {
        this.undoTo(mark);
        return false;
      }
    }

    // Pick the line with the fewest consistent placements (> 1).
    let bestIsRow = true;
    let bestI = -1;
    let bestCount = Infinity;
    for (let r = 0; r < this.height; r++) {
      const c = this.rowCount[r]!;
      if (c > 1 && c < bestCount) {
        bestCount = c;
        bestIsRow = true;
        bestI = r;
      }
    }
    for (let c = 0; c < this.width; c++) {
      const n = this.colCount[c]!;
      if (n > 1 && n < bestCount) {
        bestCount = n;
        bestIsRow = false;
        bestI = c;
      }
    }
    if (bestI < 0) {
      this.undoTo(mark);
      return false;
    }
    if (bestCount > this.worstBranch) this.worstBranch = bestCount;

    // Branch on the placements of the most constrained line when few.
    if (bestCount <= ENUM_LIMIT) {
      this.placeBranches++;
      const placements = this.enumeratePlacements(bestIsRow, bestI, ENUM_LIMIT);
      for (const placement of placements) {
        const m2 = this.trail.length;
        let ok = true;
        for (const [off, v] of placement) {
          const cur = this.grid[off]!;
          if (cur !== UNKNOWN && cur !== v) {
            ok = false;
            break;
          }
          if (cur === UNKNOWN) this.setCell(off, v);
        }
        if (ok && this.search(depth + 1)) return true;
        this.undoTo(m2);
        if (this.work > this.workLimit) {
          this.undoTo(mark);
          return false;
        }
      }
      this.undoTo(mark);
      return false;
    }

    // Otherwise branch on one cell of that line: the first unknown cell,
    // filled first (planted density is >= 0.49).
    this.cellBranches++;
    const index = bestIsRow ? this.rowIdx[bestI]! : this.colIdx[bestI]!;
    const len = bestIsRow ? this.width : this.height;
    for (let p = 0; p < len; p++) {
      const off = index[p]!;
      if (this.grid[off] !== UNKNOWN) continue;
      for (const v of [FILLED, EMPTY]) {
        const m2 = this.trail.length;
        this.setCell(off, v);
        if (this.search(depth + 1)) return true;
        this.undoTo(m2);
        if (this.work > this.workLimit) {
          this.undoTo(mark);
          return false;
        }
      }
      this.undoTo(mark);
      return false;
    }
    this.undoTo(mark);
    return false;
  }

  solve(): boolean {
    return this.search(0);
  }
}

function gridToText(grid: Int8Array, width: number, height: number): string {
  const lines: string[] = [];
  for (let r = 0; r < height; r++) {
    let line = '';
    for (let c = 0; c < width; c++) {
      line += grid[r * width + c] === FILLED ? '#' : '.';
    }
    lines.push(line);
  }
  return lines.join('\n') + '\n';
}

function verify(grid: Int8Array, puzzle: Puzzle): boolean {
  const lineOk = (cells: number[], clue: number[]): boolean => {
    const runs: number[] = [];
    let run = 0;
    for (const v of cells) {
      if (v === FILLED) run++;
      else if (run > 0) {
        runs.push(run);
        run = 0;
      }
    }
    if (run > 0) runs.push(run);
    return runs.length === clue.length && runs.every((v, i) => v === clue[i]);
  };
  for (let r = 0; r < puzzle.height; r++) {
    const cells: number[] = [];
    for (let c = 0; c < puzzle.width; c++) cells.push(grid[r * puzzle.width + c]!);
    if (!lineOk(cells, puzzle.rows[r]!)) return false;
  }
  for (let c = 0; c < puzzle.width; c++) {
    const cells: number[] = [];
    for (let r = 0; r < puzzle.height; r++) cells.push(grid[r * puzzle.width + c]!);
    if (!lineOk(cells, puzzle.cols[c]!)) return false;
  }
  return true;
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budget for the whole set, in counted DP cell operations. The limit
// is shared by puzzle size: the small puzzles settle for almost nothing,
// the medium ones (40-50 a side) are where probing plus search can win,
// and the large ones (60-70) are a token attempt — they have never been
// solved by this solver or the kit's reference search, so they get little.
// A puzzle that spends less leaves more for the ones after it.
const TOTAL_WORK = 400_000_000;

// Per-puzzle work cap by size (cells = width * height).
function tierCap(puzzle: Puzzle): number {
  const cells = puzzle.width * puzzle.height;
  if (cells <= 1000) return 5_000_000;
  if (cells <= 2600) return 170_000_000;
  return 6_000_000;
}

function main(): void {
  const ids = readdirSync(INPUT).sort();
  let remaining = TOTAL_WORK;
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i]!;
    const text = readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8');
    const puzzle = parsePuzzle(text);
    const cap = Math.min(tierCap(puzzle), remaining);
    const solver = new Solver(puzzle, cap);
    const solved = solver.solve();
    const verified = solved && verify(solver.grid, puzzle);
    let unknowns = 0;
    for (let i2 = 0; i2 < solver.grid.length; i2++) if (solver.grid[i2] === UNKNOWN) unknowns++;
    remaining -= solver.work;
    if (remaining < 0) remaining = 0;
    mkdirSync(join(OUTPUT, id), { recursive: true });
    writeFileSync(join(OUTPUT, id, 'solution.txt'), gridToText(solver.grid, puzzle.width, puzzle.height));
    process.stderr.write(
      `${id}: ${verified ? 'solved' : solved ? 'solved-unverified!' : 'unsolved'} unknown=${unknowns} work=${solver.work} nodes=${solver.nodes} placeBranches=${solver.placeBranches} cellBranches=${solver.cellBranches} worstBranch=${solver.worstBranch} maxDepth=${solver.maxDepth}\n`,
    );
  }
}

main();
