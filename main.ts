import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

type Puzzle = {
  id: string;
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
  rowIds: number[];
  colIds: number[];
  cache: Map<string, LineResult>;
};

type LineResult = {
  cells: Int8Array;
  ways: number;
  filledWays: Float64Array;
};

type LineStats = {
  rowWays: Float64Array;
  colWays: Float64Array;
  rowFilled: Float64Array;
  colFilled: Float64Array;
  rowPatterns: string[];
  colPatterns: string[];
};

type SearchContext = {
  work: number;
  budget: number;
  limit: number;
  exhausted: boolean;
  bestRoot: Int8Array;
  bestRootCount: number;
  answer: Int8Array | null;
  guidance: Float64Array;
  lastBeliefWork: number;
  beliefRuns: number;
  rng: number;
  randomized: boolean;
  invertRoot: boolean;
};

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;
const MAX_LINE_CACHE = 50000;
const PATH_COUNT_CAP = 1e15;

function random(context: { rng: number }): number {
  let value = context.rng;
  value ^= value << 13;
  value ^= value >>> 17;
  value ^= value << 5;
  context.rng = value >>> 0;
  return context.rng / 0x100000000;
}

let forwardScratch = new Float64Array(0);
let backwardScratch = new Float64Array(0);
let emptyPrefixScratch = new Int32Array(0);
let canFillScratch = new Uint8Array(0);
let canEmptyScratch = new Uint8Array(0);
let fillDeltaScratch = new Float64Array(0);
let weightedForwardScratch = new Float64Array(0);
let weightedBackwardScratch = new Float64Array(0);
let weightedLogFillScratch = new Float64Array(0);
let weightedLogEmptyScratch = new Float64Array(0);
let weightedFillPrefixScratch = new Float64Array(0);
let weightedFillBlockedScratch = new Int32Array(0);
let weightedFilledScratch = new Float64Array(0);
let weightedEmptyScratch = new Float64Array(0);

function ensureLineScratch(stateCount: number, length: number): void {
  if (forwardScratch.length < stateCount) forwardScratch = new Float64Array(stateCount);
  if (backwardScratch.length < stateCount) backwardScratch = new Float64Array(stateCount);
  if (emptyPrefixScratch.length < length + 1) emptyPrefixScratch = new Int32Array(length + 1);
  if (canFillScratch.length < length) canFillScratch = new Uint8Array(length);
  if (canEmptyScratch.length < length) canEmptyScratch = new Uint8Array(length);
  if (fillDeltaScratch.length < length + 1) fillDeltaScratch = new Float64Array(length + 1);
  if (weightedForwardScratch.length < stateCount) weightedForwardScratch = new Float64Array(stateCount);
  if (weightedBackwardScratch.length < stateCount) weightedBackwardScratch = new Float64Array(stateCount);
  if (weightedLogFillScratch.length < length) weightedLogFillScratch = new Float64Array(length);
  if (weightedLogEmptyScratch.length < length) weightedLogEmptyScratch = new Float64Array(length);
  if (weightedFillPrefixScratch.length < length + 1) weightedFillPrefixScratch = new Float64Array(length + 1);
  if (weightedFillBlockedScratch.length < length + 1) weightedFillBlockedScratch = new Int32Array(length + 1);
  if (weightedFilledScratch.length < length) weightedFilledScratch = new Float64Array(length);
  if (weightedEmptyScratch.length < length) weightedEmptyScratch = new Float64Array(length);
}

function logAdd(a: number, b: number): number {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  const high = Math.max(a, b);
  return high + Math.log1p(Math.exp(Math.min(a, b) - high));
}

function weightedLineMessages(
  grid: Int8Array,
  offset: number,
  step: number,
  length: number,
  clue: number[],
  incoming: Float64Array,
  output: Float64Array,
): boolean {
  const blockCount = clue.length;
  const stride = length + 1;
  const stateCount = (blockCount + 1) * stride;
  ensureLineScratch(stateCount, length);
  const forward = weightedForwardScratch;
  const backward = weightedBackwardScratch;
  const logFill = weightedLogFillScratch;
  const logEmpty = weightedLogEmptyScratch;
  const fillPrefix = weightedFillPrefixScratch;
  const fillBlocked = weightedFillBlockedScratch;
  const filled = weightedFilledScratch;
  const empty = weightedEmptyScratch;
  const negativeInfinity = -Infinity;

  fillPrefix[0] = 0;
  fillBlocked[0] = 0;
  for (let i = 0, index = offset; i < length; i++, index += step) {
    const value = grid[index];
    if (value === FILLED) {
      logFill[i] = 0;
      logEmpty[i] = negativeInfinity;
    } else if (value === EMPTY) {
      logFill[i] = negativeInfinity;
      logEmpty[i] = 0;
    } else {
      const probability = Math.max(1e-8, Math.min(1 - 1e-8, incoming[index]));
      logFill[i] = Math.log(probability);
      logEmpty[i] = Math.log1p(-probability);
    }
    fillPrefix[i + 1] = fillPrefix[i] + (logFill[i] === negativeInfinity ? 0 : logFill[i]);
    fillBlocked[i + 1] = fillBlocked[i] + (logFill[i] === negativeInfinity ? 1 : 0);
  }

  forward.fill(negativeInfinity, 0, stateCount);
  backward.fill(negativeInfinity, 0, stateCount);
  filled.fill(negativeInfinity, 0, length);
  empty.fill(negativeInfinity, 0, length);
  const canPlace = (start: number, run: number): boolean =>
    start + run <= length && fillBlocked[start + run] === fillBlocked[start];
  const runWeight = (start: number, block: number): number => {
    const end = start + clue[block];
    let weight = fillPrefix[end] - fillPrefix[start];
    if (block + 1 < blockCount) weight += logEmpty[end];
    return weight;
  };

  forward[0] = 0;
  for (let position = 0; position <= length; position++) {
    for (let block = 0; block <= blockCount; block++) {
      const state = block * stride + position;
      const prefix = forward[state];
      if (prefix === negativeInfinity) continue;
      if (position < length && logEmpty[position] !== negativeInfinity) {
        const target = state + 1;
        forward[target] = logAdd(forward[target], prefix + logEmpty[position]);
      }
      if (block < blockCount && canPlace(position, clue[block])) {
        const end = position + clue[block];
        const next = end + (block + 1 < blockCount ? 1 : 0);
        if (next <= length) {
          const target = (block + 1) * stride + next;
          forward[target] = logAdd(forward[target], prefix + runWeight(position, block));
        }
      }
    }
  }

  const finalState = blockCount * stride + length;
  if (forward[finalState] === negativeInfinity) return false;
  backward[finalState] = 0;
  for (let position = length; position >= 0; position--) {
    for (let block = blockCount; block >= 0; block--) {
      const state = block * stride + position;
      if (state === finalState) continue;
      let suffix = negativeInfinity;
      if (position < length && logEmpty[position] !== negativeInfinity) {
        suffix = logEmpty[position] + backward[state + 1];
      }
      if (block < blockCount && canPlace(position, clue[block])) {
        const end = position + clue[block];
        const next = end + (block + 1 < blockCount ? 1 : 0);
        if (next <= length) {
          const throughRun = runWeight(position, block) + backward[(block + 1) * stride + next];
          suffix = logAdd(suffix, throughRun);
        }
      }
      backward[state] = suffix;
    }
  }

  for (let position = 0; position <= length; position++) {
    for (let block = 0; block <= blockCount; block++) {
      const state = block * stride + position;
      const prefix = forward[state];
      if (prefix === negativeInfinity) continue;
      if (position < length && logEmpty[position] !== negativeInfinity) {
        const path = prefix + logEmpty[position] + backward[state + 1];
        empty[position] = logAdd(empty[position], path);
      }
      if (block < blockCount && canPlace(position, clue[block])) {
        const end = position + clue[block];
        const next = end + (block + 1 < blockCount ? 1 : 0);
        if (next > length) continue;
        const path = prefix + runWeight(position, block) + backward[(block + 1) * stride + next];
        for (let cell = position; cell < end; cell++) filled[cell] = logAdd(filled[cell], path);
        if (next > end) empty[end] = logAdd(empty[end], path);
      }
    }
  }

  for (let i = 0, index = offset; i < length; i++, index += step) {
    if (grid[index] !== UNKNOWN) continue;
    const fillMessage = filled[i] - logFill[i];
    const emptyMessage = empty[i] - logEmpty[i];
    const difference = emptyMessage - fillMessage;
    let probability = difference > 40 ? 0 : difference < -40 ? 1 : 1 / (1 + Math.exp(difference));
    probability = Math.max(1e-8, Math.min(1 - 1e-8, probability));
    output[index] = probability;
  }
  return true;
}

function runBeliefPropagation(puzzle: Puzzle, grid: Int8Array, beliefs: Float64Array, sweeps: number): void {
  const { width, height } = puzzle;
  const rowMessages = new Float64Array(grid.length);
  const colMessages = new Float64Array(grid.length);
  rowMessages.fill(0.5);
  colMessages.fill(0.5);
  for (let sweep = 0; sweep < sweeps; sweep++) {
    let maxChange = 0;
    for (let y = 0; y < height; y++) {
      if (!weightedLineMessages(grid, y * width, 1, width, puzzle.rows[y], colMessages, beliefs)) continue;
      for (let x = 0; x < width; x++) {
        const index = y * width + x;
        if (grid[index] !== UNKNOWN) continue;
        const old = rowMessages[index];
        const next = old * 0.35 + beliefs[index] * 0.65;
        rowMessages[index] = next;
        maxChange = Math.max(maxChange, Math.abs(next - old));
      }
    }
    for (let x = 0; x < width; x++) {
      if (!weightedLineMessages(grid, x, width, height, puzzle.cols[x], rowMessages, beliefs)) continue;
      for (let y = 0; y < height; y++) {
        const index = y * width + x;
        if (grid[index] !== UNKNOWN) continue;
        const old = colMessages[index];
        const next = old * 0.35 + beliefs[index] * 0.65;
        colMessages[index] = next;
        maxChange = Math.max(maxChange, Math.abs(next - old));
      }
    }
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) {
        const row = Math.max(1e-8, Math.min(1 - 1e-8, rowMessages[i]));
        const col = Math.max(1e-8, Math.min(1 - 1e-8, colMessages[i]));
        beliefs[i] = (row * col) / (row * col + (1 - row) * (1 - col));
      } else beliefs[i] = grid[i];
    }
    if (maxChange < 1e-5) break;
  }
}

function parseClue(line: string): number[] {
  const text = line.trim();
  if (text === '' || text === '0') return [];
  return text.split(/\s+/).map(Number);
}

function readPuzzle(id: string, inputDir: string): Puzzle {
  const raw = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8').trim().split(/\r?\n/);
  const [width, height] = raw[0].trim().split(/\s+/).map(Number);
  const rows = raw.slice(1, 1 + height).map(parseClue);
  const cols = raw.slice(1 + height, 1 + height + width).map(parseClue);
  const rowIds = rows.map((_, i) => i);
  const colIds = cols.map((_, i) => height + i);
  return { id, width, height, rows, cols, rowIds, colIds, cache: new Map() };
}

function capCount(value: number): number {
  return value >= PATH_COUNT_CAP ? PATH_COUNT_CAP : value;
}

/* Solve one line by walking a DAG of (cell position, next clue) states.
   A path either leaves the next cell blank or places the next whole run.
   Forward and backward path counts identify every transition that belongs
   to at least one complete placement. */
function solveLine(line: Int8Array, clue: number[]): LineResult | null {
  const length = line.length;
  const blockCount = clue.length;
  const stride = length + 1;
  const stateCount = (blockCount + 1) * stride;
  ensureLineScratch(stateCount, length);
  const forward = forwardScratch;
  const backward = backwardScratch;
  const emptyPrefix = emptyPrefixScratch;
  const canFill = canFillScratch;
  const canEmpty = canEmptyScratch;
  const fillDelta = fillDeltaScratch;
  forward.fill(0, 0, stateCount);
  backward.fill(0, 0, stateCount);
  emptyPrefix.fill(0, 0, length + 1);
  canFill.fill(0, 0, length);
  canEmpty.fill(0, 0, length);
  fillDelta.fill(0, 0, length + 1);

  for (let i = 0; i < length; i++) {
    emptyPrefix[i + 1] = emptyPrefix[i] + (line[i] === EMPTY ? 1 : 0);
  }

  const canPlace = (start: number, run: number): boolean =>
    start + run <= length && emptyPrefix[start + run] === emptyPrefix[start];
  const nextAfterRun = (start: number, block: number): number => {
    const end = start + clue[block];
    if (block + 1 < blockCount) {
      if (end >= length || line[end] === FILLED) return -1;
      return end + 1;
    }
    return end;
  };

  forward[0] = 1;
  for (let position = 0; position <= length; position++) {
    for (let block = 0; block <= blockCount; block++) {
      const ways = forward[block * stride + position];
      if (ways === 0) continue;

      if (position < length && line[position] !== FILLED) {
        const target = block * stride + position + 1;
        forward[target] = capCount(forward[target] + ways);
      }

      if (block < blockCount && canPlace(position, clue[block])) {
        const next = nextAfterRun(position, block);
        if (next >= 0) {
          const target = (block + 1) * stride + next;
          forward[target] = capCount(forward[target] + ways);
        }
      }
    }
  }

  const finalState = blockCount * stride + length;
  const totalWays = forward[finalState];
  if (totalWays === 0) return null;

  backward[finalState] = 1;
  for (let position = length; position >= 0; position--) {
    for (let block = blockCount; block >= 0; block--) {
      const state = block * stride + position;
      if (state === finalState) continue;
      let ways = 0;

      if (position < length && line[position] !== FILLED) {
        ways += backward[state + 1];
      }

      if (block < blockCount && canPlace(position, clue[block])) {
        const next = nextAfterRun(position, block);
        if (next >= 0) ways += backward[(block + 1) * stride + next];
      }

      backward[state] = capCount(ways);
    }
  }

  for (let position = 0; position <= length; position++) {
    for (let block = 0; block <= blockCount; block++) {
      const state = block * stride + position;
      const prefixWays = forward[state];
      if (prefixWays === 0) continue;

      if (position < length && line[position] !== FILLED && backward[state + 1] > 0) {
        canEmpty[position] = 1;
      }

      if (block < blockCount && canPlace(position, clue[block])) {
        const next = nextAfterRun(position, block);
        if (next < 0) continue;
        const suffixWays = backward[(block + 1) * stride + next];
        if (suffixWays === 0) continue;

        const end = position + clue[block];
        for (let cell = position; cell < end; cell++) canFill[cell] = 1;
        const pathWays = capCount(prefixWays * suffixWays);
        fillDelta[position] += pathWays;
        fillDelta[end] -= pathWays;
        if (next > end) canEmpty[end] = 1;
      }
    }
  }

  const cells = new Int8Array(length);
  const filledWays = new Float64Array(length);
  let running = 0;
  for (let i = 0; i < length; i++) {
    running += fillDelta[i];
    filledWays[i] = Math.min(totalWays, Math.max(0, running));
    if (canFill[i] && canEmpty[i]) cells[i] = UNKNOWN;
    else if (canFill[i]) cells[i] = FILLED;
    else if (canEmpty[i]) cells[i] = EMPTY;
    else return null;
  }
  return { cells, ways: totalWays, filledWays };
}

function makeStats(puzzle: Puzzle): LineStats {
  return {
    rowWays: new Float64Array(puzzle.height),
    colWays: new Float64Array(puzzle.width),
    rowFilled: new Float64Array(puzzle.width * puzzle.height),
    colFilled: new Float64Array(puzzle.width * puzzle.height),
    rowPatterns: new Array(puzzle.height).fill(''),
    colPatterns: new Array(puzzle.width).fill(''),
  };
}

function patternFromLine(line: Int8Array): string {
  let pattern = '';
  for (let i = 0; i < line.length; i++) {
    pattern += line[i] === UNKNOWN ? '?' : line[i] === FILLED ? '#' : '.';
  }
  return pattern;
}

function patternFromGrid(grid: Int8Array, offset: number, step: number, length: number): string {
  let pattern = '';
  for (let i = 0, index = offset; i < length; i++, index += step) {
    pattern += grid[index] === UNKNOWN ? '?' : grid[index] === FILLED ? '#' : '.';
  }
  return pattern;
}

function getLineResult(
  puzzle: Puzzle,
  lineId: number,
  line: Int8Array,
  clue: number[],
  pattern: string,
): LineResult | null {
  const key = `${lineId}:${pattern}`;
  const cached = puzzle.cache.get(key);
  if (cached !== undefined) return cached;

  const result = solveLine(line, clue);
  if (puzzle.cache.size >= MAX_LINE_CACHE) {
    const oldest = puzzle.cache.keys().next().value;
    if (oldest !== undefined) puzzle.cache.delete(oldest);
  }
  puzzle.cache.set(key, result as LineResult);
  return result;
}

type PropagationStatus = 'stuck' | 'solved' | 'contradiction' | 'budget';

function propagate(
  puzzle: Puzzle,
  grid: Int8Array,
  stats: LineStats,
  context: SearchContext,
  seedCells: number[] | null,
): PropagationStatus {
  const { width, height } = puzzle;
  const dirtyRows = new Uint8Array(height);
  const dirtyCols = new Uint8Array(width);
  if (seedCells === null) {
    dirtyRows.fill(1);
    dirtyCols.fill(1);
  } else {
    for (const cell of seedCells) {
      dirtyRows[Math.floor(cell / width)] = 1;
      dirtyCols[cell % width] = 1;
    }
  }

  const rowLine = new Int8Array(width);
  const colLine = new Int8Array(height);
  let changed = true;
  while (changed) {
    changed = false;
    for (let y = 0; y < height; y++) {
      if (dirtyRows[y] === 0) continue;
      dirtyRows[y] = 0;
      for (let x = 0; x < width; x++) rowLine[x] = grid[y * width + x];
      if (context.work >= context.limit) return 'budget';
      context.work++;
      const pattern = patternFromLine(rowLine);
      const result = getLineResult(puzzle, puzzle.rowIds[y], rowLine, puzzle.rows[y], pattern);
      if (result === null) return 'contradiction';
      stats.rowWays[y] = result.ways;
      stats.rowPatterns[y] = pattern;
      for (let x = 0; x < width; x++) {
        const index = y * width + x;
        stats.rowFilled[index] = result.filledWays[x];
        if (grid[index] === UNKNOWN && result.cells[x] !== UNKNOWN) {
          grid[index] = result.cells[x];
          dirtyCols[x] = 1;
          changed = true;
        }
      }
    }

    for (let x = 0; x < width; x++) {
      if (dirtyCols[x] === 0) continue;
      dirtyCols[x] = 0;
      for (let y = 0; y < height; y++) colLine[y] = grid[y * width + x];
      if (context.work >= context.limit) return 'budget';
      context.work++;
      const pattern = patternFromLine(colLine);
      const result = getLineResult(puzzle, puzzle.colIds[x], colLine, puzzle.cols[x], pattern);
      if (result === null) return 'contradiction';
      stats.colWays[x] = result.ways;
      stats.colPatterns[x] = pattern;
      for (let y = 0; y < height; y++) {
        const index = y * width + x;
        stats.colFilled[index] = result.filledWays[y];
        if (grid[index] === UNKNOWN && result.cells[y] !== UNKNOWN) {
          grid[index] = result.cells[y];
          dirtyRows[y] = 1;
          changed = true;
        }
      }
    }
  }

  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

type RefreshStatus = 'ok' | 'contradiction' | 'budget';

function refreshStaleStats(
  puzzle: Puzzle,
  grid: Int8Array,
  stats: LineStats,
  context: SearchContext,
): RefreshStatus {
  const { width, height } = puzzle;
  const rowLine = new Int8Array(width);
  const colLine = new Int8Array(height);

  for (let y = 0; y < height; y++) {
    const offset = y * width;
    const pattern = patternFromGrid(grid, offset, 1, width);
    if (pattern === stats.rowPatterns[y]) continue;
    for (let x = 0; x < width; x++) rowLine[x] = grid[offset + x];
    if (context.work >= context.limit) return 'budget';
    context.work++;
    const result = getLineResult(puzzle, puzzle.rowIds[y], rowLine, puzzle.rows[y], pattern);
    if (result === null) return 'contradiction';
    stats.rowWays[y] = result.ways;
    stats.rowPatterns[y] = pattern;
    for (let x = 0; x < width; x++) stats.rowFilled[offset + x] = result.filledWays[x];
  }

  for (let x = 0; x < width; x++) {
    const pattern = patternFromGrid(grid, x, width, height);
    if (pattern === stats.colPatterns[x]) continue;
    for (let y = 0; y < height; y++) colLine[y] = grid[y * width + x];
    if (context.work >= context.limit) return 'budget';
    context.work++;
    const result = getLineResult(puzzle, puzzle.colIds[x], colLine, puzzle.cols[x], pattern);
    if (result === null) return 'contradiction';
    stats.colWays[x] = result.ways;
    stats.colPatterns[x] = pattern;
    for (let y = 0; y < height; y++) stats.colFilled[y * width + x] = result.filledWays[y];
  }
  return 'ok';
}

type Candidate = { cell: number; score: number; balance: number };

const PROBE_BATCH_SIZE = 8;

function cellProbability(filled: number, ways: number): number {
  if (ways <= 0) return 0.5;
  return Math.max(0, Math.min(1, filled / ways));
}

function orderedProbeCells(
  puzzle: Puzzle,
  grid: Int8Array,
  stats: LineStats,
  attempted: Uint8Array | null,
): Candidate[] {
  const candidates: Candidate[] = [];
  const { width, height } = puzzle;
  let minimumWays = Infinity;

  for (let y = 0; y < height; y++) {
    let hasUnknown = false;
    for (let x = 0; x < width; x++) {
      if (grid[y * width + x] === UNKNOWN) {
        hasUnknown = true;
        break;
      }
    }
    if (hasUnknown) minimumWays = Math.min(minimumWays, stats.rowWays[y] || 1);
  }
  for (let x = 0; x < width; x++) {
    let hasUnknown = false;
    for (let y = 0; y < height; y++) {
      if (grid[y * width + x] === UNKNOWN) {
        hasUnknown = true;
        break;
      }
    }
    if (hasUnknown) minimumWays = Math.min(minimumWays, stats.colWays[x] || 1);
  }
  const lineLimit = minimumWays * 4;

  for (let cell = 0; cell < grid.length; cell++) {
    if (grid[cell] !== UNKNOWN || (attempted !== null && attempted[cell] !== 0)) continue;
    const y = Math.floor(cell / width);
    const x = cell % width;
    const rowWays = stats.rowWays[y] || 1;
    const colWays = stats.colWays[x] || 1;
    if (rowWays > lineLimit && colWays > lineLimit) continue;
    const rowProbability = cellProbability(stats.rowFilled[cell], stats.rowWays[y]);
    const colProbability = cellProbability(stats.colFilled[cell], stats.colWays[x]);
    const score = Math.log(rowWays) + Math.log(colWays);
    const balance = Math.abs(rowProbability - 0.5) + Math.abs(colProbability - 0.5);
    const candidate = { cell, score, balance };
    let insertAt = candidates.length;
    while (insertAt > 0) {
      const previous = candidates[insertAt - 1];
      if (previous.score < score || (previous.score === score && previous.balance <= balance)) break;
      insertAt--;
    }
    if (insertAt >= PROBE_BATCH_SIZE) continue;
    candidates.splice(insertAt, 0, candidate);
    if (candidates.length > PROBE_BATCH_SIZE) candidates.pop();
  }
  return candidates;
}

function countKnown(grid: Int8Array): number {
  let count = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] !== UNKNOWN) count++;
  return count;
}

function rememberRoot(context: SearchContext, grid: Int8Array): void {
  const known = countKnown(grid);
  if (known > context.bestRootCount) {
    context.bestRoot = grid.slice();
    context.bestRootCount = known;
  }
}

function visit(
  puzzle: Puzzle,
  grid: Int8Array,
  parentStats: LineStats,
  context: SearchContext,
  depth: number,
  changedCells: number[] | null,
): boolean {
  if (context.exhausted || context.answer !== null) return false;
  const stats = parentStats;
  const status = propagate(puzzle, grid, stats, context, changedCells);
  if (status === 'budget') {
    context.exhausted = true;
    return false;
  }
  if (status === 'contradiction') return false;
  if (depth === 0) rememberRoot(context, grid);
  if (status === 'solved') {
    context.answer = grid.slice();
    return true;
  }
  const refreshed = refreshStaleStats(puzzle, grid, stats, context);
  if (refreshed === 'budget') {
    context.exhausted = true;
    return false;
  }
  if (refreshed === 'contradiction') return false;
  if ((depth === 0 && context.beliefRuns === 0) ||
      (context.beliefRuns < 16 && context.work - context.lastBeliefWork >= 20000)) {
    runBeliefPropagation(puzzle, grid, context.guidance, 12);
    context.lastBeliefWork = context.work;
    context.beliefRuns++;
    if (process.env.SOLVER_DEBUG === '1') {
      let strongest = 0;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN) strongest = Math.max(strongest, Math.abs(context.guidance[i] - 0.5));
      }
      console.error(`${puzzle.id} belief certainty=${strongest.toFixed(4)}`);
    }
  }

  const { width, height } = puzzle;
  let selectedCell = -1;
  let selectedWays = Infinity;
  let selectedUnknowns = Infinity;
  let selectedLine = -1;
  let selectedIsRow = true;

  for (let y = 0; y < height; y++) {
    let unknowns = 0;
    for (let x = 0; x < width; x++) if (grid[y * width + x] === UNKNOWN) unknowns++;
    if (unknowns === 0) continue;
    const ways = stats.rowWays[y] || 1;
    if (ways < selectedWays || (ways === selectedWays && unknowns < selectedUnknowns) ||
        (context.randomized && ways === selectedWays && unknowns === selectedUnknowns && random(context) < 0.08)) {
      selectedWays = ways;
      selectedUnknowns = unknowns;
      selectedLine = y;
      selectedIsRow = true;
    }
  }
  for (let x = 0; x < width; x++) {
    let unknowns = 0;
    for (let y = 0; y < height; y++) if (grid[y * width + x] === UNKNOWN) unknowns++;
    if (unknowns === 0) continue;
    const ways = stats.colWays[x] || 1;
    if (ways < selectedWays || (ways === selectedWays && unknowns < selectedUnknowns) ||
        (context.randomized && ways === selectedWays && unknowns === selectedUnknowns && random(context) < 0.08)) {
      selectedWays = ways;
      selectedUnknowns = unknowns;
      selectedLine = x;
      selectedIsRow = false;
    }
  }

  let bestBalance = Infinity;
  let bestCrossWays = Infinity;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const y = Math.floor(i / width);
    const x = i % width;
    if ((selectedIsRow && y !== selectedLine) || (!selectedIsRow && x !== selectedLine)) continue;
    const probability = context.beliefRuns > 0
      ? context.guidance[i]
      : cellProbability(selectedIsRow ? stats.rowFilled[i] : stats.colFilled[i],
        selectedIsRow ? stats.rowWays[y] : stats.colWays[x]);
    const balance = Math.abs(probability - 0.5);
    const crossWays = selectedIsRow ? stats.colWays[x] : stats.rowWays[y];
    if (balance < bestBalance || (balance === bestBalance && crossWays < bestCrossWays) ||
        (context.randomized && balance === bestBalance && crossWays === bestCrossWays && random(context) < 0.15)) {
      bestBalance = balance;
      bestCrossWays = crossWays;
      selectedCell = i;
    }
  }
  if (selectedCell < 0) return false;

  let guidedCell = -1;
  let strongestBelief = 0.08;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const certainty = Math.abs(context.guidance[i] - 0.5);
    if (certainty > strongestBelief) {
      strongestBelief = certainty;
      guidedCell = i;
    }
  }
  if (guidedCell >= 0) selectedCell = guidedCell;

  const y = Math.floor(selectedCell / width);
  const x = selectedCell % width;
  const probability = guidedCell === selectedCell
    ? context.guidance[selectedCell]
    : (cellProbability(stats.rowFilled[selectedCell], stats.rowWays[y]) +
      cellProbability(stats.colFilled[selectedCell], stats.colWays[x])) / 2;
  let firstValue = probability >= 0.5 ? FILLED : EMPTY;
  if (depth === 0 && context.invertRoot) firstValue = firstValue === FILLED ? EMPTY : FILLED;
  else if (context.randomized && random(context) < 0.3) firstValue = firstValue === FILLED ? EMPTY : FILLED;
  for (const value of [firstValue, firstValue === FILLED ? EMPTY : FILLED]) {
    const child = grid.slice();
    child[selectedCell] = value;
    if (visit(puzzle, child, stats, context, depth + 1, [selectedCell])) return true;
    if (context.exhausted || context.answer !== null) return context.answer !== null;
  }
  return false;
}

let placementCostScratch = new Float64Array(0);
let placementPrefixScratch = new Float64Array(0);
let placementBlockedScratch = new Int32Array(0);

/* Closest legal placement under arbitrary additive cell costs. Unlike DFS,
   this optimization considers every placement of a whole line in one pass. */
function placeLine(
  costs: Float64Array,
  fixed: Int8Array,
  output: Int8Array,
  offset: number,
  step: number,
  length: number,
  clue: number[],
): number {
  const stride = length + 1;
  const states = (clue.length + 1) * stride;
  if (placementCostScratch.length < states) placementCostScratch = new Float64Array(states);
  if (placementPrefixScratch.length < stride) placementPrefixScratch = new Float64Array(stride);
  if (placementBlockedScratch.length < stride) placementBlockedScratch = new Int32Array(stride);
  const dp = placementCostScratch;
  const prefix = placementPrefixScratch;
  const blocked = placementBlockedScratch;
  prefix[0] = 0;
  blocked[0] = 0;
  for (let p = 0, i = offset; p < length; p++, i += step) {
    prefix[p + 1] = prefix[p] + costs[i];
    blocked[p + 1] = blocked[p] + (fixed[i] === EMPTY ? 1 : 0);
  }
  dp.fill(Infinity, 0, states);
  const last = clue.length * stride;
  dp[last + length] = 0;
  for (let p = length - 1; p >= 0; p--) {
    dp[last + p] = fixed[offset + p * step] === FILLED ? Infinity : dp[last + p + 1];
  }
  let required = 0;
  for (let block = clue.length - 1; block >= 0; block--) {
    const run = clue[block];
    const separator = block + 1 < clue.length ? 1 : 0;
    required += run + separator;
    const base = block * stride;
    const nextBase = base + stride;
    for (let p = length - required; p >= 0; p--) {
      let best = fixed[offset + p * step] === FILLED ? Infinity : dp[base + p + 1];
      const end = p + run;
      if (blocked[end] === blocked[p] &&
          (separator === 0 || fixed[offset + end * step] !== FILLED)) {
        const placed = prefix[end] - prefix[p] + dp[nextBase + end + separator];
        if (placed < best) best = placed;
      }
      dp[base + p] = best;
    }
  }
  if (!Number.isFinite(dp[0])) throw new Error('No placement satisfies the proven cells');
  let p = 0;
  for (let block = 0; block < clue.length; block++) {
    const run = clue[block];
    const separator = block + 1 < clue.length ? 1 : 0;
    const base = block * stride;
    while (p < length) {
      const end = p + run;
      const placed = end <= length && blocked[end] === blocked[p] &&
        (separator === 0 || (end < length && fixed[offset + end * step] !== FILLED))
        ? prefix[end] - prefix[p] + dp[base + stride + end + separator] : Infinity;
      if (placed <= dp[base + p] + 1e-9) {
        for (; p < end; p++) output[offset + p * step] = FILLED;
        if (separator) output[offset + p++ * step] = EMPTY;
        break;
      }
      output[offset + p++ * step] = EMPTY;
    }
  }
  for (; p < length; p++) output[offset + p * step] = EMPTY;
  return dp[0];
}

/* Relaxed alternating projections keep a real-valued memory of disagreements.
   Reflecting before the column projection lets whole runs move together and
   escapes the fixed points of ordinary greedy row/column coordinate descent.
   Each sweep performs exactly height + width bounded line optimizations. */
function placementSearch(puzzle: Puzzle, fixed: Int8Array, seed: number, sweeps: number): Int8Array {
  const { width, height } = puzzle;
  const state = { rng: seed || 1 };
  const values = new Float64Array(fixed.length);
  const costs = new Float64Array(fixed.length);
  const rows = new Int8Array(fixed.length);
  const cols = new Int8Array(fixed.length);
  let best = fixed.slice();
  let bestError = Infinity;
  values.fill(0.5);
  runBeliefPropagation(puzzle, fixed, values, 60);
  for (let i = 0; i < values.length; i++) values[i] += (random(state) - 0.5) * 0.02;
  for (let sweep = 0; sweep < sweeps; sweep++) {
    for (let i = 0; i < values.length; i++) costs[i] = 1 - 2 * values[i];
    for (let y = 0; y < height; y++) placeLine(costs, fixed, rows, y * width, 1, width, puzzle.rows[y]);
    for (let i = 0; i < values.length; i++) costs[i] = 1 - 2 * (2 * rows[i] - values[i]);
    for (let x = 0; x < width; x++) placeLine(costs, fixed, cols, x, width, height, puzzle.cols[x]);
    let error = 0;
    for (let i = 0; i < values.length; i++) {
      const difference = cols[i] - rows[i];
      error += Math.abs(difference);
      values[i] += 0.05 * difference;
    }
    if (error < bestError) {
      bestError = error;
      best = rows.slice();
      if (process.env.SOLVER_DEBUG === '1') console.error(`${puzzle.id} placement sweep=${sweep} error=${error}`);
      if (error === 0) return best;
    }
  }
  return best;
}

function solvePuzzle(puzzle: Puzzle, budget: number): Int8Array {
  let baseSeed = 0x6d2b79f5;
  for (let i = 0; i < puzzle.id.length; i++) baseSeed = Math.imul(baseSeed ^ puzzle.id.charCodeAt(i), 0x45d9f3b);
  baseSeed >>>= 0;
  const cellCount = puzzle.width * puzzle.height;
  const initial = new Int8Array(cellCount);
  initial.fill(UNKNOWN);
  const context: SearchContext = {
    work: 0,
    budget,
    limit: budget,
    exhausted: false,
    bestRoot: initial.slice(),
    bestRootCount: 0,
    answer: null,
    guidance: new Float64Array(cellCount).fill(0.5),
    lastBeliefWork: -20000,
    beliefRuns: 0,
    rng: baseSeed || 1,
    randomized: false,
    invertRoot: false,
  };
  let found = false;
  let restart = 0;
  const restartWork = 1000000;
  while (!found && context.work < budget) {
    context.exhausted = false;
    context.limit = Math.min(budget, context.work + restartWork);
    context.rng = (baseSeed + Math.imul(restart + 1, 0x9e3779b9)) >>> 0 || 1;
    context.randomized = restart >= 2;
    context.invertRoot = restart === 1;
    const grid = initial.slice();
    found = visit(puzzle, grid, makeStats(puzzle), context, 0, null);
    if (!context.exhausted) break;
    restart++;
  }
  if (process.env.SOLVER_DEBUG === '1') console.error(`${puzzle.id} work=${context.work}/${context.budget} restarts=${restart} exhausted=${context.exhausted} rootKnown=${context.bestRootCount} found=${found}`);
  return found && context.answer !== null ? context.answer
    : placementSearch(puzzle, context.bestRoot, baseSeed, 2000);
}

function renderGrid(grid: Int8Array, width: number, height: number): string {
  const rows: string[] = [];
  for (let y = 0; y < height; y++) {
    let row = '';
    for (let x = 0; x < width; x++) row += grid[y * width + x] === FILLED ? '#' : '.';
    rows.push(row);
  }
  return rows.join('\n') + '\n';
}

const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const puzzles = readdirSync(inputDir)
  .sort()
  .map((id) => readPuzzle(id, inputDir))
  .sort((a, b) => a.width * a.height - b.width * b.height || a.id.localeCompare(b.id));

for (const puzzle of puzzles) {
  const cells = puzzle.width * puzzle.height;
  // Exact search gets about twice the hardest successful practice search
  // (105,477 line solves), then hands off to bounded placement optimization.
  const budget = cells <= 1000 ? 20000 : cells <= 2500 ? 40000 : 200000;
  const solution = solvePuzzle(puzzle, budget);
  const directory = join(outputDir, puzzle.id);
  mkdirSync(directory, { recursive: true });
  writeFileSync(join(directory, 'solution.txt'), renderGrid(solution, puzzle.width, puzzle.height), 'utf8');
}
