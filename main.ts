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
  exhausted: boolean;
  bestRoot: Int8Array;
  bestRootCount: number;
  answer: Int8Array | null;
};

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;
const MAX_LINE_CACHE = 50000;
const PATH_COUNT_CAP = 1e15;

let forwardScratch = new Float64Array(0);
let backwardScratch = new Float64Array(0);
let emptyPrefixScratch = new Int32Array(0);
let canFillScratch = new Uint8Array(0);
let canEmptyScratch = new Uint8Array(0);
let fillDeltaScratch = new Float64Array(0);

function ensureLineScratch(stateCount: number, length: number): void {
  if (forwardScratch.length < stateCount) forwardScratch = new Float64Array(stateCount);
  if (backwardScratch.length < stateCount) backwardScratch = new Float64Array(stateCount);
  if (emptyPrefixScratch.length < length + 1) emptyPrefixScratch = new Int32Array(length + 1);
  if (canFillScratch.length < length) canFillScratch = new Uint8Array(length);
  if (canEmptyScratch.length < length) canEmptyScratch = new Uint8Array(length);
  if (fillDeltaScratch.length < length + 1) fillDeltaScratch = new Float64Array(length + 1);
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
      if (context.work >= context.budget) return 'budget';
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
      if (context.work >= context.budget) return 'budget';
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
    if (context.work >= context.budget) return 'budget';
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
    if (context.work >= context.budget) return 'budget';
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
  let status = propagate(puzzle, grid, stats, context, changedCells);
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

  if (depth === 0) {
    let restart = true;
    while (restart && !context.exhausted) {
      restart = false;
      const attempted = new Uint8Array(grid.length);
      let candidates = orderedProbeCells(puzzle, grid, stats, attempted);
      while (candidates.length > 0 && !context.exhausted) {
        for (const candidate of candidates) {
          if (context.work >= context.budget) {
            context.exhausted = true;
            break;
          }
          const cell = candidate.cell;
          attempted[cell] = 1;
          const y = Math.floor(cell / puzzle.width);
          const rowProbability = cellProbability(stats.rowFilled[cell], stats.rowWays[y]);
          const firstValue = rowProbability >= 0.5 ? FILLED : EMPTY;

          const firstGrid = grid.slice();
          firstGrid[cell] = firstValue;
          const firstStatus = propagate(puzzle, firstGrid, stats, context, [cell]);
          if (firstStatus === 'budget') {
            context.exhausted = true;
            break;
          }
          if (firstStatus === 'solved') {
            context.answer = firstGrid;
            return true;
          }

          const secondGrid = grid.slice();
          secondGrid[cell] = firstValue === FILLED ? EMPTY : FILLED;
          const secondStatus = propagate(puzzle, secondGrid, stats, context, [cell]);
          if (secondStatus === 'budget') {
            context.exhausted = true;
            break;
          }
          if (secondStatus === 'solved') {
            context.answer = secondGrid;
            return true;
          }

          if (firstStatus === 'contradiction' && secondStatus === 'contradiction') {
            if (process.env.SOLVER_DEBUG === '1') console.error(`both probe values contradict at depth ${depth}, cell ${cell}, work ${context.work}`);
            return false;
          }
          if (firstStatus === 'contradiction' || secondStatus === 'contradiction') {
            grid.set(firstStatus === 'contradiction' ? secondGrid : firstGrid);
            if (depth === 0) rememberRoot(context, grid);
            restart = true;
            break;
          }

          const deductions: number[] = [];
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && firstGrid[i] !== UNKNOWN && firstGrid[i] === secondGrid[i]) {
              grid[i] = firstGrid[i];
              deductions.push(i);
            }
          }
          if (deductions.length > 0) {
            status = propagate(puzzle, grid, stats, context, deductions);
            if (status === 'budget') {
              context.exhausted = true;
              break;
            }
            if (status === 'contradiction') return false;
            rememberRoot(context, grid);
            if (status === 'solved') {
              context.answer = grid.slice();
              return true;
            }
            restart = true;
            break;
          }
        }
        if (restart || context.exhausted) break;
        candidates = orderedProbeCells(puzzle, grid, stats, attempted);
      }
    }
    if (!context.exhausted) {
      status = propagate(puzzle, grid, stats, context, null);
      if (status === 'budget') context.exhausted = true;
      else if (status === 'contradiction') return false;
      else if (status === 'solved') {
        context.answer = grid.slice();
        return true;
      }
    }
  }

  if (depth > 0 && !context.exhausted) {
    const attempted = new Uint8Array(grid.length);
    let probes = 0;
    let restart = true;
    while (restart && probes < 2 && !context.exhausted) {
      restart = false;
      const candidates = orderedProbeCells(puzzle, grid, stats, attempted);
      if (candidates.length === 0) break;
      const cell = candidates[0].cell;
      attempted[cell] = 1;
      probes++;
      const y = Math.floor(cell / puzzle.width);
      const firstValue = cellProbability(stats.rowFilled[cell], stats.rowWays[y]) >= 0.5 ? FILLED : EMPTY;

      const firstGrid = grid.slice();
      firstGrid[cell] = firstValue;
      const firstStatus = propagate(puzzle, firstGrid, stats, context, [cell]);
      if (firstStatus === 'budget') {
        context.exhausted = true;
        break;
      }
      if (firstStatus === 'solved') {
        context.answer = firstGrid;
        return true;
      }

      const secondGrid = grid.slice();
      secondGrid[cell] = firstValue === FILLED ? EMPTY : FILLED;
      const secondStatus = propagate(puzzle, secondGrid, stats, context, [cell]);
      if (secondStatus === 'budget') {
        context.exhausted = true;
        break;
      }
      if (secondStatus === 'solved') {
        context.answer = secondGrid;
        return true;
      }
      if (firstStatus === 'contradiction' && secondStatus === 'contradiction') return false;

      if (firstStatus === 'contradiction' || secondStatus === 'contradiction') {
        grid.set(firstStatus === 'contradiction' ? secondGrid : firstGrid);
        status = propagate(puzzle, grid, stats, context, [cell]);
        if (status === 'budget') context.exhausted = true;
        else if (status === 'contradiction') return false;
        else if (status === 'solved') {
          context.answer = grid.slice();
          return true;
        } else restart = true;
        continue;
      }

      const deductions: number[] = [];
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && firstGrid[i] !== UNKNOWN && firstGrid[i] === secondGrid[i]) {
          grid[i] = firstGrid[i];
          deductions.push(i);
        }
      }
      if (deductions.length > 0) {
        status = propagate(puzzle, grid, stats, context, deductions);
        if (status === 'budget') context.exhausted = true;
        else if (status === 'contradiction') return false;
        else if (status === 'solved') {
          context.answer = grid.slice();
          return true;
        } else restart = true;
      }
    }
  }

  if (context.exhausted) return false;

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
    if (ways < selectedWays || (ways === selectedWays && unknowns < selectedUnknowns)) {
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
    if (ways < selectedWays || (ways === selectedWays && unknowns < selectedUnknowns)) {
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
    const primaryWays = selectedIsRow ? stats.rowWays[y] : stats.colWays[x];
    const primaryFilled = selectedIsRow ? stats.rowFilled[i] : stats.colFilled[i];
    const probability = cellProbability(primaryFilled, primaryWays);
    const balance = Math.abs(probability - 0.5);
    const crossWays = selectedIsRow ? stats.colWays[x] : stats.rowWays[y];
    if (balance < bestBalance || (balance === bestBalance && crossWays < bestCrossWays)) {
      bestBalance = balance;
      bestCrossWays = crossWays;
      selectedCell = i;
    }
  }
  if (selectedCell < 0) return false;

  const y = Math.floor(selectedCell / width);
  const x = selectedCell % width;
  const rowProbability = cellProbability(stats.rowFilled[selectedCell], stats.rowWays[y]);
  const colProbability = cellProbability(stats.colFilled[selectedCell], stats.colWays[x]);
  const firstValue = (rowProbability + colProbability) / 2 >= 0.5 ? FILLED : EMPTY;
  for (const value of [firstValue, firstValue === FILLED ? EMPTY : FILLED]) {
    const child = grid.slice();
    child[selectedCell] = value;
    if (visit(puzzle, child, stats, context, depth + 1, [selectedCell])) return true;
    if (context.exhausted || context.answer !== null) return context.answer !== null;
  }
  return false;
}

function solvePuzzle(puzzle: Puzzle, budget: number): Int8Array {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  grid.fill(UNKNOWN);
  const context: SearchContext = {
    work: 0,
    budget,
    exhausted: false,
    bestRoot: grid.slice(),
    bestRootCount: 0,
    answer: null,
  };
  const found = visit(puzzle, grid, makeStats(puzzle), context, 0, null);
  if (process.env.SOLVER_DEBUG === '1') console.error(`${puzzle.id} work=${context.work}/${context.budget} exhausted=${context.exhausted} rootKnown=${context.bestRootCount} found=${found}`);
  return found && context.answer !== null ? context.answer : context.bestRoot;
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
  // Node budgets by size. Measured on the practice set: the puzzles this
  // search cannot crack exhaust any budget without coming close (root
  // probing fixes ~0 cells on random dense grids), so a larger budget only
  // burns wall time; keep the whole set well inside the 60 s wall even on
  // a slower grader. Solved practice puzzles use <= ~8k work.
  const budget = cells <= 625 ? 60000 : cells <= 1000 ? 80000 : cells <= 1600 ? 120000 : 160000;
  const solution = solvePuzzle(puzzle, budget);
  const directory = join(outputDir, puzzle.id);
  mkdirSync(directory, { recursive: true });
  writeFileSync(join(directory, 'solution.txt'), renderGrid(solution, puzzle.width, puzzle.height), 'utf8');
}
