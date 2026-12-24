/**
 * Sampling state shared by every experiment page.
 *
 * An observation is a stored result with a unique ID. Drawing reveals IDs without replacement.
 * The set of revealed IDs is the only truth: counts, means and tallies are always derived from it,
 * and animation never feeds back into it. Histories live under a canonical filter key, so two
 * conditions can never share a denominator.
 */
export interface RunState {
  readonly ids: readonly string[];
  /** Revealed IDs in draw order. */
  readonly revealed: readonly string[];
  /** IDs added by the last action, for the display layer. */
  readonly batch: readonly string[];
  readonly selected: string | null;
}

export type RunAction =
  | { type: "draw"; count: number; seed: number }
  | { type: "revealAll" }
  | { type: "reset" }
  | { type: "select"; id: string };

export function startRun(ids: readonly string[]): RunState {
  if (new Set(ids).size !== ids.length) throw new Error("Observation IDs must be unique");
  return { ids, revealed: [], batch: [], selected: null };
}

/** Small seeded generator (mulberry32) that keeps the reducer pure. */
export function seededRandom(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function remaining(state: RunState): string[] {
  const seen = new Set(state.revealed);
  return state.ids.filter((id) => !seen.has(id));
}

function reveal(state: RunState, batch: string[]): RunState {
  if (!batch.length) return state;
  return { ...state, revealed: [...state.revealed, ...batch], batch, selected: batch.at(-1) ?? null };
}

export function run(state: RunState, action: RunAction): RunState {
  switch (action.type) {
    case "draw": {
      const pool = remaining(state);
      const random = seededRandom(action.seed);
      const count = Math.min(Math.max(0, Math.floor(action.count)), pool.length);
      for (let i = 0; i < count; i += 1) {
        const j = i + Math.floor(random() * (pool.length - i));
        [pool[i], pool[j]] = [pool[j] as string, pool[i] as string];
      }
      return reveal(state, pool.slice(0, count));
    }
    case "revealAll":
      return reveal(state, remaining(state));
    case "reset":
      return startRun(state.ids);
    case "select":
      return state.revealed.includes(action.id) ? { ...state, batch: [], selected: action.id } : state;
  }
}
