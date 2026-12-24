import { useCallback, useReducer } from "react";
import { run, startRun, type RunAction, type RunState } from "./runner";

type Store = Readonly<Record<string, RunState>>;
interface StoreAction { key: string; ids: readonly string[]; action: RunAction }

function reduce(store: Store, { key, ids, action }: StoreAction): Store {
  return { ...store, [key]: run(store[key] ?? startRun(ids), action) };
}

export interface Runner {
  key: string;
  state: RunState;
  /** Histories of every condition visited so far, by filter key. */
  store: Store;
  draw: (count: number) => void;
  revealAll: () => void;
  reset: () => void;
  select: (id: string) => void;
}

/** filterKey must name every condition that changes which observations exist. */
export function useRunner(filterKey: string, ids: readonly string[]): Runner {
  const [store, dispatch] = useReducer(reduce, {});
  const act = useCallback((action: RunAction) => dispatch({ key: filterKey, ids, action }), [filterKey, ids]);
  return {
    key: filterKey,
    state: store[filterKey] ?? startRun(ids),
    store,
    draw: (count) => act({ type: "draw", count, seed: Math.floor(Math.random() * 2 ** 32) }),
    revealAll: () => act({ type: "revealAll" }),
    reset: () => act({ type: "reset" }),
    select: (id) => act({ type: "select", id }),
  };
}
