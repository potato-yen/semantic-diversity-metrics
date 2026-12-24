import { act, renderHook } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { remaining, run, startRun, type RunState } from "../src/runner/runner";
import { useRunner } from "../src/runner/useRunner";

const ids = Array.from({ length: 25 }, (_, i) => `o${i}`);
const draw = (state: RunState, count: number, seed = 1) => run(state, { type: "draw", count, seed });

describe("run", () => {
  it("draws without replacement until nothing is left", () => {
    let state = startRun(ids);
    for (const [seed, size] of [[1, 10], [2, 20], [3, 25], [4, 25]] as const) {
      state = draw(state, 10, seed);
      expect(state.revealed).toHaveLength(size);
      expect(new Set(state.revealed).size).toBe(size);
    }
    expect([...state.revealed].sort()).toEqual([...ids].sort());
  });

  it("draws one, takes what remains, and ignores useless requests", () => {
    const one = draw(startRun(ids), 1);
    expect([one.batch.length, one.selected]).toEqual([1, one.batch[0]]);
    expect(draw(startRun(["a", "b"]), 10).revealed).toHaveLength(2);
    expect(draw(startRun([]), 10).revealed).toEqual([]);
    expect(draw(one, 0)).toBe(one);
    expect(run(startRun([]), { type: "revealAll" }).selected).toBeNull();
  });

  it("is reproducible from a seed and depends on it", () => {
    expect(draw(startRun(ids), 5, 9)).toEqual(draw(startRun(ids), 5, 9));
    expect(draw(startRun(ids), 5, 9).revealed).not.toEqual(draw(startRun(ids), 5, 10).revealed);
  });

  it("reveals exactly the rest, resets, and selects only revealed IDs", () => {
    const some = draw(startRun(ids), 7);
    const left = remaining(some);
    const all = run(some, { type: "revealAll" });
    expect(all.batch).toEqual(left);
    expect(all.revealed).toHaveLength(25);
    expect(run(all, { type: "revealAll" })).toBe(all);
    expect(run(all, { type: "reset" })).toEqual(startRun(ids));
    expect(run(some, { type: "select", id: left[0] as string })).toBe(some);
    expect(run(some, { type: "select", id: some.revealed[0] as string }).selected).toBe(some.revealed[0]);
  });

  it("rejects duplicate observations", () => {
    expect(() => startRun(["a", "a"])).toThrow(/unique/);
  });
});

describe("useRunner", () => {
  it("survives rapid clicks", () => {
    const { result } = renderHook(() => useRunner("k", ids));
    act(() => { for (let i = 0; i < 40; i += 1) result.current.draw(1); });
    expect(result.current.state.revealed).toHaveLength(25);
    expect(new Set(result.current.state.revealed).size).toBe(25);
  });

  it("keeps each condition's history apart", () => {
    const other = ["x", "y"];
    const { result, rerender } = renderHook(({ k, list }) => useRunner(k, list), { initialProps: { k: "a", list: ids } });
    act(() => result.current.draw(10));
    rerender({ k: "b", list: other });
    expect(result.current.state).toEqual(startRun(other));
    act(() => result.current.revealAll());
    expect(result.current.state.revealed).toHaveLength(2);
    act(() => result.current.reset());
    expect(result.current.state.revealed).toEqual([]);
    rerender({ k: "a", list: ids });
    expect(result.current.state.revealed).toHaveLength(10);
  });
});
