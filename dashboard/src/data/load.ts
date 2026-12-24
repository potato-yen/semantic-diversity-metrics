import { useEffect, useState } from "react";
import { SCHEMAS, type Files } from "./contracts";

export type Loaded<T> =
  | { status: "loading" }
  | { status: "error"; error: string; retry: () => void }
  | { status: "ready"; data: T };

const cache = new Map<string, Promise<unknown>>();

/** Fetch a published file once. A failed or unknown file rejects; nothing falls back to sample data. */
export function load<P extends keyof Files>(path: P): Promise<Files[P]> {
  const name = String(path);
  let request = cache.get(name);
  if (!request) {
    request = fetch(`${import.meta.env.BASE_URL}data/${name}`).then(async (response) => {
      if (!response.ok) throw new Error(`${name}: HTTP ${response.status}`);
      const data = (await response.json()) as { schema?: string };
      const expected = SCHEMAS.find(([pattern]) => pattern.test(name))?.[1];
      if (!expected || data.schema !== expected) {
        throw new Error(`${name}: expected schema ${expected ?? "?"}, found ${data.schema ?? "none"}`);
      }
      return data;
    });
    request.catch(() => cache.delete(name));
    cache.set(name, request);
  }
  return request as Promise<Files[P]>;
}

/** Load a file for a component. Pass null to wait until the reader asks for it. */
export function useData<P extends keyof Files>(path: P | null): Loaded<Files[P]> {
  const [attempt, setAttempt] = useState(0);
  const [result, setResult] = useState<{ path: P; attempt: number; value: Loaded<Files[P]> } | null>(null);
  useEffect(() => {
    if (path === null) return;
    let active = true;
    const finish = (value: Loaded<Files[P]>) => { if (active) setResult({ path, attempt, value }); };
    load(path).then(
      (data) => finish({ status: "ready", data }),
      (error: unknown) => finish({
        status: "error",
        error: error instanceof Error ? error.message : String(error),
        retry: () => setAttempt((value) => value + 1),
      }),
    );
    return () => { active = false; };
  }, [path, attempt]);
  // A result for another path or attempt is stale and must not be shown.
  return result && result.path === path && result.attempt === attempt ? result.value : { status: "loading" };
}
