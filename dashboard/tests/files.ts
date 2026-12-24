import { readFileSync } from "node:fs";
import type { Files } from "../src/data/contracts";

/** Tests read the same committed files the site fetches. */
export function file<P extends keyof Files>(path: P): Files[P] {
  return JSON.parse(readFileSync(`public/data/${String(path)}`, "utf8")) as Files[P];
}
