/**
 * Overview sketch: eight points on a plane.
 *
 * These are NOT the study's scores. Distance is straight-line and similarity is an RBF kernel, so
 * points can be dragged freely and the spectrum can have eight nonzero values. The study uses
 * cosine distance between text vectors. Definitions of the three averages are otherwise the same.
 */
import { vendi } from "./circle";

export type Point = readonly [x: number, y: number];
export const PLANE = { width: 640, height: 400, margin: 22, unit: 200, bandwidth: 96 } as const;

export interface PlaneScores {
  pairwise: number;
  nearest: number;
  vendi: number;
  /** Index of the closest other point, for each point. */
  neighbors: number[];
  /** Eigenvalues of K/n, largest first. They sum to 1. */
  spectrum: number[];
}

export const distance = (a: Point, b: Point) => Math.hypot(a[0] - b[0], a[1] - b[1]);

/** Eigenvalues of a small symmetric matrix by Jacobi rotations, largest first. */
export function eigenvalues(matrix: readonly (readonly number[])[]): number[] {
  const n = matrix.length;
  const a = matrix.map((row) => [...row]);
  const at = (i: number, j: number) => (a[i] as number[])[j] as number;
  const set = (i: number, j: number, value: number) => { (a[i] as number[])[j] = value; };
  for (let sweep = 0; sweep < 50; sweep += 1) {
    let rest = 0;
    for (let p = 0; p < n; p += 1) for (let q = p + 1; q < n; q += 1) {
      rest += at(p, q) ** 2;
      if (Math.abs(at(p, q)) < 1e-15) continue;
      const angle = Math.atan2(2 * at(p, q), at(q, q) - at(p, p)) / 2;
      const c = Math.cos(angle), s = Math.sin(angle);
      for (let k = 0; k < n; k += 1) { const x = at(k, p), y = at(k, q); set(k, p, c * x - s * y); set(k, q, s * x + c * y); }
      for (let k = 0; k < n; k += 1) { const x = at(p, k), y = at(q, k); set(p, k, c * x - s * y); set(q, k, s * x + c * y); }
    }
    if (rest < 1e-24) break;
  }
  return a.map((_, i) => at(i, i)).sort((x, y) => y - x);
}

export function scorePlane(points: readonly Point[]): PlaneScores {
  const n = points.length;
  if (n < 2) throw new RangeError("Expected at least two points");
  let total = 0, closest = 0;
  const neighbors = points.map((point, i) => {
    let best = -1, least = Infinity;
    points.forEach((other, j) => {
      if (i === j) return;
      const d = distance(point, other) / PLANE.unit;
      if (j > i) total += d;
      if (d < least) { least = d; best = j; }
    });
    closest += least;
    return best;
  });
  const spectrum = eigenvalues(points.map((a) => points.map((b) => Math.exp(-(distance(a, b) ** 2) / (2 * PLANE.bandwidth ** 2)) / n)));
  return { pairwise: total / ((n * (n - 1)) / 2), nearest: closest / n, vendi: vendi(spectrum, 1), neighbors, spectrum: spectrum.map((value) => Math.max(0, value)) };
}

/** Indices of points that share their position with no other point. */
export const singles = (points: readonly Point[]) =>
  points.map((_, i) => i).filter((i) => points.every((other, j) => i === j || distance(points[i] as Point, other) > 0));

export const clampPoint = ([x, y]: Point): Point => [
  Math.min(PLANE.width - PLANE.margin, Math.max(PLANE.margin, x)), Math.min(PLANE.height - PLANE.margin, Math.max(PLANE.margin, y))];
