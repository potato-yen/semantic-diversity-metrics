/**
 * Diversity scores of unit vectors on a circle, given as angles in degrees.
 *
 * This is the synthetic workbench only. It uses the same definitions as the study
 * (cosine distance, K = XXᵀ, eigenvalues of K/n) but two-dimensional vectors, so K has rank
 * at most 2 and every Vendi Score is at most 2.
 */
export interface Link { from: number; to: number; distance: number }
export interface CircleScores {
  pairwise: number;
  nearest: number;
  /** One link per point to its nearest other point. */
  links: Link[];
  /** The two eigenvalues of K/n that can be nonzero, largest first. They sum to 1. */
  spectrum: [number, number];
  vendi: number;
  q2: number;
  qinf: number;
}

const RADIANS = Math.PI / 180;

/** Cosine distance 1 - xᵀy. Identical angles give exactly 0. */
export function cosineDistance(a: number, b: number): number {
  return a === b ? 0 : 1 - Math.cos((a - b) * RADIANS);
}

export function vendi(spectrum: readonly number[], q: 1 | 2 | typeof Infinity): number {
  const positive = spectrum.filter((value) => value > 0);
  const total = positive.reduce((sum, value) => sum + value, 0);
  const p = positive.map((value) => value / total);
  if (!p.length || spectrum.some((value) => !Number.isFinite(value) || value < -1e-10)) {
    throw new RangeError("Expected eigenvalues of a positive semidefinite matrix");
  }
  if (q === 1) return Math.exp(-p.reduce((sum, value) => sum + value * Math.log(value), 0));
  if (q === 2) return 1 / p.reduce((sum, value) => sum + value * value, 0);
  return 1 / Math.max(...p);
}

export function scoreCircle(angles: readonly number[]): CircleScores {
  const n = angles.length;
  if (n < 2) throw new RangeError("Expected at least two vectors");
  let total = 0;
  const links = angles.map((angle, from): Link => {
    let best: Link = { from, to: -1, distance: Infinity };
    angles.forEach((other, to) => {
      if (to === from) return;
      const distance = cosineDistance(angle, other);
      if (to > from) total += distance;
      if (distance < best.distance) best = { from, to, distance };
    });
    return best;
  });
  // XᵀX/n is 2 x 2 with trace 1. Its eigenvalues are (1 ± R)/2 with R = |mean exp(2iθ)|.
  const x = angles.reduce((sum, angle) => sum + Math.cos(2 * angle * RADIANS), 0) / n;
  const y = angles.reduce((sum, angle) => sum + Math.sin(2 * angle * RADIANS), 0) / n;
  const spread = Math.min(1, Math.hypot(x, y));
  const spectrum: [number, number] = [(1 + spread) / 2, (1 - spread) / 2];
  return {
    pairwise: total / ((n * (n - 1)) / 2),
    nearest: links.reduce((sum, link) => sum + link.distance, 0) / n,
    links,
    spectrum,
    vendi: vendi(spectrum, 1),
    q2: vendi(spectrum, 2),
    qinf: vendi(spectrum, Infinity),
  };
}

/** Points at the same angle form one mark with a copy count. */
export function stacks(angles: readonly number[]): { angle: number; members: number[] }[] {
  const groups = new Map<number, number[]>();
  angles.forEach((angle, index) => groups.set(angle, [...(groups.get(angle) ?? []), index]));
  return [...groups].map(([angle, members]) => ({ angle, members }));
}

export function normaliseAngle(angle: number): number {
  const turned = ((((angle + 180) % 360) + 360) % 360) - 180;
  return turned === -180 ? 180 : turned;
}
