/** Standard normal CDF to near double precision: a series near zero, a continued fraction in the tail. */
export function normalCdf(x: number): number {
  if (Number.isNaN(x)) return NaN;
  const size = Math.abs(x);
  if (size > 38) return x > 0 ? 1 : 0;
  const density = Math.exp((-size * size) / 2) / Math.sqrt(2 * Math.PI);
  let tail: number;
  if (size < 4) {
    let term = size;
    let sum = size;
    for (let k = 3; Math.abs(term) > 1e-17 * sum; k += 2) sum += term *= (size * size) / k;
    tail = 0.5 - density * sum;
  } else {
    let fraction = size;
    for (let k = 60; k > 0; k -= 1) fraction = size + k / fraction;
    tail = density / fraction;
  }
  return x > 0 ? 1 - tail : tail;
}

export interface FormulaInput {
  /** Texts being scored. */
  n: number;
  /** Replaced share, 0 to 1. */
  r: number;
  /** Mean distance between two texts of the same class. */
  dW: number;
  /** Within-class spread of each text's mean distance to the whole set, self included. */
  sPlus: number;
}

function check({ n, r, dW, sPlus }: FormulaInput) {
  if (!(n > 1) || !(r >= 0 && r <= 1) || !(dW >= 0) || !(sPlus > 0)) {
    throw new RangeError("Expected n > 1, 0 ≤ r ≤ 1, d_w ≥ 0 and s⁺ > 0");
  }
}

/** Exact mean change (contaminated minus clean) under the uniform replacement design. */
export function expectedChange(input: FormulaInput): number {
  check(input);
  return (-2 * input.r * input.dW) / (input.n - 1);
}

/**
 * Normal approximation of P(change > 0). At r = 0 the formula tends to 0.5, but nothing is
 * replaced and the true reversal rate is 0, so that case is null instead of 0.5.
 */
export function reversalRate(input: FormulaInput): number | null {
  check(input);
  if (input.r === 0) return null;
  return normalCdf((-input.dW / input.sPlus) * Math.sqrt(input.r / (2 * input.n)));
}
