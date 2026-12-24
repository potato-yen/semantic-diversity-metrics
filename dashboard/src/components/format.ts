/** Number formatting happens here and only at display time. */
const MINUS = "−";
const tidy = (text: string) => text.replace("-", MINUS);

export const fixed = (value: number, digits: number) => {
  const text = value.toFixed(digits);
  return tidy(Number(text) === 0 ? text.replace("-", "") : text);
};
export const percent = (rate: number, digits = 1) => `${fixed(rate * 100, digits)}%`;
export const signed = (value: number, digits: number) => (Number(value.toFixed(digits)) > 0 ? "+" : "") + fixed(value, digits);
export const pp = (value: number, digits = 2) => `${fixed(value, digits)} pp`;
export const signedPp = (value: number, digits = 2) => `${signed(value, digits)} pp`;
export const count = (value: number) => value.toLocaleString("en-US");

/** Scores span 0.01 to several hundred. Four significant digits stay readable. */
export function score(value: number): string {
  if (value === 0) return "0";
  const size = Math.abs(value);
  return tidy(size >= 1000 ? value.toFixed(0) : size >= 100 ? value.toFixed(1) : size >= 10 ? value.toFixed(2) : value.toFixed(4));
}
/** Differences can be tiny without being ties, so they switch to powers of ten instead of rounding to 0. */
export function delta(value: number): string {
  if (value === 0) return "0";
  const sign = value > 0 ? "+" : MINUS;
  const size = Math.abs(value);
  if (size >= 1e-3) return sign + (size >= 10 ? size.toFixed(2) : size.toFixed(4));
  const [digits, exponent] = size.toExponential(2).split("e");
  return `${sign}${digits} × 10${superscript(Number(exponent))}`;
}
const DIGITS = "⁰¹²³⁴⁵⁶⁷⁸⁹";
export const superscript = (value: number) =>
  (value < 0 ? "⁻" : "") + [...String(Math.abs(value))].map((digit) => DIGITS[Number(digit)]).join("");
export const interval = (low: number, high: number, digits = 2) => `[${signed(low, digits)}, ${signed(high, digits)}]`;
