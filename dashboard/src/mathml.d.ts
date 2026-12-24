import type { DetailedHTMLProps, HTMLAttributes } from "react";

type MathProps = DetailedHTMLProps<HTMLAttributes<HTMLElement>, HTMLElement> & {
  display?: "block" | "inline"; stretchy?: "true" | "false"; mathvariant?: string; width?: string;
};
type MathTags = "math" | "mrow" | "mi" | "mn" | "mo" | "msub" | "msup" | "msubsup" | "munder" | "mfrac" | "msqrt" | "mspace" | "mtext";

declare module "react" {
  namespace JSX {
    // eslint-disable-next-line @typescript-eslint/no-empty-object-type
    interface IntrinsicElements extends Record<MathTags, MathProps> {}
  }
}
