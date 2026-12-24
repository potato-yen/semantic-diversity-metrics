import type { ReactNode } from "react";
import { useT } from "../i18n/locale";

/* MathML is supported by every current browser, so no maths library is shipped. */
type P = { children: ReactNode };
export const Mi = ({ children }: P) => <mi>{children}</mi>;
const Row = ({ children }: P) => <mrow>{children}</mrow>;
export const Sub = ({ base, sub }: { base: string; sub: string }) => <msub><mi>{base}</mi><mi>{sub}</mi></msub>;
export const Dw = () => <Sub base="d" sub="w" />;
export const Splus = () => <msup><mi>s</mi><mo>+</mo></msup>;
export const Inline = ({ children }: P) => <math>{children}</math>;
function Block({ children, label, zh }: P & { label: string; zh: string }) {
  const t = useT();
  return <div className="math" role="img" aria-label={t(label, zh)} tabIndex={0}><math display="block">{children}</math></div>;
}

export const ExpectedFormula = () => (
  <Block label="E of delta equals minus 2 r d w over n minus 1" zh="Δ 的期望值等於負的 2 r d w 除以 n 減 1">
    <mi>E</mi><mo stretchy="false">[</mo><mi mathvariant="normal">Δ</mi><mo stretchy="false">]</mo><mo>=</mo><mo>−</mo>
    <mfrac><Row><mn>2</mn><mi>r</mi><mspace width="0.15em" /><Dw /></Row><Row><mi>n</mi><mo>−</mo><mn>1</mn></Row></mfrac>
  </Block>
);
export const ReversalFormula = () => (
  <Block label="P of delta greater than zero is approximately Phi of minus d w over s plus times the square root of r over 2 n" zh="Δ 大於 0 的機率約等於 Φ，括號內為負的 d w 除以 s 加，再乘以根號 r 除以 2n">
    <mi>P</mi><mo stretchy="false">(</mo><mi mathvariant="normal">Δ</mi><mo>&gt;</mo><mn>0</mn><mo stretchy="false">)</mo><mo>≈</mo>
    <mi mathvariant="normal">Φ</mi><mrow><mo>(</mo><mo>−</mo><mfrac><Dw /><Splus /></mfrac>
      <msqrt><mfrac><mi>r</mi><Row><mn>2</mn><mi>n</mi></Row></mfrac></msqrt><mo>)</mo></mrow>
  </Block>
);
export const IdentityFormula = () => (
  <Block label="delta equals 2 e transpose D 1 plus e transpose D e, over n times n minus 1" zh="Δ 等於 2 e 轉置 D 1 加 e 轉置 D e，除以 n 乘 n 減 1">
    <mi mathvariant="normal">Δ</mi><mo>=</mo>
    <mfrac><Row><mn>2</mn><msup><mi>e</mi><mi mathvariant="normal">T</mi></msup><mi>D</mi><mn mathvariant="bold">1</mn><mo>+</mo><msup><mi>e</mi><mi mathvariant="normal">T</mi></msup><mi>D</mi><mi>e</mi></Row>
      <Row><mi>n</mi><mo stretchy="false">(</mo><mi>n</mi><mo>−</mo><mn>1</mn><mo stretchy="false">)</mo></Row></mfrac>
  </Block>
);
export const NearestFormula = () => (
  <Block label="NN c minus NN u equals one over n times the sum over i in S u without S c of delta i, which is at least zero" zh="NN c 減 NN u 等於 n 分之一乘以 δ i 的總和，i 屬於 S u 但不屬於 S c，結果不小於 0">
    <msub><mi>NN</mi><mi>c</mi></msub><mo>−</mo><msub><mi>NN</mi><mi>u</mi></msub><mo>=</mo><mfrac><mn>1</mn><mi>n</mi></mfrac>
    <munder><mo>∑</mo><Row><mi>i</mi><mo>∈</mo><msub><mi>S</mi><mi>u</mi></msub><mo>∖</mo><msub><mi>S</mi><mi>c</mi></msub></Row></munder>
    <msub><mi>δ</mi><mi>i</mi></msub><mo>≥</mo><mn>0</mn>
  </Block>
);
export const VendiFormula = () => (
  <Block label="V q equals the sum of lambda i to the q, to the power one over one minus q" zh="V q 等於 λ i 的 q 次方總和，再取 1 減 q 分之 1 次方">
    <msub><mi>V</mi><mi>q</mi></msub><mo>=</mo>
    <msup><mrow><mo>(</mo><munder><mo>∑</mo><mi>i</mi></munder><msubsup><mi>λ</mi><mi>i</mi><mi>q</mi></msubsup><mo>)</mo></mrow>
      <Row><mn>1</mn><mo>/</mo><mo stretchy="false">(</mo><mn>1</mn><mo>−</mo><mi>q</mi><mo stretchy="false">)</mo></Row></msup>
  </Block>
);
