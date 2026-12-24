import { useEffect, useMemo, useRef, useState } from "react";
import { fixed } from "../components/format";
import type { CourseMetric } from "../data/contracts";
import { useT } from "../i18n/locale";
import { clampPoint, distance, PLANE, scorePlane, singles, type PlaneScores, type Point } from "../math/plane";

const START: Point[] = [[196, 148], [284, 104], [268, 208], [364, 172], [208, 264], [316, 296], [456, 264], [552, 32]];
const LENSES: CourseMetric[] = ["pairwise", "nearest_neighbor", "vendi"];
/** Changes that round away at two decimals are shown as unchanged. */
const VISIBLE = 0.005;
const valueOf = (scores: PlaneScores, lens: CourseMetric) => (lens === "pairwise" ? scores.pairwise : lens === "vendi" ? scores.vendi : scores.nearest);

function Lines({ points, neighbors, width, opacity }: { points: readonly Point[]; neighbors: number[] | null; width: number; opacity: number }) {
  const pairs = neighbors ? neighbors.map((j, i) => [i, j] as const) : points.flatMap((_, i) => points.slice(0, i).map((_p, j) => [i, j] as const));
  return (
    <g stroke="var(--ink)" strokeWidth={width} opacity={opacity} strokeLinecap="round">
      {pairs.map(([i, j]) => { const a = points[i] as Point, b = points[j] as Point; return <line key={`${i}-${j}`} x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} />; })}
    </g>
  );
}

/** Small picture of what each score looks at. */
function Thumbnail({ lens, points, scores }: { lens: CourseMetric; points: readonly Point[]; scores: PlaneScores }) {
  if (lens === "vendi") {
    const slot = 100 / scores.spectrum.length;
    return (
      <svg viewBox="0 0 100 66" aria-hidden="true">
        {scores.spectrum.map((value, i) => { const h = Math.max(1.5, Math.min(1, value * 2) * 66); return <rect key={i} x={i * slot} y={66 - h} width={slot - 3} height={h} fill="var(--ink)" />; })}
      </svg>
    );
  }
  const near = lens === "nearest_neighbor";
  return (
    <svg viewBox={`0 0 ${PLANE.width} ${PLANE.height}`} aria-hidden="true">
      <Lines points={points} neighbors={near ? scores.neighbors : null} width={near ? 9 : 3} opacity={near ? 1 : 0.4} />
      {points.map(([x, y], i) => <circle key={i} cx={x} cy={y} r={22} fill="var(--ink)" />)}
    </svg>
  );
}

/** One canvas, three scores. Choosing a score changes what the canvas draws; all three always update. */
export function MetricBench() {
  const t = useT();
  const [points, setPoints] = useState<readonly Point[]>(START);
  const [lens, setLens] = useState<CourseMetric>("pairwise");
  // Scores to compare with: the start, or the state just before a run of copies.
  const [reference, setReference] = useState(() => scorePlane(START));
  const [copied, setCopied] = useState(false);
  const [moving, setMoving] = useState(false);
  const svg = useRef<SVGSVGElement>(null), frame = useRef(0);
  const scores = useMemo(() => scorePlane(points), [points]);
  const alone = singles(points);
  useEffect(() => () => cancelAnimationFrame(frame.current), []);

  const put = (index: number, to: Point) => {
    if (moving) return;
    if (copied) { setReference(scores); setCopied(false); }
    setPoints(points.map((point, i) => (i === index ? clampPoint(to) : point)));
  };
  const reset = () => { cancelAnimationFrame(frame.current); setMoving(false); setPoints(START); setReference(scorePlane(START)); setCopied(false); };
  const replace = () => {
    const pool = [...alone];
    const take = () => pool.splice(Math.floor(Math.random() * pool.length), 1)[0] as number;
    const removed = take(), source = take();
    const from = points[removed] as Point, to = points[source] as Point, base = points;
    if (!copied) { setReference(scores); setCopied(true); }
    const show = (share: number) => setPoints(base.map((point, i) => (i !== removed ? point : share === 1 ? to : [from[0] + (to[0] - from[0]) * share, from[1] + (to[1] - from[1]) * share])));
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) { show(1); return; }
    setMoving(true);
    const began = performance.now();
    const step = (now: number) => {
      const time = Math.min(1, Math.max(0, (now - began) / 600));
      show(time === 1 ? 1 : 1 - (1 - time) ** 3);
      if (time < 1) frame.current = requestAnimationFrame(step); else setMoving(false);
    };
    frame.current = requestAnimationFrame(step);
  };

  const names: Record<CourseMetric, string> = { pairwise: t("Mean pairwise distance", "平均成對距離"), nearest_neighbor: t("Mean nearest neighbor distance", "平均最近鄰距離"), vendi: "Vendi Score (q=1)" };
  const questions: Record<CourseMetric, string> = {
    pairwise: t("How different are any two sentences, on average?", "任意挑兩句，平均有多不一樣？"),
    nearest_neighbor: t("How different is each sentence from its closest one?", "每一句和最像它的那句，平均有多不一樣？"),
    vendi: t("How many effectively distinct sentences are there? Overlapping halos count as similar.", "實際上等於有幾句不同的話？光暈重疊越多，代表越相似。"),
  };
  return (
    <div className="bench" data-testid="bench">
      <div>
        <svg ref={svg} className="canvas" viewBox={`0 0 ${PLANE.width} ${PLANE.height}`} role="group" aria-label={t("Eight movable points", "八個可拖動的點")}>
          {lens === "vendi"
            ? points.map(([x, y], i) => <circle key={i} cx={x} cy={y} r={78} fill="var(--ink)" opacity={0.09} />)
            : <Lines points={points} neighbors={lens === "nearest_neighbor" ? scores.neighbors : null} width={lens === "nearest_neighbor" ? 4 : 1.3} opacity={lens === "nearest_neighbor" ? 1 : 0.35} />}
          {points.map((point, i) => {
            const same = points.flatMap((other, j) => (distance(point, other) === 0 ? [j] : []));
            return (
              <g key={i} className="grip" transform={`translate(${point[0]} ${point[1]})`} role="button" tabIndex={0} aria-roledescription={t("movable point", "可移動的點")}
                aria-label={`${t("Sentence", "句子")} ${i + 1}${same.length > 1 ? `, ×${same.length}` : ""}`}
                onPointerDown={(event) => { event.preventDefault(); event.currentTarget.focus(); event.currentTarget.setPointerCapture(event.pointerId); }}
                onPointerMove={(event) => {
                  // The matrix also covers short windows, where the drawing is centred inside a lower canvas.
                  const matrix = svg.current?.getScreenCTM();
                  if (!matrix || !event.currentTarget.hasPointerCapture(event.pointerId)) return;
                  const at = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
                  put(i, [at.x, at.y]);
                }}
                onKeyDown={(event) => {
                  const by = { ArrowLeft: [-12, 0], ArrowRight: [12, 0], ArrowUp: [0, -12], ArrowDown: [0, 12] }[event.key];
                  if (!by) return;
                  event.preventDefault();
                  put(i, [point[0] + (by[0] as number), point[1] + (by[1] as number)]);
                }}>
                <circle r={26} fill="transparent" /><circle className="spot" r={10} />
                {same.length > 1 && same[0] === i && <text x={15} y={-12}>×{same.length}</text>}
              </g>
            );
          })}
        </svg>
        <p className="question" aria-live="polite">{questions[lens]}</p>
        <div className="buttons">
          <button type="button" className="primary" disabled={moving || alone.length < 2} onClick={replace}>{t("Replace one with a copy", "把一句換成複本")}</button>
          <button type="button" onClick={reset}>{t("Reset", "重設")}</button>
        </div>
      </div>
      <div>
        <div className="lenses" role="group" aria-label={t("Score shown on the canvas", "畫布顯示的分數")}>
          {LENSES.map((name) => {
            const change = valueOf(scores, name) - valueOf(reference, name);
            const rose = change > VISIBLE, fell = change < -VISIBLE;
            return (
              <button key={name} type="button" className="lens" aria-pressed={name === lens} onClick={() => setLens(name)}>
                <Thumbnail lens={name} points={points} scores={scores} />
                <span>
                  <span className="name">{names[name]}</span>
                  <span className="value" data-testid={`bench-${name}`}>{fixed(valueOf(scores, name), 2)}</span>{" "}
                  <span className={rose && copied ? "accent" : "muted"}>{rose ? t("↑ higher", "↑ 上升") : fell ? t("↓ lower", "↓ 下降") : t("= unchanged", "= 不變")}</span>
                </span>
              </button>
            );
          })}
        </div>
        <p className="note">{t("Drag any dot. This is a sketch on a plane, using straight-line distance and an RBF kernel. The study uses cosine distance between text vectors.", "拖動任何一點。這是平面示意圖，用直線距離和 RBF 核。正式研究用的是文字向量的餘弦距離。")}</p>
      </div>
    </div>
  );
}
