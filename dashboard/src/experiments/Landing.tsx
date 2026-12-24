import { useEffect, useRef } from "react";
import { Link } from "react-router-dom";
import { Preferences } from "../app/Layout";
import { usePreferences } from "../i18n/locale";

const GAP = 38, LENGTH = 17;

/** A field of unit vectors that turn toward one point: the pointer, or a slow virtual point when idle. */
function VectorField({ theme }: { theme: string }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const node = canvas.current, context = node?.getContext("2d");
    if (!node || !context) return;
    const still = matchMedia("(prefers-reduced-motion: reduce)");
    const styles = getComputedStyle(document.documentElement);
    const ink = styles.getPropertyValue("--ink").trim();
    let arrows: { x: number; y: number; angle: number; fade: number }[] = [];
    let width = 0, height = 0, frame = 0, last = 0, pointerUntil = 0;
    let target = { x: 0, y: 0 };

    const paint = (ease: number) => {
      context.clearRect(0, 0, width, height);
      context.strokeStyle = context.fillStyle = ink;
      context.lineWidth = 1.3;
      const reach = Math.max(260, Math.min(width, height) * 0.6);
      for (const arrow of arrows) {
        const dx = target.x - arrow.x, dy = target.y - arrow.y;
        const goal = Math.atan2(dy, dx);
        arrow.angle += Math.atan2(Math.sin(goal - arrow.angle), Math.cos(goal - arrow.angle)) * ease;
        const near = Math.max(0, 1 - Math.hypot(dx, dy) / reach);
        context.globalAlpha = (0.36 + 0.54 * near * near) * arrow.fade;
        const c = Math.cos(arrow.angle), s = Math.sin(arrow.angle), h = LENGTH / 2;
        const tipX = arrow.x + c * h, tipY = arrow.y + s * h;
        context.beginPath();
        context.moveTo(arrow.x - c * h, arrow.y - s * h);
        context.lineTo(tipX, tipY);
        context.moveTo(tipX - 5 * Math.cos(arrow.angle - 0.5), tipY - 5 * Math.sin(arrow.angle - 0.5));
        context.lineTo(tipX, tipY);
        context.lineTo(tipX - 5 * Math.cos(arrow.angle + 0.5), tipY - 5 * Math.sin(arrow.angle + 0.5));
        context.stroke();
      }
      context.globalAlpha = 1;
    };
    const wander = (time: number) => ({
      x: width * (0.5 + 0.36 * Math.sin(time / 5200)), y: height * (0.5 + 0.36 * Math.sin(time / 3900 + 1.1)),
    });
    const tick = (time: number) => {
      frame = requestAnimationFrame(tick);
      if (time - last < 30) return; // About 30 frames per second is enough and keeps phones cool.
      last = time;
      if (time > pointerUntil) {
        const goal = wander(time);
        target = { x: target.x + (goal.x - target.x) * 0.04, y: target.y + (goal.y - target.y) * 0.04 };
      }
      paint(0.12);
    };
    const start = () => {
      cancelAnimationFrame(frame);
      if (still.matches) paint(1);
      else if (!document.hidden) frame = requestAnimationFrame(tick);
    };
    const resize = () => {
      width = node.clientWidth; height = node.clientHeight;
      const ratio = Math.min(2, devicePixelRatio || 1);
      node.width = width * ratio; node.height = height * ratio;
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      target = { x: width * 0.72, y: height * 0.3 };
      const columns = Math.ceil(width / GAP), rows = Math.ceil(height / GAP);
      const halfWidth = Math.min(470, width * 0.46), halfHeight = width < 600 ? 190 : 170;
      arrows = Array.from({ length: columns * rows }, (_, i) => {
        const x = ((i % columns) + 0.5) * (width / columns), y = (Math.floor(i / columns) + 0.5) * (height / rows);
        // Arrows fade out behind the title so the text always has full contrast.
        const inside = Math.hypot((x - width / 2) / halfWidth, (y - height / 2) / halfHeight);
        return { x, y, angle: Math.atan2(target.y - y, target.x - x), fade: Math.min(1, Math.max(0, (inside - 0.85) * 2.2)) };
      });
      start();
    };
    const move = (event: PointerEvent) => {
      target = { x: event.clientX, y: event.clientY };
      pointerUntil = performance.now() + 1600;
      if (still.matches) paint(1);
    };
    resize();
    const observer = new ResizeObserver(resize);
    observer.observe(node);
    window.addEventListener("pointermove", move, { passive: true });
    window.addEventListener("pointerdown", move, { passive: true });
    document.addEventListener("visibilitychange", start);
    still.addEventListener("change", start);
    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerdown", move);
      document.removeEventListener("visibilitychange", start);
      still.removeEventListener("change", start);
    };
  }, [theme]);
  return <canvas ref={canvas} aria-hidden="true" />;
}

export function Landing() {
  const { t, theme } = usePreferences();
  useEffect(() => { document.title = "Semantic Diversity Metrics"; }, []);
  return (
    <div className="landing">
      <VectorField theme={theme} />
      <header><Preferences /></header>
      <main>
        <h1>Semantic Diversity Metrics</h1>
        <p>{t("What do diversity scores really measure?", "多樣性分數，究竟衡量了什麼？")}</p>
        <Link to="/overview" className="enter">{t("Explore the research", "探索研究")}</Link>
      </main>
    </div>
  );
}
