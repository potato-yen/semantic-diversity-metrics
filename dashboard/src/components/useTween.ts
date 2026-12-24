import { useCallback, useEffect, useRef, useState } from "react";

/**
 * Runs one display animation at a time. onFrame gets the elapsed share from 0 to 1 and always ends
 * with exactly 1. With reduced motion it jumps straight to the end.
 */
export function useTween() {
  const frame = useRef(0);
  const [moving, setMoving] = useState(false);
  useEffect(() => () => cancelAnimationFrame(frame.current), []);
  const stop = useCallback(() => { cancelAnimationFrame(frame.current); setMoving(false); }, []);
  const start = useCallback((milliseconds: number, onFrame: (share: number) => void) => {
    cancelAnimationFrame(frame.current);
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) { setMoving(false); onFrame(1); return; }
    setMoving(true);
    const began = performance.now();
    const step = (now: number) => {
      const share = Math.min(1, Math.max(0, (now - began) / milliseconds));
      onFrame(share);
      if (share < 1) frame.current = requestAnimationFrame(step); else setMoving(false);
    };
    frame.current = requestAnimationFrame(step);
  }, []);
  return { moving, start, stop };
}
export const easeOut = (share: number) => 1 - (1 - share) ** 3;
export const easeInOut = (share: number) => (share < 0.5 ? 2 * share * share : 1 - 2 * (1 - share) ** 2);
