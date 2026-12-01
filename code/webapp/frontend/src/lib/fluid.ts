/**
 * Apple WWDC "Designing Fluid Interfaces" physical motion primitives
 * translated to the web platform.
 */

export const SPRING_DEFAULT = {
  type: "spring" as const,
  bounce: 0,
  duration: 0.38,
};

export const SPRING_SNAPPY = {
  type: "spring" as const,
  bounce: 0,
  duration: 0.28,
};

export const SPRING_MOMENTUM = {
  type: "spring" as const,
  bounce: 0.16,
  duration: 0.34,
};

/**
 * Exponential-decay momentum projection shipped by Apple UIScrollView / fluid sheets:
 *   project(v) = (v / 1000) * d / (1 - d)
 * where v is release velocity in px/sec and d is deceleration rate (0.998 standard, 0.99 snappy).
 */
export function projectMomentum(initialVelocityPxPerSec: number, decelerationRate = 0.998): number {
  if (!Number.isFinite(initialVelocityPxPerSec) || decelerationRate <= 0 || decelerationRate >= 1) {
    return 0;
  }
  return ((initialVelocityPxPerSec / 1000) * decelerationRate) / (1 - decelerationRate);
}

/**
 * Soft boundary rubber-banding:
 *   rubberband(x, d) = (x * d * c) / (d + c * |x|)
 * Progressively resists overshoot rather than hitting a hard brick wall.
 */
export function rubberband(overshootPx: number, dimensionPx: number, constant = 0.55): number {
  if (!Number.isFinite(overshootPx) || dimensionPx <= 0) return 0;
  return (overshootPx * dimensionPx * constant) / (dimensionPx + constant * Math.abs(overshootPx));
}

export interface PointerSample {
  pos: number;
  time: number; // ms
}

/** Compute trailing instantaneous velocity in px/sec from recent pointermove samples. */
export function computeVelocity(samples: PointerSample[], windowMs = 90): number {
  if (samples.length < 2) return 0;
  const latest = samples[samples.length - 1];
  let anchor = samples[0];
  for (let i = samples.length - 2; i >= 0; i--) {
    if (latest.time - samples[i].time <= windowMs) {
      anchor = samples[i];
    } else {
      break;
    }
  }
  const dt = latest.time - anchor.time;
  if (dt <= 0) return 0;
  return ((latest.pos - anchor.pos) / dt) * 1000;
}
