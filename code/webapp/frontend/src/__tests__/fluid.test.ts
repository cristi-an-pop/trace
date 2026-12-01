import { describe, expect, it } from "vitest";
import { computeVelocity, projectMomentum, rubberband } from "@/lib/fluid";

describe("Apple Fluid Motion Math", () => {
  it("computes exponential momentum projection accurately", () => {
    expect(projectMomentum(0)).toBe(0);
    // (1000 / 1000) * 0.998 / (1 - 0.998) = 499
    expect(projectMomentum(1000, 0.998)).toBeCloseTo(499, 2);
    expect(projectMomentum(-500, 0.998)).toBeCloseTo(-249.5, 2);
    expect(Math.abs(projectMomentum(800, 0.998))).toBeGreaterThan(Math.abs(projectMomentum(400, 0.998)));
  });

  it("applies progressive rubber-band damping strictly below overshoot", () => {
    expect(rubberband(0, 500)).toBe(0);
    const small = rubberband(20, 500);
    const large = rubberband(200, 500);
    expect(small).toBeGreaterThan(0);
    expect(small).toBeLessThan(20);
    expect(large).toBeGreaterThan(small);
    expect(large).toBeLessThan(200);
    expect(rubberband(-50, 500)).toBeCloseTo(-rubberband(50, 500), 5);
  });

  it("computes pointer velocity across trailing samples", () => {
    const v = computeVelocity([
      { pos: 100, time: 10 },
      { pos: 140, time: 30 },
      { pos: 200, time: 60 },
    ]);
    // 100px over 50ms = 2000 px/s
    expect(v).toBeCloseTo(2000, 1);
  });
});
