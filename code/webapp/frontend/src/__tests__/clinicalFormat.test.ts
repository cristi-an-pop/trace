import { describe, expect, it } from "vitest";
import {
  computeNiceYAxis,
  formatAxisTick,
  formatCleanDelta,
  formatDateSpan,
  formatReadableDate,
  formatUcumUnit,
  formatValueDisplay,
  humanizeClinicalLabel,
  splitProseWithDates,
} from "@/lib/clinicalFormat";

describe("clinicalFormat lossless display normalizers", () => {
  it("humanizes verbose LOINC panels, specimen tails, and SNOMED tags", () => {
    expect(humanizeClinicalLabel("Blood pressure panel with all children optional")).toBe("Blood Pressure");
    expect(humanizeClinicalLabel("Creatinine [Mass/volume] in Serum or Plasma")).toBe("Creatinine");
    expect(humanizeClinicalLabel("Leukocytes [#/volume] in Blood by Automated count")).toBe("Leukocytes");
    expect(humanizeClinicalLabel("Essential hypertension (disorder)")).toBe("Essential hypertension");
    expect(humanizeClinicalLabel("Glomerular filtration rate/1.73 sq M.predicted [Volume Rate/Area]")).toBe("eGFR");
  });

  it("formats UCUM units and composite values cleanly", () => {
    expect(formatUcumUnit("mm[Hg]")).toBe("mmHg");
    expect(formatUcumUnit("10*3/uL")).toBe("×10³/µL");
    expect(formatUcumUnit("mL/min/{1.73_m2}")).toBe("mL/min/1.73m²");
    expect(formatUcumUnit("kg/m2")).toBe("kg/m²");
    expect(formatValueDisplay("107 / 74 mm[Hg]")).toBe("107 / 74 mmHg");
  });

  it("formats ISO-8601 dates without timezone drift and splits prose cleanly", () => {
    expect(formatReadableDate("2016-12-25T16:12:51+00:00")).toBe("Dec 25, 2016");
    expect(formatDateSpan("2016-12-25T16:12:51+00:00", "2025-12-08T09:15:00Z")).toBe("Dec 2016 – Dec 2025");

    const segs = splitProseWithDates(
      "Earliest BP was 102 / 77 mm[Hg] on 2016-12-25T16:12:51+00:00 and latest on 2025-12-08.",
    );
    expect(segs.filter((s) => s.kind === "date")).toEqual([
      { kind: "date", raw: "2016-12-25T16:12:51+00:00", display: "Dec 25, 2016" },
      { kind: "date", raw: "2025-12-08", display: "Dec 8, 2025" },
    ]);
    expect(segs[0].display).toBe("Earliest BP was 102 / 77 mmHg on ");
    expect(segs[0].raw).toBe("Earliest BP was 102 / 77 mm[Hg] on ");
    expect(segs[2].display).toBe(" and latest on ");
  });

  it("snaps Y-axis bounds to clean rounded intervals and formats signed deltas", () => {
    const bpAxis = computeNiceYAxis(71, 112, 4);
    expect(bpAxis.ticks).toEqual([120, 100, 80, 60]);
    expect(bpAxis.ticks.every((t) => t % 20 === 0)).toBe(true);
    expect(bpAxis.ticks.map(formatAxisTick)).toEqual(["120", "100", "80", "60"]);

    expect(formatCleanDelta("+5")).toBe("+5");
    expect(formatCleanDelta("-3")).toBe("−3");
    expect(formatCleanDelta("0")).toBe("0");
  });
});
