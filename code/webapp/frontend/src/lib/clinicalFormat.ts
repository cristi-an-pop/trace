/**
 * Display-only clinical normalizers for calm Linear / Apple Health presentation.
 * Raw LOINC names, UCUM units, and ISO-8601 strings are always preserved verbatim
 * for hover tooltips, copy-raw, and the RFC 6901 Source Inspector.
 */

const MONTHS_SHORT = [
  "Jan",
  "Feb",
  "Mar",
  "Apr",
  "May",
  "Jun",
  "Jul",
  "Aug",
  "Sep",
  "Oct",
  "Nov",
  "Dec",
];

/**
 * Trim verbose LOINC boilerplate for calm headings while preserving core clinical meaning.
 * Example: "Blood pressure panel with all children optional" -> "Blood Pressure"
 * Example: "Creatinine [Mass/volume] in Serum or Plasma" -> "Creatinine"
 */
export function humanizeClinicalLabel(raw?: string | null): string {
  const input = (raw || "").trim();
  if (!input) return "";

  let s = input
    // Strip "panel with all children optional" / "with all children optional"
    .replace(/\s+panel\s+with\s+all\s+children\s+optional\b/gi, "")
    .replace(/\s+with\s+all\s+children\s+optional\b/gi, "")
    // Strip LOINC property brackets e.g. [Mass/volume], [Volume Rate/Area], [Moles/volume]
    .replace(/\s*\[[^\]]+\]/g, "")
    // Strip specimen/method tails e.g. "in Serum or Plasma", "in Blood by Automated count"
    .replace(
      /\s+in\s+(?:Serum,\s*Plasma\s+or\s+Blood|Serum\s+or\s+Plasma|Arterial\s+blood|Venous\s+blood|Capillary\s+blood|Whole\s+blood|Blood|Urine|Red\s+Blood\s+Cells|Body\s+fluid|Stool|Sputum)(?:\s+by\s+.*)?$/i,
      "",
    )
    .replace(/\s+by\s+(?:Automated\s+count|Creatinine-based\s+formula.*|HPLC|Immunoassay|Calculated|Estimated|Test\s+strip).*$/i, "")
    // Strip SNOMED trailing semantic tags like (disorder), (finding), (procedure)
    .replace(/\s+\((?:disorder|finding|procedure|situation|substance|regime\/therapy|environment)\)\s*$/i, "")
    .replace(/\s+/g, " ")
    .replace(/[\s,;-]+$/, "")
    .trim();

  if (!s) return input;

  // Clean well-known clinical heading casing
  const lower = s.toLowerCase();
  if (lower === "blood pressure") return "Blood Pressure";
  if (lower === "systolic blood pressure") return "Systolic Blood Pressure";
  if (lower === "diastolic blood pressure") return "Diastolic Blood Pressure";
  if (lower === "body mass index" || lower === "body mass index (bmi)") return "Body Mass Index";
  if (lower === "body weight") return "Body Weight";
  if (lower === "body height") return "Body Height";
  if (lower === "heart rate") return "Heart Rate";
  if (lower === "respiratory rate") return "Respiratory Rate";
  if (lower === "oxygen saturation") return "Oxygen Saturation";
  if (lower.startsWith("glomerular filtration rate")) return "eGFR";
  if (lower.includes("hemoglobin a1c") || lower.includes("hba1c")) return "Hemoglobin A1c";

  return s;
}

/** Short series label for BP / dual-component inline legends. */
export function shortComponentLabel(raw?: string | null, code?: string | null): string {
  const c = (code || "").trim();
  const low = (raw || "").toLowerCase();
  if (c === "8480-6" || low.includes("systolic")) return "Systolic";
  if (c === "8462-4" || low.includes("diastolic")) return "Diastolic";
  return humanizeClinicalLabel(raw);
}

/**
 * Format UCUM bracket/asterisk syntax into readable clinical units.
 * Example: "mm[Hg]" -> "mmHg", "10*3/uL" -> "×10³/µL", "kg/m2" -> "kg/m²"
 */
export function formatUcumUnit(raw?: string | null): string {
  const u = (raw || "").trim();
  if (!u) return "";

  const exact: Record<string, string> = {
    "mm[Hg]": "mmHg",
    "10*3/uL": "×10³/µL",
    "10*3/µL": "×10³/µL",
    "10*6/uL": "×10⁶/µL",
    "10*6/µL": "×10⁶/µL",
    "mL/min/{1.73_m2}": "mL/min/1.73m²",
    "mL/min/1.73m2": "mL/min/1.73m²",
    "kg/m2": "kg/m²",
    "Cel": "°C",
    "[degF]": "°F",
    "{beats}/min": "bpm",
    "{breaths}/min": "/min",
    "{score}": "pts",
    "[lb_av]": "lb",
    "[in_i]": "in",
    "uIU/mL": "µIU/mL",
    "ug/dL": "µg/dL",
    "ug/L": "µg/L",
    "umol/L": "µmol/L",
  };
  if (exact[u]) return exact[u];

  return u
    .replace(/mm\[Hg\]/g, "mmHg")
    .replace(/10\*3/g, "×10³")
    .replace(/10\*6/g, "×10⁶")
    .replace(/\/uL\b/g, "/µL")
    .replace(/\bug\//g, "µg/")
    .replace(/\bumol\//g, "µmol/")
    .replace(/\{1\.73_m2\}/g, "1.73m²")
    .replace(/\{score\}/g, "pts")
    .replace(/\{([^}]+)\}/g, "$1")
    .replace(/\[([^\]]+)\]/g, "$1");
}

/** Replace raw UCUM bracket units inside inline text without stripping leading/trailing whitespace. */
function formatInlineUcumText(raw: string): string {
  return raw
    .replace(/mm\[Hg\]/g, "mmHg")
    .replace(/10\*3\/uL/g, "×10³/µL")
    .replace(/10\*6\/uL/g, "×10⁶/µL")
    .replace(/mL\/min\/\{1\.73_m2\}/g, "mL/min/1.73m²")
    .replace(/\{score\}/g, "pts")
    .replace(/\{beats\}\/min/g, "bpm")
    .replace(/\bkg\/m2\b/g, "kg/m²");
}

/** Format a composite value display like "107 / 74 mm[Hg]" -> "107 / 74 mmHg". */
export function formatValueDisplay(raw?: string | null): string {
  const s = (raw || "").trim();
  if (!s) return "";
  return formatInlineUcumText(s);
}

/** Parse YYYY-MM-DD prefix without local-timezone date drift. */
function parseIsoDateParts(iso?: string | null): { y: number; m: number; d: number } | null {
  if (!iso) return null;
  const m = iso.match(/^(\d{4})-(\d{2})(?:-(\d{2}))?/);
  if (!m) return null;
  const y = Number(m[1]);
  const mo = Number(m[2]);
  const d = m[3] ? Number(m[3]) : 1;
  if (mo < 1 || mo > 12 || d < 1 || d > 31) return null;
  return { y, m: mo, d };
}

/** Format "2016-12-25T16:12:51+00:00" -> "Dec 25, 2016". */
export function formatReadableDate(iso?: string | null): string {
  const parts = parseIsoDateParts(iso);
  if (!parts) return iso || "";
  return `${MONTHS_SHORT[parts.m - 1]} ${parts.d}, ${parts.y}`;
}

/** Format "2016-12-25T16:12:51+00:00" -> "Dec 2016" for concise axis/header spans. */
export function formatMonthYear(iso?: string | null): string {
  const parts = parseIsoDateParts(iso);
  if (!parts) return iso || "";
  return `${MONTHS_SHORT[parts.m - 1]} ${parts.y}`;
}

/** Format a clean date span like "Dec 2016 – Dec 2025" or single "Dec 2016". */
export function formatDateSpan(earliestIso?: string | null, latestIso?: string | null): string {
  const a = formatMonthYear(earliestIso);
  const b = formatMonthYear(latestIso);
  if (!a && !b) return "";
  if (!b || a === b) return a || b;
  return `${a} – ${b}`;
}

/** Compute clean rounded Y-axis bounds & ticks (multiples of 1, 2, 5, 10, 20, 25, 50...). */
export function computeNiceYAxis(rawMin: number, rawMax: number, desiredTicks = 4): {
  min: number;
  max: number;
  ticks: number[];
} {
  if (!Number.isFinite(rawMin) || !Number.isFinite(rawMax)) {
    return { min: 0, max: 100, ticks: [100, 50, 0] };
  }
  let lo = rawMin;
  let hi = rawMax;
  if (lo === hi) {
    const pad = Math.abs(lo) > 10 ? 10 : Math.abs(lo) > 1 ? 1 : 0.5;
    lo -= pad;
    hi += pad;
  }

  const rawRange = hi - lo;
  const roughStep = rawRange / Math.max(desiredTicks - 1, 2);
  const mag = Math.pow(10, Math.floor(Math.log10(roughStep)));
  const norm = roughStep / mag;

  let niceNorm: number;
  if (norm <= 1) niceNorm = 1;
  else if (norm <= 2) niceNorm = 2;
  else if (norm <= 2.5) niceNorm = 2.5;
  else if (norm <= 5) niceNorm = 5;
  else niceNorm = 10;

  const step = niceNorm * mag;
  let minTick = Math.floor(lo / step) * step;
  let maxTick = Math.ceil(hi / step) * step;

  // Give a tiny bit of breathing room if points touch top/bottom edge exactly
  if (rawMin - minTick < step * 0.15 && minTick - step >= 0) {
    minTick -= step;
  }
  if (maxTick - rawMax < step * 0.15) {
    maxTick += step;
  }

  const ticks: number[] = [];
  const count = Math.min(8, Math.round((maxTick - minTick) / step) + 1);
  for (let i = 0; i < count; i++) {
    const v = maxTick - i * step;
    // Eliminate float epsilon artifacts like 1.2000000000000002
    ticks.push(Number(v.toPrecision(10)));
  }

  return {
    min: ticks[ticks.length - 1],
    max: ticks[0],
    ticks,
  };
}

/** Format a rounded Y-axis tick cleanly (integer if whole, else up to 1-2 decimals). */
export function formatAxisTick(val: number): string {
  if (Math.abs(val - Math.round(val)) < 1e-6) return String(Math.round(val));
  const fixed = Math.abs(val) < 10 ? val.toFixed(1) : val.toFixed(0);
  return fixed.replace(/\.0$/, "");
}

/** Format signed numeric delta cleanly with true Unicode minus sign for negative values. */
export function formatCleanDelta(signedDelta?: string | null): string {
  if (!signedDelta) return "";
  if (signedDelta === "0" || signedDelta === "+0" || signedDelta === "-0") return "0";
  if (signedDelta.startsWith("-")) return `−${signedDelta.slice(1)}`;
  return signedDelta;
}

/** Tokenize prose into plain strings and ISO-8601 timestamp segments for display-only formatting. */
const PROSE_ISO_RE = /\b(\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?)\b/g;

export interface ProseSegment {
  kind: "text" | "date";
  raw: string;
  display: string;
}

export function splitProseWithDates(text: string): ProseSegment[] {
  if (!text) return [];
  const out: ProseSegment[] = [];
  let lastIndex = 0;
  PROSE_ISO_RE.lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = PROSE_ISO_RE.exec(text)) !== null) {
    if (match.index > lastIndex) {
      const seg = text.slice(lastIndex, match.index);
      out.push({ kind: "text", raw: seg, display: formatInlineUcumText(seg) });
    }
    const rawIso = match[1];
    out.push({
      kind: "date",
      raw: rawIso,
      display: formatReadableDate(rawIso),
    });
    lastIndex = match.index + rawIso.length;
  }
  if (lastIndex < text.length) {
    const tail = text.slice(lastIndex);
    out.push({ kind: "text", raw: tail, display: formatInlineUcumText(tail) });
  }
  return out;
}
