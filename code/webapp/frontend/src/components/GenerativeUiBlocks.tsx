import React, { useEffect, useId, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Calendar,
  CheckCircle2,
  FileText,
  GitBranch,
  HeartPulse,
  Pill,
  ShieldAlert,
  ShieldCheck,
  Stethoscope,
} from "lucide-react";
import {
  ActiveSnapshotCardBlock,
  DeclarativeUiBlock,
  EpisodeChildItem,
  EpisodeTimelineBlock,
  ProofCertificateItem,
  ProofCertificatesBlock,
  TemporalSeriesChartBlock,
  TemporalSeriesPoint,
} from "@/lib/api";

type TemporalSeriesEntry = TemporalSeriesChartBlock["series"][number];
import {
  computeNiceYAxis,
  formatAxisTick,
  formatCleanDelta,
  formatDateSpan,
  formatMonthYear,
  formatReadableDate,
  formatUcumUnit,
  formatValueDisplay,
  humanizeClinicalLabel,
  shortComponentLabel,
} from "@/lib/clinicalFormat";

const SERIES_STROKE = [
  "var(--accent-blue)",
  "var(--accent-teal)",
  "var(--accent-amber)",
];

function sortClinicalSeries(series: TemporalSeriesEntry[]): TemporalSeriesEntry[] {
  return [...series].sort((a, b) => {
    const rank = (s: TemporalSeriesEntry) => {
      const code = (s.code || "").trim();
      const low = (s.display || "").toLowerCase();
      if (code === "8480-6" || low.includes("systolic")) return 0;
      if (code === "8462-4" || low.includes("diastolic")) return 1;
      return 2;
    };
    return rank(a) - rank(b);
  });
}

function formatFullDateTime(iso: string): string {
  if (!iso) return "Timestamp unavailable";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  try {
    return new Intl.DateTimeFormat("en-US", {
      year: "numeric",
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
      timeZoneName: "short",
    }).format(d);
  } catch {
    return formatReadableDate(iso);
  }
}

function roleBadgeStyle(role: TemporalSeriesPoint["role"]): string {
  if (role === "Same-Time Collision") {
    return "border-amber-500/35 bg-amber-500/12 text-[var(--accent-amber)]";
  }
  if (role === "Latest") {
    return "border-blue-500/30 bg-blue-500/10 text-[var(--accent-blue)]";
  }
  if (role === "Earliest") {
    return "border-emerald-500/30 bg-emerald-500/10 text-[var(--accent-green)]";
  }
  return "border-[var(--border-subtle)] bg-black/[0.03] text-[var(--fg-secondary)] dark:bg-white/[0.05]";
}

export function TemporalSeriesChartBlockView({
  block,
  onInspectEntry,
}: {
  block: TemporalSeriesChartBlock;
  onInspectEntry: (entryIndex: number, pointer?: string) => void;
}) {
  const [hovered, setHovered] = useState<{
    seriesIdx: number;
    point: TemporalSeriesPoint;
    x: number;
    y: number;
    xPct: number;
    yPct: number;
  } | null>(null);
  const tooltipId = useId();

  useEffect(() => {
    if (!hovered) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setHovered(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [hovered]);

  const seriesList = useMemo(() => sortClinicalSeries(block.series || []), [block.series]);
  const allPoints = useMemo(() => seriesList.flatMap((s) => s.points || []), [seriesList]);

  const isBpPanel = useMemo(
    () =>
      seriesList.length === 2 &&
      (seriesList[0].code === "8480-6" || /systolic/i.test(seriesList[0].display)) &&
      (seriesList[1].code === "8462-4" || /diastolic/i.test(seriesList[1].display)),
    [seriesList],
  );

  const displayTitle = humanizeClinicalLabel(block.title) || block.title;
  const rawUnit = block.unit || seriesList[0]?.unit || "";
  const unitDisplay = formatUcumUnit(rawUnit);
  const readingCount = seriesList[0]?.count || allPoints.length;

  const w = 600;
  const h = 192;
  const padLeft = 40;
  const padRight = 14;
  const padTop = 14;
  const padBottom = 28;
  const plotW = w - padLeft - padRight;
  const plotH = h - padTop - padBottom;

  const { yAxis, plottedSeries, pairedStems, xTicks, dateSpan } = useMemo(() => {
    const vals = allPoints.map((p) => p.numeric_value).filter((v) => Number.isFinite(v));
    const rawMin = vals.length ? Math.min(...vals) : 0;
    const rawMax = vals.length ? Math.max(...vals) : 100;
    const niceY = computeNiceYAxis(rawMin, rawMax, 4);
    const lo = niceY.min;
    const hi = niceY.max;
    const vSpan = hi - lo || 1;

    const times = allPoints.map((p) => Date.parse(p.time)).filter((t) => Number.isFinite(t));
    const tMin = times.length ? Math.min(...times) : 0;
    const tMax = times.length ? Math.max(...times) : 1;
    const useTimestamps = times.length >= 2 && tMax > tMin;

    const plotted = seriesList.map((s) => {
      const pts = s.points || [];
      const coords = pts.map((pt, idx) => {
        const parsedT = Date.parse(pt.time);
        const xRatio =
          useTimestamps && Number.isFinite(parsedT)
            ? (parsedT - tMin) / (tMax - tMin)
            : pts.length <= 1
              ? 0.5
              : idx / (pts.length - 1);
        const x = padLeft + xRatio * plotW;
        const y = padTop + plotH - ((pt.numeric_value - lo) / vSpan) * plotH;
        return {
          point: pt,
          x,
          y,
          xRatio,
          xPct: (x / w) * 100,
          yPct: (y / h) * 100,
        };
      });
      return {
        series: s,
        coords,
        polyline: coords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" "),
      };
    });

    // Paired vertical connector stems linking Systolic & Diastolic points from the same visit/observation
    const stems: Array<{
      key: string;
      x: number;
      y1: number;
      y2: number;
      entryIndex: number;
      time: string;
    }> = [];
    if (isBpPanel && plotted.length === 2) {
      const diaByEntry = new Map<number, (typeof plotted)[1]["coords"][number]>();
      const diaByTime = new Map<string, (typeof plotted)[1]["coords"][number]>();
      for (const c of plotted[1].coords) {
        if (!diaByEntry.has(c.point.entry_index)) diaByEntry.set(c.point.entry_index, c);
        if (c.point.time && !diaByTime.has(c.point.time)) diaByTime.set(c.point.time, c);
      }
      for (const sysC of plotted[0].coords) {
        const diaC = diaByEntry.get(sysC.point.entry_index) || diaByTime.get(sysC.point.time);
        if (diaC) {
          stems.push({
            key: `stem-${sysC.point.entry_index}-${sysC.point.time}`,
            x: sysC.x,
            y1: sysC.y,
            y2: diaC.y,
            entryIndex: sysC.point.entry_index,
            time: sysC.point.time,
          });
        }
      }
    }

    // Concise non-overlapping X-axis month-year ticks
    const sortedIso = Array.from(new Set(allPoints.map((p) => p.time).filter(Boolean))).sort();
    const firstIso = sortedIso[0] || "";
    const lastIso = sortedIso[sortedIso.length - 1] || "";
    const span = formatDateSpan(firstIso, lastIso);

    const computedXTicks: Array<{
      key: string;
      x: number;
      label: string;
      anchor: "start" | "middle" | "end";
    }> = [];

    const firstLabel = formatMonthYear(firstIso);
    const lastLabel = formatMonthYear(lastIso);
    if (firstLabel) {
      computedXTicks.push({ key: "x-first", x: padLeft, label: firstLabel, anchor: "start" });
    }
    if (useTimestamps && sortedIso.length >= 4) {
      let prevRatio = 0;
      const usedLabels = new Set([firstLabel, lastLabel]);
      for (let i = 1; i < sortedIso.length - 1; i++) {
        const iso = sortedIso[i];
        const parsed = Date.parse(iso);
        if (!Number.isFinite(parsed)) continue;
        const ratio = (parsed - tMin) / (tMax - tMin);
        const lbl = formatMonthYear(iso);
        if (ratio - prevRatio >= 0.22 && 1 - ratio >= 0.22 && lbl && !usedLabels.has(lbl)) {
          computedXTicks.push({
            key: `x-mid-${i}`,
            x: padLeft + ratio * plotW,
            label: lbl,
            anchor: "middle",
          });
          usedLabels.add(lbl);
          prevRatio = ratio;
        }
      }
    }
    if (lastLabel && lastLabel !== firstLabel) {
      computedXTicks.push({ key: "x-last", x: w - padRight, label: lastLabel, anchor: "end" });
    }

    return {
      yAxis: niceY,
      plottedSeries: plotted,
      pairedStems: stems,
      xTicks: computedXTicks,
      dateSpan: span,
    };
  }, [allPoints, seriesList, isBpPanel, plotW, plotH]);

  const allCollisions = seriesList.flatMap((s) =>
    (s.collisions || []).map((c) => ({ ...c, seriesDisplay: s.display, code: s.code })),
  );

  const rawTitleTooltip = useMemo(() => {
    const codes = seriesList.map((s) => s.code).filter(Boolean).join(", ");
    const unitNote = rawUnit ? ` · ${rawUnit}` : "";
    return codes ? `${block.title} (LOINC ${codes}${unitNote})` : `${block.title}${unitNote}`;
  }, [block.title, seriesList, rawUnit]);

  const tooltipAlignClass =
    !hovered || (hovered.xPct >= 25 && hovered.xPct <= 75)
      ? "-translate-x-1/2"
      : hovered.xPct < 25
        ? "-translate-x-[10%]"
        : "-translate-x-[90%]";

  const ySpan = yAxis.max - yAxis.min || 1;

  return (
    <section
      aria-label={`${displayTitle} trend chart`}
      className="surface-card rounded-2xl px-4 py-3.5 space-y-3"
    >
      {/* Calm 2-Line Typographic Header (Linear / Apple Health style) */}
      <div className="space-y-1.5">
        {/* Line 1: Clean Title (left) + Muted Reading Count & Date Span (right) */}
        <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5">
          <h3
            title={rawTitleTooltip}
            className="text-sm font-semibold tracking-tight text-[var(--fg-primary)]"
          >
            {displayTitle}
          </h3>
          <span className="text-xs text-[var(--fg-secondary)] num-tabular">
            {readingCount} reading{readingCount === 1 ? "" : "s"}
            {dateSpan ? ` · ${dateSpan}` : ""}
          </span>
        </div>

        {/* Line 2: Latest Tabular Reading + Quiet Unboxed Inline Legend & Deltas */}
        {isBpPanel ? (
          <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
            <div className="flex items-baseline gap-1.5">
              <span className="text-[22px] leading-none font-semibold tracking-tight text-[var(--fg-primary)] num-tabular">
                {seriesList[0].latest.value} / {seriesList[1].latest.value}
              </span>
              {unitDisplay ? (
                <span className="text-xs font-medium text-[var(--fg-secondary)]">{unitDisplay}</span>
              ) : null}
            </div>

            <div className="flex flex-wrap items-center gap-x-3 gap-y-0.5 text-xs text-[var(--fg-secondary)] num-tabular">
              {seriesList.map((s, idx) => {
                const delta = formatCleanDelta(s.signed_delta);
                return (
                  <span
                    key={`${s.code}-${idx}`}
                    title={`${s.display}${s.code ? ` (LOINC ${s.code})` : ""}`}
                    className="inline-flex items-center gap-1.5"
                  >
                    <span
                      className="inline-block h-2 w-2 rounded-full"
                      style={{ backgroundColor: SERIES_STROKE[idx % SERIES_STROKE.length] }}
                      aria-hidden="true"
                    />
                    <span>{shortComponentLabel(s.display, s.code)}</span>
                    {delta ? (
                      <span className="font-medium text-[var(--fg-primary)]">{delta}</span>
                    ) : null}
                  </span>
                );
              })}
            </div>
          </div>
        ) : seriesList.length === 1 ? (
          <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
            <div className="flex items-baseline gap-1.5">
              <span className="text-[22px] leading-none font-semibold tracking-tight text-[var(--fg-primary)] num-tabular">
                {seriesList[0].latest.value}
              </span>
              {formatUcumUnit(seriesList[0].unit) || unitDisplay ? (
                <span className="text-xs font-medium text-[var(--fg-secondary)]">
                  {formatUcumUnit(seriesList[0].unit) || unitDisplay}
                </span>
              ) : null}
            </div>

            {seriesList[0].signed_delta !== null && seriesList[0].signed_delta !== undefined ? (
              <span className="text-xs text-[var(--fg-secondary)] num-tabular">
                <span className="font-medium text-[var(--fg-primary)]">
                  {formatCleanDelta(seriesList[0].signed_delta)}
                </span>{" "}
                {formatUcumUnit(seriesList[0].unit) || unitDisplay}
                {seriesList[0].earliest?.time ? ` since ${formatMonthYear(seriesList[0].earliest.time)}` : ""}
              </span>
            ) : null}
          </div>
        ) : (
          <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1 text-xs num-tabular">
            {seriesList.map((s, idx) => {
              const sUnit = formatUcumUnit(s.unit);
              const delta = formatCleanDelta(s.signed_delta);
              return (
                <span
                  key={`${s.code}-${idx}`}
                  title={`${s.display}${s.code ? ` (LOINC ${s.code})` : ""}`}
                  className="inline-flex items-center gap-1.5 text-[var(--fg-secondary)]"
                >
                  <span
                    className="inline-block h-2 w-2 rounded-full"
                    style={{ backgroundColor: SERIES_STROKE[idx % SERIES_STROKE.length] }}
                    aria-hidden="true"
                  />
                  <span>{shortComponentLabel(s.display, s.code)}</span>
                  <span className="font-semibold text-[var(--fg-primary)]">
                    {s.latest.value}
                    {sUnit ? ` ${sUnit}` : ""}
                  </span>
                  {delta ? <span>({delta})</span> : null}
                </span>
              );
            })}
          </div>
        )}
      </div>

      {/* Interactive Responsive Chart + Floating Hover/Focus Tooltip */}
      <div className="relative" onMouseLeave={() => setHovered(null)}>
        <svg
          viewBox={`0 0 ${w} ${h}`}
          className="block h-48 w-full select-none overflow-visible"
          role="img"
          aria-label={`${displayTitle} time-series chart with ${allPoints.length} data points`}
        >
          {/* Rounded Y-axis hairline gridlines & crisp tick labels */}
          {yAxis.ticks.map((val, idx) => {
            const y = padTop + plotH - ((val - yAxis.min) / ySpan) * plotH;
            const isBottom = idx === yAxis.ticks.length - 1;
            return (
              <g key={`${val}-${idx}`}>
                <line
                  x1={padLeft}
                  y1={y}
                  x2={w - padRight}
                  y2={y}
                  stroke="var(--border-subtle)"
                  strokeOpacity={isBottom ? 0.95 : 0.65}
                />
                <text
                  x={padLeft - 8}
                  y={y + 3.5}
                  textAnchor="end"
                  fontSize={10.5}
                  fill="var(--fg-secondary)"
                  className="num-tabular"
                >
                  {formatAxisTick(val)}
                </text>
              </g>
            );
          })}

          {/* Subtle vertical hover hairline */}
          {hovered ? (
            <line
              x1={hovered.x}
              y1={padTop}
              x2={hovered.x}
              y2={padTop + plotH}
              stroke="var(--border-strong)"
              strokeDasharray="2 3"
              strokeOpacity={0.65}
            />
          ) : null}

          {/* Concise X-axis month-year labels */}
          {xTicks.map((tick) => (
            <text
              key={tick.key}
              x={tick.x}
              y={h - 6}
              textAnchor={tick.anchor}
              fontSize={10.5}
              fill="var(--fg-secondary)"
              className="num-tabular"
            >
              {tick.label}
            </text>
          ))}

          {/* Paired vertical connector stems linking Systolic & Diastolic BP points */}
          {pairedStems.map((stem) => {
            const active =
              hovered &&
              (hovered.point.entry_index === stem.entryIndex || hovered.point.time === stem.time);
            return (
              <line
                key={stem.key}
                data-testid="bp-connector-stem"
                x1={stem.x}
                y1={stem.y1}
                x2={stem.x}
                y2={stem.y2}
                stroke={active ? "var(--fg-secondary)" : "var(--border-strong)"}
                strokeWidth={active ? 1.75 : 1.25}
                strokeOpacity={active ? 0.85 : 0.45}
              />
            );
          })}

          {/* Crisp solid series polylines */}
          {plottedSeries.map((ps, sIdx) => {
            const stroke = SERIES_STROKE[sIdx % SERIES_STROKE.length];
            if (ps.coords.length < 2) return null;
            return (
              <polyline
                key={`line-${ps.series.code}-${sIdx}`}
                fill="none"
                stroke={stroke}
                strokeWidth={2}
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeOpacity={0.92}
                points={ps.polyline}
              />
            );
          })}

          {/* Interactive hoverable, focusable, clickable data points */}
          {plottedSeries.map((ps, sIdx) => {
            const stroke = SERIES_STROKE[sIdx % SERIES_STROKE.length];
            return ps.coords.map((c, pIdx) => {
              const pt = c.point;
              const isActive = hovered?.point.id === pt.id && hovered?.point.code === pt.code;
              const isEndpoint = pt.role === "Earliest" || pt.role === "Latest";
              const r = isActive ? 5.5 : pt.is_collision ? 5 : isEndpoint ? 4 : 3.25;
              const fill = pt.is_collision ? "var(--accent-amber)" : stroke;
              const ptUnitDisplay = formatUcumUnit(pt.unit);
              return (
                <g
                  key={`${sIdx}-${pt.id}-${pIdx}`}
                  tabIndex={0}
                  role="button"
                  aria-label={`${pt.display}: ${pt.value} ${ptUnitDisplay} on ${formatReadableDate(pt.time)} (${pt.role}, ${pt.id}). Press Enter to inspect raw FHIR record.`}
                  aria-describedby={isActive ? tooltipId : undefined}
                  className="cursor-pointer outline-none"
                  onMouseEnter={() =>
                    setHovered({ seriesIdx: sIdx, point: pt, x: c.x, y: c.y, xPct: c.xPct, yPct: c.yPct })
                  }
                  onFocus={() =>
                    setHovered({ seriesIdx: sIdx, point: pt, x: c.x, y: c.y, xPct: c.xPct, yPct: c.yPct })
                  }
                  onClick={() => onInspectEntry(pt.entry_index, pt.pointer)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      onInspectEntry(pt.entry_index, pt.pointer);
                    }
                  }}
                >
                  <circle cx={c.x} cy={c.y} r={12} fill="transparent" />
                  <circle
                    cx={c.x}
                    cy={c.y}
                    r={r}
                    fill={fill}
                    stroke="var(--bg-surface)"
                    strokeWidth={isActive ? 2.25 : 1.5}
                  />
                </g>
              );
            });
          })}
        </svg>

        {/* Floating Lossless Hover/Focus Tooltip (WCAG 1.4.13 hoverable + Escape dismissible) */}
        {hovered ? (
          <div
            id={tooltipId}
            role="tooltip"
            style={{
              left: `${hovered.xPct}%`,
              top:
                hovered.yPct > 55
                  ? `${Math.max(0, hovered.yPct - 10)}%`
                  : `${Math.min(92, hovered.yPct + 12)}%`,
            }}
            className={[
              "surface-popover absolute z-30 w-72 rounded-xl p-3 text-xs shadow-xl",
              tooltipAlignClass,
              hovered.yPct > 55 ? "-translate-y-full" : "",
            ].join(" ")}
          >
            <div className="flex items-start justify-between gap-2">
              <div className="num-tabular text-base font-semibold text-[var(--fg-primary)]">
                {hovered.point.value}{" "}
                <span className="text-xs font-medium text-[var(--fg-secondary)]">
                  {formatUcumUnit(hovered.point.unit)}
                </span>
              </div>
              <span
                className={`shrink-0 rounded-full border px-2 py-0.5 text-[10px] font-medium ${roleBadgeStyle(hovered.point.role)}`}
              >
                {hovered.point.role}
              </span>
            </div>

            {/* Lossless raw LOINC display, code, and raw UCUM unit */}
            <div className="mt-1 font-medium text-[var(--fg-primary)]">
              {hovered.point.display}
              {hovered.point.code ? (
                <span className="ml-1.5 font-mono text-[10px] text-[var(--fg-secondary)]">
                  LOINC {hovered.point.code}
                </span>
              ) : null}
            </div>

            <div className="mt-1.5 space-y-1 text-[11px] text-[var(--fg-secondary)]">
              <div className="num-tabular" title={hovered.point.time}>
                {formatFullDateTime(hovered.point.time)}
              </div>
              <div className="flex items-center justify-between gap-2">
                <span>Change vs. earliest</span>
                <strong className="font-medium text-[var(--fg-primary)] num-tabular">
                  {formatCleanDelta(hovered.point.delta_from_earliest)} {formatUcumUnit(hovered.point.unit)}
                </strong>
              </div>
              {hovered.point.unit && formatUcumUnit(hovered.point.unit) !== hovered.point.unit ? (
                <div className="flex items-center justify-between gap-2">
                  <span>Raw UCUM</span>
                  <code className="font-mono text-[10px] text-[var(--fg-primary)]">{hovered.point.unit}</code>
                </div>
              ) : null}
              <div className="flex items-center justify-between gap-2 border-t border-[var(--border-subtle)] pt-1.5">
                <code className="truncate font-mono text-[10px] text-[var(--accent-blue)]">
                  [{hovered.point.id}] {hovered.point.pointer}
                </code>
              </div>
              <div className="text-[10px] text-[var(--fg-secondary)]">
                Click point to inspect raw FHIR record
              </div>
            </div>
          </div>
        ) : null}
      </div>

      {/* Same-Timestamp Collision Warnings */}
      {allCollisions.length > 0 ? (
        <div className="flex flex-wrap gap-1.5 border-t border-[var(--border-subtle)] pt-2">
          {allCollisions.map((c, idx) => (
            <button
              key={idx}
              type="button"
              onClick={() => c.entries?.[0] !== undefined && onInspectEntry(c.entries[0], `/entry/${c.entries[0]}`)}
              className="pressable inline-flex items-center gap-1.5 rounded-lg border border-amber-500/30 bg-amber-500/[0.08] px-2 py-1 text-[11px] font-medium text-[var(--accent-amber)]"
            >
              <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              Same-time collision {formatReadableDate(c.time)}: {c.values.join(" vs ")} {formatUcumUnit(c.unit)} (
              {c.evidence_ids.join(", ")})
            </button>
          ))}
        </div>
      ) : null}
    </section>
  );
}

export function ActiveSnapshotCardBlockView({
  block,
  onInspectEntry,
}: {
  block: ActiveSnapshotCardBlock;
  onInspectEntry: (entryIndex: number, pointer?: string) => void;
}) {
  const tabDefs = useMemo(
    () =>
      [
        { key: "conditions" as const, label: "Conditions", icon: HeartPulse, items: block.sections.conditions || [] },
        { key: "medications" as const, label: "Medications", icon: Pill, items: block.sections.medications || [] },
        { key: "allergies" as const, label: "Allergies", icon: ShieldAlert, items: block.sections.allergies || [] },
        { key: "labs_vitals" as const, label: "Labs & Vitals", icon: Activity, items: block.sections.labs_vitals || [] },
        { key: "encounters" as const, label: "Encounters", icon: Calendar, items: block.sections.encounters || [] },
        { key: "notes" as const, label: "Notes", icon: FileText, items: block.sections.notes || [] },
      ].filter((t) => t.items.length > 0),
    [block.sections],
  );

  const [activeKey, setActiveKey] = useState(tabDefs[0]?.key || "conditions");
  const currentTab = tabDefs.find((t) => t.key === activeKey) || tabDefs[0];
  const baseId = useId();

  if (!currentTab) return null;

  return (
    <section
      aria-label="Active clinical snapshot overview"
      className="surface-card rounded-2xl px-4 py-3.5 space-y-3"
    >
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div className="flex items-center gap-2">
          <Stethoscope className="h-4 w-4 text-[var(--fg-secondary)]" aria-hidden="true" />
          <h3 className="text-sm font-semibold tracking-tight text-[var(--fg-primary)]">{block.title}</h3>
        </div>
        <span className="num-tabular text-xs text-[var(--fg-secondary)]">
          {block.packed_count}/{block.matched_count} records
        </span>
      </div>

      {/* Single-row accessible tablist with hairline underline indicator */}
      <div
        role="tablist"
        aria-label="Active snapshot clinical sections"
        className="flex flex-nowrap gap-1 overflow-x-auto border-b border-[var(--border-subtle)]"
      >
        {tabDefs.map((tab) => {
          const Icon = tab.icon;
          const selected = tab.key === currentTab.key;
          return (
            <button
              key={tab.key}
              id={`${baseId}-tab-${tab.key}`}
              type="button"
              role="tab"
              aria-selected={selected}
              onClick={() => setActiveKey(tab.key)}
              className={[
                "pressable relative inline-flex shrink-0 items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium transition-colors",
                selected
                  ? "border-b-2 border-[var(--fg-primary)] text-[var(--fg-primary)]"
                  : "border-b-2 border-transparent text-[var(--fg-secondary)] hover:text-[var(--fg-primary)]",
              ].join(" ")}
            >
              <Icon className="h-3.5 w-3.5" aria-hidden="true" />
              <span>{tab.label}</span>
              <span className="text-[11px] opacity-70 num-tabular">{tab.items.length}</span>
            </button>
          );
        })}
      </div>

      <div
        role="tabpanel"
        aria-labelledby={`${baseId}-tab-${currentTab.key}`}
        className="pt-0.5"
      >
        {currentTab.key === "labs_vitals" ? (
          <div className="table-wrapper">
            <table className="text-xs">
              <thead>
                <tr className="border-b border-[var(--border-subtle)] text-left text-[11px] text-[var(--fg-secondary)]">
                  <th className="py-1.5 pr-3 font-medium">Measurement</th>
                  <th className="py-1.5 pr-3 font-medium">Value</th>
                  <th className="py-1.5 pr-3 font-medium">Date</th>
                  <th className="py-1.5 text-right font-medium">Source</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {currentTab.items.map((item) => (
                  <tr key={item.id}>
                    <td className="py-1.5 pr-3 font-medium text-[var(--fg-primary)]" title={item.label}>
                      {humanizeClinicalLabel(item.label) || item.label}
                    </td>
                    <td className="py-1.5 pr-3 font-semibold text-[var(--fg-primary)] num-tabular" title={item.value || undefined}>
                      {formatValueDisplay(item.value) || "—"}
                    </td>
                    <td className="py-1.5 pr-3 text-[var(--fg-secondary)] num-tabular" title={item.date || undefined}>
                      {item.date ? formatReadableDate(item.date) : "—"}
                    </td>
                    <td className="py-1.5 text-right">
                      <button
                        type="button"
                        onClick={() => onInspectEntry(item.entry_index, item.pointer)}
                        title={item.verbalized}
                        className="font-mono text-[11px] text-[var(--accent-blue)] hover:underline"
                      >
                        {item.id}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <ul className="divide-y divide-[var(--border-subtle)] text-xs">
            {currentTab.items.map((item) => (
              <li key={item.id} className="py-2 first:pt-0 last:pb-0 space-y-1">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-2">
                    <button
                      type="button"
                      onClick={() => onInspectEntry(item.entry_index, item.pointer)}
                      title={item.verbalized}
                      className="truncate text-left font-medium text-[var(--fg-primary)] hover:text-[var(--accent-blue)] hover:underline"
                    >
                      {humanizeClinicalLabel(item.label) || item.label}
                    </button>
                    {item.status ? (
                      <span className="shrink-0 text-[11px] text-[var(--fg-secondary)]">
                        {item.status}
                      </span>
                    ) : null}
                  </div>
                  <div className="flex shrink-0 items-center gap-2 text-[11px] text-[var(--fg-secondary)] num-tabular">
                    {item.date ? <span title={item.date}>{formatReadableDate(item.date)}</span> : null}
                    <button
                      type="button"
                      onClick={() => onInspectEntry(item.entry_index, item.pointer)}
                      className="font-mono text-[11px] text-[var(--accent-blue)] hover:underline"
                    >
                      {item.id}
                    </button>
                  </div>
                </div>
                {item.dosage ? (
                  <div className="text-[11px] text-[var(--fg-secondary)]">{item.dosage}</div>
                ) : null}
                {item.preview ? (
                  <details className="rounded-lg border border-[var(--border-subtle)] px-2.5 py-1.5 text-[11px]">
                    <summary className="cursor-pointer select-none font-medium text-[var(--fg-secondary)] hover:text-[var(--fg-primary)]">
                      Preview clinical note
                    </summary>
                    <p className="mt-1 whitespace-pre-wrap leading-relaxed text-[var(--fg-primary)]">
                      {item.preview}
                    </p>
                  </details>
                ) : null}
              </li>
            ))}
          </ul>
        )}
      </div>
    </section>
  );
}

const EPISODE_GROUP_LABELS: Record<string, string> = {
  conditions: "Conditions",
  procedures: "Procedures",
  medications: "Medications",
  diagnostic_reports: "Diagnostic Reports",
  notes: "Clinical Notes",
  observations: "Observations",
  other: "Other Clinical",
};

export function EpisodeTimelineBlockView({
  block,
  onInspectEntry,
}: {
  block: EpisodeTimelineBlock;
  onInspectEntry: (entryIndex: number, pointer?: string) => void;
}) {
  const renderChild = (child: EpisodeChildItem) => (
    <div
      key={child.id}
      className="py-1.5 text-xs first:pt-0 last:pb-0"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <button
          type="button"
          onClick={() => onInspectEntry(child.entry_index, child.pointer)}
          title={child.verbalized}
          className="text-left font-medium text-[var(--fg-primary)] hover:text-[var(--accent-blue)] hover:underline"
        >
          {humanizeClinicalLabel(child.label) || child.label}
          {child.value ? (
            <span className="ml-1.5 font-normal text-[var(--fg-secondary)] num-tabular">
              {formatValueDisplay(child.value)}
            </span>
          ) : null}
        </button>
        <div className="flex items-center gap-2 text-[11px] text-[var(--fg-secondary)] num-tabular">
          {child.date ? <span title={child.date}>{formatReadableDate(child.date)}</span> : null}
          <button
            type="button"
            onClick={() => onInspectEntry(child.entry_index, child.pointer)}
            className="font-mono text-[11px] text-[var(--accent-blue)] hover:underline"
          >
            {child.id}
          </button>
        </div>
      </div>
      {child.preview ? (
        <details className="mt-1.5 rounded-lg border border-[var(--border-subtle)] px-2.5 py-1.5 text-[11px]">
          <summary className="cursor-pointer select-none font-medium text-[var(--fg-secondary)] hover:text-[var(--fg-primary)]">
            Expand note / report excerpt
          </summary>
          <p className="mt-1 whitespace-pre-wrap leading-relaxed text-[var(--fg-primary)]">{child.preview}</p>
        </details>
      ) : null}
    </div>
  );

  return (
    <section
      aria-label="2-hop clinical episode timeline"
      className="surface-card rounded-2xl px-4 py-3.5 space-y-3"
    >
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div className="flex items-center gap-2">
          <GitBranch className="h-4 w-4 text-[var(--fg-secondary)]" aria-hidden="true" />
          <h3 className="text-sm font-semibold tracking-tight text-[var(--fg-primary)]">{block.title}</h3>
        </div>
        <span className="num-tabular text-xs text-[var(--fg-secondary)]">
          {block.episodes.length} encounter{block.episodes.length === 1 ? "" : "s"} · {block.packed_count}/{block.matched_count} records
        </span>
      </div>

      {/* Seed Diagnosis / Concept Anchor Strip */}
      {block.seeds.length > 0 ? (
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-[var(--fg-secondary)]">
          <span className="text-[11px] font-medium">Anchor</span>
          {block.seeds.map((s) => (
            <button
              key={s.id}
              type="button"
              onClick={() => onInspectEntry(s.entry_index, s.pointer)}
              title={s.verbalized}
              className="inline-flex items-center gap-1 font-medium text-[var(--fg-primary)] hover:text-[var(--accent-blue)] hover:underline"
            >
              <span>{humanizeClinicalLabel(s.label) || s.label}</span>
              <code className="font-mono text-[10px] text-[var(--fg-secondary)]">[{s.id}]</code>
            </button>
          ))}
        </div>
      ) : null}

      {/* Chronological Encounter Star Cards */}
      <div className="divide-y divide-[var(--border-subtle)] border-t border-[var(--border-subtle)]">
        {block.episodes.map((ep) => (
          <div key={ep.encounter.id} className="py-3 first:pt-2.5 last:pb-0 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => onInspectEntry(ep.encounter.entry_index, ep.encounter.pointer)}
                  className="text-xs font-semibold text-[var(--fg-primary)] hover:text-[var(--accent-blue)] hover:underline"
                >
                  {humanizeClinicalLabel(ep.encounter.label) || ep.encounter.label}
                </button>
                {ep.encounter.class_code ? (
                  <span className="font-mono text-[10px] text-[var(--fg-secondary)]">
                    {ep.encounter.class_code}
                  </span>
                ) : null}
              </div>

              <div className="flex items-center gap-2 text-[11px] text-[var(--fg-secondary)] num-tabular">
                <span title={ep.encounter.date}>{formatReadableDate(ep.encounter.date)}</span>
                <button
                  type="button"
                  onClick={() => onInspectEntry(ep.encounter.entry_index, ep.encounter.pointer)}
                  className="font-mono text-[11px] text-[var(--accent-blue)] hover:underline"
                >
                  {ep.encounter.id}
                </button>
              </div>
            </div>

            <div className="space-y-2 border-l border-[var(--border-subtle)] pl-3">
              {Object.entries(ep.groups).map(([gKey, items]) => (
                <div key={gKey} className="space-y-0.5">
                  <div className="inline-flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wider text-[var(--fg-secondary)]">
                    <ArrowRight className="h-2.5 w-2.5" aria-hidden="true" />
                    {EPISODE_GROUP_LABELS[gKey] || gKey} ({items.length})
                  </div>
                  <div className="divide-y divide-[var(--border-subtle)]">{items.map(renderChild)}</div>
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>

      {block.related_records.length > 0 ? (
        <div className="space-y-1 border-t border-[var(--border-subtle)] pt-2">
          <div className="text-[11px] font-medium text-[var(--fg-secondary)]">Directly Linked Records</div>
          <div className="divide-y divide-[var(--border-subtle)]">{block.related_records.map(renderChild)}</div>
        </div>
      ) : null}
    </section>
  );
}

/**
 * Escalated proof strip — used strictly for Verified Absence proofs or critical
 * primary-operator truncations (routine COMPLETE receipts live inside Trace).
 */
export function ProofCertificatesBlockView({
  block,
  fullCertText,
  onInspectCertificate,
}: {
  block: ProofCertificatesBlock;
  fullCertText?: string;
  onInspectCertificate?: (cert: ProofCertificateItem, fullText?: string) => void;
}) {
  if (!block.certificates?.length) return null;

  return (
    <div aria-label="Escalated completeness proofs" className="space-y-1.5">
      {block.certificates.map((cert) => {
        const isAbsence = cert.status === "VERIFIED_ABSENCE";
        const isComplete = cert.status === "COMPLETE";
        const stripClass = isAbsence
          ? "border-emerald-500/25 bg-emerald-500/[0.06] text-[var(--accent-green)]"
          : isComplete
            ? "border-[var(--border-subtle)] bg-black/[0.02] text-[var(--fg-secondary)] dark:bg-white/[0.03]"
            : "border-amber-500/30 bg-amber-500/[0.07] text-[var(--accent-amber)]";

        const Icon = isAbsence ? ShieldCheck : isComplete ? CheckCircle2 : AlertTriangle;
        const statusTitle = isAbsence
          ? "Verified Absence"
          : isComplete
            ? "Complete"
            : "Partial Scope";

        return (
          <button
            key={cert.cert_id}
            type="button"
            onClick={() => onInspectCertificate?.(cert, fullCertText)}
            title={cert.summary_line || cert.scope_summary}
            className={`pressable flex w-full items-center justify-between gap-2 rounded-xl border px-3 py-2 text-left text-xs ${stripClass}`}
          >
            <span className="flex min-w-0 items-center gap-2">
              <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span className="font-semibold shrink-0">{statusTitle}</span>
              <span className="truncate text-[var(--fg-primary)]">{cert.scope_summary}</span>
            </span>
            <span className="shrink-0 font-mono text-[11px] opacity-80">{cert.cert_id}</span>
          </button>
        );
      })}
    </div>
  );
}

export function GenerativeUiBlockRenderer({
  blocks,
  fullCertText,
  onInspectEntry,
  onInspectCertificate,
}: {
  blocks: DeclarativeUiBlock[];
  fullCertText?: string;
  onInspectEntry: (entryIndex: number, pointer?: string) => void;
  onInspectCertificate?: (cert: ProofCertificateItem, fullText?: string) => void;
}) {
  if (!blocks || !blocks.length) return null;

  return (
    <div className="space-y-3">
      {blocks.map((blk) => {
        if (blk.type === "temporal_series_chart") {
          return (
            <TemporalSeriesChartBlockView
              key={blk.id}
              block={blk}
              onInspectEntry={onInspectEntry}
            />
          );
        }
        if (blk.type === "active_snapshot_card") {
          return (
            <ActiveSnapshotCardBlockView
              key={blk.id}
              block={blk}
              onInspectEntry={onInspectEntry}
            />
          );
        }
        if (blk.type === "episode_timeline") {
          return (
            <EpisodeTimelineBlockView
              key={blk.id}
              block={blk}
              onInspectEntry={onInspectEntry}
            />
          );
        }
        if (blk.type === "proof_certificates") {
          return (
            <ProofCertificatesBlockView
              key={blk.id}
              block={blk}
              fullCertText={fullCertText}
              onInspectCertificate={onInspectCertificate}
            />
          );
        }
        return null;
      })}
    </div>
  );
}
