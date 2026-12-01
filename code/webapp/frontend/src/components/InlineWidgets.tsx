import React from "react";
import { AlertTriangle, CheckCircle2, Network, Pill } from "lucide-react";
import { LabTrendSeries, MedSafetyWidget, UiWidgets } from "@/lib/api";

export function LabTrendCard({
  series,
  onInspectEntry,
}: {
  series: LabTrendSeries;
  onInspectEntry: (entryIndex: number) => void;
}) {
  const pts = series.points || [];
  const w = 440;
  const h = 76;
  const padX = 14;
  const padY = 14;

  const vals = pts.map((p) => p.numeric_value);
  const minV = vals.length ? Math.min(...vals) : 0;
  const maxV = vals.length ? Math.max(...vals) : 1;
  const span = maxV - minV || 1;

  const coords = pts.map((p, idx) => {
    const x = pts.length === 1 ? w / 2 : padX + (idx / (pts.length - 1)) * (w - padX * 2);
    const y = h - padY - ((p.numeric_value - minV) / span) * (h - padY * 2);
    return { ...p, x, y };
  });

  const polyline = coords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
  const hasCollisions = (series.collisions || []).length > 0;

  return (
    <div className="surface-card rounded-2xl p-4 space-y-2.5">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <div className="text-xs font-medium text-[var(--fg-secondary)]">
            {series.display || "Laboratory Trend"}{" "}
            {series.code ? <span className="font-mono text-[11px]">({series.code})</span> : null}
          </div>
          {series.latest ? (
            <div className="mt-0.5 flex flex-wrap items-baseline gap-2">
              <span className="num-tabular text-lg font-semibold">
                {series.latest.value} {series.unit_code}
              </span>
              {series.delta !== null && series.delta !== undefined ? (
                <span className="num-tabular text-xs text-[var(--fg-secondary)]">
                  Δ {series.delta} ({series.earliest?.time.slice(0, 10)} → {series.latest.time.slice(0, 10)})
                </span>
              ) : null}
            </div>
          ) : null}
        </div>

        <span className="num-tabular rounded-full border border-[var(--border-subtle)] px-2.5 py-0.5 text-[11px] text-[var(--fg-secondary)]">
          {series.count} UCUM readings
        </span>
      </div>

      {coords.length >= 2 ? (
        <svg
          viewBox={`0 0 ${w} ${h}`}
          className="block h-20 w-full overflow-visible"
          role="img"
          aria-label={`${series.display || "Lab"} sparkline across ${coords.length} readings`}
        >
          <polyline
            fill="none"
            stroke="var(--fg-primary)"
            strokeOpacity={0.35}
            strokeWidth={1.75}
            points={polyline}
          />
          {coords.map((pt, i) => {
            const isEndpoint = i === 0 || i === coords.length - 1;
            const fill = pt.is_collision
              ? "var(--accent-amber)"
              : isEndpoint
                ? "var(--fg-primary)"
                : "var(--fg-secondary)";
            return (
              <g
                key={`${pt.id}-${i}`}
                className="cursor-pointer"
                onClick={() => onInspectEntry(pt.entry_index)}
              >
                <title>{`${pt.time.slice(0, 10)}: ${pt.value} ${series.unit_code || ""} (${pt.id}) — click to inspect`}</title>
                <circle
                  cx={pt.x}
                  cy={pt.y}
                  r={pt.is_collision ? 5.2 : isEndpoint ? 4.4 : 3.2}
                  fill={fill}
                  stroke="var(--bg-surface)"
                  strokeWidth={1.5}
                />
              </g>
            );
          })}
        </svg>
      ) : null}

      {hasCollisions ? (
        <div className="flex flex-wrap gap-1.5 pt-0.5">
          {series.collisions.map((c, idx) => (
            <button
              key={idx}
              type="button"
              onClick={() => c.entries?.[0] !== undefined && onInspectEntry(c.entries[0])}
              className="pressable inline-flex items-center gap-1.5 rounded-full border border-amber-500/30 bg-amber-500/10 px-2.5 py-1 text-[11px] font-medium text-[var(--accent-amber)]"
            >
              <AlertTriangle className="h-3 w-3 shrink-0" aria-hidden="true" />
              Same-time collision {c.time.slice(0, 10)}: {c.values.join(" vs ")} {c.unit_code} ({c.evidence_ids.join(", ")})
            </button>
          ))}
        </div>
      ) : null}
    </div>
  );
}

export function MedicationSafetyCard({
  med,
  onInspectEntry,
}: {
  med: MedSafetyWidget;
  onInspectEntry: (entryIndex: number) => void;
}) {
  const scannedReqs = med.scanned_med_requests ?? med.scanned_meds ?? 0;
  const packedCount = med.packed_count ?? med.matched_items.length;
  const unpackedCount = med.unpacked_count ?? med.omitted_items?.length ?? 0;
  const omitted = med.omitted_items || [];

  return (
    <div className="surface-card rounded-2xl p-4 space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-xs font-semibold">
          <Pill className="h-4 w-4 text-[var(--fg-secondary)]" aria-hidden="true" />
          <span>Medication & Allergy Screening</span>
        </div>
        {med.verified_true_negative ? (
          <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/10 px-2.5 py-0.5 text-[11px] font-medium text-[var(--accent-green)]">
            <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
            Verified absence · Scanned {scannedReqs}/{scannedReqs} prescriptions · 0 matches
          </span>
        ) : (
          <span className="num-tabular text-[11px] text-[var(--fg-secondary)]">
            {packedCount} shown to model
            {unpackedCount > 0 ? ` · ${unpackedCount} more in chart` : ""} · {med.allergy_count}/{med.raw_allergy_count} allergies
          </span>
        )}
      </div>

      {med.matched_items.length > 0 ? (
        <div className="space-y-1.5">
          {unpackedCount > 0 ? (
            <div className="text-[11px] font-medium text-[var(--fg-secondary)]">
              Shown to model (in context pack):
            </div>
          ) : null}
          <ul className="divide-y divide-[var(--border-subtle)] text-xs">
            {med.matched_items.map((item) => (
              <li key={item.id} className="flex flex-wrap items-center justify-between gap-2 py-1.5 first:pt-0 last:pb-0">
                <button
                  type="button"
                  onClick={() => onInspectEntry(item.entry_index)}
                  className="text-left font-medium hover:text-[var(--accent-blue)] hover:underline"
                >
                  {item.name}
                </button>
                <div className="flex items-center gap-2 text-[11px] text-[var(--fg-secondary)] num-tabular">
                  {item.code ? <code>RxNorm {item.code}</code> : null}
                  {item.status ? <span className="rounded bg-black/[0.05] px-1.5 py-0.5 dark:bg-white/[0.08]">{item.status}</span> : null}
                  {item.date ? <span>{item.date}</span> : null}
                </div>
              </li>
            ))}
          </ul>
        </div>
      ) : unpackedCount > 0 ? (
        <p className="text-xs text-[var(--fg-secondary)]">
          No matching prescriptions fit in the current token budget ({packedCount} packed). Increase budget to inspect the records below.
        </p>
      ) : null}

      {omitted.length > 0 || unpackedCount > 0 ? (
        <details className="rounded-xl border border-[var(--border-subtle)] bg-black/[0.02] px-3 py-2 text-xs dark:bg-white/[0.03]">
          <summary className="cursor-pointer select-none font-medium text-[var(--fg-secondary)] hover:text-[var(--fg-primary)]">
            Additional {unpackedCount} matching record(s) in chart — omitted by token budget (increase budget to include)
          </summary>
          <ul className="mt-2 divide-y divide-[var(--border-subtle)]">
            {omitted.map((item) => (
              <li key={item.id} className="flex flex-wrap items-center justify-between gap-2 py-1.5 first:pt-0 last:pb-0">
                <button
                  type="button"
                  onClick={() => onInspectEntry(item.entry_index)}
                  className="text-left font-medium text-[var(--fg-secondary)] hover:text-[var(--accent-blue)] hover:underline"
                >
                  {item.name}
                </button>
                <div className="flex items-center gap-2 text-[11px] text-[var(--fg-secondary)] num-tabular">
                  <span>{item.resource_type}</span>
                  {item.status ? <span className="rounded bg-black/[0.05] px-1.5 py-0.5 dark:bg-white/[0.08]">{item.status}</span> : null}
                  {item.date ? <span>{item.date}</span> : null}
                </div>
              </li>
            ))}
          </ul>
        </details>
      ) : null}
    </div>
  );
}

export function EvidenceStrip({
  widgets,
  onOpenGraph,
}: {
  widgets: UiWidgets;
  onOpenGraph?: () => void;
}) {
  const counts = Object.entries(widgets.evidence_strip?.counts_by_type || {});
  if (!counts.length) return null;
  return (
    <div className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-[var(--border-subtle)] bg-black/[0.02] px-3.5 py-2 text-xs dark:bg-white/[0.03]">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[var(--fg-secondary)] num-tabular">
        {counts.slice(0, 5).map(([rt, n]) => (
          <span key={rt}>
            <strong className="font-medium text-[var(--fg-primary)]">{n}</strong> {rt}
          </span>
        ))}
      </div>
      {onOpenGraph ? (
        <button
          type="button"
          onClick={onOpenGraph}
          className="pressable inline-flex items-center gap-1 font-medium text-[var(--fg-secondary)] hover:text-[var(--fg-primary)]"
        >
          <Network className="h-3.5 w-3.5" aria-hidden="true" />
          Open Evidence Graph →
        </button>
      ) : null}
    </div>
  );
}
