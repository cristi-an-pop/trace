import React, { useCallback, useEffect, useRef, useState } from "react";
import { animate, motion, useMotionValue } from "motion/react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  FileCode2,
  FileText,
  Network,
  ShieldCheck,
  X,
} from "lucide-react";
import { GraphEdge, GraphNode, ProofCertificateItem, SourceInspection } from "@/lib/api";
import {
  SPRING_DEFAULT,
  SPRING_MOMENTUM,
  computeVelocity,
  PointerSample,
  projectMomentum,
  rubberband,
} from "@/lib/fluid";
import { GroundedEvidenceGraph } from "./GroundedEvidenceGraph";

export type CanvasTab = "source" | "graph";

const PANEL_WIDTH = 480;

function JsonTokenLine({ line }: { line: string }) {
  const m = line.match(/^(\s*)"([^"]+)":\s*(.*)$/);
  if (!m) {
    return <span>{line}</span>;
  }
  const [, indent, key, rest] = m;
  let valClass = "text-[var(--fg-primary)]";
  if (rest.startsWith('"')) valClass = "text-[var(--accent-green)]";
  else if (/^(true|false|null)/.test(rest)) valClass = "text-[var(--accent-amber)]";
  else if (/^-?\d/.test(rest)) valClass = "text-[var(--accent-blue)]";
  return (
    <span>
      {indent}
      <span className="text-[var(--fg-secondary)]">"{key}"</span>: <span className={valClass}>{rest}</span>
    </span>
  );
}

export function ArtifactCanvas({
  open,
  activeTab,
  onTabChange,
  loading,
  error,
  inspection,
  inspectedCertificate,
  graphData,
  onInspectEntry,
  onClose,
}: {
  open: boolean;
  activeTab: CanvasTab;
  onTabChange: (tab: CanvasTab) => void;
  loading: boolean;
  error: string | null;
  inspection: SourceInspection | null;
  inspectedCertificate?: { cert: ProofCertificateItem; fullText?: string } | null;
  graphData: { patientId: string; nodes: GraphNode[]; edges: GraphEdge[] } | null;
  onInspectEntry: (patientId: string, entryIndex: number, pointer?: string) => void;
  onClose: () => void;
}) {
  const x = useMotionValue(0);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const dragState = useRef<{
    active: boolean;
    startX: number;
    startTranslate: number;
    samples: PointerSample[];
    anim?: ReturnType<typeof animate>;
  }>({ active: false, startX: 0, startTranslate: 0, samples: [] });

  const [copied, setCopied] = useState(false);

  const animateTo = useCallback(
    (targetX: number, velocityPxSec = 0, onDone?: () => void) => {
      dragState.current.anim?.stop();
      const prefersReduced =
        typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
      if (prefersReduced) {
        x.set(targetX);
        onDone?.();
        return;
      }
      const spring = Math.abs(velocityPxSec) > 80 ? SPRING_MOMENTUM : SPRING_DEFAULT;
      dragState.current.anim = animate(x, targetX, {
        ...spring,
        velocity: velocityPxSec,
        onComplete: onDone,
      });
    },
    [x],
  );

  useEffect(() => {
    if (open) {
      dragState.current.anim?.stop();
      x.set(0);
    }
  }, [open, x]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        dragState.current.anim?.stop();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  const onGripPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if ((e.target as HTMLElement | null)?.closest("button, a, input, [role='tab']")) return;
    dragState.current.anim?.stop();
    dragState.current = {
      active: true,
      startX: e.clientX,
      startTranslate: x.get(),
      samples: [{ pos: e.clientX, time: performance.now() }],
    };
  };

  const onGripPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragState.current.active) return;
    const dx = e.clientX - dragState.current.startX;
    if (Math.abs(dx) > 8 && !e.currentTarget.hasPointerCapture?.(e.pointerId)) {
      try {
        e.currentTarget.setPointerCapture(e.pointerId);
      } catch {
        /* ignore in test env */
      }
    }
    const raw = dragState.current.startTranslate + dx;
    x.set(raw < 0 ? rubberband(raw, PANEL_WIDTH, 0.35) : raw);
    dragState.current.samples.push({ pos: e.clientX, time: performance.now() });
    if (dragState.current.samples.length > 8) dragState.current.samples.shift();
  };

  const onGripPointerUp = () => {
    if (!dragState.current.active) return;
    dragState.current.active = false;
    const v = computeVelocity(dragState.current.samples);
    const projected = x.get() + projectMomentum(v, 0.998);
    if (projected > PANEL_WIDTH * 0.4) {
      animateTo(PANEL_WIDTH, Math.max(v, 220), onClose);
    } else {
      animateTo(0, v);
    }
  };

  const copyJson = async () => {
    const payload = inspection
      ? JSON.stringify(inspection.entry, null, 2)
      : inspectedCertificate
        ? JSON.stringify(inspectedCertificate.cert, null, 2)
        : null;
    if (!payload) return;
    try {
      await navigator.clipboard.writeText(payload);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1400);
    } catch {
      /* ignore */
    }
  };

  if (!open) return null;

  const jsonLines = inspection ? JSON.stringify(inspection.entry, null, 2).split("\n") : [];
  const certObj = inspectedCertificate?.cert || null;

  return (
    <motion.aside
      aria-label="Clinical Source and Evidence Artifact Panel"
      style={{ x }}
      className="fixed inset-y-0 right-0 z-40 flex w-full max-w-[480px] flex-col border-l border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--fg-primary)] shadow-2xl lg:static lg:z-auto lg:h-dvh lg:w-[440px] xl:w-[490px] lg:shrink-0 lg:shadow-none"
    >
      {/* Mobile-only swipe-to-dismiss grip strip */}
      <div
        onPointerDown={onGripPointerDown}
        onPointerMove={onGripPointerMove}
        onPointerUp={onGripPointerUp}
        onPointerCancel={onGripPointerUp}
        className="lg:hidden flex cursor-grab justify-center pt-2 pb-1 touch-none active:cursor-grabbing"
        aria-hidden="true"
      >
        <span className="h-1 w-10 rounded-full bg-black/15 dark:bg-white/20" />
      </div>

      {/* Header bar with accessible tabs & close button */}
      <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] px-4 py-3">
        <div role="tablist" aria-label="Artifact panel views" className="flex items-center gap-1 rounded-xl bg-black/[0.04] p-0.5 dark:bg-white/[0.06]">
          <button
            type="button"
            role="tab"
            id="artifact-tab-source"
            aria-selected={activeTab === "source"}
            onClick={() => onTabChange("source")}
            className={[
              "pressable relative inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium",
              activeTab === "source"
                ? "bg-[var(--bg-surface)] text-[var(--fg-primary)] shadow-sm border-b-2 border-[var(--fg-primary)]"
                : "text-[var(--fg-secondary)] hover:text-[var(--fg-primary)]",
            ].join(" ")}
          >
            <FileCode2 className="h-3.5 w-3.5" aria-hidden="true" />
            Source Inspector
          </button>
          <button
            type="button"
            role="tab"
            id="artifact-tab-graph"
            aria-selected={activeTab === "graph"}
            disabled={!graphData?.nodes?.length}
            onClick={() => onTabChange("graph")}
            className={[
              "pressable relative inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium disabled:opacity-40",
              activeTab === "graph"
                ? "bg-[var(--bg-surface)] text-[var(--fg-primary)] shadow-sm border-b-2 border-[var(--fg-primary)]"
                : "text-[var(--fg-secondary)] hover:text-[var(--fg-primary)]",
            ].join(" ")}
          >
            <Network className="h-3.5 w-3.5" aria-hidden="true" />
            Evidence Graph
          </button>
        </div>

        <button
          ref={closeBtnRef}
          type="button"
          onClick={() => {
            dragState.current.anim?.stop();
            onClose();
          }}
          aria-label="Close artifact panel"
          className="pressable inline-flex h-8 w-8 items-center justify-center rounded-lg text-[var(--fg-secondary)] hover:bg-black/[0.05] hover:text-[var(--fg-primary)] dark:hover:bg-white/[0.07]"
        >
          <X className="h-4 w-4" aria-hidden="true" />
        </button>
      </div>

      {/* Panel Body */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {activeTab === "graph" && graphData ? (
          <div className="space-y-3">
            <GroundedEvidenceGraph
              nodes={graphData.nodes}
              edges={graphData.edges}
              onSelectEntry={(entryIdx) => {
                onTabChange("source");
                onInspectEntry(graphData.patientId, entryIdx);
              }}
            />
            <p className="text-xs text-[var(--fg-secondary)]">
              Click any FHIR entity node to inspect its unmodified raw bundle JSON and RFC 6901 pointer.
            </p>
          </div>
        ) : loading ? (
          <div className="text-xs text-[var(--fg-secondary)]">Verifying SHA-256 snapshot and loading FHIR entry…</div>
        ) : error ? (
          <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-[var(--accent-red)]">
            {error}
          </div>
        ) : certObj ? (
          <div className="space-y-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="type-title font-mono">
                {certObj.cert_id} · {certObj.op}
              </h2>
              <span
                className={[
                  "inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-medium",
                  certObj.status === "VERIFIED_ABSENCE"
                    ? "bg-emerald-500/10 text-[var(--accent-green)]"
                    : certObj.status === "COMPLETE"
                      ? "bg-blue-500/10 text-[var(--accent-blue)]"
                      : "bg-amber-500/10 text-[var(--accent-amber)]",
                ].join(" ")}
              >
                {certObj.status === "TRUNCATED" ? (
                  <AlertTriangle className="h-3 w-3" aria-hidden="true" />
                ) : (
                  <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
                )}
                {certObj.status}
              </span>
            </div>

            <div className="surface-card rounded-2xl p-3.5 space-y-2 text-xs">
              <div className="font-medium text-[var(--fg-primary)]">{certObj.scope_summary}</div>
              <div className="grid grid-cols-2 gap-2 pt-1 text-[11px] num-tabular">
                <div className="rounded-xl bg-black/[0.03] px-2.5 py-2 dark:bg-white/[0.04]">
                  <div className="text-[var(--fg-secondary)]">Scanned</div>
                  <div className="font-semibold text-[var(--fg-primary)]">
                    {certObj.scanned_count !== null && certObj.scanned_count !== undefined
                      ? certObj.scanned_count.toLocaleString()
                      : "—"}
                  </div>
                </div>
                <div className="rounded-xl bg-black/[0.03] px-2.5 py-2 dark:bg-white/[0.04]">
                  <div className="text-[var(--fg-secondary)]">Matched</div>
                  <div className="font-semibold text-[var(--fg-primary)]">{certObj.matched_count}</div>
                </div>
                <div className="rounded-xl bg-black/[0.03] px-2.5 py-2 dark:bg-white/[0.04]">
                  <div className="text-[var(--fg-secondary)]">Packed in Context</div>
                  <div className="font-semibold text-[var(--accent-green)]">{certObj.packed_count}</div>
                </div>
                <div className="rounded-xl bg-black/[0.03] px-2.5 py-2 dark:bg-white/[0.04]">
                  <div className="text-[var(--fg-secondary)]">Omitted</div>
                  <div className="font-semibold text-[var(--accent-amber)]">{certObj.omitted_count}</div>
                </div>
              </div>
              {certObj.summary_line ? (
                <div className="rounded-xl bg-black/[0.03] p-2.5 font-mono text-[11px] leading-relaxed text-[var(--fg-secondary)] dark:bg-white/[0.04]">
                  {certObj.summary_line}
                </div>
              ) : null}
            </div>

            {inspectedCertificate?.fullText ? (
              <div className="surface-card rounded-2xl p-3 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="type-micro uppercase text-[var(--fg-secondary)]">Full Completeness Ledger</span>
                  <button
                    type="button"
                    onClick={copyJson}
                    className="pressable inline-flex items-center gap-1 rounded-lg border border-[var(--border-subtle)] px-2 py-1 text-[11px] font-medium"
                  >
                    {copied ? <Check className="h-3 w-3 text-[var(--accent-green)]" /> : <Copy className="h-3 w-3" />}
                    {copied ? "Copied" : "Copy Receipt"}
                  </button>
                </div>
                <pre className="max-h-[48vh] overflow-auto whitespace-pre-wrap rounded-xl bg-black/[0.03] p-3 font-mono text-[11px] leading-relaxed text-[var(--fg-secondary)] dark:bg-black/30">
                  {inspectedCertificate.fullText}
                </pre>
              </div>
            ) : null}
          </div>
        ) : inspection ? (
          <>
            <div className="space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="type-title font-mono">
                  {inspection.id} · {inspection.pointer}
                </h2>
                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-[var(--accent-green)]">
                  <ShieldCheck className="h-3 w-3" /> SHA-256 verified
                </span>
              </div>
              <div className="truncate font-mono text-[11px] text-[var(--fg-secondary)]">
                {inspection.source_sha256}
              </div>

              {inspection.verbalized ? (
                <div className="rounded-xl border border-emerald-500/25 bg-emerald-500/[0.06] p-3 text-xs leading-relaxed text-[var(--fg-primary)]">
                  <div className="type-micro uppercase text-[var(--accent-green)] mb-1">
                    Deterministic Graph Verbalization
                  </div>
                  <p>{inspection.verbalized}</p>
                </div>
              ) : null}

              {inspection.requested_pointer ? (
                <div className="rounded-xl border border-blue-500/25 bg-blue-500/[0.07] p-3 text-xs">
                  <div className="font-mono text-[11px] text-[var(--accent-blue)]">
                    RFC 6901: {inspection.requested_pointer}
                  </div>
                  {inspection.resolved_value !== null && inspection.resolved_value !== undefined ? (
                    <pre className="mt-1 whitespace-pre-wrap break-all font-mono text-xs text-[var(--fg-primary)]">
                      {JSON.stringify(inspection.resolved_value, null, 2)}
                    </pre>
                  ) : null}
                </div>
              ) : null}

              {(inspection.decoded_attachments || []).length > 0 ? (
                <div className="surface-card rounded-2xl p-3 space-y-1.5">
                  <div className="inline-flex items-center gap-1.5 type-micro uppercase text-[var(--fg-secondary)]">
                    <FileText className="h-3 w-3" aria-hidden="true" />
                    Lossless Decoded Clinical Attachment
                  </div>
                  <pre className="max-h-48 overflow-auto whitespace-pre-wrap rounded-xl bg-black/[0.03] p-2.5 text-xs leading-relaxed text-[var(--fg-primary)] dark:bg-black/30">
                    {inspection.decoded_attachments![0].text}
                  </pre>
                </div>
              ) : null}
            </div>

            <div className="surface-card rounded-2xl p-3">
              <div className="mb-2 flex items-center justify-between">
                <span className="type-micro uppercase text-[var(--fg-secondary)]">Unmodified FHIR R4 Entry</span>
                <button
                  type="button"
                  onClick={copyJson}
                  className="pressable inline-flex items-center gap-1 rounded-lg border border-[var(--border-subtle)] px-2 py-1 text-[11px] font-medium"
                >
                  {copied ? <Check className="h-3 w-3 text-[var(--accent-green)]" /> : <Copy className="h-3 w-3" />}
                  {copied ? "Copied" : "Copy JSON"}
                </button>
              </div>
              <pre className="max-h-[60vh] overflow-auto rounded-xl bg-black/[0.03] p-3 font-mono text-[11px] leading-relaxed dark:bg-black/30">
                {jsonLines.map((line, idx) => (
                  <div key={idx}>
                    <JsonTokenLine line={line} />
                  </div>
                ))}
              </pre>
            </div>
          </>
        ) : (
          <p className="text-xs text-[var(--fg-secondary)]">
            Click any citation chip (`e53`, `#cert_1`), chart point, or pinned clinical item to inspect its verified FHIR source.
          </p>
        )}
      </div>
    </motion.aside>
  );
}
