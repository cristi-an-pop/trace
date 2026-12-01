import React, { useEffect, useId, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Network,
  ShieldCheck,
  Stethoscope,
} from "lucide-react";
import {
  AssistantResult,
  CitationPreview,
  CitationRef,
  DeclarativeUiBlock,
  GraphEdge,
  GraphNode,
  ProofCertificateItem,
  ProofCertificatesBlock,
  TemporalSeriesChartBlock,
} from "@/lib/api";
import { humanizeClinicalLabel, splitProseWithDates } from "@/lib/clinicalFormat";
import { EvidenceStrip, LabTrendCard, MedicationSafetyCard } from "./InlineWidgets";
import { GenerativeUiBlockRenderer, ProofCertificatesBlockView } from "./GenerativeUiBlocks";

function entryFromPointer(pointer?: string, citeId?: string): number | null {
  if (typeof pointer === "string") {
    const parts = pointer.split("/");
    if (parts.length >= 3 && parts[1] === "entry") {
      const n = Number(parts[2]);
      if (Number.isInteger(n) && n >= 0) return n;
    }
  }
  if (typeof citeId === "string" && /^e\d+$/.test(citeId)) {
    return Number(citeId.slice(1));
  }
  return null;
}

function certIdFromCitation(pointer?: string, citeId?: string): string | null {
  if (typeof citeId === "string" && /^#cert_\d+$/.test(citeId.trim())) {
    return citeId.trim();
  }
  if (typeof pointer === "string" && pointer.trim().startsWith("#cert_")) {
    return pointer.trim().split("/")[0];
  }
  return null;
}

interface GroupedCitation {
  key: string;
  label: string;
  kind: "resource" | "certificate";
  entryIndex: number | null;
  certId: string | null;
  pointer?: string;
  fields: string[];
}

function groupClaimCitations(citations: CitationRef[] = []): GroupedCitation[] {
  const map = new Map<string, GroupedCitation>();
  for (const cit of citations) {
    const certId = certIdFromCitation(cit.pointer, cit.id);
    if (certId) {
      const key = `cert-${certId}`;
      const existing = map.get(key);
      const fieldCandidates: string[] = [];
      if (Array.isArray(cit.fields)) {
        for (const f of cit.fields) if (f) fieldCandidates.push(f);
      }
      if (!existing) {
        map.set(key, {
          key,
          label: certId,
          kind: "certificate",
          entryIndex: null,
          certId,
          pointer: cit.pointer || certId,
          fields: Array.from(new Set(fieldCandidates)),
        });
      } else {
        for (const f of fieldCandidates) {
          if (!existing.fields.includes(f)) existing.fields.push(f);
        }
      }
      continue;
    }

    const eIdx = entryFromPointer(cit.pointer, cit.id);
    const label = cit.id || (eIdx !== null ? `e${eIdx}` : "ref");
    const key = eIdx !== null ? `entry-${eIdx}` : `${label}-${cit.pointer || ""}`;

    const fieldCandidates: string[] = [];
    if (Array.isArray(cit.fields)) {
      for (const f of cit.fields) if (f) fieldCandidates.push(f);
    }
    if (typeof cit.pointer === "string" && cit.pointer) {
      const m = cit.pointer.match(/^\/entry\/\d+\/resource\/(.+)$/);
      if (m && m[1]) fieldCandidates.push(m[1]);
    }

    const existing = map.get(key);
    if (!existing) {
      map.set(key, {
        key,
        label,
        kind: "resource",
        entryIndex: eIdx,
        certId: null,
        pointer: eIdx !== null ? `/entry/${eIdx}` : cit.pointer,
        fields: Array.from(new Set(fieldCandidates)),
      });
    } else {
      for (const f of fieldCandidates) {
        if (!existing.fields.includes(f)) existing.fields.push(f);
      }
      if (!existing.pointer && cit.pointer) existing.pointer = cit.pointer;
    }
  }
  return Array.from(map.values());
}

/** Display-only renderer that humanizes raw ISO-8601 timestamps and UCUM brackets while preserving exact raw values in title/datetime. */
function FormattedProse({ text }: { text: string }) {
  const segments = useMemo(() => splitProseWithDates(text), [text]);
  return (
    <>
      {segments.map((seg, idx) =>
        seg.kind === "date" ? (
          <time
            key={idx}
            dateTime={seg.raw}
            title={seg.raw}
            className="whitespace-nowrap"
          >
            {seg.display}
          </time>
        ) : (
          <React.Fragment key={idx}>{seg.display}</React.Fragment>
        ),
      )}
    </>
  );
}

function buildCompactRecordSummary(
  certs: ProofCertificateItem[],
  visualBlocks: DeclarativeUiBlock[],
): string | null {
  if (!certs.length) return null;

  const seriesCert = certs.find((c) => c.op === "TEMPORAL_SERIES" && c.matched_count > 0);
  if (seriesCert) {
    const chartBlock = visualBlocks.find(
      (b): b is TemporalSeriesChartBlock => b.type === "temporal_series_chart",
    );
    const rawLabel = chartBlock ? humanizeClinicalLabel(chartBlock.title) : "";
    const shortLabel =
      rawLabel.toLowerCase() === "blood pressure"
        ? "BP"
        : rawLabel && rawLabel.length <= 18
          ? rawLabel
          : "";
    return `${seriesCert.packed_count}/${seriesCert.matched_count}${shortLabel ? ` ${shortLabel}` : ""} records`;
  }

  const absenceCert = certs.find((c) => c.status === "VERIFIED_ABSENCE");
  if (absenceCert) {
    return typeof absenceCert.scanned_count === "number" && absenceCert.scanned_count > 0
      ? `0/${absenceCert.scanned_count} matched`
      : "0 matches verified";
  }

  const primaryCert =
    certs.find((c) => c.op !== "HYBRID_SEARCH" && c.matched_count > 0) ||
    certs.find((c) => c.matched_count > 0);
  if (primaryCert) {
    return `${primaryCert.packed_count}/${primaryCert.matched_count} records`;
  }

  return null;
}

function CitationPillWithPreview({
  cit,
  preview,
  onClick,
}: {
  cit: GroupedCitation;
  preview?: CitationPreview;
  onClick: () => void;
}) {
  const [open, setOpen] = useState(false);
  const tipId = useId();
  const disabled = cit.kind === "resource" ? cit.entryIndex === null : false;

  const isCert = cit.kind === "certificate";
  const pillClass = isCert
    ? "border-emerald-500/25 bg-emerald-500/[0.06] text-[var(--accent-green)] hover:bg-emerald-500/[0.14]"
    : "border-[var(--border-subtle)] bg-black/[0.02] text-[var(--fg-primary)] hover:border-[var(--border-strong)] hover:text-[var(--accent-blue)] dark:bg-white/[0.04]";

  return (
    <span
      className="relative inline-flex"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      <button
        type="button"
        disabled={disabled}
        aria-describedby={open && preview ? tipId : undefined}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        onKeyDown={(e) => {
          if (e.key === "Escape") setOpen(false);
        }}
        onClick={onClick}
        className={`pressable inline-flex items-center rounded-md border px-1.5 py-0.5 font-mono text-[11px] font-medium transition-colors ${pillClass}`}
      >
        {cit.label}
      </button>

      {open && preview ? (
        <span
          id={tipId}
          role="tooltip"
          className="surface-popover pointer-events-none absolute bottom-[calc(100%+6px)] left-0 z-40 w-72 rounded-xl p-2.5 text-left text-[11px] leading-snug text-[var(--fg-primary)]"
        >
          <span className="flex items-center justify-between gap-2 pb-1">
            <span className="font-mono font-semibold text-[var(--accent-blue)]">
              {preview.id}
              {preview.resource_type ? ` · ${preview.resource_type}` : preview.op ? ` · ${preview.op}` : ""}
            </span>
            <span className="inline-flex items-center gap-1.5 font-mono text-[10px]">
              <span className={preview.tier1_passed ? "text-[var(--accent-green)]" : "text-[var(--accent-red)]"}>
                T1
              </span>
              <span className={preview.tier2_passed ? "text-[var(--accent-green)]" : "text-[var(--accent-amber)]"}>
                T2
              </span>
              {preview.tier3_label ? (
                <span
                  className={
                    preview.tier3_label === "entailment"
                      ? "text-[var(--accent-green)]"
                      : preview.tier3_label === "contradiction"
                        ? "text-[var(--accent-red)]"
                        : "text-[var(--accent-amber)]"
                  }
                >
                  T3:{preview.tier3_label.slice(0, 3)}
                </span>
              ) : null}
            </span>
          </span>
          <span className="block text-[var(--fg-primary)]">{preview.verbalized}</span>
          {cit.fields.length > 0 ? (
            <span className="mt-1 block font-mono text-[10px] text-[var(--fg-secondary)]">
              Fields: {cit.fields.join(", ")}
            </span>
          ) : null}
        </span>
      ) : null}
    </span>
  );
}

export function AssistantMessage({
  result,
  onInspectCitation,
  onInspectCertificate,
  onOpenEvidenceGraph,
}: {
  result: AssistantResult;
  onInspectCitation: (
    patientId: string,
    entryIndex: number,
    pointer?: string,
    evidenceGraph?: { nodes: GraphNode[]; edges: GraphEdge[] },
  ) => void;
  onInspectCertificate?: (cert: ProofCertificateItem, fullText?: string) => void;
  onOpenEvidenceGraph: (result: AssistantResult) => void;
}) {
  const [sourcesOpen, setSourcesOpen] = useState(false);
  const [traceOpen, setTraceOpen] = useState(false);
  const [rawTraceOpen, setRawTraceOpen] = useState(false);
  const [tipPinned, setTipPinned] = useState(false);
  const [tipHovered, setTipHovered] = useState(false);
  const tipOpen = tipPinned || tipHovered;
  const [copied, setCopied] = useState(false);
  const tipWrapRef = useRef<HTMLDivElement | null>(null);
  const tipId = useId();

  useEffect(() => {
    if (!tipOpen) return;
    const onDown = (e: MouseEvent) => {
      if (tipWrapRef.current && !tipWrapRef.current.contains(e.target as Node)) {
        setTipPinned(false);
        setTipHovered(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setTipPinned(false);
        setTipHovered(false);
      }
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [tipOpen]);

  const claims = result.answer?.claims || [];
  const rawClinicalContext = (result.answer?.clinical_context || "").trim();
  const clinicalContext = rawClinicalContext
    .replace(/^\[UNVERIFIED GENERAL COMMENTARY[^\]]*\]\s*/i, "")
    .trim();

  const isConversational =
    result.turn_type === "direct_chat" ||
    result.turn_type === "conversational" ||
    result.status === "conversational";
  const gaps = (result.answer?.gaps || []).filter((g) => g && g.trim().length > 0);
  const redPct =
    typeof result.token_tiers?.reduction_vs_raw === "number"
      ? `${(result.token_tiers.reduction_vs_raw * 100).toFixed(1)}% smaller`
      : null;
  const elapsed =
    typeof result.elapsed_seconds === "number" ? `${result.elapsed_seconds.toFixed(1)}s` : null;

  const finalVer = result.verification?.final || {};
  const initVer = result.verification?.initial || null;
  const repairAttempts = Number(result.verification?.repair_attempts || 0);
  const verified = Boolean(
    finalVer.all_passed ||
      result.status === "passed_integrity" ||
      result.status === "router_preview_verified",
  );
  const certText = result.certificate?.certificate_text || result.certificate_text || "";
  const routerFamily = result.router?.query_family;
  const graphOps: Array<{ op: string; params?: Record<string, any>; weight?: number; rationale?: string }> =
    result.graph_ops || result.plan?.graph_ops || [];

  // Declarative v15 ui_blocks[] take precedence; keep legacy ui_widgets fallback for saved Seminar 6 runs
  const allBlocks = result.ui_blocks || [];
  const visualBlocks = allBlocks.filter((b) => b.type !== "proof_certificates");
  const certBlock =
    (allBlocks.find((b) => b.type === "proof_certificates") as ProofCertificatesBlock | undefined) || null;
  const hasDeclarativeBlocks = allBlocks.length > 0;

  const allCerts: ProofCertificateItem[] =
    certBlock?.certificates || result.certificate?.operator_certificates || [];

  // Smart Escalation Only: surface VERIFIED_ABSENCE proofs and primary-target truncations inline;
  // keep routine COMPLETE certificates and secondary HYBRID_SEARCH truncations cleanly inside Trace.
  const escalatedCerts = allCerts.filter(
    (c) =>
      c.status === "VERIFIED_ABSENCE" ||
      (c.status === "TRUNCATED" && c.omitted_count > 0 && c.op !== "HYBRID_SEARCH"),
  );

  const widgets = result.ui_widgets;
  const showLegacyLabTrend = Boolean(!hasDeclarativeBlocks && widgets?.lab_trends && widgets.lab_trends.length > 0);
  const showLegacyMedSafety = Boolean(!hasDeclarativeBlocks && widgets?.med_safety && !showLegacyLabTrend);
  const showLegacyEvidenceStrip = Boolean(
    !hasDeclarativeBlocks &&
      !showLegacyLabTrend &&
      !showLegacyMedSafety &&
      widgets?.evidence_strip &&
      Object.keys(widgets.evidence_strip.counts_by_type || {}).length > 0,
  );
  const evidenceGraph = result.evidence_graph || undefined;
  const previews = result.citation_previews || {};

  const certLookup = useMemo(() => {
    const map = new Map<string, ProofCertificateItem>();
    for (const c of allCerts) {
      if (c?.cert_id) map.set(c.cert_id, c);
    }
    return map;
  }, [allCerts]);

  const allCitations = useMemo(
    () => groupClaimCitations(claims.flatMap((c) => c.citations || [])),
    [claims],
  );

  const compactSummary = useMemo(
    () => buildCompactRecordSummary(allCerts, visualBlocks),
    [allCerts, visualBlocks],
  );

  const packedTok = Number(result.token_tiers?.packed_tokens || 0);
  const budgetCap = Number(result.budget_resolved || 0);
  const budgetPct = budgetCap > 0 ? Math.min(100, Math.round((packedTok / budgetCap) * 100)) : 0;

  // Lossless Copy: always copies verbatim raw claim text (exact ISO timestamps & UCUM units)
  const handleCopy = async () => {
    const parts = claims.map((c) => c.text || c.statement || "").filter(Boolean);
    if (clinicalContext) parts.push(`Clinical Context: ${clinicalContext}`);
    try {
      await navigator.clipboard.writeText(parts.join("\n\n"));
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      /* ignore */
    }
  };

  const inspectGroupedCitation = (cit: GroupedCitation) => {
    if (cit.kind === "certificate" && cit.certId) {
      const certItem = certLookup.get(cit.certId) || {
        cert_id: cit.certId,
        op: previews[cit.certId]?.op || "CERTIFICATE",
        status: previews[cit.certId]?.status || "VERIFIED",
        matched_count: 0,
        packed_count: 0,
        omitted_count: 0,
        scope_summary: previews[cit.certId]?.verbalized || certText,
        summary_line: previews[cit.certId]?.summary_line || "",
      };
      onInspectCertificate?.(certItem, certText);
    } else if (cit.entryIndex !== null) {
      onInspectCitation(result.patient_id, cit.entryIndex, cit.pointer, evidenceGraph);
    }
  };

  if (isConversational) {
    return (
      <article className="space-y-2 py-2 text-[var(--fg-primary)]">
        <div className="space-y-2.5 type-prose">
          {claims.map((cl, idx) => (
            <p key={idx} className="whitespace-pre-line leading-[1.62]">
              {cl.text || cl.statement || ""}
            </p>
          ))}
        </div>
        <div className="flex items-center gap-3 pt-0.5 text-xs text-[var(--fg-secondary)]">
          <button
            type="button"
            onClick={handleCopy}
            className="pressable inline-flex items-center gap-1 hover:text-[var(--fg-primary)]"
          >
            {copied ? <Check className="h-3.5 w-3.5 text-[var(--accent-green)]" /> : <Copy className="h-3.5 w-3.5" />}
            <span>{copied ? "Copied" : "Copy"}</span>
          </button>
        </div>
      </article>
    );
  }

  return (
    <article className="space-y-3.5 py-2 text-[var(--fg-primary)]">
      {/* 1. Declarative Generative UI Visual Blocks (TEMPORAL_SERIES, ACTIVE_SNAPSHOT, NEIGHBORHOOD) */}
      {visualBlocks.length > 0 ? (
        <GenerativeUiBlockRenderer
          blocks={visualBlocks}
          fullCertText={certText}
          onInspectEntry={(entryIdx, ptr) =>
            onInspectCitation(result.patient_id, entryIdx, ptr || `/entry/${entryIdx}`, evidenceGraph)
          }
          onInspectCertificate={onInspectCertificate}
        />
      ) : null}

      {/* Legacy fallback for historical Seminar 6 saved benchmark runs */}
      {showLegacyLabTrend
        ? widgets!.lab_trends!.map((series, idx) => (
            <LabTrendCard
              key={series.code || idx}
              series={series}
              onInspectEntry={(entryIdx) =>
                onInspectCitation(result.patient_id, entryIdx, `/entry/${entryIdx}`, evidenceGraph)
              }
            />
          ))
        : null}

      {showLegacyMedSafety && widgets?.med_safety ? (
        <MedicationSafetyCard
          med={widgets.med_safety}
          onInspectEntry={(entryIdx) =>
            onInspectCitation(result.patient_id, entryIdx, `/entry/${entryIdx}`, evidenceGraph)
          }
        />
      ) : null}

      {showLegacyEvidenceStrip && widgets ? (
        <EvidenceStrip
          widgets={widgets}
          onOpenGraph={
            result.evidence_graph?.nodes?.length ? () => onOpenEvidenceGraph(result) : undefined
          }
        />
      ) : null}

      {/* 2. Clean, Uncluttered Clinical Prose with Readable Dates (Hover = Exact ISO-8601) */}
      <div className="space-y-2.5 type-prose">
        {clinicalContext ? (
          <div className="inline-flex items-center gap-1.5 type-micro uppercase text-[var(--accent-green)]">
            <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
            Chart Facts (Verified)
          </div>
        ) : null}

        {claims.map((cl, idx) => {
          const text = cl.text || cl.statement || "";
          return (
            <p key={idx} className="leading-[1.68]">
              <FormattedProse text={text} />
            </p>
          );
        })}
      </div>

      {/* 3. Smart Escalation Callout Only (VERIFIED_ABSENCE or Primary Target Truncation) */}
      {escalatedCerts.length > 0 ? (
        <ProofCertificatesBlockView
          block={{
            type: "proof_certificates",
            id: "escalated-proofs",
            certificates: escalatedCerts,
          }}
          fullCertText={certText}
          onInspectCertificate={onInspectCertificate}
        />
      ) : null}

      {/* 4. Visually Separated General Clinical Context Callout (Never mixed into verified claims) */}
      {clinicalContext ? (
        <aside
          aria-label="General clinical context"
          className="rounded-2xl border border-blue-500/20 bg-blue-500/[0.04] px-3.5 py-3 space-y-1.5"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[var(--fg-primary)]">
              <Stethoscope className="h-3.5 w-3.5 text-[var(--accent-blue)]" aria-hidden="true" />
              General Clinical Context
            </span>
            <span className="text-[11px] text-[var(--fg-secondary)]">
              General medical reasoning — not a substitute for clinical judgment
            </span>
          </div>
          <p className="type-prose text-sm leading-relaxed text-[var(--fg-primary)]">{clinicalContext}</p>
        </aside>
      ) : null}

      {/* 5. Single Consolidated Hairline Footer Bar */}
      <div className="border-t border-[var(--border-subtle)] pt-2.5 space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1.5 text-xs text-[var(--fg-secondary)]">
          {/* Left: Subtle Verification Dot + Compact Scope Summary + Single Expandable Sources Toggle */}
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
            <div ref={tipWrapRef} className="relative inline-flex items-center">
              <button
                type="button"
                aria-label="How verification works"
                aria-expanded={tipOpen}
                aria-describedby={tipOpen ? tipId : undefined}
                onClick={() => setTipPinned((v) => !v)}
                onMouseEnter={() => setTipHovered(true)}
                onMouseLeave={() => setTipHovered(false)}
                onFocus={() => setTipHovered(true)}
                onBlur={() => {
                  setTipHovered(false);
                  setTipPinned(false);
                }}
                className="inline-flex items-center gap-1.5 font-medium text-[var(--fg-primary)] transition-opacity hover:opacity-80"
              >
                {verified ? (
                  <Check className="h-3.5 w-3.5 text-[var(--accent-green)]" aria-hidden="true" />
                ) : (
                  <AlertCircle className="h-3.5 w-3.5 text-[var(--accent-amber)]" aria-hidden="true" />
                )}
                <span>
                  {result.mode === "router_preview"
                    ? "Preview"
                    : verified
                      ? "Verified"
                      : "Review"}
                </span>
              </button>

              {tipOpen ? (
                <div
                  id={tipId}
                  role="tooltip"
                  className="surface-popover absolute bottom-[calc(100%+8px)] left-0 z-30 w-80 rounded-xl p-3 text-xs leading-relaxed text-[var(--fg-primary)]"
                >
                  Every claim links to an exact unmodified FHIR record or #cert_N receipt (Tier-1), every Decimal number, date, and polarity was checked against packed evidence (Tier-2), and semantic entailment is auditable via local DeBERTa-v3-large NLI (Tier-3).
                </div>
              ) : null}
            </div>

            {compactSummary ? (
              <>
                <span aria-hidden="true" className="text-[var(--border-strong)]">
                  ·
                </span>
                <span className="num-tabular">{compactSummary}</span>
              </>
            ) : null}

            {allCitations.length > 0 ? (
              <>
                <span aria-hidden="true" className="text-[var(--border-strong)]">
                  ·
                </span>
                <button
                  type="button"
                  aria-expanded={sourcesOpen}
                  onClick={() => setSourcesOpen((v) => !v)}
                  className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 font-medium text-[var(--fg-secondary)] transition-colors hover:bg-black/[0.04] hover:text-[var(--fg-primary)] dark:hover:bg-white/[0.06] num-tabular"
                >
                  <span>
                    {allCitations.length} source{allCitations.length === 1 ? "" : "s"}
                  </span>
                  <ChevronDown
                    className={`h-3 w-3 transition-transform ${sourcesOpen ? "rotate-180" : ""}`}
                    aria-hidden="true"
                  />
                </button>
              </>
            ) : null}
          </div>

          {/* Right: Quiet Ghost Actions */}
          <div className="flex items-center gap-0.5">
            <button
              type="button"
              onClick={handleCopy}
              className="pressable inline-flex items-center gap-1 rounded-md px-2 py-1 hover:bg-black/[0.04] hover:text-[var(--fg-primary)] dark:hover:bg-white/[0.06]"
            >
              {copied ? <Check className="h-3.5 w-3.5 text-[var(--accent-green)]" /> : <Copy className="h-3.5 w-3.5" />}
              <span>{copied ? "Copied" : "Copy"}</span>
            </button>

            {result.evidence_graph?.nodes?.length ? (
              <button
                type="button"
                onClick={() => onOpenEvidenceGraph(result)}
                className="pressable inline-flex items-center gap-1 rounded-md px-2 py-1 hover:bg-black/[0.04] hover:text-[var(--fg-primary)] dark:hover:bg-white/[0.06]"
              >
                <Network className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Graph</span>
              </button>
            ) : null}

            <button
              type="button"
              aria-expanded={traceOpen}
              onClick={() => setTraceOpen((v) => !v)}
              className="pressable inline-flex items-center gap-1 rounded-md px-2 py-1 hover:bg-black/[0.04] hover:text-[var(--fg-primary)] dark:hover:bg-white/[0.06] num-tabular"
            >
              <span>Trace{elapsed ? ` · ${elapsed}` : ""}</span>
              <ChevronDown
                className={`h-3 w-3 transition-transform ${traceOpen ? "rotate-180" : ""}`}
                aria-hidden="true"
              />
            </button>
          </div>
        </div>

        {/* Expandable Deduplicated Evidence Source Tray */}
        {sourcesOpen && allCitations.length > 0 ? (
          <div
            aria-label="Verified evidence sources"
            className="flex flex-wrap items-center gap-1.5 pt-0.5"
          >
            {allCitations.map((cit) => {
              const pKey = cit.certId || (cit.entryIndex !== null ? `e${cit.entryIndex}` : cit.label);
              return (
                <CitationPillWithPreview
                  key={cit.key}
                  cit={cit}
                  preview={previews[pKey]}
                  onClick={() => inspectGroupedCitation(cit)}
                />
              );
            })}
          </div>
        ) : null}

        {/* De-Cluttered Expandable Trace Drawer (Hairline Dividers, Tabular Values, Zero Pill Soup) */}
        {traceOpen ? (
          <div
            aria-label="Proof and routing trace"
            className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-3 text-xs divide-y divide-[var(--border-subtle)]"
          >
            {/* Section 1: Summary & Steps */}
            <div className="pb-2.5 space-y-1.5">
              <div className="font-medium text-[var(--fg-primary)]">
                {result.audit_summary?.headline ||
                  `Checked chart records (${redPct || "context packed"} into active window).`}
              </div>
              {(result.audit_summary?.steps || []).length > 0 ? (
                <ul className="list-disc space-y-0.5 pl-4 text-[var(--fg-secondary)]">
                  {result.audit_summary!.steps.map((st, idx) => (
                    <li key={idx}>{st}</li>
                  ))}
                </ul>
              ) : null}
            </div>

            {/* Section 2: Routing, Budget & Compression Telemetry */}
            <div className="grid grid-cols-2 gap-x-4 gap-y-2.5 py-2.5 sm:grid-cols-4">
              <div className="space-y-0.5">
                <div className="type-micro uppercase text-[var(--fg-secondary)]">Router</div>
                <div className="font-medium text-[var(--fg-primary)] truncate">
                  {routerFamily || "hybrid"}
                </div>
                <div className="text-[11px] text-[var(--fg-secondary)] num-tabular">
                  {typeof result.router?.family_confidence === "number"
                    ? `${(result.router.family_confidence * 100).toFixed(0)}% conf`
                    : "deterministic"}
                  {result.plan?.shortcut_used ? " · shortcut" : ""}
                </div>
              </div>

              <div className="space-y-1">
                <div className="type-micro uppercase text-[var(--fg-secondary)]">Context</div>
                <div className="font-medium text-[var(--fg-primary)] num-tabular">
                  {budgetCap > 0
                    ? `${packedTok.toLocaleString()} / ${budgetCap.toLocaleString()}`
                    : packedTok > 0
                      ? `${packedTok.toLocaleString()} tok`
                      : "—"}
                </div>
                {budgetCap > 0 ? (
                  <div className="h-1 w-full overflow-hidden rounded-full bg-black/[0.08] dark:bg-white/[0.10]">
                    <div
                      className="h-full rounded-full bg-[var(--fg-secondary)]"
                      style={{ width: `${budgetPct}%` }}
                    />
                  </div>
                ) : null}
              </div>

              <div className="space-y-0.5">
                <div className="type-micro uppercase text-[var(--fg-secondary)]">Compression</div>
                <div className="font-medium text-[var(--fg-primary)] num-tabular">
                  {redPct || "—"}
                </div>
                {result.token_tiers?.raw_tokens ? (
                  <div className="text-[11px] text-[var(--fg-secondary)] num-tabular">
                    of {result.token_tiers.raw_tokens.toLocaleString()} raw
                  </div>
                ) : null}
              </div>

              <div className="space-y-0.5">
                <div className="type-micro uppercase text-[var(--fg-secondary)]">Est. Cost</div>
                <div className="font-medium text-[var(--fg-primary)] num-tabular">
                  ${Number(result.provider_cost_upper_estimate_usd || 0).toFixed(5)}
                </div>
                {elapsed ? (
                  <div className="text-[11px] text-[var(--fg-secondary)] num-tabular">{elapsed} total</div>
                ) : null}
              </div>
            </div>

            {/* Section 3: Verification Ledger */}
            <div className="py-2.5 space-y-1.5">
              <div className="type-micro uppercase text-[var(--fg-secondary)]">Verification</div>
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-[var(--fg-secondary)] num-tabular">
                <span className="inline-flex items-center gap-1.5">
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      finalVer.tier1_passed !== false ? "bg-[var(--accent-green)]" : "bg-[var(--accent-red)]"
                    }`}
                  />
                  <span>Tier-1 Pointers</span>
                  <span className="font-medium text-[var(--fg-primary)]">
                    {finalVer.tier1_passed !== false ? "Pass" : "Fail"}
                  </span>
                </span>

                <span className="inline-flex items-center gap-1.5">
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      finalVer.tier2_passed !== false ? "bg-[var(--accent-green)]" : "bg-[var(--accent-amber)]"
                    }`}
                  />
                  <span>Tier-2 Decimal & Date</span>
                  <span className="font-medium text-[var(--fg-primary)]">
                    {finalVer.tier2_passed !== false ? "Pass" : "Fail"}
                  </span>
                </span>

                {typeof finalVer.tier3_passed === "boolean" ? (
                  <span className="inline-flex items-center gap-1.5">
                    <span
                      className={`h-1.5 w-1.5 rounded-full ${
                        finalVer.tier3_passed ? "bg-[var(--accent-green)]" : "bg-[var(--accent-amber)]"
                      }`}
                    />
                    <span>Tier-3 NLI</span>
                    <span className="font-medium text-[var(--fg-primary)]">
                      {finalVer.tier3_passed ? "Entailed" : "Flagged"}
                    </span>
                  </span>
                ) : null}

                {repairAttempts > 0 && initVer ? (
                  <span>
                    Repair:{" "}
                    <span className="font-medium text-[var(--fg-primary)]">
                      1-shot (T1 {initVer.tier1_passed ? "Pass" : "Fail"}→{finalVer.tier1_passed ? "Pass" : "Fail"} · T2{" "}
                      {initVer.tier2_passed ? "Pass" : "Fail"}→{finalVer.tier2_passed ? "Pass" : "Fail"})
                    </span>
                  </span>
                ) : null}
              </div>
            </div>

            {/* Section 4: Completeness Certificates & Executed GraphOps */}
            {allCerts.length > 0 || graphOps.length > 0 ? (
              <div className="py-2.5 space-y-1.5">
                <div className="type-micro uppercase text-[var(--fg-secondary)]">
                  Operators & Certificates
                </div>
                {allCerts.length > 0 ? (
                  <ul className="divide-y divide-[var(--border-subtle)]">
                    {allCerts.map((cert) => {
                      const dotColor =
                        cert.status === "VERIFIED_ABSENCE" || cert.status === "COMPLETE"
                          ? "bg-[var(--accent-green)]"
                          : "bg-[var(--accent-amber)]";
                      const statusText =
                        cert.status === "VERIFIED_ABSENCE"
                          ? "Verified Absence"
                          : cert.status === "COMPLETE"
                            ? "Complete"
                            : "Truncated";
                      return (
                        <li key={cert.cert_id} className="py-1.5 first:pt-0 last:pb-0">
                          <button
                            type="button"
                            onClick={() => onInspectCertificate?.(cert, certText)}
                            className="flex w-full flex-wrap items-baseline justify-between gap-2 text-left hover:text-[var(--accent-blue)]"
                          >
                            <span className="flex min-w-0 items-center gap-2">
                              <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${dotColor}`} />
                              <code className="font-mono text-[11px] font-medium text-[var(--fg-primary)]">
                                {cert.cert_id}
                              </code>
                              <code className="font-mono text-[11px] text-[var(--fg-secondary)]">
                                {cert.op}
                              </code>
                              <span className="truncate text-[11px] text-[var(--fg-secondary)]">
                                {cert.scope_summary}
                              </span>
                            </span>
                            <span className="shrink-0 text-[11px] text-[var(--fg-secondary)] num-tabular">
                              {statusText} · {cert.packed_count}/{cert.matched_count}
                            </span>
                          </button>
                        </li>
                      );
                    })}
                  </ul>
                ) : (
                  <div className="flex flex-wrap gap-x-3 gap-y-1 font-mono text-[11px] text-[var(--fg-secondary)]">
                    {graphOps.map((op, idx) => (
                      <span key={idx}>
                        #cert_{idx + 1} {op.op}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            ) : null}

            {/* Section 5: Scope Notes (Previously boxed below prose; cleanly tucked here) */}
            {gaps.length > 0 ? (
              <div className="py-2.5 space-y-1">
                <div className="type-micro uppercase text-[var(--fg-secondary)]">Scope Notes</div>
                <ul className="list-disc space-y-0.5 pl-4 text-[11px] text-[var(--fg-secondary)]">
                  {gaps.map((g, idx) => (
                    <li key={idx}>
                      <FormattedProse text={g} />
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}

            {/* Section 6: Raw Technical Trace */}
            <div className="pt-2.5">
              <button
                type="button"
                aria-expanded={rawTraceOpen}
                onClick={() => setRawTraceOpen((v) => !v)}
                className="inline-flex items-center gap-1 text-[11px] font-medium text-[var(--fg-secondary)] hover:text-[var(--fg-primary)]"
              >
                {rawTraceOpen ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
                <span>View raw technical trace</span>
              </button>

              {rawTraceOpen ? (
                <div className="mt-2 space-y-2">
                  {(result.tool_trace || []).length > 0 ? (
                    <div className="flex flex-wrap gap-x-3 gap-y-1 font-mono text-[11px] text-[var(--fg-secondary)]">
                      {(result.tool_trace || []).map((st, idx) => (
                        <span key={idx}>
                          R{st.round || 1}:{st.op || st.tool}
                        </span>
                      ))}
                    </div>
                  ) : null}
                  {certText ? (
                    <pre className="overflow-x-auto whitespace-pre-wrap rounded-xl bg-black/[0.03] p-2.5 font-mono text-[11px] leading-relaxed text-[var(--fg-secondary)] dark:bg-white/[0.04]">
                      {certText}
                    </pre>
                  ) : null}
                </div>
              ) : null}
            </div>
          </div>
        ) : null}
      </div>
    </article>
  );
}
