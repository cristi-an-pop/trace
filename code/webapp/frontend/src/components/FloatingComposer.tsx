import React, { useEffect, useRef, useState } from "react";
import { ArrowUp, ChevronDown, Plus, Square } from "lucide-react";

export type ModeChoice = "router_preview" | "agent" | "qwen" | "bm25";
export type BudgetChoice = "adaptive" | "1024" | "2048" | "4096" | "8192";

const MODE_LABELS: Record<ModeChoice, string> = {
  router_preview: "Preview $0",
  agent: "Clinical Agent",
  qwen: "Flat Qwen",
  bm25: "BM25",
};

const MODE_DESCRIPTIONS: Record<ModeChoice, string> = {
  agent: "Full GraphOp routing, #cert_N proofs & 3-tier verification",
  router_preview: "Instant local GraphOp retrieval without LLM cost",
  qwen: "Dense-embedding retrieval baseline",
  bm25: "Lexical keyword retrieval baseline",
};

const BUDGET_ORDER: BudgetChoice[] = ["adaptive", "1024", "2048", "4096", "8192"];

const BUDGET_LABELS: Record<BudgetChoice, string> = {
  adaptive: "Adaptive",
  "1024": "1k",
  "2048": "2k",
  "4096": "4k",
  "8192": "8k",
};

const BUDGET_DESCRIPTIONS: Record<BudgetChoice, string> = {
  adaptive: "Automatically expands budget for broader clinical questions (4k focused / 8k broad).",
  "1024": "Caps packed FHIR context at 1,024 tokens for minimal fast checks.",
  "2048": "Caps packed FHIR context at 2,048 tokens for compact single-topic queries.",
  "4096": "Caps packed FHIR context at 4,096 tokens (standard benchmark budget).",
  "8192": "Caps packed FHIR context at 8,192 tokens for comprehensive multi-part questions.",
};

export function FloatingComposer({
  value,
  onChange,
  onSubmit,
  onStop,
  streaming,
  mode,
  onModeChange,
  budget,
  onBudgetChange,
  onOpenUpload,
  patientName,
}: {
  value: string;
  onChange: (next: string) => void;
  onSubmit: () => void;
  onStop?: () => void;
  streaming: boolean;
  mode: ModeChoice;
  onModeChange: (m: ModeChoice) => void;
  budget: BudgetChoice;
  onBudgetChange: (b: BudgetChoice) => void;
  onOpenUpload: () => void;
  patientName?: string;
}) {
  const [settingsOpen, setSettingsOpen] = useState(false);
  const popoverRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    if (!settingsOpen) return;
    const onDown = (e: MouseEvent) => {
      if (popoverRef.current && !popoverRef.current.contains(e.target as Node)) {
        setSettingsOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setSettingsOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [settingsOpen]);

  // IME-safe Enter-to-submit (guards isComposing + WebKit keyCode 229)
  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      const native = e.nativeEvent as KeyboardEvent;
      if (native.isComposing || native.keyCode === 229) return;
      if (!streaming && value.trim()) onSubmit();
    }
  };

  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        if (!streaming && value.trim()) onSubmit();
      }}
      className="surface-pill relative w-full rounded-[24px] px-4 pb-3 pt-3.5 transition-shadow"
    >
      <label htmlFor="chat-composer-input" className="visually-hidden">
        Ask a question about {patientName || "the patient"}'s chart
      </label>
      <textarea
        ref={textareaRef}
        id="chat-composer-input"
        rows={1}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={handleKeyDown}
        placeholder={`Message about ${patientName || "patient"}'s FHIR record…`}
        className="composer-textarea type-prose text-[var(--fg-primary)] placeholder:text-[var(--fg-secondary)]"
      />

      <div className="mt-2.5 flex items-center justify-between gap-2">
        <div ref={popoverRef} className="relative flex items-center gap-1.5">
          <button
            type="button"
            onClick={onOpenUpload}
            aria-label="Upload FHIR R4 Bundle JSON"
            title="Upload FHIR Bundle JSON"
            className="pressable inline-flex h-8 w-8 items-center justify-center rounded-full border border-[var(--border-subtle)] text-[var(--fg-secondary)] hover:bg-black/[0.04] hover:text-[var(--fg-primary)] dark:hover:bg-white/[0.06]"
          >
            <Plus className="h-4 w-4" />
          </button>

          <button
            type="button"
            aria-expanded={settingsOpen}
            onClick={() => setSettingsOpen((v) => !v)}
            className="pressable inline-flex items-center gap-1 rounded-full border border-[var(--border-subtle)] px-3 py-1 text-xs font-medium text-[var(--fg-secondary)] hover:bg-black/[0.04] hover:text-[var(--fg-primary)] dark:hover:bg-white/[0.06]"
          >
            <span>
              {MODE_LABELS[mode]} · {BUDGET_LABELS[budget]}
            </span>
            <ChevronDown className="h-3.5 w-3.5 opacity-75" />
          </button>

          {settingsOpen ? (
            <div
              role="dialog"
              aria-label="Query routing and budget settings"
              className="surface-popover absolute bottom-[calc(100%+10px)] left-0 z-30 w-80 sm:w-96 rounded-2xl p-3.5 space-y-3"
            >
              <div>
                <div className="type-micro uppercase text-[var(--fg-secondary)]">Execution Mode</div>
                <div className="mt-1.5 grid grid-cols-1 gap-1.5 sm:grid-cols-2">
                  {(["router_preview", "agent", "qwen", "bm25"] as ModeChoice[]).map((m) => (
                    <button
                      key={m}
                      type="button"
                      title={MODE_DESCRIPTIONS[m]}
                      onClick={() => onModeChange(m)}
                      className={[
                        "pressable rounded-xl border px-2.5 py-2 text-left transition-colors",
                        mode === m
                          ? "border-[var(--fg-primary)] bg-[var(--fg-primary)] text-[var(--bg-canvas)]"
                          : "border-[var(--border-subtle)] text-[var(--fg-primary)] hover:border-black/25 dark:hover:border-white/25",
                      ].join(" ")}
                    >
                      <div className="text-xs font-semibold">{MODE_LABELS[m]}</div>
                      <div
                        className={[
                          "mt-0.5 text-[10px] leading-snug",
                          mode === m ? "opacity-85" : "text-[var(--fg-secondary)]",
                        ].join(" ")}
                      >
                        {MODE_DESCRIPTIONS[m]}
                      </div>
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <div className="type-micro uppercase text-[var(--fg-secondary)]">Context Budget</div>
                <div className="mt-1.5 flex flex-wrap gap-1.5">
                  {BUDGET_ORDER.map((b) => (
                    <button
                      key={b}
                      type="button"
                      title={BUDGET_DESCRIPTIONS[b]}
                      onClick={() => onBudgetChange(b)}
                      className={[
                        "pressable rounded-xl border px-2.5 py-1 text-xs font-medium transition-colors",
                        budget === b
                          ? "border-[var(--fg-primary)] bg-[var(--fg-primary)] text-[var(--bg-canvas)]"
                          : "border-[var(--border-subtle)] text-[var(--fg-secondary)] hover:text-[var(--fg-primary)]",
                      ].join(" ")}
                    >
                      {BUDGET_LABELS[b]}
                    </button>
                  ))}
                </div>
                <p className="mt-1.5 text-[11px] leading-snug text-[var(--fg-secondary)]">
                  {BUDGET_DESCRIPTIONS[budget]}
                </p>
              </div>
            </div>
          ) : null}
        </div>

        {streaming ? (
          <button
            type="button"
            onClick={onStop}
            aria-label="Stop generation"
            className="pressable inline-flex h-8 w-8 items-center justify-center rounded-full bg-[var(--fg-primary)] text-[var(--bg-canvas)]"
          >
            <Square className="h-3.5 w-3.5 fill-current" />
          </button>
        ) : (
          <button
            type="submit"
            disabled={!value.trim()}
            aria-label="Send query"
            className="pressable inline-flex h-8 w-8 items-center justify-center rounded-full bg-[var(--fg-primary)] text-[var(--bg-canvas)] disabled:opacity-30"
          >
            <ArrowUp className="h-4 w-4" />
          </button>
        )}
      </div>
    </form>
  );
}
