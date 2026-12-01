import React, { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowLeft, FileSearch } from "lucide-react";
import { AssistantResult, api } from "@/lib/api";
import { useWorkspace } from "@/lib/workspace";
import { ResponsiveTable, TableColumn } from "@/components/ResponsiveTable";

export default function BenchmarksPage() {
  const { inspectCitation } = useWorkspace();
  const [bench, setBench] = useState<Record<string, any> | null>(null);
  const [arm, setArm] = useState("arm2_agent_4k_v8");
  const [subtype, setSubtype] = useState("all");
  const [runs, setRuns] = useState<AssistantResult[]>([]);
  const [selectedRun, setSelectedRun] = useState<AssistantResult | null>(null);

  useEffect(() => {
    document.title = "Eval Benchmarks | ICR";
    api.getBenchmarks().then(setBench).catch(() => {});
  }, []);

  useEffect(() => {
    api
      .getSavedRuns(arm, subtype, "", 80)
      .then((d) => {
        const list = Array.isArray(d?.items) ? d.items : [];
        setRuns(list);
        setSelectedRun(list[0] || null);
      })
      .catch(() => {});
  }, [arm, subtype]);

  const armRows = useMemo(() => {
    const arms = bench?.seminar6_summary?.arms || {};
    const labels: Record<string, string> = {
      arm1_flat_qwen_4k: "Flat-Qwen Baseline (4k)",
      arm2_agent_4k: "Router Agent — Initial (4k)",
      arm2_agent_4k_v8: "Router Agent — Verified (4k)",
      arm3_long_context_128k: "Long-Context Baseline (<=128k)",
    };
    return ["arm1_flat_qwen_4k", "arm2_agent_4k", "arm2_agent_4k_v8", "arm3_long_context_128k"]
      .filter((k) => k in arms)
      .map((k) => ({ key: k, name: labels[k], ...arms[k] }));
  }, [bench]);

  const cols: TableColumn<any>[] = [
    { key: "arm", label: "Arm", render: (r) => <span className="font-medium text-[var(--fg-primary)]">{r.name}</span> },
    { key: "direct", label: "Direct", align: "right", render: (r) => r.layer2_recall.overall_direct_recall.toFixed(3) },
    { key: "scope", label: "Scope", align: "right", render: (r) => r.layer2_recall.overall_scope_recall.toFixed(3) },
    { key: "coll", label: "Coll. Pair", align: "right", render: (r) => r.layer2_recall.collision_pair_recall.toFixed(3) },
    { key: "int", label: "Integrity", align: "right", render: (r) => r.layer3_faithfulness.combined_integrity_rate.toFixed(3) },
    { key: "fact", label: "Fact Acc", align: "right", render: (r) => r.layer3_faithfulness.temporal_endpoint_fact_accuracy.toFixed(3) },
    { key: "tneg", label: "True-Neg", align: "right", render: (r) => r.layer3_faithfulness.true_negative_verified_rate.toFixed(3) },
    { key: "spend", label: "Spend", align: "right", render: (r) => `$${r.layer4_efficiency.total_cost_usd.toFixed(4)}` },
  ];

  return (
    <div className="flex-1 overflow-y-auto">
      <div className="mx-auto max-w-5xl px-5 py-6 space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <Link
              to="/"
              className="inline-flex items-center gap-1.5 text-xs font-medium text-[var(--fg-secondary)] hover:text-[var(--fg-primary)]"
            >
              <ArrowLeft className="h-3.5 w-3.5" /> Back to Chat
            </Link>
            <h1 className="type-display mt-1">Held-Out Evaluation & Checkpoints</h1>
            <p className="mt-0.5 text-xs text-[var(--fg-secondary)]">
              32 held-out evaluation patients · 160 tasks/arm · 0.9537 router macro-F1 · 0.875 temporal endpoint accuracy · $0.8474 total spend.
            </p>
          </div>
        </div>

        <ResponsiveTable caption="Held-out 32-patient ablation" columns={cols} rows={armRows} rowKey={(r) => r.key} />

        <section className="surface-card rounded-2xl p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="type-title">Saved Checkpoint Explorer ($0)</h2>
              <p className="text-xs text-[var(--fg-secondary)]">Click any citation pill to inspect its unmodified raw FHIR entry in the right panel.</p>
            </div>
            <div className="flex flex-wrap gap-2 text-xs">
              <select
                aria-label="Checkpoint arm"
                value={arm}
                onChange={(e) => setArm(e.target.value)}
                className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-1.5"
              >
                <option value="arm2_agent_4k_v8">Router Agent — Verified (160)</option>
                <option value="arm2_agent_4k_v9_temporal">Router Agent — Temporal (32)</option>
                <option value="arm2_agent_4k">Router Agent — Initial (160)</option>
                <option value="arm1_flat_qwen_4k">Flat-Qwen Baseline (160)</option>
                <option value="arm3_long_context_128k">Long-Context &lt;=128k</option>
              </select>
              <select
                aria-label="Checkpoint subtype"
                value={subtype}
                onChange={(e) => setSubtype(e.target.value)}
                className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-1.5"
              >
                <option value="all">All Subtypes</option>
                <option value="lab_extremes">lab_extremes</option>
                <option value="collision_extremes">collision_extremes</option>
                <option value="synonym_med_and_allergy">synonym_med_and_allergy</option>
                <option value="negative_med_and_allergy">negative_med_and_allergy</option>
                <option value="condition_episode_join">condition_episode_join</option>
                <option value="open_clinical_summary">open_clinical_summary</option>
                <option value="unindexed_billing_claim">unindexed_billing_claim</option>
                <option value="v2_rare_clinical">rare_clinical</option>
              </select>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-[320px_minmax(0,1fr)]">
            <div className="max-h-[420px] space-y-1.5 overflow-y-auto pr-1">
              {runs.map((r) => (
                <button
                  key={r.task_id}
                  type="button"
                  onClick={() => setSelectedRun(r)}
                  className={[
                    "pressable w-full rounded-xl border p-2.5 text-left text-xs",
                    selectedRun?.task_id === r.task_id
                      ? "border-[var(--fg-primary)] bg-black/[0.04] dark:bg-white/[0.06]"
                      : "border-[var(--border-subtle)]",
                  ].join(" ")}
                >
                  <div className="flex justify-between font-medium">
                    <span className="truncate">{r.patient_name}</span>
                    <span className="text-[11px] text-[var(--accent-green)]">{r.status}</span>
                  </div>
                  <div className="mt-0.5 line-clamp-2 text-[var(--fg-secondary)]">{r.question}</div>
                </button>
              ))}
            </div>

            <div className="rounded-xl border border-[var(--border-subtle)] p-4 space-y-3 text-xs">
              {selectedRun ? (
                <>
                  <div className="font-mono text-[11px] text-[var(--fg-secondary)]">{selectedRun.task_id}</div>
                  <div className="text-sm font-semibold">{selectedRun.question}</div>
                  <ul className="space-y-2">
                    {(selectedRun.answer?.claims || []).map((cl, idx) => {
                      const byEntry = new Map<string, { eIdx: number | null; pointer: string; fields: string[] }>();
                      for (const cit of cl.citations || []) {
                        const ptr = cit.pointer || "";
                        const parts = ptr.split("/");
                        const eIdx = parts[1] === "entry" ? Number(parts[2]) : null;
                        const key = eIdx !== null ? `e${eIdx}` : ptr || `k-${byEntry.size}`;
                        const field = ptr.replace(/^\/entry\/\d+\/resource\/?/, "");
                        const cur = byEntry.get(key);
                        if (!cur) {
                          byEntry.set(key, {
                            eIdx,
                            pointer: eIdx !== null ? `/entry/${eIdx}` : ptr,
                            fields: field ? [field] : [],
                          });
                        } else if (field && !cur.fields.includes(field)) {
                          cur.fields.push(field);
                        }
                      }
                      return (
                        <li key={idx} className="leading-relaxed">
                          <span>{cl.text || cl.statement}</span>
                          <span className="ml-1.5 inline-flex flex-wrap gap-1">
                            {Array.from(byEntry.entries()).map(([key, c]) => (
                              <button
                                key={key}
                                type="button"
                                title={c.fields.length ? `${key} · Fields: ${c.fields.join(", ")}` : c.pointer}
                                onClick={() => c.eIdx !== null && inspectCitation(selectedRun.patient_id, c.eIdx, c.pointer)}
                                className="inline-flex items-center gap-1 rounded bg-blue-500/10 px-1.5 py-0.5 font-mono text-[10px] text-[var(--accent-blue)]"
                              >
                                <FileSearch className="h-3 w-3" /> {key}
                              </button>
                            ))}
                          </span>
                        </li>
                      );
                    })}
                  </ul>
                  {selectedRun.certificate_text ? (
                    <pre className="overflow-x-auto whitespace-pre-wrap rounded-xl bg-black/[0.04] p-3 font-mono text-[11px] text-[var(--fg-secondary)] dark:bg-white/[0.05]">
                      {selectedRun.certificate_text}
                    </pre>
                  ) : null}
                </>
              ) : null}
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
