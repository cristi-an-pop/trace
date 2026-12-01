import React, { useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { motion } from "motion/react";
import { AssistantResult, PatientListItem, PatientOverview, api } from "@/lib/api";
import {
  ChatThread,
  createThread,
  deletePatientThread,
  listPatientThreads,
  savePatientThread,
} from "@/lib/chatStore";
import { SPRING_DEFAULT } from "@/lib/fluid";
import { useWorkspace } from "@/lib/workspace";
import { ChatSidebar } from "@/components/ChatSidebar";
import { ClinicalContextBar } from "@/components/ClinicalContextBar";
import { BudgetChoice, FloatingComposer, ModeChoice } from "@/components/FloatingComposer";
import { AssistantMessage } from "@/components/AssistantMessage";
import { UploadBundleDialog } from "@/components/UploadBundleDialog";

export default function ChatPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const { inspectCitation, inspectCertificate, openEvidenceGraph, closeCanvas, announce } = useWorkspace();

  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [patients, setPatients] = useState<PatientListItem[]>([]);
  const [selectedPatientKey, setSelectedPatientKey] = useState<string>(searchParams.get("patient") || "stanley");
  const [overview, setOverview] = useState<PatientOverview | null>(null);

  const [threads, setThreads] = useState<ChatThread[]>([]);
  const [activeThread, setActiveThread] = useState<ChatThread>(() => createThread("stanley"));

  const [composerValue, setComposerValue] = useState<string>(searchParams.get("q") || "");
  const [mode, setMode] = useState<ModeChoice>("router_preview");
  const [budget, setBudget] = useState<BudgetChoice>("adaptive");
  const [uploadOpen, setUploadOpen] = useState(false);

  const [streaming, setStreaming] = useState(false);
  const [streamStatusText, setStreamStatusText] = useState<string>("");
  const abortRef = useRef<AbortController | null>(null);
  const scrollEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    document.title = overview?.patient.name
      ? `${overview.patient.name} | ICR Clinical Chat`
      : "ICR Clinical Workspace";
  }, [overview?.patient.name]);

  const reloadPatients = () => {
    api
      .listPatients("all", "")
      .then((d) => setPatients(d.patients))
      .catch(() => {});
  };

  useEffect(() => {
    reloadPatients();
  }, []);

  useEffect(() => {
    const qpPatient = searchParams.get("patient");
    if (qpPatient && qpPatient !== selectedPatientKey) {
      setSelectedPatientKey(qpPatient);
    }
    const qpQ = searchParams.get("q");
    if (qpQ) {
      setComposerValue(qpQ);
    }
  }, [searchParams]);

  useEffect(() => {
    if (!selectedPatientKey) return;
    const saved = listPatientThreads(selectedPatientKey);
    setThreads(saved.length ? saved : [createThread(selectedPatientKey)]);
    setActiveThread(saved.length ? saved[0] : createThread(selectedPatientKey));

    api
      .getPatientOverview(selectedPatientKey)
      .then(setOverview)
      .catch(() => setOverview(null));
  }, [selectedPatientKey]);

  const activePatientMeta = useMemo(
    () =>
      overview?.patient ||
      patients.find((p) => p.alias === selectedPatientKey || p.patient_id === selectedPatientKey),
    [overview, patients, selectedPatientKey],
  );

  const handleSelectPatient = (nextKey: string) => {
    abortRef.current?.abort();
    closeCanvas();
    setStreaming(false);
    setStreamStatusText("");
    setSelectedPatientKey(nextKey);
    setSearchParams({ patient: nextKey });
  };

  const handleNewChat = () => {
    abortRef.current?.abort();
    closeCanvas();
    setStreaming(false);
    setStreamStatusText("");
    const fresh = createThread(selectedPatientKey);
    setActiveThread(fresh);
    setComposerValue("");
  };

  const handleSelectThread = (threadId: string) => {
    const found = threads.find((t) => t.id === threadId);
    if (found) setActiveThread(found);
  };

  const handleDeleteThread = (threadId: string) => {
    const remaining = deletePatientThread(selectedPatientKey, threadId);
    if (activeThread.id === threadId) {
      const next = remaining[0] || createThread(selectedPatientKey);
      setActiveThread(next);
    }
    setThreads(remaining.length ? remaining : [createThread(selectedPatientKey)]);
  };

  const submitQuery = async (overrideText?: string) => {
    const q = (overrideText ?? composerValue).trim();
    if (!q || !selectedPatientKey || streaming) return;

    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;

    const userMsgId = `u-${Date.now()}`;
    const nextTitle =
      activeThread.messages.length === 0 ? (q.length > 42 ? `${q.slice(0, 42)}…` : q) : activeThread.title;

    const priorHistory = activeThread.messages
      .slice(-10)
      .map((m) => {
        if (m.role === "user") {
          return { role: "user" as const, content: m.content || "" };
        }
        const summary = [
          ...(m.result?.answer?.claims || []).map((c) => c.text || c.statement || ""),
          m.result?.answer?.clinical_context || "",
        ]
          .filter(Boolean)
          .join(" ");
        return { role: "assistant" as const, content: summary };
      })
      .filter((h) => h.content.trim().length > 0);

    let currentThread: ChatThread = {
      ...activeThread,
      title: nextTitle,
      updatedAt: Date.now(),
      messages: [
        ...activeThread.messages,
        { id: userMsgId, role: "user", content: q, createdAt: Date.now() },
      ],
    };
    setActiveThread(currentThread);
    setThreads(savePatientThread(currentThread));
    setComposerValue("");
    setStreaming(true);
    setStreamStatusText("Checking chart records…");
    announce(`Querying ${activePatientMeta?.name || selectedPatientKey}`);

    window.setTimeout(() => scrollEndRef.current?.scrollIntoView({ behavior: "smooth" }), 40);

    try {
      await api.streamQuery(
        {
          patient_id: selectedPatientKey,
          question: q,
          mode,
          budget,
          thread_id: activeThread.id,
          history: priorHistory,
        },
        (evName, data) => {
          if (evName === "orchestrate") {
            setStreamStatusText("Understanding your question…");
          } else if (evName === "verify_hash") {
            setStreamStatusText("Confirming patient record integrity…");
          } else if (evName === "router") {
            setStreamStatusText("Selecting relevant clinical sections…");
          } else if (evName === "planner") {
            setStreamStatusText("Planning chart lookup steps…");
          } else if (evName === "tools") {
            setStreamStatusText("Searching patient records & lab timelines…");
          } else if (evName === "pack") {
            setStreamStatusText(`Packing ${data.packed_count || ""} records (${data.packed_tokens?.toLocaleString() || ""} tok)…`);
          } else if (evName === "summarizer") {
            setStreamStatusText("Writing source-linked clinical response…");
          } else if (evName === "verifier") {
            setStreamStatusText("Verifying sources, dates, and numbers…");
          } else if (evName === "repair") {
            setStreamStatusText("Double-checking citations…");
          } else if (evName === "commentary") {
            setStreamStatusText("Preparing clinical context…");
          } else if (evName === "complete") {
            const finalized: ChatThread = {
              ...currentThread,
              updatedAt: Date.now(),
              messages: [
                ...currentThread.messages,
                {
                  id: `a-${Date.now()}`,
                  role: "assistant",
                  result: data as AssistantResult,
                  createdAt: Date.now(),
                },
              ],
            };
            currentThread = finalized;
            setActiveThread(finalized);
            setThreads(savePatientThread(finalized));
            announce("Verified response ready");
            window.setTimeout(() => scrollEndRef.current?.scrollIntoView({ behavior: "smooth" }), 60);
          } else if (evName === "error") {
            const errThread: ChatThread = {
              ...currentThread,
              updatedAt: Date.now(),
              messages: [
                ...currentThread.messages,
                {
                  id: `err-${Date.now()}`,
                  role: "assistant",
                  error: data?.error || "Query failed",
                  createdAt: Date.now(),
                },
              ],
            };
            currentThread = errThread;
            setActiveThread(errThread);
            setThreads(savePatientThread(errThread));
          }
        },
        ctrl.signal,
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        const errThread: ChatThread = {
          ...currentThread,
          updatedAt: Date.now(),
          messages: [
            ...currentThread.messages,
            {
              id: `err-${Date.now()}`,
              role: "assistant",
              error: err instanceof Error ? err.message : "Query failed",
              createdAt: Date.now(),
            },
          ],
        };
        setActiveThread(errThread);
        setThreads(savePatientThread(errThread));
      }
    } finally {
      setStreaming(false);
      setStreamStatusText("");
    }
  };

  const hasMessages = activeThread.messages.length > 0;
  const firstName = (activePatientMeta?.name || "this patient").split(" ")[0];

  return (
    <div className="flex h-dvh w-full overflow-hidden">
      <ChatSidebar
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        patients={patients}
        selectedPatientKey={selectedPatientKey}
        onSelectPatient={handleSelectPatient}
        threads={threads}
        activeThreadId={activeThread.id}
        onNewChat={handleNewChat}
        onSelectThread={handleSelectThread}
        onDeleteThread={handleDeleteThread}
        onOpenUpload={() => setUploadOpen(true)}
      />

      <div className="relative flex min-w-0 flex-1 flex-col bg-[var(--bg-canvas)]">
        {/* Always-Visible Persistent Patient Clinical Context Strip + Collapsible Rail */}
        <ClinicalContextBar
          sidebarOpen={sidebarOpen}
          onOpenSidebar={() => setSidebarOpen(true)}
          selectedPatientKey={selectedPatientKey}
          patientMeta={activePatientMeta}
          overview={overview}
          onInspectEntry={(pid, entryIdx, ptr) => inspectCitation(pid, entryIdx, ptr)}
          onPrefillQuestion={(q) => setComposerValue(q)}
        />

        {/* Centered Chat Canvas */}
        <main id="main-content" tabIndex={-1} className="relative flex-1 overflow-y-auto outline-none">
          {!hasMessages ? (
            <div className="mx-auto flex min-h-[calc(100%-24px)] max-w-[780px] flex-col items-center justify-center px-4 py-8">
              <motion.div
                layout
                transition={SPRING_DEFAULT}
                className="w-full space-y-6 text-center"
              >
                <div className="space-y-2">
                  <h1 className="type-greeting">What would you like to check in {firstName}&apos;s chart?</h1>
                </div>

                {/* Centered Floating Pill Composer */}
                <div className="text-left">
                  <FloatingComposer
                    value={composerValue}
                    onChange={setComposerValue}
                    onSubmit={() => submitQuery()}
                    onStop={() => abortRef.current?.abort()}
                    streaming={streaming}
                    mode={mode}
                    onModeChange={setMode}
                    budget={budget}
                    onBudgetChange={setBudget}
                    onOpenUpload={() => setUploadOpen(true)}
                    patientName={firstName}
                  />
                </div>

                {/* 3–4 Minimal Grounded Prompt Pills */}
                {(overview?.suggested_questions || []).length > 0 ? (
                  <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
                    {(overview?.suggested_questions || []).slice(0, 4).map((sq, idx) => (
                      <button
                        key={idx}
                        type="button"
                        onClick={() => submitQuery(sq.question)}
                        className="pressable rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3.5 py-1.5 text-xs text-[var(--fg-secondary)] hover:border-black/20 hover:text-[var(--fg-primary)] dark:hover:border-white/20"
                      >
                        {sq.label}
                      </button>
                    ))}
                  </div>
                ) : null}
              </motion.div>
            </div>
          ) : (
            <div className="mx-auto max-w-[780px] px-4 pb-36 pt-6 space-y-6">
              {activeThread.messages.map((msg) =>
                msg.role === "user" ? (
                  <div key={msg.id} className="flex justify-end">
                    <div className="max-w-[82%] rounded-[20px] bg-[var(--bg-bubble)] px-4 py-2.5 type-prose text-[var(--fg-primary)]">
                      {msg.content}
                    </div>
                  </div>
                ) : msg.error ? (
                  <div
                    key={msg.id}
                    role="alert"
                    className="rounded-2xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-xs text-[var(--accent-red)]"
                  >
                    {msg.error}
                  </div>
                ) : msg.result ? (
                  <AssistantMessage
                    key={msg.id}
                    result={msg.result}
                    onInspectCitation={inspectCitation}
                    onInspectCertificate={inspectCertificate}
                    onOpenEvidenceGraph={openEvidenceGraph}
                  />
                ) : null,
              )}

              {streaming ? (
                <div className="py-2">
                  <span className="shimmer-status text-xs font-medium">
                    {streamStatusText || "Thinking…"}
                  </span>
                </div>
              ) : null}

              <div ref={scrollEndRef} />
            </div>
          )}
        </main>

        {/* Docked Bottom Composer with Smooth Scroll-Fade Mask */}
        {hasMessages ? (
          <div className="composer-dock-fade pointer-events-none absolute inset-x-0 bottom-0 z-10 px-4 pb-4 pt-8">
            <div className="pointer-events-auto mx-auto max-w-[780px]">
              <FloatingComposer
                value={composerValue}
                onChange={setComposerValue}
                onSubmit={() => submitQuery()}
                onStop={() => abortRef.current?.abort()}
                streaming={streaming}
                mode={mode}
                onModeChange={setMode}
                budget={budget}
                onBudgetChange={setBudget}
                onOpenUpload={() => setUploadOpen(true)}
                patientName={firstName}
              />
            </div>
          </div>
        ) : null}
      </div>

      <UploadBundleDialog
        open={uploadOpen}
        onClose={() => setUploadOpen(false)}
        onUploaded={(created) => {
          reloadPatients();
          handleSelectPatient(created.patient_id);
        }}
      />
    </div>
  );
}
