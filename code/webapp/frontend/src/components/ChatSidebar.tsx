import React, { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  BarChart3,
  Check,
  ChevronDown,
  FileText,
  Moon,
  PanelLeftClose,
  Plus,
  ShieldCheck,
  SquarePen,
  Sun,
  Trash2,
  Upload,
} from "lucide-react";
import { PatientListItem } from "@/lib/api";
import { ChatThread } from "@/lib/chatStore";
import { useTheme } from "@/lib/theme";

export function ChatSidebar({
  open,
  onClose,
  patients,
  selectedPatientKey,
  onSelectPatient,
  threads,
  activeThreadId,
  onNewChat,
  onSelectThread,
  onDeleteThread,
  onOpenUpload,
}: {
  open: boolean;
  onClose: () => void;
  patients: PatientListItem[];
  selectedPatientKey: string;
  onSelectPatient: (patientKey: string) => void;
  threads: ChatThread[];
  activeThreadId: string;
  onNewChat: () => void;
  onSelectThread: (threadId: string) => void;
  onDeleteThread: (threadId: string) => void;
  onOpenUpload: () => void;
}) {
  const { resolvedTheme, setTheme } = useTheme();
  const [pickerOpen, setPickerOpen] = useState(false);
  const [search, setSearch] = useState("");
  const pickerRef = useRef<HTMLDivElement | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);

  const activePatient = useMemo(
    () => patients.find((p) => p.alias === selectedPatientKey || p.patient_id === selectedPatientKey) || patients[0],
    [patients, selectedPatientKey],
  );

  const filteredPatients = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return patients;
    return patients.filter(
      (p) =>
        p.name.toLowerCase().includes(q) ||
        p.patient_id.toLowerCase().includes(q) ||
        (p.alias && p.alias.toLowerCase().includes(q)),
    );
  }, [patients, search]);

  useEffect(() => {
    if (!pickerOpen) return;
    const t = window.setTimeout(() => searchInputRef.current?.focus(), 20);
    const onDown = (e: MouseEvent) => {
      if (pickerRef.current && !pickerRef.current.contains(e.target as Node)) {
        setPickerOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setPickerOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      window.clearTimeout(t);
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [pickerOpen]);

  const recordKey = activePatient?.alias || activePatient?.patient_id || selectedPatientKey;

  if (!open) return null;

  return (
    <aside
      aria-label="Conversations and patient selector"
      className="flex h-dvh w-[260px] shrink-0 flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-sidebar)] text-[var(--fg-primary)]"
    >
      {/* Top Row: Collapse & New Chat */}
      <div className="flex items-center justify-between px-3 pt-3 pb-2">
        <button
          type="button"
          onClick={onClose}
          aria-label="Collapse sidebar"
          title="Collapse sidebar"
          className="pressable inline-flex h-8 w-8 items-center justify-center rounded-lg text-[var(--fg-secondary)] hover:bg-black/[0.05] hover:text-[var(--fg-primary)] dark:hover:bg-white/[0.07]"
        >
          <PanelLeftClose className="h-4 w-4" />
        </button>

        <span className="text-xs font-semibold tracking-tight text-[var(--fg-secondary)]">ICR Clinical</span>

        <button
          type="button"
          onClick={onNewChat}
          aria-label="New clinical chat"
          title="New chat"
          className="pressable inline-flex h-8 w-8 items-center justify-center rounded-lg text-[var(--fg-secondary)] hover:bg-black/[0.05] hover:text-[var(--fg-primary)] dark:hover:bg-white/[0.07]"
        >
          <SquarePen className="h-4 w-4" />
        </button>
      </div>

      {/* Active Patient Picker Popover */}
      <div ref={pickerRef} className="relative px-2.5 py-1.5">
        <button
          type="button"
          aria-expanded={pickerOpen}
          onClick={() => setPickerOpen((v) => !v)}
          className="pressable flex w-full items-center justify-between gap-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-left text-xs transition-colors hover:border-black/20 dark:hover:border-white/20"
        >
          <div className="min-w-0">
            <div className="flex items-center justify-between gap-2">
              <span className="truncate font-semibold">{activePatient?.name || "Select patient"}</span>
            </div>
            <div className="mt-0.5 truncate text-[11px] text-[var(--fg-secondary)] num-tabular">
              {activePatient
                ? `${activePatient.resources.toLocaleString()} res · ${activePatient.alias ? activePatient.alias : activePatient.split}${
                    activePatient.allergies > 0 ? ` · ${activePatient.allergies} allergy` : ""
                  }`
                : "112 Synthea charts"}
            </div>
          </div>
          <ChevronDown className="h-3.5 w-3.5 shrink-0 text-[var(--fg-secondary)]" />
        </button>

        {pickerOpen ? (
          <div className="surface-popover absolute left-2.5 right-2.5 top-[calc(100%+4px)] z-40 rounded-2xl p-2">
            <label htmlFor="sidebar-patient-search" className="sr-only">
              Search 112 patients
            </label>
            <input
              ref={searchInputRef}
              id="sidebar-patient-search"
              type="search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder={`Search ${patients.length || 112} patients…`}
              className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2.5 py-1.5 text-xs placeholder:text-[var(--fg-secondary)]"
            />
            <ul className="mt-2 max-h-60 space-y-0.5 overflow-y-auto pr-0.5">
              {filteredPatients.map((p) => {
                const key = p.alias || p.patient_id;
                const selected = key === recordKey || p.patient_id === activePatient?.patient_id;
                return (
                  <li key={p.patient_id}>
                    <button
                      type="button"
                      onClick={() => {
                        onSelectPatient(key);
                        setPickerOpen(false);
                        setSearch("");
                      }}
                      className="flex w-full items-center justify-between gap-2 rounded-lg px-2 py-1.5 text-left text-xs hover:bg-black/[0.05] dark:hover:bg-white/[0.06]"
                    >
                      <div className="min-w-0">
                        <div className="truncate font-medium">{p.name}</div>
                        <div className="flex flex-wrap items-center gap-x-1.5 text-[10px] text-[var(--fg-secondary)] num-tabular">
                          <span>{p.source ? `${p.source} · ` : ""}{p.alias ? p.alias : p.split} · {(p.raw_tokens / 1000).toFixed(0)}k tok</span>
                          {p.allergies > 0 ? (
                            <span className="text-[var(--accent-red)]">
                              · {p.allergies} {p.allergies === 1 ? "allergy" : "allergies"}
                            </span>
                          ) : null}
                          {p.different_value_groups > 0 ? (
                            <span className="text-[var(--accent-amber)]">· lab collision</span>
                          ) : null}
                        </div>
                      </div>
                      {selected ? <Check className="h-3.5 w-3.5 shrink-0 text-[var(--accent-blue)]" /> : null}
                    </button>
                  </li>
                );
              })}
            </ul>
            <div className="mt-2 border-t border-[var(--border-subtle)] pt-1.5">
              <button
                type="button"
                onClick={() => {
                  setPickerOpen(false);
                  onOpenUpload();
                }}
                className="pressable flex w-full items-center justify-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-medium text-[var(--fg-primary)] hover:bg-black/[0.05] dark:hover:bg-white/[0.06]"
              >
                <Upload className="h-3.5 w-3.5" />
                Upload FHIR Bundle…
              </button>
            </div>
          </div>
        ) : null}
      </div>

      {/* Chat Threads for Active Patient */}
      <div className="flex-1 overflow-y-auto px-2.5 py-2">
        <div className="mb-1.5 flex items-center justify-between px-2">
          <span className="type-micro uppercase text-[var(--fg-secondary)]">Chats</span>
          <button
            type="button"
            onClick={onNewChat}
            className="inline-flex items-center gap-1 text-[11px] text-[var(--fg-secondary)] hover:text-[var(--fg-primary)]"
          >
            <Plus className="h-3 w-3" /> New
          </button>
        </div>

        <ul className="space-y-0.5">
          {threads.map((thr) => {
            const active = thr.id === activeThreadId;
            return (
              <li key={thr.id} className="group relative flex items-center">
                <button
                  type="button"
                  onClick={() => onSelectThread(thr.id)}
                  className={[
                    "w-full truncate rounded-xl px-2.5 py-2 pr-7 text-left text-xs transition-colors",
                    active
                      ? "bg-black/[0.07] font-medium text-[var(--fg-primary)] dark:bg-white/[0.10]"
                      : "text-[var(--fg-secondary)] hover:bg-black/[0.04] hover:text-[var(--fg-primary)] dark:hover:bg-white/[0.05]",
                  ].join(" ")}
                >
                  {thr.title}
                </button>
                {threads.length > 1 || thr.messages.length > 0 ? (
                  <button
                    type="button"
                    aria-label={`Delete chat ${thr.title}`}
                    onClick={() => onDeleteThread(thr.id)}
                    className="absolute right-1.5 rounded-md p-1 text-[var(--fg-secondary)] opacity-0 transition-opacity hover:text-[var(--accent-red)] group-hover:opacity-100 focus-visible:opacity-100"
                  >
                    <Trash2 className="h-3 w-3" />
                  </button>
                ) : null}
              </li>
            );
          })}
        </ul>
      </div>

      {/* Quiet Utility Footer */}
      <div className="border-t border-[var(--border-subtle)] px-2.5 py-2.5 space-y-0.5 text-xs">
        <Link
          to={`/record/${encodeURIComponent(recordKey)}`}
          className="flex items-center gap-2 rounded-xl px-2.5 py-1.5 text-[var(--fg-secondary)] hover:bg-black/[0.04] hover:text-[var(--fg-primary)] dark:hover:bg-white/[0.06]"
        >
          <FileText className="h-3.5 w-3.5" />
          <span>Patient Record</span>
        </Link>
        <Link
          to="/benchmarks"
          className="flex items-center gap-2 rounded-xl px-2.5 py-1.5 text-[var(--fg-secondary)] hover:bg-black/[0.04] hover:text-[var(--fg-primary)] dark:hover:bg-white/[0.06]"
        >
          <BarChart3 className="h-3.5 w-3.5" />
          <span>Eval Benchmarks</span>
        </Link>
        <div className="flex items-center justify-between px-2.5 pt-1 text-[11px] text-[var(--fg-secondary)]">
          <span
            className="inline-flex items-center gap-1"
            title="Deterministic FHIR temporal graph — SHA-256 verified"
          >
            <ShieldCheck className="h-3.5 w-3.5 text-[var(--accent-green)]" aria-hidden="true" />
            Verified
          </span>
          <button
            type="button"
            onClick={() => setTheme(resolvedTheme === "dark" ? "light" : "dark")}
            aria-label={`Switch to ${resolvedTheme === "dark" ? "light" : "dark"} mode`}
            className="pressable inline-flex items-center gap-1 rounded-lg px-2 py-1 hover:bg-black/[0.05] hover:text-[var(--fg-primary)] dark:hover:bg-white/[0.07]"
          >
            {resolvedTheme === "dark" ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
            <span>{resolvedTheme === "dark" ? "Light" : "Dark"}</span>
          </button>
        </div>
      </div>
    </aside>
  );
}
