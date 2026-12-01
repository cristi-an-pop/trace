import { AssistantResult } from "./api";

export interface ChatTurnMessage {
  id: string;
  role: "user" | "assistant";
  content?: string;
  result?: AssistantResult;
  error?: string;
  createdAt: number;
}

export interface ChatThread {
  id: string;
  patientKey: string;
  title: string;
  updatedAt: number;
  messages: ChatTurnMessage[];
}

const STORAGE_KEY = "icr_studio_threads_v1";

function readStore(): Record<string, ChatThread[]> {
  if (typeof window === "undefined") return {};
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

function writeStore(store: Record<string, ChatThread[]>) {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(store));
  } catch {
    /* ignore storage quota failures */
  }
}

export function listPatientThreads(patientKey: string): ChatThread[] {
  const store = readStore();
  return [...(store[patientKey] || [])].sort((a, b) => b.updatedAt - a.updatedAt);
}

export function createThread(patientKey: string, title = "New clinical chat"): ChatThread {
  return {
    id: `thr-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    patientKey,
    title,
    updatedAt: Date.now(),
    messages: [],
  };
}

export function savePatientThread(thread: ChatThread): ChatThread[] {
  const store = readStore();
  const list = [...(store[thread.patientKey] || [])];
  const idx = list.findIndex((t) => t.id === thread.id);
  if (idx >= 0) {
    list[idx] = thread;
  } else {
    list.unshift(thread);
  }
  store[thread.patientKey] = list.slice(0, 25);
  writeStore(store);
  return listPatientThreads(thread.patientKey);
}

export function deletePatientThread(patientKey: string, threadId: string): ChatThread[] {
  const store = readStore();
  store[patientKey] = (store[patientKey] || []).filter((t) => t.id !== threadId);
  writeStore(store);
  return listPatientThreads(patientKey);
}
