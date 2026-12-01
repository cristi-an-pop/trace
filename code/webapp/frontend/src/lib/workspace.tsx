import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { useLocation } from "react-router-dom";
import {
  AssistantResult,
  GraphEdge,
  GraphNode,
  ProofCertificateItem,
  SourceInspection,
  api,
} from "./api";
import { ArtifactCanvas, CanvasTab } from "@/components/ArtifactCanvas";

export interface InspectedCertificate {
  cert: ProofCertificateItem;
  fullText?: string;
}

interface WorkspaceContextValue {
  inspectCitation: (
    patientId: string,
    entryIndex: number,
    pointer?: string,
    evidenceGraph?: { nodes: GraphNode[]; edges: GraphEdge[] },
  ) => void;
  inspectCertificate: (cert: ProofCertificateItem, fullText?: string) => void;
  openEvidenceGraph: (result: AssistantResult) => void;
  closeCanvas: () => void;
  canvasOpen: boolean;
  announce: (msg: string) => void;
}

const WorkspaceContext = createContext<WorkspaceContextValue>({
  inspectCitation: () => {},
  inspectCertificate: () => {},
  openEvidenceGraph: () => {},
  closeCanvas: () => {},
  canvasOpen: false,
  announce: () => {},
});

export function useWorkspace() {
  return useContext(WorkspaceContext);
}

export function WorkspaceShell({ children }: { children: React.ReactNode }) {
  const location = useLocation();
  const [canvasOpen, setCanvasOpen] = useState(false);
  const [canvasTab, setCanvasTab] = useState<CanvasTab>("source");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [inspection, setInspection] = useState<SourceInspection | null>(null);
  const [inspectedCert, setInspectedCert] = useState<InspectedCertificate | null>(null);
  const [graphData, setGraphData] = useState<{ patientId: string; nodes: GraphNode[]; edges: GraphEdge[] } | null>(null);
  const [liveMessage, setLiveMessage] = useState("");

  // Never bleed open ArtifactCanvas across routes (/ -> /record/:id -> /benchmarks)
  useEffect(() => {
    setCanvasOpen(false);
    setGraphData(null);
    setInspection(null);
    setInspectedCert(null);
    setError(null);
  }, [location.pathname]);

  const inspectCitation = useCallback(
    async (
      patientId: string,
      entryIndex: number,
      pointer?: string,
      evidenceGraph?: { nodes: GraphNode[]; edges: GraphEdge[] },
    ) => {
      if (evidenceGraph?.nodes?.length) {
        setGraphData({
          patientId,
          nodes: evidenceGraph.nodes,
          edges: evidenceGraph.edges,
        });
      }
      setInspectedCert(null);
      setCanvasOpen(true);
      setCanvasTab("source");
      setLoading(true);
      setError(null);
      try {
        const data = await api.getSourceEntry(patientId, entryIndex, pointer);
        setInspection(data);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to inspect source entry");
      } finally {
        setLoading(false);
      }
    },
    [],
  );

  const inspectCertificate = useCallback((cert: ProofCertificateItem, fullText?: string) => {
    setInspection(null);
    setError(null);
    setLoading(false);
    setInspectedCert({ cert, fullText });
    setCanvasTab("source");
    setCanvasOpen(true);
  }, []);

  const openEvidenceGraph = useCallback((result: AssistantResult) => {
    if (!result.evidence_graph?.nodes?.length) return;
    setGraphData({
      patientId: result.patient_id,
      nodes: result.evidence_graph.nodes,
      edges: result.evidence_graph.edges,
    });
    setCanvasTab("graph");
    setCanvasOpen(true);
  }, []);

  const closeCanvas = useCallback(() => {
    setCanvasOpen(false);
  }, []);

  const announce = useCallback((msg: string) => {
    setLiveMessage(msg);
  }, []);

  return (
    <WorkspaceContext.Provider
      value={{ inspectCitation, inspectCertificate, openEvidenceGraph, closeCanvas, canvasOpen, announce }}
    >
      <div className="flex h-dvh w-full overflow-hidden bg-[var(--bg-canvas)] text-[var(--fg-primary)]">
        <a
          href="#main-content"
          className="visually-hidden fixed left-3 top-3 z-50 rounded-xl bg-[var(--fg-primary)] px-4 py-2 text-xs font-semibold text-[var(--bg-canvas)] shadow-lg"
        >
          Skip to main content
        </a>

        <div className="flex min-w-0 flex-1 overflow-hidden">{children}</div>

        <ArtifactCanvas
          open={canvasOpen}
          activeTab={canvasTab}
          onTabChange={setCanvasTab}
          loading={loading}
          error={error}
          inspection={inspection}
          inspectedCertificate={inspectedCert}
          graphData={graphData}
          onInspectEntry={inspectCitation}
          onClose={closeCanvas}
        />

        <div className="sr-only" aria-live="polite" aria-atomic="true">
          {liveMessage}
        </div>
      </div>
    </WorkspaceContext.Provider>
  );
}
