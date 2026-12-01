import React, { useEffect, useMemo, useRef, useState } from "react";
import { GraphEdge, GraphNode } from "@/lib/api";

const TYPE_COLORS: Record<string, string> = {
  Patient: "#0071e3",
  Encounter: "#6366f1",
  Observation: "#0d9488",
  Condition: "#e11d48",
  MedicationRequest: "#d97706",
  Medication: "#f59e0b",
  AllergyIntolerance: "#dc2626",
  DiagnosticReport: "#8b5cf6",
  Procedure: "#2563eb",
  Immunization: "#16a34a",
  CarePlan: "#059669",
  DocumentReference: "#64748b",
  Claim: "#9333ea",
  ExplanationOfBenefit: "#7c3aed",
};

function colorForType(rt: string): string {
  return TYPE_COLORS[rt] || "#475569";
}

export function GroundedEvidenceGraph({
  nodes,
  edges,
  onSelectEntry,
}: {
  nodes: GraphNode[];
  edges: GraphEdge[];
  onSelectEntry: (entryIndex: number) => void;
}) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const [width, setWidth] = useState(640);
  const height = 270;
  const [positions, setPositions] = useState<Record<string, { x: number; y: number }>>({});
  const dragRef = useRef<{
    id: string | null;
    offsetX: number;
    offsetY: number;
    moved: boolean;
  }>({ id: null, offsetX: 0, offsetY: 0, moved: false });

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const measure = () => setWidth(Math.max(320, el.clientWidth || 640));
    measure();
    if (typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(measure);
      ro.observe(el);
      return () => ro.disconnect();
    }
  }, []);

  const displayNodes = useMemo(() => nodes.slice(0, 18), [nodes]);
  const nodeIds = useMemo(() => new Set(displayNodes.map((n) => n.id)), [displayNodes]);
  const displayEdges = useMemo(
    () => edges.filter((e) => nodeIds.has(e.source) && nodeIds.has(e.target)),
    [edges, nodeIds],
  );

  useEffect(() => {
    const cx = width / 2;
    const cy = height / 2;
    const center = displayNodes.find((n) => n.is_center) || displayNodes[0];
    const others = displayNodes.filter((n) => !center || n.id !== center.id);
    const rx = Math.max(90, width * 0.36);
    const ry = Math.max(70, height * 0.36);
    const next: Record<string, { x: number; y: number }> = {};
    if (center) next[center.id] = { x: cx, y: cy };
    others.forEach((n, idx) => {
      const theta = -Math.PI / 2 + (2 * Math.PI * idx) / Math.max(1, others.length);
      next[n.id] = { x: cx + rx * Math.cos(theta), y: cy + ry * Math.sin(theta) };
    });
    setPositions(next);
  }, [displayNodes, width]);

  if (!displayNodes.length) return null;

  const onNodePointerDown = (e: React.PointerEvent<SVGGElement>, nodeId: string) => {
    const p = positions[nodeId];
    const svg = e.currentTarget.ownerSVGElement;
    if (!p || !svg) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    const rect = svg.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    dragRef.current = {
      id: nodeId,
      offsetX: p.x - px,
      offsetY: p.y - py,
      moved: false,
    };
  };

  const onSvgPointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const d = dragRef.current;
    if (!d.id) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const nx = Math.max(24, Math.min(width - 24, e.clientX - rect.left + d.offsetX));
    const ny = Math.max(24, Math.min(height - 24, e.clientY - rect.top + d.offsetY));
    d.moved = true;
    setPositions((prev) => ({ ...prev, [d.id as string]: { x: nx, y: ny } }));
  };

  const onSvgPointerUp = (node?: GraphNode) => {
    const wasMoved = dragRef.current.moved;
    dragRef.current.id = null;
    if (!wasMoved && node) {
      onSelectEntry(node.entry_index);
    }
  };

  return (
    <div ref={wrapRef} className="glass-card rounded-2xl p-3">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="type-micro uppercase text-[var(--fg-secondary)]">Grounded Evidence Thread</div>
          <p className="text-xs text-[var(--fg-secondary)]">
            Drag any FHIR node to rearrange; click a node to open its raw JSON & RFC 6901 pointer.
          </p>
        </div>
        <span className="num-tabular rounded-full bg-black/[0.05] px-2.5 py-0.5 text-xs font-medium dark:bg-white/[0.08]">
          {displayNodes.length} nodes · {displayEdges.length} links
        </span>
      </div>
      <svg
        width={width}
        height={height}
        viewBox={`0 0 ${width} ${height}`}
        onPointerMove={onSvgPointerMove}
        className="block w-full select-none rounded-xl bg-black/[0.025] dark:bg-white/[0.03]"
        role="img"
        aria-label="Interactive grounded FHIR evidence graph"
      >
        <g>
          {displayEdges.map((edge, idx) => {
            const s = positions[edge.source];
            const t = positions[edge.target];
            if (!s || !t) return null;
            return (
              <line
                key={`${edge.source}-${edge.target}-${idx}`}
                x1={s.x}
                y1={s.y}
                x2={t.x}
                y2={t.y}
                stroke="currentColor"
                strokeOpacity={0.22}
                strokeWidth={1.5}
              />
            );
          })}
        </g>
        <g>
          {displayNodes.map((node) => {
            const p = positions[node.id];
            if (!p) return null;
            const fill = colorForType(node.resource_type);
            const r = node.is_center ? 16 : node.cited ? 13 : 10;
            return (
              <g
                key={node.id}
                transform={`translate(${p.x}, ${p.y})`}
                onPointerDown={(e) => onNodePointerDown(e, node.id)}
                onPointerUp={() => onSvgPointerUp(node)}
                className="cursor-pointer"
              >
                {node.cited ? <circle r={r + 4} fill="none" stroke="#f59e0b" strokeWidth={2} /> : null}
                <circle r={r} fill={fill} stroke="#ffffff" strokeWidth={1.5} />
                <text
                  y={r + 12}
                  textAnchor="middle"
                  className="fill-[var(--fg-primary)] text-[10px] font-medium"
                >
                  {node.is_center ? "Patient" : `${node.id} · ${node.resource_type.slice(0, 10)}`}
                </text>
              </g>
            );
          })}
        </g>
      </svg>
    </div>
  );
}
