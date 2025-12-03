"use client";

import dynamic from "next/dynamic";
import { useMemo } from "react";

const ForceGraph2D = dynamic(() => import("react-force-graph").then((mod) => mod.ForceGraph2D), { ssr: false });

export interface NetworkProps {
  nodes: { id: string; name: string; department: string; churnRisk?: number; degree?: number }[];
  links: { source: string; target: string; value: number }[];
}

export function NetworkGraph({ nodes, links }: NetworkProps) {
  const graphData = useMemo(
    () => ({
      nodes: nodes.map((n) => ({ ...n, val: (n.degree || 1) + 2 })),
      links: links.map((l) => ({ ...l })),
    }),
    [nodes, links]
  );

  return (
    <div className="h-96 bg-slate-900/60 rounded-xl border border-slate-800">
      <ForceGraph2D
        graphData={graphData as any}
        nodeLabel={(node: any) => `${node.name} (risk ${(node.churnRisk ?? 0).toFixed(2)})`}
        nodeColor={(node: any) => (node.churnRisk ?? 0) > 0.6 ? "#ef4444" : "#22c55e"}
        linkColor={() => "#64748b"}
      />
    </div>
  );
}
