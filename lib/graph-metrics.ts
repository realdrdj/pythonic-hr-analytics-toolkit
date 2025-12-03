export interface GraphNode {
  id: string;
  label: string;
}

export interface GraphEdge {
  source: string;
  target: string;
  weight: number;
}

export interface GraphMetricsResult {
  degreeCentrality: Record<string, number>;
  betweennessCentrality: Record<string, number>;
  interactionLoad: Record<string, number>;
  churnRiskScores: Record<string, number>;
}

export function buildGraph(
  employees: { id: string }[],
  interactions: { fromEmployeeId: string; toEmployeeId: string; interactionCount: number }[]
) {
  const nodes: GraphNode[] = employees.map((e) => ({ id: e.id, label: e.id }));
  const edges: GraphEdge[] = interactions.map((i) => ({
    source: i.fromEmployeeId,
    target: i.toEmployeeId,
    weight: i.interactionCount,
  }));
  return { nodes, edges };
}

export function computeDegreeCentrality(nodes: GraphNode[], edges: GraphEdge[]) {
  const centrality: Record<string, number> = {};
  nodes.forEach((node) => {
    const inDegree = edges.filter((e) => e.target === node.id).length;
    const outDegree = edges.filter((e) => e.source === node.id).length;
    centrality[node.id] = inDegree + outDegree;
  });
  return centrality;
}

export function computeInteractionLoad(nodes: GraphNode[], edges: GraphEdge[]) {
  const load: Record<string, number> = {};
  nodes.forEach((node) => {
    const outgoing = edges
      .filter((e) => e.source === node.id)
      .reduce((sum, e) => sum + e.weight, 0);
    const incoming = edges
      .filter((e) => e.target === node.id)
      .reduce((sum, e) => sum + e.weight, 0);
    load[node.id] = outgoing + incoming;
  });
  return load;
}

export function computeApproximateBetweennessCentrality(nodes: GraphNode[], edges: GraphEdge[]) {
  const betweenness: Record<string, number> = {};
  nodes.forEach((node) => {
    const inDegree = edges.filter((e) => e.target === node.id).length;
    const outDegree = edges.filter((e) => e.source === node.id).length;
    betweenness[node.id] = inDegree * outDegree;
  });
  return betweenness;
}

export function computeChurnRiskScore(
  degreeCentrality: number,
  betweennessCentrality: number,
  interactionLoad: number,
  tenureInYears: number,
  avgDegreeCentrality: number,
  avgInteractionLoad: number
) {
  let score = 0;
  const tenureRisk = Math.max(0, 1 - tenureInYears / 5);
  score += tenureRisk * 0.3;

  const centralityDeviation = Math.abs(degreeCentrality - avgDegreeCentrality) / (avgDegreeCentrality || 1);
  const centralityRisk = Math.min(1, centralityDeviation / 2);
  score += centralityRisk * 0.3;

  const loadDeviation = Math.abs(interactionLoad - avgInteractionLoad) / (avgInteractionLoad || 1);
  const loadRisk = Math.min(1, loadDeviation / 2);
  score += loadRisk * 0.4;

  return Math.min(1, Math.max(0, score));
}

export function computeMetrics(
  employees: { id: string; hireDate: Date }[],
  interactions: { fromEmployeeId: string; toEmployeeId: string; interactionCount: number }[]
): GraphMetricsResult {
  const { nodes, edges } = buildGraph(employees, interactions);
  const degreeCentrality = computeDegreeCentrality(nodes, edges);
  const betweennessCentrality = computeApproximateBetweennessCentrality(nodes, edges);
  const interactionLoad = computeInteractionLoad(nodes, edges);

  const avgDegreeCentrality =
    Object.values(degreeCentrality).reduce((sum, v) => sum + v, 0) / (nodes.length || 1);
  const avgInteractionLoad =
    Object.values(interactionLoad).reduce((sum, v) => sum + v, 0) / (nodes.length || 1);

  const churnRiskScores: Record<string, number> = {};
  nodes.forEach((node) => {
    const tenureMs = Date.now() - employees.find((e) => e.id === node.id)!.hireDate.getTime();
    const tenureYears = tenureMs / (1000 * 60 * 60 * 24 * 365);
    churnRiskScores[node.id] = computeChurnRiskScore(
      degreeCentrality[node.id],
      betweennessCentrality[node.id],
      interactionLoad[node.id],
      tenureYears,
      avgDegreeCentrality,
      avgInteractionLoad
    );
  });

  return { degreeCentrality, betweennessCentrality, interactionLoad, churnRiskScores };
}
