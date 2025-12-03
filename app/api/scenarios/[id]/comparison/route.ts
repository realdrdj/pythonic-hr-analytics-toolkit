import { NextResponse } from "next/server";
import { prisma } from "@/lib/prisma";
import { computeMetrics } from "@/lib/graph-metrics";
import { adjustInteractionsForScenario } from "@/lib/scenario-utils";
import { requireAuth } from "@/lib/session";

async function ensureBaselineMetrics(organizationId: string) {
  const existing = await prisma.employeeMetrics.findFirst({ where: { organizationId, scenarioId: null } });
  if (existing) return;
  const [employees, interactions] = await Promise.all([
    prisma.employee.findMany({ where: { organizationId } }),
    prisma.interaction.findMany({ where: { organizationId } }),
  ]);
  const metrics = computeMetrics(
    employees.map((e) => ({ id: e.id, hireDate: e.hireDate })),
    interactions.map((i) => ({
      fromEmployeeId: i.fromEmployeeId,
      toEmployeeId: i.toEmployeeId,
      interactionCount: i.interactionCount,
    }))
  );
  await prisma.employeeMetrics.createMany({
    data: employees.map((e) => ({
      employeeId: e.id,
      degreeCentrality: metrics.degreeCentrality[e.id] || 0,
      betweennessCentrality: metrics.betweennessCentrality[e.id] || 0,
      interactionLoad: metrics.interactionLoad[e.id] || 0,
      churnRiskScore: metrics.churnRiskScores[e.id] || 0,
      organizationId,
      scenarioId: null,
    })),
    skipDuplicates: true,
  });
}

async function ensureScenarioMetrics(scenarioId: string, organizationId: string) {
  const existing = await prisma.employeeMetrics.findFirst({ where: { scenarioId, organizationId } });
  if (existing) return;
  const [employees, interactions, changes] = await Promise.all([
    prisma.employee.findMany({ where: { organizationId } }),
    prisma.interaction.findMany({ where: { organizationId } }),
    prisma.scenarioChange.findMany({ where: { scenarioId } }),
  ]);

  const interactionSet = adjustInteractionsForScenario(interactions, changes);
  const metrics = computeMetrics(
    employees.map((e) => ({ id: e.id, hireDate: e.hireDate })),
    interactionSet
  );
  await prisma.employeeMetrics.createMany({
    data: employees.map((e) => ({
      employeeId: e.id,
      degreeCentrality: metrics.degreeCentrality[e.id] || 0,
      betweennessCentrality: metrics.betweennessCentrality[e.id] || 0,
      interactionLoad: metrics.interactionLoad[e.id] || 0,
      churnRiskScore: metrics.churnRiskScores[e.id] || 0,
      organizationId,
      scenarioId,
    })),
    skipDuplicates: true,
  });
}

export async function GET(_request: Request, { params }: { params: { id: string } }) {
  try {
    const session = await requireAuth();
    const organizationId = session.user!.organizationId;
    const scenario = await prisma.scenario.findUnique({ where: { id: params.id } });
    if (!scenario || scenario.organizationId !== organizationId) {
      return NextResponse.json({ error: "Scenario not found" }, { status: 404 });
    }

    await ensureBaselineMetrics(organizationId);
    await ensureScenarioMetrics(scenario.id, organizationId);

    const [baseline, scenarioMetrics, changes] = await Promise.all([
      prisma.employeeMetrics.findMany({ where: { organizationId, scenarioId: null }, include: { employee: true } }),
      prisma.employeeMetrics.findMany({ where: { organizationId, scenarioId: scenario.id }, include: { employee: true } }),
      prisma.scenarioChange.findMany({ where: { scenarioId: scenario.id }, include: { employee: true, newManager: true } }),
    ]);

    return NextResponse.json({ baseline, scenario: scenarioMetrics, changes, scenario });
  } catch (error: any) {
    const status = error?.message === "Unauthorized" ? 401 : 500;
    return NextResponse.json({ error: error?.message || "Unable to load comparison" }, { status });
  }
}
