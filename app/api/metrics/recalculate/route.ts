import { NextResponse } from "next/server";
import { prisma } from "@/lib/prisma";
import { computeMetrics } from "@/lib/graph-metrics";
import { adjustInteractionsForScenario } from "@/lib/scenario-utils";
import { ensureAdmin, requireAuth } from "@/lib/session";

export async function POST(request: Request) {
  try {
    const session = await requireAuth();
    ensureAdmin(session);
    const { searchParams } = new URL(request.url);
    const scenarioId = searchParams.get("scenarioId");

    const organizationId = session.user!.organizationId;

    const [employees, interactions, scenarioChanges] = await Promise.all([
      prisma.employee.findMany({ where: { organizationId } }),
      prisma.interaction.findMany({ where: { organizationId } }),
      scenarioId
        ? prisma.scenarioChange.findMany({ where: { scenarioId }, include: { employee: true } })
        : Promise.resolve([]),
    ]);

    let interactionSet = interactions.map((i) => ({
      fromEmployeeId: i.fromEmployeeId,
      toEmployeeId: i.toEmployeeId,
      interactionCount: i.interactionCount,
    }));

    if (scenarioId) {
      interactionSet = adjustInteractionsForScenario(interactions, scenarioChanges);
    }

    const metrics = computeMetrics(
      employees.map((e) => ({ id: e.id, hireDate: e.hireDate })),
      interactionSet
    );

    await prisma.$transaction(async (tx) => {
      if (!scenarioId) {
        await tx.employeeMetrics.deleteMany({ where: { organizationId, scenarioId: null } });
      } else {
        await tx.employeeMetrics.deleteMany({ where: { organizationId, scenarioId } });
      }

      for (const employee of employees) {
        await tx.employeeMetrics.create({
          data: {
            employeeId: employee.id,
            degreeCentrality: metrics.degreeCentrality[employee.id] || 0,
            betweennessCentrality: metrics.betweennessCentrality[employee.id] || 0,
            interactionLoad: metrics.interactionLoad[employee.id] || 0,
            churnRiskScore: metrics.churnRiskScores[employee.id] || 0,
            organizationId,
            scenarioId: scenarioId || null,
          },
        });
      }
    });

    return NextResponse.json({ message: "Metrics recalculated", metrics });
  } catch (error: any) {
    console.error("Metrics recalculation error", error);
    const status = error?.message === "Unauthorized" ? 401 : error?.message === "Forbidden" ? 403 : 500;
    return NextResponse.json({ error: error?.message || "Unable to recalculate" }, { status });
  }
}
