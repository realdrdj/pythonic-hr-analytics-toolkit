import { prisma } from "@/lib/prisma";
import { authOptions } from "@/lib/auth";
import { getServerSession } from "next-auth";
import { redirect } from "next/navigation";
import { AddChangeForm } from "@/components/scenarios/AddChangeForm";
import { RecalculateButton } from "@/components/data/RecalculateButton";
import { NetworkGraph } from "@/components/network/NetworkGraph";
import { adjustInteractionsForScenario } from "@/lib/scenario-utils";

export default async function ScenarioDetail({ params }: { params: { id: string } }) {
  const session = await getServerSession(authOptions);
  if (!session?.user) redirect("/login");
  const organizationId = session.user.organizationId;

  const scenario = await prisma.scenario.findUnique({
    where: { id: params.id },
    include: { changes: { include: { employee: true, newManager: true } }, createdByUser: true },
  });
  if (!scenario || scenario.organizationId !== organizationId) redirect("/app/scenarios");

  const [employees, interactions, baselineMetrics, scenarioMetrics] = await Promise.all([
    prisma.employee.findMany({ where: { organizationId } }),
    prisma.interaction.findMany({ where: { organizationId } }),
    prisma.employeeMetrics.findMany({ where: { organizationId, scenarioId: null }, include: { employee: true } }),
    prisma.employeeMetrics.findMany({ where: { organizationId, scenarioId: scenario.id }, include: { employee: true } }),
  ]);

  const scenarioInteractions = adjustInteractionsForScenario(interactions, scenario.changes);

  const baselineNodes = employees.map((e) => ({
    id: e.id,
    name: e.name,
    department: e.department,
    churnRisk: baselineMetrics.find((m) => m.employeeId === e.id)?.churnRiskScore ?? 0,
    degree: baselineMetrics.find((m) => m.employeeId === e.id)?.degreeCentrality ?? 1,
  }));
  const scenarioNodes = employees.map((e) => ({
    id: e.id,
    name: e.name,
    department: e.department,
    churnRisk: scenarioMetrics.find((m) => m.employeeId === e.id)?.churnRiskScore ?? 0,
    degree: scenarioMetrics.find((m) => m.employeeId === e.id)?.degreeCentrality ?? 1,
  }));

  const baselineLinks = interactions.map((i) => ({ source: i.fromEmployeeId, target: i.toEmployeeId, value: i.interactionCount }));
  const scenarioLinks = scenarioInteractions.map((i) => ({ source: i.fromEmployeeId, target: i.toEmployeeId, value: i.interactionCount }));

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <p className="text-sm text-slate-400">Scenario</p>
          <h1 className="text-2xl font-bold">{scenario.name}</h1>
          <p className="text-sm text-slate-400">{scenario.description}</p>
        </div>
        {session.user.role === "admin" && <RecalculateButton scenarioId={scenario.id} />}
      </div>

      <div className="grid md:grid-cols-3 gap-4">
        <div className="md:col-span-2 card space-y-3">
          <div className="flex items-center gap-3">
            <h3 className="text-lg font-semibold">Network comparison</h3>
          </div>
          <div className="grid md:grid-cols-2 gap-3">
            <div>
              <p className="text-sm text-slate-400 mb-2">Baseline</p>
              <NetworkGraph nodes={baselineNodes} links={baselineLinks} />
            </div>
            <div>
              <p className="text-sm text-slate-400 mb-2">Scenario</p>
              <NetworkGraph nodes={scenarioNodes} links={scenarioLinks} />
            </div>
          </div>
        </div>
        <div className="space-y-3">
          {session.user.role === "admin" && <AddChangeForm scenarioId={scenario.id} employees={employees.map((e) => ({ id: e.id, name: e.name }))} />}
          <div className="card space-y-2">
            <h3 className="font-semibold">Changes</h3>
            <ul className="text-sm space-y-1">
              {scenario.changes.map((change) => (
                <li key={change.id} className="flex justify-between">
                  <span>
                    {change.employee.name} → {change.newManager.name}
                  </span>
                  <span className="text-xs text-slate-500">{change.notes}</span>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </div>

      <div className="card space-y-3">
        <h3 className="text-lg font-semibold">Churn risk for affected employees</h3>
        <table className="w-full text-sm">
          <thead className="text-left text-slate-400">
            <tr>
              <th>Name</th>
              <th>Baseline</th>
              <th>Scenario</th>
            </tr>
          </thead>
          <tbody>
            {scenario.changes.map((change) => {
              const base = baselineMetrics.find((m) => m.employeeId === change.employeeId)?.churnRiskScore ?? 0;
              const scen = scenarioMetrics.find((m) => m.employeeId === change.employeeId)?.churnRiskScore ?? 0;
              return (
                <tr key={change.id} className="border-t border-slate-800">
                  <td>{change.employee.name}</td>
                  <td className="text-red-300">{base.toFixed(2)}</td>
                  <td className="text-green-300">{scen.toFixed(2)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
