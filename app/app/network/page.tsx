import { getServerSession } from "next-auth";
import { authOptions } from "@/lib/auth";
import { redirect } from "next/navigation";
import { prisma } from "@/lib/prisma";
import { NetworkGraph } from "@/components/network/NetworkGraph";

export default async function NetworkPage() {
  const session = await getServerSession(authOptions);
  if (!session?.user) redirect("/login");
  const organizationId = session.user.organizationId;

  const [employees, interactions, metrics] = await Promise.all([
    prisma.employee.findMany({ where: { organizationId } }),
    prisma.interaction.findMany({ where: { organizationId } }),
    prisma.employeeMetrics.findMany({ where: { organizationId, scenarioId: null } }),
  ]);

  const nodes = employees.map((e) => ({
    id: e.id,
    name: e.name,
    department: e.department,
    churnRisk: metrics.find((m) => m.employeeId === e.id)?.churnRiskScore ?? 0,
    degree: metrics.find((m) => m.employeeId === e.id)?.degreeCentrality ?? 1,
  }));

  const links = interactions.map((i) => ({
    source: i.fromEmployeeId,
    target: i.toEmployeeId,
    value: i.interactionCount,
  }));

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold">Network graph</h1>
          <p className="text-sm text-slate-400">Node size reflects degree centrality; color reflects churn risk.</p>
        </div>
      </div>
      <NetworkGraph nodes={nodes} links={links} />
    </div>
  );
}
