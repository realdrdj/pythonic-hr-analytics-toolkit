import { prisma } from "@/lib/prisma";
import { authOptions } from "@/lib/auth";
import { getServerSession } from "next-auth";
import { redirect } from "next/navigation";
import { ChurnDistribution } from "@/components/charts/ChurnDistribution";

export default async function DashboardPage() {
  const session = await getServerSession(authOptions);
  if (!session?.user) redirect("/login");
  const organizationId = session.user.organizationId;

  const [employees, metrics] = await Promise.all([
    prisma.employee.findMany({ where: { organizationId } }),
    prisma.employeeMetrics.findMany({ where: { organizationId, scenarioId: null }, include: { employee: true } }),
  ]);
  const avgChurn = metrics.reduce((sum, m) => sum + m.churnRiskScore, 0) / (metrics.length || 1);
  const topRisk = [...metrics].sort((a, b) => b.churnRiskScore - a.churnRiskScore).slice(0, 5);
  const topCentrality = [...metrics].sort((a, b) => b.degreeCentrality - a.degreeCentrality).slice(0, 5);
  const lastCalculated = metrics.reduce<(Date | null)>((acc, m) => {
    if (!acc) return m.calculatedAt;
    return acc > m.calculatedAt ? acc : m.calculatedAt;
  }, null);

  const departmentRisk: Record<string, { total: number; count: number }> = {};
  metrics.forEach((m) => {
    const dept = m.employee.department;
    departmentRisk[dept] = departmentRisk[dept] || { total: 0, count: 0 };
    departmentRisk[dept].total += m.churnRiskScore;
    departmentRisk[dept].count += 1;
  });
  const deptChart = Object.entries(departmentRisk).map(([department, value]) => ({
    department,
    risk: value.total / (value.count || 1),
  }));

  return (
    <div className="space-y-6">
      <div className="grid md:grid-cols-4 gap-4">
        <div className="card">
          <p className="text-sm text-slate-400">Employees</p>
          <p className="text-3xl font-bold">{employees.length}</p>
        </div>
        <div className="card">
          <p className="text-sm text-slate-400">Departments</p>
          <p className="text-3xl font-bold">{new Set(employees.map((e) => e.department)).size}</p>
        </div>
        <div className="card">
          <p className="text-sm text-slate-400">Avg churn risk</p>
          <p className="text-3xl font-bold">{avgChurn.toFixed(2)}</p>
        </div>
        <div className="card">
          <p className="text-sm text-slate-400">Last calculated</p>
          <p className="text-3xl font-bold">{lastCalculated ? lastCalculated.toLocaleDateString() : "N/A"}</p>
        </div>
      </div>

      <div className="grid md:grid-cols-2 gap-4">
        <div className="card space-y-3">
          <h2 className="text-lg font-semibold">Top 5 churn risk</h2>
          <ul className="space-y-2 text-sm">
            {topRisk.map((m) => (
              <li key={m.id} className="flex justify-between">
                <span>{m.employee.name}</span>
                <span className="text-red-300">{m.churnRiskScore.toFixed(2)}</span>
              </li>
            ))}
          </ul>
        </div>
        <div className="card space-y-3">
          <h2 className="text-lg font-semibold">Top degree centrality</h2>
          <ul className="space-y-2 text-sm">
            {topCentrality.map((m) => (
              <li key={m.id} className="flex justify-between">
                <span>{m.employee.name}</span>
                <span className="text-green-300">{m.degreeCentrality.toFixed(2)}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>

      <div className="card space-y-3">
        <h2 className="text-lg font-semibold">Churn risk by department</h2>
        <ChurnDistribution data={deptChart} />
      </div>
    </div>
  );
}
