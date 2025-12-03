import Link from "next/link";
import { getServerSession } from "next-auth";
import { authOptions } from "@/lib/auth";
import { redirect } from "next/navigation";
import { prisma } from "@/lib/prisma";
import { CreateScenarioForm } from "@/components/scenarios/CreateScenarioForm";

export default async function ScenariosPage() {
  const session = await getServerSession(authOptions);
  if (!session?.user) redirect("/login");
  const organizationId = session.user.organizationId;

  const scenarios = await prisma.scenario.findMany({
    where: { organizationId },
    orderBy: { createdAt: "desc" },
    include: { _count: { select: { changes: true } } },
  });

  return (
    <div className="space-y-4">
      <div className="flex flex-col md:flex-row gap-4">
        <div className="flex-1 space-y-3">
          <h1 className="text-2xl font-bold">Scenarios</h1>
          <div className="grid md:grid-cols-2 gap-3">
            {scenarios.map((scenario) => (
              <Link key={scenario.id} href={`/app/scenarios/${scenario.id}`} className="card hover:border-indigo-500">
                <div className="flex justify-between items-center">
                  <h3 className="text-lg font-semibold">{scenario.name}</h3>
                  <span className="text-xs text-slate-400">{scenario.type}</span>
                </div>
                <p className="text-sm text-slate-300">{scenario.description}</p>
                <p className="text-xs text-slate-500">Changes: {scenario._count.changes}</p>
              </Link>
            ))}
          </div>
        </div>
        {session.user.role === "admin" && <div className="md:w-80"><CreateScenarioForm /></div>}
      </div>
    </div>
  );
}
