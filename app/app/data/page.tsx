import { UploadCard } from "@/components/data/UploadCard";
import { RecalculateButton } from "@/components/data/RecalculateButton";
import { getServerSession } from "next-auth";
import { authOptions } from "@/lib/auth";
import { redirect } from "next/navigation";

export default async function DataPage() {
  const session = await getServerSession(authOptions);
  if (!session?.user) redirect("/login");

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <h1 className="text-2xl font-bold">Data Ingestion</h1>
        {session.user.role === "admin" && <RecalculateButton />}
      </div>
      <div className="grid md:grid-cols-2 gap-4">
        <UploadCard
          title="Employee HR data"
          endpoint="/api/data/employees/upload"
          sample={`employee_external_id,name,email,role_title,department,manager_external_id,hire_date,location\nE100,Ada Lovelace,ada@example.com,Engineer,Engineering,E050,2022-02-01,Remote`}
        />
        <UploadCard
          title="Collaboration interactions"
          endpoint="/api/data/interactions/upload"
          sample={`from_employee_external_id,to_employee_external_id,interaction_count\nE100,E050,12\nE050,E100,18`}
        />
      </div>
      <p className="text-sm text-slate-400">
        Upload HR and collaboration CSV files. Baseline metrics are scoped to your organization and only admins can trigger recalculation.
      </p>
    </div>
  );
}
