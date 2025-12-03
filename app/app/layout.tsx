import Link from "next/link";
import { getServerSession } from "next-auth";
import { authOptions } from "@/lib/auth";
import { redirect } from "next/navigation";

export default async function AppLayout({ children }: { children: React.ReactNode }) {
  const session = await getServerSession(authOptions);
  if (!session?.user) redirect("/login");

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <p className="text-sm text-slate-400">Organization</p>
          <h1 className="text-2xl font-bold">{session.user.organizationId}</h1>
          <p className="text-sm text-slate-400">Signed in as {session.user.name}</p>
        </div>
        <nav className="flex flex-wrap gap-3">
          <Link href="/app" className="btn-secondary">Dashboard</Link>
          <Link href="/app/data" className="btn-secondary">Data</Link>
          <Link href="/app/network" className="btn-secondary">Network</Link>
          <Link href="/app/scenarios" className="btn-secondary">Scenarios</Link>
        </nav>
      </div>
      {children}
    </div>
  );
}
