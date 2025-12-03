import Link from "next/link";

export default function LandingPage() {
  return (
    <main className="space-y-10">
      <header className="space-y-4 text-center">
        <p className="text-indigo-400 font-semibold">OrgND v0</p>
        <h1 className="text-4xl font-bold">Organizational Network Digital-twin</h1>
        <p className="text-slate-300 max-w-2xl mx-auto">
          Ingest HR and collaboration data, visualize people networks, calculate churn risk, and
          simulate structural changes before implementing them.
        </p>
        <div className="flex items-center justify-center gap-4">
          <Link href="/signup" className="btn-primary">
            Create organization
          </Link>
          <Link href="/login" className="btn-secondary">
            Login
          </Link>
        </div>
      </header>

      <section className="grid md:grid-cols-3 gap-4">
        {[
          {
            title: "Multi-tenant SaaS",
            copy: "Isolated data per organization with role-based access control for admins and viewers.",
          },
          {
            title: "Network intelligence",
            copy: "Degree centrality, betweenness, interaction load, and churn risk computed from collaboration graphs.",
          },
          {
            title: "Scenario simulation",
            copy: "Model manager changes and see predicted shifts in collaboration patterns and churn risk.",
          },
        ].map((item) => (
          <div key={item.title} className="card space-y-2">
            <h3 className="text-lg font-semibold">{item.title}</h3>
            <p className="text-sm text-slate-300">{item.copy}</p>
          </div>
        ))}
      </section>
    </main>
  );
}
