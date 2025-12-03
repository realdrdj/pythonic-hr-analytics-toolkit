"use client";

import { FormEvent, useState } from "react";

export function CreateScenarioForm() {
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const onSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setMessage(null);
    setError(null);
    const res = await fetch("/api/scenarios", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, description, type: "manager_change" }),
    });
    const body = await res.json();
    if (res.ok) {
      setMessage("Scenario created");
      setName("");
      setDescription("");
      window.location.reload();
    } else {
      setError(body.error || "Unable to create scenario");
    }
  };

  return (
    <form className="card space-y-3" onSubmit={onSubmit}>
      <div className="flex items-center justify-between">
        <h3 className="font-semibold">Create scenario</h3>
        <code className="text-xs bg-slate-800 px-2 py-1 rounded">Manager change</code>
      </div>
      {message && <p className="text-green-400 text-sm">{message}</p>}
      {error && <p className="text-red-400 text-sm">{error}</p>}
      <div className="space-y-2">
        <label className="text-sm text-slate-300">Name</label>
        <input value={name} onChange={(e) => setName(e.target.value)} required />
      </div>
      <div className="space-y-2">
        <label className="text-sm text-slate-300">Description</label>
        <textarea value={description} onChange={(e) => setDescription(e.target.value)} rows={3} />
      </div>
      <button className="btn-primary" type="submit">
        Save & simulate
      </button>
    </form>
  );
}
