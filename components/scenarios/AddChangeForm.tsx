"use client";

import { FormEvent, useState } from "react";

interface EmployeeOption {
  id: string;
  name: string;
}

export function AddChangeForm({ scenarioId, employees }: { scenarioId: string; employees: EmployeeOption[] }) {
  const [employeeId, setEmployeeId] = useState("");
  const [newManagerId, setNewManagerId] = useState("");
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setMessage(null);
    setError(null);
    const res = await fetch(`/api/scenarios/${scenarioId}/changes`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ employeeId, newManagerId }),
    });
    const body = await res.json();
    if (res.ok) {
      setMessage("Change added");
      window.location.reload();
    } else {
      setError(body.error || "Unable to add change");
    }
  };

  return (
    <form onSubmit={submit} className="card space-y-3">
      <h3 className="font-semibold">Add manager reassignment</h3>
      {message && <p className="text-green-400 text-sm">{message}</p>}
      {error && <p className="text-red-400 text-sm">{error}</p>}
      <div className="space-y-2">
        <label className="text-sm">Employee</label>
        <select value={employeeId} onChange={(e) => setEmployeeId(e.target.value)} required>
          <option value="">Select employee</option>
          {employees.map((e) => (
            <option key={e.id} value={e.id}>
              {e.name}
            </option>
          ))}
        </select>
      </div>
      <div className="space-y-2">
        <label className="text-sm">New Manager</label>
        <select value={newManagerId} onChange={(e) => setNewManagerId(e.target.value)} required>
          <option value="">Select manager</option>
          {employees.map((e) => (
            <option key={e.id} value={e.id}>
              {e.name}
            </option>
          ))}
        </select>
      </div>
      <button className="btn-primary" type="submit">
        Save change
      </button>
    </form>
  );
}
