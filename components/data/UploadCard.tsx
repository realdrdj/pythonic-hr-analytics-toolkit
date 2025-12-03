"use client";

import { FormEvent, useState } from "react";

export function UploadCard({ title, endpoint, sample }: { title: string; endpoint: string; sample: string }) {
  const [file, setFile] = useState<File | null>(null);
  const [status, setStatus] = useState<string>("");
  const [error, setError] = useState<string>("");

  const onSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setStatus("");
    setError("");
    if (!file) return setError("Please select a CSV file");
    const formData = new FormData();
    formData.append("file", file);
    const res = await fetch(endpoint, { method: "POST", body: formData });
    const body = await res.json();
    if (res.ok) {
      setStatus(body.message || "Upload complete");
    } else {
      setError(body.error || "Upload failed");
    }
  };

  return (
    <div className="card space-y-3">
      <div className="flex items-center justify-between">
        <h3 className="text-lg font-semibold">{title}</h3>
        <code className="text-xs bg-slate-800 px-2 py-1 rounded">CSV</code>
      </div>
      <form className="space-y-3" onSubmit={onSubmit}>
        <input type="file" accept=".csv" onChange={(e) => setFile(e.target.files?.[0] || null)} />
        <button className="btn-primary" type="submit">
          Upload
        </button>
        {status && <p className="text-green-400 text-sm">{status}</p>}
        {error && <p className="text-red-400 text-sm">{error}</p>}
      </form>
      <div>
        <p className="text-xs text-slate-400">Sample</p>
        <pre className="bg-slate-800 text-xs p-3 rounded overflow-x-auto">{sample}</pre>
      </div>
    </div>
  );
}
