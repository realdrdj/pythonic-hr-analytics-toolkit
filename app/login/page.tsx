"use client";

import { signIn } from "next-auth/react";
import { FormEvent, useState } from "react";
import Link from "next/link";

export default function LoginPage() {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);

  const onSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    const res = await signIn("credentials", { email, password, redirect: false, callbackUrl: "/app" });
    if (res?.error) setError(res.error);
    if (res?.ok) window.location.href = "/app";
  };

  return (
    <div className="max-w-md mx-auto space-y-6">
      <h1 className="text-2xl font-bold">Log in</h1>
      <form onSubmit={onSubmit} className="card space-y-4">
        {error && <p className="text-red-400 text-sm">{error}</p>}
        <div className="space-y-2">
          <label className="text-sm text-slate-300">Email</label>
          <input value={email} onChange={(e) => setEmail(e.target.value)} type="email" required />
        </div>
        <div className="space-y-2">
          <label className="text-sm text-slate-300">Password</label>
          <input value={password} onChange={(e) => setPassword(e.target.value)} type="password" required />
        </div>
        <button type="submit" className="btn-primary w-full">
          Log in
        </button>
        <button type="button" className="btn-secondary w-full" onClick={() => signIn("google", { callbackUrl: "/app" })}>
          Continue with Google
        </button>
        <p className="text-sm text-slate-400 text-center">
          New to OrgND? <Link href="/signup" className="text-indigo-400">Create an account</Link>
        </p>
      </form>
    </div>
  );
}
