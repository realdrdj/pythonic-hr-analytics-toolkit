import { getServerSession } from "next-auth";
import { authOptions } from "@/lib/auth";

export async function requireAuth() {
  const session = await getServerSession(authOptions);
  if (!session || !session.user) {
    throw new Error("Unauthorized");
  }
  return session;
}

export function ensureAdmin(session: Awaited<ReturnType<typeof requireAuth>>) {
  if (session.user?.role !== "admin") {
    throw new Error("Forbidden");
  }
}
