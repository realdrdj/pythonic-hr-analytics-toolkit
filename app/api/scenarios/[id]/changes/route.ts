import { NextResponse } from "next/server";
import { z } from "zod";
import { prisma } from "@/lib/prisma";
import { ensureAdmin, requireAuth } from "@/lib/session";

const changeSchema = z.object({
  employeeId: z.string(),
  newManagerId: z.string(),
  notes: z.string().optional(),
});

export async function POST(request: Request, { params }: { params: { id: string } }) {
  try {
    const session = await requireAuth();
    ensureAdmin(session);
    const body = await request.json();
    const parsed = changeSchema.safeParse(body);
    if (!parsed.success) {
      return NextResponse.json({ error: parsed.error.flatten() }, { status: 400 });
    }

    const scenario = await prisma.scenario.findUnique({ where: { id: params.id } });
    if (!scenario || scenario.organizationId !== session.user!.organizationId) {
      return NextResponse.json({ error: "Scenario not found" }, { status: 404 });
    }

    const change = await prisma.scenarioChange.create({
      data: {
        scenarioId: scenario.id,
        employeeId: parsed.data.employeeId,
        newManagerId: parsed.data.newManagerId,
        notes: parsed.data.notes,
      },
    });

    return NextResponse.json({ change });
  } catch (error: any) {
    console.error("Scenario change error", error);
    const status = error?.message === "Unauthorized" ? 401 : error?.message === "Forbidden" ? 403 : 500;
    return NextResponse.json({ error: error?.message || "Unable to add change" }, { status });
  }
}
