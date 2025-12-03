import { NextResponse } from "next/server";
import { z } from "zod";
import { prisma } from "@/lib/prisma";
import { ensureAdmin, requireAuth } from "@/lib/session";

const scenarioSchema = z.object({
  name: z.string().min(2),
  description: z.string().optional(),
  type: z.string().default("manager_change"),
});

export async function GET() {
  try {
    const session = await requireAuth();
    const organizationId = session.user!.organizationId;
    const scenarios = await prisma.scenario.findMany({
      where: { organizationId },
      orderBy: { createdAt: "desc" },
      include: { changes: true },
    });
    return NextResponse.json({ scenarios });
  } catch (error: any) {
    const status = error?.message === "Unauthorized" ? 401 : 500;
    return NextResponse.json({ error: error?.message || "Unable to fetch scenarios" }, { status });
  }
}

export async function POST(request: Request) {
  try {
    const session = await requireAuth();
    ensureAdmin(session);
    const body = await request.json();
    const parsed = scenarioSchema.safeParse(body);
    if (!parsed.success) {
      return NextResponse.json({ error: parsed.error.flatten() }, { status: 400 });
    }

    const scenario = await prisma.scenario.create({
      data: {
        name: parsed.data.name,
        description: parsed.data.description,
        type: parsed.data.type,
        createdByUserId: session.user!.id,
        organizationId: session.user!.organizationId,
      },
    });

    return NextResponse.json({ scenario });
  } catch (error: any) {
    console.error("Scenario creation error", error);
    const status = error?.message === "Unauthorized" ? 401 : error?.message === "Forbidden" ? 403 : 500;
    return NextResponse.json({ error: error?.message || "Unable to create scenario" }, { status });
  }
}
