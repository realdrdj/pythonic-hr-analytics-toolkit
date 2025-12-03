import { NextResponse } from "next/server";
import { prisma } from "@/lib/prisma";
import { parseInteractionCSV } from "@/lib/csv-parser";
import { ensureAdmin, requireAuth } from "@/lib/session";

export async function POST(request: Request) {
  try {
    const session = await requireAuth();
    ensureAdmin(session);
    const formData = await request.formData();
    const file = formData.get("file") as File | null;
    if (!file) return NextResponse.json({ error: "File required" }, { status: 400 });
    if (file.size > 2 * 1024 * 1024) {
      return NextResponse.json({ error: "File too large" }, { status: 400 });
    }

    const text = await file.text();
    const { data, errors } = await parseInteractionCSV(text);
    if (errors.length > 0) {
      return NextResponse.json({ error: errors.slice(0, 5) }, { status: 400 });
    }

    const organizationId = session.user!.organizationId;
    const employees = await prisma.employee.findMany({ where: { organizationId } });
    const employeeMap = new Map(employees.map((e) => [e.externalId, e.id]));

    await prisma.$transaction(async (tx) => {
      for (const row of data) {
        const fromId = employeeMap.get(row.from_employee_external_id);
        const toId = employeeMap.get(row.to_employee_external_id);
        if (!fromId || !toId) continue;
        await tx.interaction.upsert({
          where: {
            fromEmployeeId_toEmployeeId_organizationId: {
              fromEmployeeId: fromId,
              toEmployeeId: toId,
              organizationId,
            },
          },
          update: { interactionCount: row.interaction_count },
          create: {
            fromEmployeeId: fromId,
            toEmployeeId: toId,
            interactionCount: row.interaction_count,
            organizationId,
          },
        });
      }
    });

    return NextResponse.json({ message: "Interactions processed", count: data.length });
  } catch (error: any) {
    const message = error?.message === "Unauthorized" ? "Unauthorized" : error?.message === "Forbidden" ? "Forbidden" : "Upload failed";
    const status = message === "Unauthorized" ? 401 : message === "Forbidden" ? 403 : 500;
    console.error("Interaction upload error", error);
    return NextResponse.json({ error: message }, { status });
  }
}
