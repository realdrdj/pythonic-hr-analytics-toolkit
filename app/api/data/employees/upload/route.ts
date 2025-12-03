import { NextResponse } from "next/server";
import { prisma } from "@/lib/prisma";
import { parseEmployeeCSV } from "@/lib/csv-parser";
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
    const { data, errors } = await parseEmployeeCSV(text);
    if (errors.length > 0) {
      return NextResponse.json({ error: errors.slice(0, 5) }, { status: 400 });
    }

    const organizationId = session.user!.organizationId;

    const createdEmployees = await prisma.$transaction(async (tx) => {
      const results = [] as { id: string; externalId: string }[];
      for (const row of data) {
        const employee = await tx.employee.upsert({
          where: { externalId_organizationId: { externalId: row.employee_external_id, organizationId } },
          update: {
            name: row.name,
            email: row.email,
            roleTitle: row.role_title,
            department: row.department,
            location: row.location,
            hireDate: new Date(row.hire_date),
          },
          create: {
            externalId: row.employee_external_id,
            name: row.name,
            email: row.email,
            roleTitle: row.role_title,
            department: row.department,
            location: row.location,
            hireDate: new Date(row.hire_date),
            organizationId,
          },
        });
        results.push({ id: employee.id, externalId: employee.externalId });
      }

      // update managers
      for (const row of data) {
        if (row.manager_external_id) {
          const employee = await tx.employee.findUnique({
            where: { externalId_organizationId: { externalId: row.employee_external_id, organizationId } },
          });
          const manager = await tx.employee.findUnique({
            where: { externalId_organizationId: { externalId: row.manager_external_id, organizationId } },
          });
          if (employee && manager) {
            await tx.employee.update({ where: { id: employee.id }, data: { managerId: manager.id } });
          }
        }
      }

      return results.length;
    });

    return NextResponse.json({ message: "Employees processed", count: createdEmployees });
  } catch (error: any) {
    const message = error?.message === "Unauthorized" ? "Unauthorized" : error?.message === "Forbidden" ? "Forbidden" : "Upload failed";
    const status = message === "Unauthorized" ? 401 : message === "Forbidden" ? 403 : 500;
    console.error("Employee upload error", error);
    return NextResponse.json({ error: message }, { status });
  }
}
