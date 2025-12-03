import Papa from "papaparse";
import { z } from "zod";

export const EmployeeCSVSchema = z.object({
  employee_external_id: z.string(),
  name: z.string(),
  email: z.string().email(),
  role_title: z.string(),
  department: z.string(),
  manager_external_id: z.string().optional(),
  hire_date: z.string(),
  location: z.string(),
});

export const InteractionCSVSchema = z.object({
  from_employee_external_id: z.string(),
  to_employee_external_id: z.string(),
  interaction_count: z.coerce.number(),
});

export type EmployeeCSVRow = z.infer<typeof EmployeeCSVSchema>;
export type InteractionCSVRow = z.infer<typeof InteractionCSVSchema>;

export function parseEmployeeCSV(
  fileContent: string
): Promise<{ data: EmployeeCSVRow[]; errors: string[] }> {
  const errors: string[] = [];
  const data: EmployeeCSVRow[] = [];

  return new Promise((resolve) => {
    Papa.parse(fileContent, {
      header: true,
      skipEmptyLines: true,
      complete: (results) => {
        (results.data as any[]).forEach((row, index) => {
          const parsed = EmployeeCSVSchema.safeParse(row);
          if (!parsed.success) {
            errors.push(`Row ${index + 2}: ${parsed.error.message}`);
          } else {
            data.push(parsed.data);
          }
        });
        resolve({ data, errors });
      },
      error: (error) => {
        errors.push(`Parse error: ${error.message}`);
        resolve({ data, errors });
      },
    });
  });
}

export function parseInteractionCSV(
  fileContent: string
): Promise<{ data: InteractionCSVRow[]; errors: string[] }> {
  const errors: string[] = [];
  const data: InteractionCSVRow[] = [];

  return new Promise((resolve) => {
    Papa.parse(fileContent, {
      header: true,
      skipEmptyLines: true,
      complete: (results) => {
        (results.data as any[]).forEach((row, index) => {
          const parsed = InteractionCSVSchema.safeParse(row);
          if (!parsed.success) {
            errors.push(`Row ${index + 2}: ${parsed.error.message}`);
          } else {
            data.push(parsed.data);
          }
        });
        resolve({ data, errors });
      },
      error: (error) => {
        errors.push(`Parse error: ${error.message}`);
        resolve({ data, errors });
      },
    });
  });
}
