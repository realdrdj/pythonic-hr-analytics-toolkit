import { Interaction, ScenarioChange } from "@prisma/client";

export function applyManagerChanges(
  employees: { id: string; managerId: string | null }[],
  changes: ScenarioChange[]
) {
  const updated = employees.map((e) => ({ ...e }));
  changes.forEach((change) => {
    const employee = updated.find((e) => e.id === change.employeeId);
    if (employee) employee.managerId = change.newManagerId;
  });
  return updated;
}

export function adjustInteractionsForScenario(
  interactions: Interaction[],
  changes: ScenarioChange[]
): { fromEmployeeId: string; toEmployeeId: string; interactionCount: number }[] {
  const interactionMap = new Map<string, number>();
  interactions.forEach((i) => {
    interactionMap.set(`${i.fromEmployeeId}-${i.toEmployeeId}`, i.interactionCount);
  });

  changes.forEach((change) => {
    // boost interactions with new manager and reduce with others
    const boostKey = `${change.employeeId}-${change.newManagerId}`;
    const reverseBoostKey = `${change.newManagerId}-${change.employeeId}`;
    const current = interactionMap.get(boostKey) || 0;
    const reverseCurrent = interactionMap.get(reverseBoostKey) || 0;
    interactionMap.set(boostKey, current + 10);
    interactionMap.set(reverseBoostKey, reverseCurrent + 8);

    // dampen interactions with previous peers by small factor
    Array.from(interactionMap.keys()).forEach((key) => {
      const [from, to] = key.split("-");
      if (from === change.employeeId && to !== change.newManagerId) {
        const val = interactionMap.get(key) || 0;
        interactionMap.set(key, val * 0.9);
      }
    });
  });

  return Array.from(interactionMap.entries()).map(([key, count]) => {
    const [fromEmployeeId, toEmployeeId] = key.split("-");
    return { fromEmployeeId, toEmployeeId, interactionCount: count };
  });
}
