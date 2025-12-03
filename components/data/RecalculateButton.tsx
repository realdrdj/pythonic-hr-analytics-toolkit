"use client";

export function RecalculateButton({ scenarioId }: { scenarioId?: string }) {
  const recalc = async () => {
    const res = await fetch(`/api/metrics/recalculate${scenarioId ? `?scenarioId=${scenarioId}` : ""}`, { method: "POST" });
    if (res.ok) {
      alert("Metrics recalculated");
      window.location.reload();
    } else {
      const body = await res.json();
      alert(body.error || "Unable to recalc metrics");
    }
  };

  return (
    <button className="btn-primary" onClick={recalc}>
      Recalculate {scenarioId ? "scenario" : "baseline"} metrics
    </button>
  );
}
