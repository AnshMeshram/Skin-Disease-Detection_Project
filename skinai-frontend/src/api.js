// Central API layer – all fetch calls to the FastAPI backend
const BASE = import.meta.env.VITE_API_URL || "http://localhost:8080";

export async function checkHealth() {
  const res = await fetch(`${BASE}/health`);
  if (!res.ok) throw new Error("API offline");
  const health = await res.json();
  if (!health.model_loaded || health.backend_ready === false) {
    throw new Error(health.model_error || "Model is loading");
  }
  return health;
}

export async function predictImage(file) {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${BASE}/predict`, { method: "POST", body: form });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  const result = await res.json();
  // The model returns ordered class codes. Results and PDF components use label keys.
  const labels = {
    MEL: "melanoma", NV: "nevus", BCC: "basal_cell_carcinoma",
    AK: "actinic_keratosis", BKL: "benign_keratosis", DF: "dermatofibroma",
    VASC: "vascular_lesion", SCC: "squamous_cell_carcinoma", Healthy: "healthy",
  };
  result.probabilities = Object.fromEntries(
    Object.entries(result.probabilities).map(([code, value]) => [labels[code] ?? code, value]),
  );
  return result;
}

export async function getMetrics(model = null, fold = null) {
  const params = new URLSearchParams();
  if (model) params.set("model", model);
  if (fold !== null) params.set("fold", fold);
  const res = await fetch(`${BASE}/metrics/latest?${params}`);
  if (!res.ok) throw new Error("Metrics unavailable");
  return res.json();
}

export async function generateReportPdf(payload) {
  const res = await fetch(`${BASE}/generate_pdf`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error("PDF generation failed on server");
  return res.blob();
}

