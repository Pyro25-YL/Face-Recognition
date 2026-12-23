import express from "express";
import multer from "multer";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

const PORT = process.env.PORT || 3000;
// Alamat endpoint model default (Flask/FastAPI). Harus menerima multipart dengan file gambar & field `model`.
const MODEL_API_URL = process.env.MODEL_API_URL || "http://127.0.0.1:5000/predict";
// Nama field file dan field pilihan model yang diharapkan oleh API modelmu.
const MODEL_FIELD = process.env.MODEL_FIELD || "image";
const MODEL_SELECTOR_FIELD = process.env.MODEL_SELECTOR_FIELD || "model";
// DEMO=true -> tidak memanggil model, mengembalikan hasil acak (untuk melihat tampilan).
// Di Vercel, aktifkan DEMO otomatis jika MODEL_API_URL belum diset.
const DEMO = process.env.DEMO === "true" || (Boolean(process.env.VERCEL) && !process.env.MODEL_API_URL);

// Daftar 5 model yang tersedia di dropdown UI.
// Bisa diarahkan ke endpoint berbeda lewat env var masing-masing, atau memakai MODEL_API_URL yang sama.
const MODELS = [
  { id: "svm-manual-smo", name: "SVM Poly2 QuickHull – Manual SMO", url: process.env.MODEL_URL_SVM_MANUAL_SMO || MODEL_API_URL },
  { id: "arcface-r50", name: "ArcFace ResNet50", url: process.env.MODEL_URL_ARCFACE_R50 || MODEL_API_URL },
  ...[
    { id: "svm-baseline", name: "SVM Baseline", url: process.env.MODEL_URL_SVM_BASELINE },
    { id: "svm-quickhull", name: "SVM QuickHull", url: process.env.MODEL_URL_SVM_QUICKHULL },
    { id: "svm-weighted-hull", name: "SVM Weighted Hull", url: process.env.MODEL_URL_SVM_WEIGHTED_HULL },
    { id: "svm-optimized", name: "SVM Optimized", url: process.env.MODEL_URL_SVM_OPTIMIZED },
  ].filter(m => m.url || DEMO).map(m => ({...m, url: m.url || MODEL_API_URL})),
];
const MODEL_MAP = new Map(MODELS.map((m) => [m.id, m]));

const app = express();
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 8 * 1024 * 1024 },
});

app.use(express.static(path.join(__dirname, "public")));

app.get("/api/config", async (_req, res) => {
  let health = null;
  if (!DEMO) {
    try {
      const endpoint = new URL("/health", MODEL_API_URL);
      const response = await fetch(endpoint, {signal: AbortSignal.timeout(2500)});
      if (response.ok) health = await response.json();
    } catch { /* status is shown as unavailable */ }
  }
  res.json({
    demo: DEMO,
    modelApi: DEMO ? null : MODEL_API_URL,
    detector: health?.detector ?? null,
    models: MODELS.map(({id, name, url}) => ({
      id, name,
      ready: DEMO || (url !== MODEL_API_URL ? null : health?.models?.[id]?.ready ?? false),
      reason: DEMO || url !== MODEL_API_URL ? null : health?.models?.[id]?.reason ?? (health ? null : "Backend Python belum aktif.")
    })),
  });
});

function fakeResult(model) {
  const names = ["Alya", "Budi", "Citra", "Dimas"];
  const raw = names.map(() => Math.random() ** 2 + 0.05);
  const sum = raw.reduce((a, b) => a + b, 0);
  const probabilities = Object.fromEntries(names.map((n, i) => [n, raw[i] / sum]));
  const [label, confidence] = Object.entries(probabilities).sort((a, b) => b[1] - a[1])[0];
  return { label, confidence, probabilities, model: model.id, modelName: model.name };
}

app.post("/api/predict", upload.single("image"), async (req, res) => {
  if (!req.file) return res.status(400).json({ error: "Tidak ada gambar yang dikirim." });

  const requestedId = typeof req.body?.model === "string" ? req.body.model.trim() : "";
  const selectedModel = requestedId ? MODEL_MAP.get(requestedId) : MODELS[0];
  if (!selectedModel) {
    return res.status(400).json({ error: `Model tidak dikenal: ${requestedId}` });
  }

  if (DEMO) {
    await new Promise((r) => setTimeout(r, 400));
    return res.json(fakeResult(selectedModel));
  }

  const targetUrl = selectedModel.url;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 30000);
  try {
    const form = new FormData();
    form.append(MODEL_SELECTOR_FIELD, selectedModel.id);
    form.append(
      MODEL_FIELD,
      new Blob([req.file.buffer], { type: req.file.mimetype }),
      req.file.originalname || "frame.jpg"
    );

    const upstream = await fetch(targetUrl, {
      method: "POST",
      body: form,
      signal: controller.signal,
    });
    const data = await upstream.json().catch(() => ({}));

    if (!upstream.ok) {
      return res
        .status(upstream.status)
        .json({ error: data.error || `API model membalas status ${upstream.status}` });
    }
    res.json({
      ...data,
      model: data.model ?? selectedModel.id,
      modelName: data.modelName ?? selectedModel.name,
    });
  } catch (err) {
    const msg =
      err.name === "AbortError"
        ? "API model terlalu lama merespons (timeout)."
        : `Tidak bisa menghubungi API model (${selectedModel.name}) di ${targetUrl}`;
    res.status(502).json({ error: msg });
  } finally {
    clearTimeout(timer);
  }
});

// Penanganan error multer (mis. file terlalu besar)
app.use((err, _req, res, _next) => {
  const msg = err.code === "LIMIT_FILE_SIZE" ? "Ukuran gambar maksimal 8 MB." : err.message;
  res.status(400).json({ error: msg });
});

if (!process.env.VERCEL) {
  app.listen(PORT, process.env.HOST || "127.0.0.1", () => {
    console.log(`\n  Face UI berjalan di http://localhost:${PORT}`);
    console.log(DEMO ? "  Mode: DEMO (hasil acak)" : `  Model API: ${MODEL_API_URL}`);
    console.log("");
  });
}

export default app;
