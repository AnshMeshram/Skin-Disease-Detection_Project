from __future__ import annotations

import asyncio
import base64
import gc
import json
import os
import re
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import yaml
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from src.checkpoint import ensure_release
from src.inference import CLASS_NAMES
from src.memory import log_memory


PREDICTION_LABELS = {
    "MEL": "melanoma",
    "NV": "nevus",
    "BCC": "basal_cell_carcinoma",
    "AK": "actinic_keratosis",
    "BKL": "benign_keratosis",
    "DF": "dermatofibroma",
    "VASC": "vascular_lesion",
    "SCC": "squamous_cell_carcinoma",
    "Healthy": "healthy",
}

_model = None
_detector = None
_config = None
_model_loading = False
_model_error: str | None = None
_load_lock = threading.Lock()
MAX_FILE = 5 * 1024 * 1024
MAX_BODY = MAX_FILE + 16 * 1024
MAX_PDF_BODY = 12 * 1024 * 1024


@asynccontextmanager
async def lifespan(app):
    global _model_loading
    log_memory("FastAPI startup")
    _model_loading = _detector is None
    loader = asyncio.create_task(asyncio.to_thread(_load_model_sync))
    try:
        yield
    finally:
        await loader


class RequestLimits:
    """Reject excess work before FastAPI reads multipart data or JSON."""

    def __init__(self, app):
        self.app = app
        self.busy = asyncio.Lock()

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if scope["type"] != "http" or path not in ("/predict", "/generate_pdf", "/metrics/latest"):
            await self.app(scope, receive, send)
            return

        async def reject(status, detail):
            headers = {"Retry-After": "2"} if status in (429, 503) else {}
            await JSONResponse({"detail": detail}, status_code=status, headers=headers)(scope, receive, send)

        if _detector is None and (path == "/predict" or app.state.render):
            await reject(503, _model_error or "Model is loading. Retry when /health reports backend_ready.")
            return
        if self.busy.locked():
            await reject(429, "Backend is busy. Please retry shortly.")
            return
        limit = MAX_PDF_BODY if path == "/generate_pdf" else MAX_BODY
        length = dict(scope["headers"]).get(b"content-length", b"0")
        if not length.isdigit() or len(length) > 16 or int(length) > limit:
            await reject(413, "Request body too large")
            return

        total = 0
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 30

        async def limited_receive():
            nonlocal total
            try:
                message = await asyncio.wait_for(receive(), timeout=deadline - loop.time())
            except asyncio.TimeoutError as exc:
                raise HTTPException(408, "Upload timed out") from exc
            total += len(message.get("body", b""))
            if total > limit:
                raise HTTPException(413, "Request body too large")
            return message

        async with self.busy:
            await self.app(scope, limited_receive, send)


app = FastAPI(title="Skin Disease Detection API", version="1.0", lifespan=lifespan)
app.state.render = False
app.add_middleware(RequestLimits)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_config(config_path: str = "config.yaml") -> dict:
    p = Path(config_path)
    if not p.exists():
        raise FileNotFoundError(f"Config not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve_monitor_run(model: str | None, fold: int | None) -> tuple[dict, str, int, Path]:
    cfg = _config if _config is not None else _load_config("config.yaml")
    model_name = str(model or cfg.get("model", "efficientnet_b3"))
    if model_name not in {"efficientnet_b3", "convnext_tiny", "inception_v3"}:
        raise HTTPException(400, "Unknown model")
    monitor_cfg = cfg.get("monitor", {})
    fold_id = int(fold) if fold is not None else int(monitor_cfg.get("fold", 0))
    out_root = Path(cfg.get("data", {}).get("output_dir", "outputs"))
    run_dir = out_root / model_name / f"fold_{fold_id}"
    return cfg, model_name, fold_id, run_dir


def _read_history(run_dir: Path) -> dict:
    history_path = run_dir / "history.json"
    if not history_path.exists():
        return {}
    try:
        with open(history_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _safe_last(history: dict, key: str) -> float | None:
    series = history.get(key, [])
    if not isinstance(series, list) or not series:
        return None
    try:
        return float(series[-1])
    except Exception:
        return None


def _read_checkpoint(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        import torch

        ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception as e:
        return {"path": str(path), "error": str(e)}

    metrics = ckpt.get("metrics", {}) if isinstance(ckpt, dict) else {}
    return {
        "path": str(path),
        "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
        "phase": ckpt.get("phase") if isinstance(ckpt, dict) else None,
        "best_bal_acc": ckpt.get("best_bal_acc") if isinstance(ckpt, dict) else None,
        "metrics": metrics,
    }


def _tail(series: list, max_len: int = 200) -> list:
    if not isinstance(series, list):
        return []
    if len(series) <= max_len:
        return series
    return series[-max_len:]


def _load_model_sync():
    global _model, _config, _detector, _model_loading, _model_error
    if not _load_lock.acquire(blocking=False):
        return
    try:
        if _detector is not None:
            return
        _model_loading = True
        _model_error = None
        _config = _load_config()
        model_name = _config["model"]
        live = _config["live"]
        fold = int(live["fold"])
        ensemble = bool(live.get("use_ensemble", False))
        release_path = None
        if app.state.render:
            if (model_name, fold, ensemble, _config["image_size"], _config["num_classes"]) != (
                "efficientnet_b3", 4, False, 192, len(CLASS_NAMES)
            ):
                raise ValueError("Render requires single EfficientNet-B3 Fold 4, 192px and nine classes")

        log_memory("before PyTorch import")
        import torch

        log_memory("after PyTorch import")
        if app.state.render:
            torch.set_num_threads(1)
            if torch.get_num_interop_threads() != 1:
                torch.set_num_interop_threads(1)
        import cv2
        from src.live_detection import LiveDetector, load_runtime_predictor

        if app.state.render:
            cv2.setNumThreads(1)
        log_memory("after inference imports")
        if app.state.render or (os.getenv("MODEL_WEIGHTS_URL") and not ensemble
                                and model_name == "efficientnet_b3" and fold == 4):
            root = Path(_config["data"]["output_dir"])
            release_path = ensure_release(root / model_name / f"fold_{fold}" / "best.pth")

        model = load_runtime_predictor(_config, model_name, ensemble, fold, release_path=release_path)
        detector = LiveDetector(
            model, _config, device="cpu" if release_path else None,
            preview_limit=768 if app.state.render else None,
        )
        log_memory("after detector initialization")
        _model, _detector = model, detector
        log_memory("backend ready")
    except Exception as exc:
        _model = _detector = None
        _model_error = f"{type(exc).__name__}: {exc}"[:500]
        print(f"Backend initialization failed: {_model_error}", flush=True)
        log_memory("initialization failed")
    finally:
        _model_loading = False
        _load_lock.release()


@app.get("/health")
async def health():
    ready = _model is not None and _detector is not None
    return {
        "status": "ok",
        "backend_ready": ready,
        "model_loaded": ready,
        "model_loading": _model_loading and not ready,
        "model_error": _model_error,
        "classes": len(CLASS_NAMES),
    }


@app.get("/metrics/latest")
def latest_metrics(model: str | None = Query(None), fold: int | None = Query(None)):
    _, model_name, fold_id, run_dir = _resolve_monitor_run(model, fold)
    history = _read_history(run_dir)

    latest_ckpt = _read_checkpoint(run_dir / "latest.pth")
    best_ckpt = _read_checkpoint(run_dir / "best.pth")

    train_acc = _tail(history.get("train_acc", []))
    val_acc = _tail(history.get("val_acc", []))
    val_bal = _tail(history.get("val_balanced_accuracy", []))

    payload = {
        "model": model_name,
        "fold": fold_id,
        "run_dir": str(run_dir),
        "current": {
            "epoch": len(history.get("train_acc", [])),
            "train_acc": _safe_last(history, "train_acc"),
            "val_acc": _safe_last(history, "val_acc"),
            "val_balanced_accuracy": _safe_last(history, "val_balanced_accuracy"),
            "val_f1": _safe_last(history, "val_f1"),
            "lr": _safe_last(history, "lr"),
        },
        "history": {
            "train_acc": train_acc,
            "val_acc": val_acc,
            "val_balanced_accuracy": val_bal,
        },
        "latest_checkpoint": latest_ckpt,
        "best_checkpoint": best_ckpt,
        "updated_at": f"{datetime.utcnow().isoformat()}Z",
    }
    return payload


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard():
    html = """
<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Live Training Accuracy</title>
    <style>
        :root {
            --bg: #0f172a;
            --card: #111827;
            --text: #e5e7eb;
            --muted: #94a3b8;
            --accent: #38bdf8;
            --accent-2: #34d399;
            --border: #1f2937;
        }
        * { box-sizing: border-box; }
        body {
            margin: 0;
            font-family: "Segoe UI", Arial, sans-serif;
            background: radial-gradient(circle at 10% 10%, #1f2937 0%, #0f172a 45%, #0b1020 100%);
            color: var(--text);
        }
        .container {
            max-width: 980px;
            margin: 40px auto;
            padding: 0 16px 40px;
        }
        h1 { margin: 0 0 6px; font-size: 28px; }
        .sub { color: var(--muted); margin-bottom: 18px; }
        .grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
            gap: 16px;
            margin-bottom: 16px;
        }
        .card {
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 14px 16px;
            box-shadow: 0 8px 30px rgba(0,0,0,0.25);
        }
        .metric {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin: 6px 0;
            font-size: 14px;
        }
        .metric span:last-child { font-weight: 600; }
        .badge {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 999px;
            background: rgba(56,189,248,0.2);
            color: var(--accent);
            font-size: 12px;
            margin-left: 6px;
        }
        .chart {
            width: 100%;
            height: 220px;
            margin-top: 8px;
            background: #0b1224;
            border: 1px solid var(--border);
            border-radius: 10px;
        }
        .legend {
            display: flex;
            gap: 12px;
            margin-top: 8px;
            font-size: 12px;
            color: var(--muted);
        }
        .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 6px; }
        .dot.train { background: var(--accent); }
        .dot.val { background: var(--accent-2); }
        .status { color: var(--muted); font-size: 12px; margin-top: 10px; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Live Training Accuracy</h1>
        <div class="sub" id="run-label">Waiting for data...</div>

        <div class="grid">
            <div class="card">
                <div><strong>Current</strong><span class="badge" id="epoch">epoch -</span></div>
                <div class="metric"><span>Train acc</span><span id="train-acc">-</span></div>
                <div class="metric"><span>Val acc</span><span id="val-acc">-</span></div>
                <div class="metric"><span>Val bal acc</span><span id="val-bal">-</span></div>
                <div class="metric"><span>Val F1</span><span id="val-f1">-</span></div>
                <div class="metric"><span>LR</span><span id="lr">-</span></div>
            </div>
            <div class="card">
                <div><strong>Best checkpoint</strong></div>
                <div class="metric"><span>Epoch</span><span id="best-epoch">-</span></div>
                <div class="metric"><span>Best bal acc</span><span id="best-bal">-</span></div>
                <div class="metric"><span>Val acc</span><span id="best-val-acc">-</span></div>
                <div class="metric"><span>Val F1</span><span id="best-val-f1">-</span></div>
                <div class="metric"><span>Phase</span><span id="best-phase">-</span></div>
            </div>
            <div class="card">
                <div><strong>Latest checkpoint</strong></div>
                <div class="metric"><span>Epoch</span><span id="latest-epoch">-</span></div>
                <div class="metric"><span>Val acc</span><span id="latest-val-acc">-</span></div>
                <div class="metric"><span>Val F1</span><span id="latest-val-f1">-</span></div>
                <div class="metric"><span>Phase</span><span id="latest-phase">-</span></div>
            </div>
        </div>

        <div class="card">
            <div><strong>Accuracy trend</strong></div>
            <svg id="acc-chart" class="chart" viewBox="0 0 600 220" preserveAspectRatio="none"></svg>
            <div class="legend">
                <span><span class="dot train"></span>Train acc</span>
                <span><span class="dot val"></span>Val acc</span>
            </div>
        </div>

        <div class="status" id="status">Last updated: -</div>
    </div>

    <script>
        const formatNum = (v, digits = 2, suffix = "") => {
            if (v === null || v === undefined || Number.isNaN(v)) return "-";
            return Number(v).toFixed(digits) + suffix;
        };

        const safe = (v) => (v === null || v === undefined ? "-" : v);

        function buildPoints(values, width, height) {
            if (!values || values.length < 2) return "";
            const min = Math.min(...values);
            const max = Math.max(...values);
            const span = (max - min) || 1;
            return values.map((v, i) => {
                const x = (i / (values.length - 1)) * width;
                const y = height - ((v - min) / span) * height;
                return `${x.toFixed(2)},${y.toFixed(2)}`;
            }).join(" ");
        }

        function renderChart(train, val) {
            const svg = document.getElementById("acc-chart");
            const width = 600;
            const height = 220;
            const trainPts = buildPoints(train, width, height);
            const valPts = buildPoints(val, width, height);
            const grid = [0, 25, 50, 75, 100].map((pct) => {
                const y = height - (pct / 100) * height;
                return `<line x1="0" y1="${y}" x2="${width}" y2="${y}" stroke="#1f2937" stroke-width="1" />`;
            }).join("");

            svg.innerHTML = `
                <rect width="${width}" height="${height}" fill="#0b1224" />
                ${grid}
                ${trainPts ? `<polyline points="${trainPts}" fill="none" stroke="#38bdf8" stroke-width="2" />` : ""}
                ${valPts ? `<polyline points="${valPts}" fill="none" stroke="#34d399" stroke-width="2" />` : ""}
            `;
        }

        async function refresh() {
            const qs = window.location.search || "";
            try {
                const res = await fetch(`/metrics/latest${qs}`);
                const data = await res.json();

                document.getElementById("run-label").textContent = `Model: ${data.model} | Fold: ${data.fold}`;
                document.getElementById("epoch").textContent = `epoch ${safe(data.current.epoch)}`;
                document.getElementById("train-acc").textContent = formatNum(data.current.train_acc, 2, "%");
                document.getElementById("val-acc").textContent = formatNum(data.current.val_acc, 2, "%");
                document.getElementById("val-bal").textContent = formatNum(data.current.val_balanced_accuracy, 4, "");
                document.getElementById("val-f1").textContent = formatNum(data.current.val_f1, 4, "");
                document.getElementById("lr").textContent = formatNum(data.current.lr, 6, "");

                const best = data.best_checkpoint || {};
                const bestMetrics = best.metrics || {};
                document.getElementById("best-epoch").textContent = safe(best.epoch);
                document.getElementById("best-bal").textContent = formatNum(best.best_bal_acc, 4, "");
                document.getElementById("best-val-acc").textContent = formatNum(bestMetrics.val_acc, 2, "%");
                document.getElementById("best-val-f1").textContent = formatNum(bestMetrics.val_f1, 4, "");
                document.getElementById("best-phase").textContent = safe(best.phase);

                const latest = data.latest_checkpoint || {};
                const latestMetrics = latest.metrics || {};
                document.getElementById("latest-epoch").textContent = safe(latest.epoch);
                document.getElementById("latest-val-acc").textContent = formatNum(latestMetrics.val_acc, 2, "%");
                document.getElementById("latest-val-f1").textContent = formatNum(latestMetrics.val_f1, 4, "");
                document.getElementById("latest-phase").textContent = safe(latest.phase);

                renderChart(data.history.train_acc || [], data.history.val_acc || []);
                document.getElementById("status").textContent = `Last updated: ${data.updated_at}`;
            } catch (err) {
                document.getElementById("status").textContent = `Last updated: error (${err})`;
            }
        }

        refresh();
        setInterval(refresh, 5000);
    </script>
</body>
</html>
"""
    return HTMLResponse(content=html)


def _bgr_to_b64(img_bgr) -> str:
    import cv2

    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return base64.b64encode(buf).decode("ascii")


class _ImageForm(MultiPartParser):
    # Starlette renamed this threshold in 0.46. Keep bounded uploads in RAM.
    spool_max_size = max_file_size = MAX_BODY

    def on_header_end(self):
        if len(self._current_part.item_headers) >= 16:
            raise MultiPartException("Too many multipart headers")
        super().on_header_end()

    @asynccontextmanager
    async def open_form(self):
        try:
            try:
                form = await self.parse()
            except (MultiPartException, ValueError, LookupError) as exc:
                raise HTTPException(400, "Invalid multipart upload") from exc
            yield form
        finally:
            # Starlette tracks buffers before a part is complete. Its own cleanup
            # covers multipart errors but misses body limits, timeouts and disconnects.
            for stream in self._files_to_close_on_error:
                stream.close()


def _predict_sync(stream):
    import numpy as np

    from src.images import ImageTooLarge, decode_rgb
    from src.preprocessing import run_full_pipeline

    log_memory("before prediction")
    try:
        try:
            with decode_rgb(stream) as image:
                frame = np.frombuffer(image.tobytes("raw", "BGR"), dtype=np.uint8).reshape(
                    image.height, image.width, 3
                )
        except ImageTooLarge as exc:
            raise HTTPException(413, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

        pipe = run_full_pipeline(frame, config={"device": "cpu"}, images_only=True)
        result = _detector.predict_frame(frame, processed_bgr=pipe["step5_no_hair"])
        del frame
        images = {key: _bgr_to_b64(pipe[key]) for key in (
            "step1_resized", "step2_denoised", "step3_lab", "step4_clahe", "step5_no_hair"
        )}
        # The original visualization and first step are the same 300px resize.
        images["original"] = images["step1_resized"]
        overlay = result["gradcam_overlay_bgr"]
        encoded = _bgr_to_b64(overlay) if overlay is not None else ""
        cls_name = result["class"]
        return JSONResponse({
            "status": "success",
            "prediction": PREDICTION_LABELS[cls_name],
            "class_index": CLASS_NAMES.index(cls_name),
            "confidence": result["confidence"],
            "is_uncertain": result["is_uncertain"],
            "probabilities": result["probabilities"],
            "preprocessing_applied": True,
            "pipeline_images": images,
            "gradcam": encoded,
            "gradcam_image": f"data:image/png;base64,{encoded}" if encoded else "",
        })
    except HTTPException:
        raise
    except Exception as exc:
        print(f"Prediction failed ({type(exc).__name__})", flush=True)
        raise HTTPException(500, "Prediction or visualization failed") from exc
    finally:
        log_memory("after prediction")


@app.post("/predict", openapi_extra={"requestBody": {"required": True, "content": {
    "multipart/form-data": {"schema": {"type": "object", "required": ["file"], "properties": {
        "file": {"type": "string", "format": "binary"}
    }}}
}}})
async def predict(request: Request):
    if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        raise HTTPException(415, "Send one multipart image in the file field")
    parser = _ImageForm(request.headers, request.stream(), max_files=1, max_fields=0)
    async with parser.open_form() as form:
        file = form.get("file")
        if not isinstance(file, UploadFile) or not file.size:
            raise HTTPException(400, "Expected a nonempty image in the file field")
        if file.size > MAX_FILE:
            raise HTTPException(413, "Image exceeds 5 MiB")
        return await run_in_threadpool(_predict_sync, file.file)


@app.post("/generate_pdf", openapi_extra={"requestBody": {"required": True, "content": {
    "application/json": {"schema": {"type": "object"}}
}}})
async def generate_pdf_endpoint(request: Request):
    # Avoid FastAPI retaining the entire JSON body alongside decoded report images.
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
    return await run_in_threadpool(_pdf_sync, body)


def _pdf_sync(body):
    from src.images import ImageTooLarge

    log_memory("before PDF")
    try:
        # A report contains two base64 strings and a small amount of metadata.
        # Bound structural expansion before parsing a large JSON array or object.
        if sum(body.count(c) for c in (b",", b"[", b"{")) > 1024:
            raise HTTPException(413, "Report metadata too large")
        payload = json.loads(body)
        body.clear()
        if not isinstance(payload, dict):
            raise ValueError("Report must be an object")
        for key, value in payload.items():
            if key in ("image_base64", "heatmap_base64"):
                if value is not None and not isinstance(value, str):
                    raise ValueError("Invalid report image")
            elif len(key) > 128 or len(str(value)) > 4096:
                raise HTTPException(413, "Report metadata too large")

        from src.pdf_generator import generate_clinical_pdf

        pdf_bytes = generate_clinical_pdf(payload)
        report_id = re.sub(r"[^a-zA-Z0-9_-]", "_", str(payload.get("report_id", "TR-AI-REPORT")))[:64]
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="Clinical_Report_{report_id}.pdf"',
                "Access-Control-Expose-Headers": "Content-Disposition",
            },
        )
    except HTTPException:
        raise
    except ImageTooLarge as exc:
        raise HTTPException(413, str(exc)) from exc
    except (ValueError, TypeError, AttributeError, RecursionError) as exc:
        raise HTTPException(400, "Invalid report data or images") from exc
    except Exception as exc:
        print(f"PDF generation failed ({type(exc).__name__})", flush=True)
        raise HTTPException(500, "PDF generation failed") from exc
    finally:
        # Figure and axes references are cyclic. Release image buffers between reports.
        gc.collect()
        log_memory("after PDF")
