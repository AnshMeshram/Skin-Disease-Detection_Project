"""Run from the repository root with python -m unittest discover -s tests -p test_render.py."""
import asyncio
import base64
import hashlib
import http.client
import io
import json
import math
import os
import socket
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import uvicorn
from PIL import Image

from src import api, checkpoint
from src.render_api import app

CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "Healthy"]
# Outputs from the original 819f0f0 detector, v1-model, CPU, on the three crops below.
REFERENCE = [
    ("actinic_keratosis", [0.025912052, 0.003626086, 0.006680507, 0.914291322, 0.029665591,
                           0.002452988, 0.000710567, 0.016485322, 0.000175656]),
    ("nevus", [0.036098704, 0.906910479, 0.002343186, 0.003791791, 0.034472823,
               0.007888344, 0.003502490, 0.003875537, 0.001116606]),
    ("benign_keratosis", [0.035243060, 0.416186690, 0.002740431, 0.005884111, 0.517396569,
                          0.015757840, 0.002219479, 0.003196176, 0.001375611]),
]


def png(image):
    output = io.BytesIO()
    image.save(output, "PNG")
    return output.getvalue()


def examples():
    with Image.open("docs/assets/graphs/pipeline_grid.png") as grid:
        return [png(grid.crop((175, y, 835, y + 660)).convert("RGB").resize((384, 384)))
                for y in (120, 840, 1560)]


class MemoryTests(unittest.TestCase):
    def test_cgroup_v1_and_v2(self):
        from src.memory import _linux_memory

        for controllers, base, current, limit in [
            ("0::/worker", "/sys/fs/cgroup/worker/", "memory.current", "memory.max"),
            ("1:memory:/worker", "/sys/fs/cgroup/memory/worker/", "memory.usage_in_bytes",
             "memory.limit_in_bytes"),
        ]:
            files = {"/proc/self/status": "VmRSS: 10 kB\nVmHWM: 20 kB",
                     "/proc/self/cgroup": controllers, base + current: "4194304", base + limit: "536870912"}

            def read(path):
                if path.as_posix() not in files:
                    raise FileNotFoundError
                return files[path.as_posix()]

            with patch.object(Path, "read_text", read):
                self.assertEqual(_linux_memory(), dict(rss=10240, peak=20480, cgroup=4194304, limit=536870912))


class DownloadTests(unittest.TestCase):
    def test_incomplete_corrupt_oversize_and_network_failure(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, MODEL_WEIGHTS_URL="https://example.invalid"):
            path = Path(directory) / "probe.bin"
            for data in (b"", b"short", b"x" * 8, b"y" * 9):
                response = io.BytesIO(data)
                response.headers = {}
                with patch.object(checkpoint, "RELEASE_SIZE", 8), patch(
                    "urllib.request.urlopen", return_value=response
                ), self.assertRaises(ValueError):
                    checkpoint.ensure_release(path)
                self.assertFalse(path.exists())
                self.assertFalse(list(path.parent.glob("*.part")))
            with patch("urllib.request.urlopen", side_effect=TimeoutError), self.assertRaises(RuntimeError):
                checkpoint.ensure_release(path)
            self.assertFalse(list(path.parent.glob("*.part")))
            path.write_bytes(b"do not overwrite")
            with self.assertRaises(ValueError):
                checkpoint.ensure_release(path)
            self.assertEqual(path.read_bytes(), b"do not overwrite")

    def test_concurrent_download_and_cache(self):
        data = b"test download"
        response = io.BytesIO(data)
        response.headers = {"Content-Length": str(len(data))}
        with (tempfile.TemporaryDirectory() as directory,
              patch.dict(os.environ, MODEL_WEIGHTS_URL="https://example.invalid"),
              patch.object(checkpoint, "RELEASE_SIZE", len(data)),
              patch.object(checkpoint, "RELEASE_SHA256", hashlib.sha256(data).hexdigest()),
              patch("urllib.request.urlopen", return_value=response) as get,
              ThreadPoolExecutor(2) as workers):
            path = Path(directory) / "probe.bin"
            self.assertEqual(list(workers.map(checkpoint.ensure_release, [path, path])), [path, path])
            self.assertEqual(path.read_bytes(), data)
            get.assert_called_once()

    def test_startup_failure_never_signals_ready(self):
        with (patch.object(api, "_model", None), patch.object(api, "_detector", None),
              patch.object(api, "_model_error", None),
              patch.object(api, "_load_config", side_effect=ValueError("broken config"))):
            api._load_model_sync()
            health = asyncio.run(api.health())
            self.assertFalse(health["backend_ready"] or health["model_loading"] or health["model_loaded"])
            self.assertIn("broken config", health["model_error"])


class UploadTests(unittest.IsolatedAsyncioTestCase):
    async def test_interrupted_multipart_closes_partial_file(self):
        from starlette.datastructures import Headers

        async def interrupted():
            yield b'--test\r\nContent-Disposition: form-data; name="file"; filename="img"\r\n\r\ndata'
            raise api.HTTPException(413, "Request body too large")

        headers = Headers({"Content-Type": "multipart/form-data; boundary=test"})
        parser = api._ImageForm(headers, interrupted(), max_files=1, max_fields=0)
        with tempfile.SpooledTemporaryFile() as buffer:
            with patch("starlette.formparsers.SpooledTemporaryFile", return_value=buffer) as opened:
                with self.assertRaises(api.HTTPException) as error:
                    async with parser.open_form():
                        self.fail("Incomplete upload was accepted")
            opened.assert_called_once()
            self.assertEqual(error.exception.status_code, 413)
            self.assertTrue(buffer.closed)


class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = examples()
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        cls.port = sock.getsockname()[1]
        cls.server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False))
        thread = threading.Thread(target=cls.server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        cls.addClassCleanup(thread.join, 10)
        cls.addClassCleanup(setattr, cls.server, "should_exit", True)
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if not thread.is_alive():
                raise RuntimeError("Local Uvicorn failed to start")
            if cls.server.started:
                status = json.loads(cls.request("GET", "/health")[1])
                if status["model_error"]:
                    raise RuntimeError(status["model_error"])
                if status["backend_ready"]:
                    return
            time.sleep(0.05)
        raise TimeoutError("Model did not become ready")

    @classmethod
    def request(cls, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", cls.port, timeout=30)
        try:
            conn.request(method, path, body, headers or {})
            res = conn.getresponse()
            return res.status, res.read(), res.headers
        finally:
            conn.close()

    @classmethod
    def predict(cls, data):
        body = (b'--test\r\nContent-Disposition: form-data; name="file"; filename="image.png"\r\n'
                b'Content-Type: image/png\r\n\r\n' + data + b'\r\n--test--\r\n')
        return cls.request("POST", "/predict", body, {"Content-Type": "multipart/form-data; boundary=test"})

    def test_health_docs_and_cors(self):
        self.assertEqual(json.loads(self.request("GET", "/health")[1]), {
            "status": "ok", "backend_ready": True, "model_loaded": True,
            "model_loading": False, "model_error": None, "classes": 9,
        })
        self.assertEqual(self.request("GET", "/docs")[0], 200)
        origin = "https://twacharakshak.netlify.app"
        status, _, headers = self.request("OPTIONS", "/predict", headers={
            "Origin": origin, "Access-Control-Request-Method": "POST",
        })
        self.assertEqual(status, 200)
        self.assertIn(headers["Access-Control-Allow-Origin"], (origin, "*"))
        with patch.object(api, "_detector", None):
            self.assertEqual(self.predict(b"early")[0], 503)
        self.assertEqual(self.request("GET", "/metrics/latest")[0], 200)

    def test_model_and_idempotent_startup(self):
        import torch
        from src.efficientnet_b3 import SkinEfficientNetB3, _TorchvisionEffNetB3Trunk

        model = api._model
        api._load_model_sync()
        self.assertIs(model, api._model)
        self.assertIsInstance(model, SkinEfficientNetB3)
        self.assertIsInstance(model.backbone, _TorchvisionEffNetB3Trunk)
        self.assertEqual(len(model.state_dict()), 576)
        self.assertEqual(model.head[-1].weight.shape, (9, 768))
        self.assertEqual(next(model.parameters()).device.type, "cpu")
        self.assertFalse(model.training)
        self.assertEqual(torch.get_num_threads(), 1)
        self.assertEqual(torch.get_num_interop_threads(), 1)
        x = torch.zeros(1, 3, 192, 192)
        self.assertEqual(api._detector._infer_probs(x).shape, (1, 9))
        with patch.object(model.head, "forward", side_effect=RuntimeError("injected failure")):
            self.assertEqual(self.predict(self.inputs[0])[0], 500)
        self.assertFalse(api._detector.gradcam.target_layer._forward_hooks)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_reject_incompatible_weights(self):
        from src.live_detection import _load_single_model

        target = Path("outputs/efficientnet_b3/fold_4/best.pth")
        state = api._model.state_dict()
        missing = dict(state)
        missing.pop("sa.attn.gamma")
        wrong_shape = {**state, "head.2.weight": state["head.2.weight"][:-1]}
        for invalid in (missing, wrong_shape, {**state, "unexpected": state["sa.attn.gamma"]}):
            with patch("torch.load", return_value={"model_state": invalid}) as load:
                with self.assertRaisesRegex(ValueError, "keys|tensor"):
                    _load_single_model(api._config, "efficientnet_b3", 4, release_path=target)
                load.assert_called_once_with(target, map_location="cpu", weights_only=True, mmap=True)

    def test_chunked_limits_and_malformed_report(self):
        headers = {"Content-Type": "application/json"}
        with patch.object(api, "MAX_PDF_BODY", 32):
            status, _, _ = self.request("POST", "/generate_pdf", iter([b"x" * 20] * 2), headers)
            self.assertEqual(status, 413)
        with patch.object(api, "MAX_BODY", 256):
            data = [b'--test\r\nContent-Disposition: form-data; name="file"; filename="img"\r\n\r\n',
                    b"z" * 211, b"\r\n--test--\r\n"]
            status, _, _ = self.request("POST", "/predict", iter(data),
                                        {"Content-Type": "multipart/form-data; boundary=test"})
            self.assertEqual(status, 413)
        self.assertEqual(self.request("POST", "/generate_pdf", b"{", headers)[0], 400)
        self.assertEqual(self.request("POST", "/generate_pdf", b"{}", headers)[0], 400)

    def test_reference_outputs_and_repetition(self):
        for i in [0, 1, 2, 0, 0]:
            with patch.object(api._model, "forward", wraps=api._model.forward) as forward:
                status, body, _ = self.predict(self.inputs[i])
                self.assertEqual(status, 200)
                forward.assert_called_once()
            result = json.loads(body)
            predicted, reference = REFERENCE[i]
            self.assertEqual(result["status"], "success")
            self.assertTrue(result["preprocessing_applied"])
            self.assertEqual(result["prediction"], predicted)
            self.assertEqual(result["class_index"], reference.index(max(reference)))
            self.assertEqual(list(result["probabilities"]), CLASSES)
            actual = list(result["probabilities"].values())
            self.assertTrue(all(math.isfinite(p) and 0 <= p <= 1 for p in actual))
            self.assertAlmostEqual(sum(actual), 1, places=5)
            for value, expected in zip(actual, reference):
                self.assertAlmostEqual(value, expected, delta=2e-5)
            self.assertEqual(result["confidence"], max(actual))
            self.assertEqual(result["is_uncertain"], max(actual) < 0.70)
            self.assertEqual(result["gradcam_image"], "data:image/png;base64," + result["gradcam"])
            self.assertEqual(set(result["pipeline_images"]), {
                "original", "step1_resized", "step2_denoised", "step3_lab", "step4_clahe", "step5_no_hair",
            })
            for value in [result["gradcam"], *result["pipeline_images"].values()]:
                with Image.open(io.BytesIO(base64.b64decode(value, validate=True))) as image:
                    self.assertEqual(image.format, "PNG")
                    image.verify()
            self.assertFalse(api._detector.gradcam.target_layer._forward_hooks)
            self.assertTrue(all(p.grad is None for p in api._model.parameters()))

    def test_upload_limits_and_recovery(self):
        for data in (b"", b"invalid", self.inputs[0][:500]):
            self.assertEqual(self.predict(data)[0], 400)
        for size in [(4097, 10), (2100, 2000)]:
            self.assertEqual(self.predict(png(Image.new("RGB", size)))[0], 413)
        self.assertEqual(self.predict(b"x" * (api.MAX_FILE + 1))[0], 413)
        self.assertEqual(self.request("POST", "/predict", b"abc")[0], 415)
        self.assertEqual(self.predict(self.inputs[0])[0], 200)

    def test_pdf_and_corrupt_image(self):
        prediction = json.loads(self.predict(self.inputs[0])[1])
        payload = {"report_id": "TEST", "finding": prediction["prediction"],
                   "confidence": prediction["confidence"], "heatmap_base64": prediction["gradcam_image"],
                   "image_base64": base64.b64encode(self.inputs[0]).decode(),
                   "probabilities": [{"code": k, "name": k, "pct": v * 100}
                                     for k, v in prediction["probabilities"].items()]}
        headers = {"Content-Type": "application/json"}
        status, data, response = self.request("POST", "/generate_pdf", json.dumps(payload), headers)
        self.assertEqual(status, 200)
        self.assertEqual(response["Content-Type"], "application/pdf")
        self.assertTrue(data.startswith(b"%PDF") and b"%%EOF" in data)
        self.assertGreaterEqual(data.count(b"/Subtype /Image"), 2)
        payload["image_base64"] = "invalid"
        self.assertEqual(self.request("POST", "/generate_pdf", json.dumps(payload), headers)[0], 400)

    def test_concurrent_prediction_is_bounded(self):
        entered = threading.Event()
        release = threading.Event()
        original = api._detector.predict_frame

        def delayed(*args, **kwargs):
            entered.set()
            release.wait(10)
            return original(*args, **kwargs)

        with ThreadPoolExecutor(1) as worker, patch.object(api._detector, "predict_frame", delayed):
            active = worker.submit(self.predict, self.inputs[0])
            try:
                self.assertTrue(entered.wait(10))
                self.assertEqual(self.predict(self.inputs[1])[0], 429)
                self.assertEqual(self.request("GET", "/health")[0], 200)
            finally:
                release.set()
            self.assertEqual(active.result()[0], 200)
