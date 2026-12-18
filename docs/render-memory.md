# TwachaRakshak inference incident and verification

## Baseline and pre-mortem

The local repository started clean on `fix/render-memory` at `819f0f0`, also the local main and origin/main tip. Both diffs were empty. No local weights or production requirements existed. The reported Render incident was a restart during background loading with liveness already green. There was no stage-level Render RSS trace. The original wrapper probed the URL, imported the full API, then called its loader. Only the outer startup event ran in that path. Two separate startup handlers were a maintenance risk, with no evidence of two simultaneous models in the incident.

Windows baseline environment included Python 3.13, torch 2.7.1+cu118, torchvision 0.22.1+cu118, timm 1.0.25, Albumentations 2.0.8, pandas 3.0.1, sklearn 1.8.0, NumPy 2.4.3, OpenCV 4.13.0.92, Matplotlib 3.10.8, Pillow 12.1.1, FastAPI 0.115.4, Uvicorn 0.32.1 and PyYAML 6.0.3. All local inference probes use CPU.

The [v1-model asset](https://github.com/AnshMeshram/Skin-Disease-Detection_Project/releases/tag/v1-model) had 41,055,300 bytes and SHA-256 `83d7b1e1b9bc5b80b744224b5e6054824345190e87721d6c444ce61408d56cc5` in GitHub's release API. The downloaded file matched. This zip checkpoint contains epoch 21, phase1, model_name efficientnet_b3, model_state, optimizer, scheduler, scaler, best balanced accuracy and metrics. No fold field is present. Fold identity relies on release provenance and config. The 576 state entries include Torchvision backbone.features, sa.attn.conv3d with 16 kernels, gamma and a 9 × 768 final weight.

The original form field is `file`. The response contains status, prediction, class_index, confidence, is_uncertain, probabilities (nine ordered codes), preprocessing_applied, pipeline_images (original, step1_resized, step2_denoised, step3_lab, step4_clahe, step5_no_hair), gradcam (raw PNG base64) and gradcam_image (data URL). The PDF route takes JSON and returns an attachment. Health exposes status, backend_ready, model_loaded, model_loading, model_error and classes.

Risk ratings below are qualitative estimates made before implementation. Severity and likelihood use H, M and L for high, medium and low.

| Failure | Likely cause | Severity | Likelihood | Detection | Prevention | Recovery |
|---|---|---|---|---|---|---|
| Import crash or stall | Python or wheel mismatch, missing dependencies, training imports | H | H | Clean install, pip check and import RSS | CPU pins, lazy imports, separate dependencies | Rebuild known environment |
| Two loads | Multiple workers or racing startup | H | M | Count construction logs, parallel start test | Single worker and guarded loader | Restart one worker |
| Missing or partial weights | Bad URL, network timeout, wrong directory | H | M | Check status, length, digest and health | Stream with timeout, verify then publish atomically | Restore URL or verified cache and restart |
| Incorrect predictions | Wrong backbone, permissive keys, wrong classes, scaling or fold | H | M | Match digest, state shapes and reference outputs | Explicit architecture, strict keys, parity tests | Reject load and restore matching release/config |
| Startup OOM | Heavy import tree and duplicate tensors | H | H | Stage RSS, peak and cgroup events | Defer research modules, map CPU state and avoid extra copies | Review highest stage, revert or reassess runtime |
| Request OOM | Large compressed images, duplicate responses or overlapping uploads | H | H | Body, pixel and parallel tests | Bound bytes, dimensions and active processing before decoding | Return clear 4xx or retry after busy |
| Memory rises over time | Graphs, persistent hooks, PDF figures or allocator fragmentation | H | M | Repeated RSS and gradient/hook checks | Scoped gradients, explicit cleanup and one worker | Inspect trend, reproduce and restart |
| Missing heatmaps, previews or PDF | Swallowed exceptions, backend mismatch or missing library | H | M | Decode PNGs, compare overlays, inspect PDF images | Reuse validated stages, surface errors and test real payloads | Restore last verified version |
| Browser fails or shows zero scores | CORS, response key mismatch, cold start or timeout | H | H | Preflight and real client contract test | Keep field names, test client mapping, nonblocking health and 503 | Retry when ready, verify existing API URL |
| Bad deploy or false green | Wrong branch, root, environment, port or readiness check | H | M | Inspect build, bind, health and real requests | Explicit commands and separate model readiness | Restore settings and previous revision |
| Limit still exceeded | CPU runtime, file cache and native libraries exceed cgroup budget | H | M | 512 MiB Linux test, memory.peak and oom_kill | Require constrained evidence before rollout | Hold rollout, evaluate an approved fallback |

## Incident and root cause

**Verdict — NOT READY — BLOCKED** for the existing Render service. All local functional checks passed. Windows completed the tested workload under a 512 MiB Job Object cap. Linux cgroup enforcement, the effective Render limit, and the deployed end-to-end path remain unverified. No deployment was attempted.

Render reportedly killed and restarted the original worker while the loading flag was true. The browser then lost its backend connection. A 200 from liveness only showed that Uvicorn had started. The original logs cannot identify the instruction at which Render killed the process.

The strongest evidence points to startup pressure. In the original Windows process, importing the API after PyTorch added 255.72 MiB. Building the model then added 117.12 MiB before deserialization. The import chain pulled in pandas, scikit-learn, Albumentations, the ensemble, alternative model modules, timm and Matplotlib. The training architecture tried timm before falling back to Torchvision. The old loader allocated regular parameters before reading a checkpoint that also held training state. Only 8.63 MiB of additional current RSS was observed directly across the old load call. These differences reflect the allocator, imported libraries and mapped memory as well as tensors.

The old preliminary URL request, permissive loading and separate startup handlers were reliability problems. No evidence establishes any of them as the cause of the kill. Full backward propagation, duplicate preprocessing, request buffering and repeated encoding increased request cost after startup. They cannot explain a crash before the first request. There is no evidence of an original startup memory leak.

## Corrective actions and reviewed files

| Modified file | Change and reason |
|---|---|
| `src/render_api.py` | Expose the same FastAPI app in Render mode. Eliminate the preflight download, independent loader and buffering proxy. |
| `src/api.py` | Load on a guarded background thread during lifespan. Publish readiness only after detector setup. Keep health and docs responsive. Configure PyTorch intra-op/inter-op and OpenCV threads, enforce the release config, limit streamed bodies before parsing, and serialize expensive routes. Offload CPU work. Return bounded errors and reuse PNG encodings. Restrict monitor paths and use safe mapped metadata loads. |
| `src/dataset.py` | Re-export the existing class lists and share normalization constants. Preserve the training and Albumentations validation APIs. |
| `src/model_factory.py` | Import only the chosen architecture, optimizer or scheduler, and allow explicit backbone selection. |
| `src/efficientnet_b3.py` | Select the saved Torchvision feature trunk directly for deployment. Keep the original automatic training selection, custom attention and classifier. |
| `src/live_detection.py` | Defer ensemble loading, skip CUDA probes on Render, create the release model on the meta device, load with CPU mapping, weights_only and mmap, check metadata, exact keys, dtypes and shapes, and assign strictly. Release temporary references, freeze parameters and use eval. Reuse processed pixels and raw logits. Ordinary classification uses inference mode. |
| `src/gradcam.py` | Use one scoped forward hook and differentiate the predicted score against the detached target activation with autograd.grad. Remove the hook in finally. Serialize access and keep plots and data loaders outside inference. No weight gradients or persistent activation buffers. |
| `src/preprocessing.py` | Defer plotting imports, avoid float64 NaN checks on integer pixels and repeated resizing. Reuse the visual stages for classification while retaining normalization at 192 px. The full six-stage research path remains available. |
| `src/pdf_generator.py` | Use a local Matplotlib figure with guaranteed cleanup, bound and verify both images, require actual finding and confidence, and display nine probabilities. The server report identifies the single model. |
| `skinai-frontend/src/api.js` | Check readiness and map the nine API codes to the label keys already consumed by results and reports. The wire format stays unchanged. |
| `skinai-frontend/src/pages/Home.jsx` | Give the PDF handlers the selected image as a data URL. The browser previously passed a blob URL that the PDF writers could not decode. |
| `skinai-frontend/src/components/ClinicalReportCard.jsx` | Keep React hook order stable. Opening the report previously produced React error 310 and a blank page in Chrome. |

| New file | Purpose |
|---|---|
| `src/checkpoint.py` | Lock, stream with a 30-second socket timeout and 256 KiB chunks, validate length and release digest, then rename a same-directory temporary file. Clean up on failure and reject invalid existing files without overwriting them. |
| `src/inference.py` | Share class names and implement the measured float32 resize, normalization and tensor layout without training imports. |
| `src/images.py` | Check header dimensions, format and animation before RGB conversion, verify PNG structure and reject corrupt images. |
| `src/memory.py` | Immediately flush elapsed time, current and peak process RSS in MiB and available Linux cgroup v1/v2 current, limit and peak readings. Use Windows working-set counters when applicable. |
| `requirements-render.txt` | Separate CPU production packages. Keep Matplotlib for vector PDF generation and filelock for cross-process downloads. |
| `tests/test_render.py` | Exercise the real API on an ephemeral loopback port, the saved model, baseline equivalence, bounded requests, negative cases and cleanup with no training dataset. |
| `docs/render-memory.md` | This report, risk register and runbook. |

The model state follows the [PyTorch memory-efficient checkpoint loading recipe](https://docs.pytorch.org/tutorials/recipes/recipes/module_load_state_dict_tips.html). Importing Torchvision inside the meta context first caused a circular initialization error in the installed training build. Loading Torchvision before entering that context corrected it. No unsafe deserialization retry is implemented.

### Operational limits chosen for this worker

- Accept one static JPEG, PNG, WebP or BMP, up to 5 MiB, at most 4096 px per side and 4,000,000 total pixels. Multipart overhead is bounded by the 5 MiB plus 16 KiB request limit. A 30-second body read deadline applies. File content remains in memory. No uploads are saved or logged.
- Large Render Grad-CAM overlays preserve aspect ratio with a maximum edge of 768 px. PDF image thumbnails are bounded to 768 px. These limits affect display resolution. Classification still uses the validated full upload, original 300 px preprocessing and 192 px model input.
- PDF JSON is limited to 12 MiB with small metadata. Invalid or incomplete reports produce a client error. Both report images use the same pixel limits. The server will no longer invent a default result if required fields are absent.
- One heavy request can run at a time, including prediction, PDF and metrics reads. Overlap returns 429 with Retry-After. While loading or after a failed load, model requests return 503. Invalid files return 400, excess size 413, wrong request type 415, and a body timeout 408. A failed prediction or requested visualization returns 500 without a fabricated result. Health stays available during work.

## Measurements

All values are MiB. These are local Windows working-set measurements. Cgroup current, peak, limit and OOM counts were unavailable. Python, operating system, wheel build, CPU speed, caches and allocation accounting can change the result. The preferred RSS target was below 450 MiB. There is no measured minimum Linux memory requirement.

### Before and after in the same existing Python environment

The probes imported the entry point, PyTorch and API in sequence, ran the loader synchronously against the verified cache, and measured the original route or optimized worker on the same eight inputs, followed by one report. Both ran on CPU with the existing CUDA-capable wheels. This isolates code changes from the CPU-only package change. The optimized column is the initial implementation before final PDF and upload cleanup. Sampling and OS cache conditions varied. These times are observations from individual runs.

| Stage | Original current / peak | Optimized current / peak |
|---|---:|---:|
| Initial probe | 27.38 / 27.38 | 27.30 / 27.42 |
| Render entry | 49.54 / 49.54 | 51.21 / 51.21 |
| PyTorch | 337.75 / 337.75 | 339.34 / 339.34 |
| API import | 593.47 / 593.47 | 339.34 / 339.34 |
| Before checkpoint deserialization | 710.59 / 710.59 | 430.63 / 430.63 |
| After deserialization | 719.22 / 719.22 | 432.41 / 432.41 |
| Detector ready | 719.36 / 719.36 | 432.52 / 432.52 |
| Before first Grad-CAM | 712.85 / 739.30 | 442.71 / 442.71 |
| After first Grad-CAM | 840.81 / 841.48 | 522.93 / 523.62 |
| First prediction complete | 843.00 / 844.03 | 526.22 / 528.29 |
| Eighth prediction | 857.47 / 864.89 | 528.30 / 530.92 |
| PDF complete | 869.75 / 872.72 | 556.84 / 559.82 |
| Ready after | 26.686 s | 8.479 s |
| First prediction | 2.044 s | 0.443 s |
| Median of eight | 1.923 s | 0.225 s |

Peak dropped by 312.90 MiB in that comparison. Even the optimized code exceeded 512 MiB with the existing CUDA-capable installation. A dedicated production environment matters. The original first Grad-CAM ran after a separate classification pass. The new one includes classification and first-touch model pages, so the two Grad-CAM deltas are not isolated backward-pass costs.

### Final CPU-only environment

Python 3.11.9, torch 2.8.0+cpu, torchvision 0.23.0+cpu, single Uvicorn worker. A separate fresh-directory startup downloaded the real asset in 6.89 seconds. RSS went from 202.67 to 210.02 MiB over download and reached 281.48 MiB at readiness. External health polling observed readiness in 11.36 seconds. A second server launch with MODEL_WEIGHTS_URL removed reused the cache and reached readiness in 4.22 seconds at 276.96 MiB. SHA-256 matched on both launches.

For the final stress run, a Windows Job Object enforced a 536,870,912-byte committed-memory limit across the interpreter launcher and worker. The HTTP driver ran outside the job. Peak job commitment was **496.89 MiB**, leaving about 15.11 MiB under that particular limit. Peak server RSS was **443.11 MiB**. These are different counters. The test does not reproduce Linux file-cache accounting or Render's cgroup.

| Final cached startup and requests | Current RSS | Peak RSS |
|---|---:|---:|
| Entry point | 28.09 | 28.09 |
| FastAPI startup | 46.20 | 46.20 |
| Before / after PyTorch import | 46.46 / 196.45 | 46.46 / 196.45 |
| Inference imports | 201.43 | 201.43 |
| Verified cache | 202.69 | 202.69 |
| Before architecture / after Torchvision import | 202.70 / 273.15 | 202.70 / 273.15 |
| Architecture built | 275.14 | 275.14 |
| Before / after deserialization | 275.14 / 276.96 | 275.14 / 276.96 |
| State loaded, detector initialized, ready | 277.09 | 277.09 |
| Before first prediction | 277.55 | 277.55 |
| Before / after first Grad-CAM including forward | 287.60 / 350.78 | 287.60 / 350.78 |
| First response encoded | 355.47 | 356.51 |
| After requests 10 / 20 / 30 | 360.12 / 360.69 / 360.73 | 362.84 / 362.94 / 363.45 |
| After first / twelfth PDF | 392.24 / 394.36 | 398.61 / 400.73 |
| 4 MP JPEG followed by ten more predictions | 399.30 | 433.39 |
| After two additional 4 MP noisy JPEG and PDF pairs | 399.27 | 443.11 |

The first health response arrived at 1.05 s, readiness at 4.25 s, first prediction in 279 ms and median over 30 in 121 ms. The first PDF took 985 ms and the twelfth 393 ms. A separate in-process comparison on the same input gave a 150 ms warm median for classification and 160 ms with Grad-CAM. The peak rose from 347.61 to 357.45 MiB when adding six explained requests after six ordinary requests. This measures incremental warm-path memory including the overlay. Grad-CAM stayed enabled in config.

In the first stress pass, five PDFs grew current RSS from 394.42 to 415.73 MiB. The subsequent 4 MP request peaked at 456.54 MiB. Explicitly collecting figure cycles after every report, releasing the JSON body and reducing decoded-image copies brought the final PDF series to a 2.12 MiB change over 12 reports. Repeated predictions added 0.61 MiB between requests 10 and 30. A longer production soak is still required.

## Verification matrix

PASS means the stated check ran and met its criterion. Earlier failures and corrective retests appear above. These tests establish software equivalence on the sampled inputs, with no claim about clinical accuracy.

| Check | Outcome | Evidence |
|---|---|---|
| Branch, status, diffs, protected paths | PASS | Started at clean 819f0f0 on fix/render-memory. No changes to config.yaml, research requirements, training results or release. |
| Syntax, imports and change review | PASS | compileall on src and tests, diff review and whitespace checks. No dataset, ensemble, pandas, sklearn, plotting, timm or alternative models at production readiness. |
| Production install and dependency consistency on Windows | PASS | Isolated 3.11.9 environment, CPU pair installed from PyTorch, requirements-render.txt installed, pip check clean. |
| Original dataset-independent tests | PASS | 5 passed, including model shape, loss, sampler, preprocessing and evaluation. |
| Original CSV and dataset tests | NOT RUN | 2 excluded because the dataset was absent and downloading it was out of scope. |
| Deployment suite | PASS | 13 tests via unittest, including real Uvicorn on an ephemeral port. Final review found an unclosed buffer on interrupted uploads. The parser now closes partial files and the regression test passed with resource warnings enabled. |
| Actual release download and identity | PASS | Verified GitHub size and digest, real cold startup, then cached offline restart. Two concurrent download callers also produced one verified test file. |
| Interrupted, empty, corrupt, oversized download, existing invalid cache | PASS | Injected timeout, wrong content and sizes. No incomplete file published, temporary files cleaned, existing file unchanged. |
| Architecture, strict state, model identity | PASS | 576 entries, CPU, eval, expected attention and head. Negative tests rejected missing, unexpected and wrong-shape entries with safe load options. |
| Class order, output shape and probability semantics | PASS | MEL, NV, BCC, AK, BKL, DF, VASC, SCC, Healthy. One row of nine finite probabilities in range, sum within 1e-5, matching index, label, confidence and uncertainty. |
| Normalization and original equivalence | PASS | Four deterministic RGB sizes matched Albumentations tensor-for-tensor. Reference predictions, six preview PNGs and overlay PNGs matched across three input crops and repeats. |
| Uvicorn and port binding | PASS | Local command on 127.0.0.1 port 8000, docs and health returned 200. |
| Liveness, readiness, failure, idempotence | PASS | Loading health returned 200 and prediction 503. Ready health matched all six fields. Injected config failure reported the reason with both ready flags false. Repeated startup retained one model. |
| Valid, empty, unsupported and truncated upload | PASS | PNG and JPEG successful, empty and malformed content 400, incorrect request type 415. |
| Size and dimension checks | PASS | Over 5 MiB, over 4096 px per edge, over 4 MP and chunked overflow rejected with 413. A 4,690,916-byte 2000 × 2000 JPEG succeeded twice. |
| Previews and explanation | PASS | Decoded all six PNGs and both representations of a single real Grad-CAM. One model forward per explained CPU prediction. |
| Failure cleanup | PASS | Injected classifier exception returned 500. Hook count and parameter gradients returned to zero. Subsequent requests succeeded. |
| PDF generation and errors | PASS | Server vector PDF opened as one page with two embedded images. Malformed report JSON, missing results and invalid image data rejected. Large report payloads around 8.1 MB succeeded. |
| Concurrency and responsiveness | PASS | Four simultaneous predictions gave one 200 and three 429 responses. Health stayed available while a prediction was held open. |
| Repetition and constrained Windows run | PASS | 30 initial predictions, a four-way burst, 12 reports, a 4 MP prediction, ten more predictions and two large prediction/report pairs under the Windows cap. |
| CORS, frontend build and browser flow | PASS | Netlify-origin preflight passed. Local Chrome upload rendered results and seven data images. Report opened without React errors, displayed 91.4% for AK, and downloaded a one-page PDF with two images. Production bundle built with the original backend URL. Vite warned about bundle size. |
| Linux diagnostics parsing | PASS | v1 and v2 proc/cgroup fixtures passed. |
| Linux CPU dependency resolution | PASS | A pip dry run and an independent uv resolution found 36 binary distributions for CPython 3.11.9 on Linux x86-64, including torch 2.8.0+cpu and torchvision 0.23.0+cpu. Both checks ran on Windows against Linux wheel targets. |
| Actual Linux 512 MiB enforcement, event counts and Linux installation | BLOCKED | Docker executable absent. WSL reported zero installed distributions. Windows job accounting is not a Linux cgroup measurement. |
| Live Render and Netlify round trip | NOT RUN | No authorization to deploy. Current services were left unchanged. |
| Full training, cross-validation, ONNX conversion | NOT RUN | Intentionally outside the task. |

The three 384 px examples are deterministic crops from the repository's tracked `docs/assets/graphs/pipeline_grid.png`. The reference was recorded before source changes. Across the 30 repeated requests, the largest observed per-class difference was 0.0 and decoded PNG SHA-256 values matched the original for all three examples. The regression test uses a 2e-5 tolerance for cross-platform floating-point variation.

| Example | Label | Confidence | Uncertain at 0.70 |
|---|---|---:|---|
| 1 | actinic_keratosis | 0.91429132 | No |
| 2 | nevus | 0.90691048 | No |
| 3 | benign_keratosis | 0.51739657 | Yes |

### Gates and remaining risk

Gates 1–4 passed locally for repository and dependencies, checkpoint loading, correctness and API compatibility. Gate 5 passed for local optimization and remains blocked for the Linux budget. Gate 6 passed locally from browser to model and report. Gate 7 is blocked on a constrained Linux run and deployment review. No evidence yet establishes that the existing Render free instance will sustain this workload.

PyTorch and Torchvision were the largest import costs. The first real inference also faults in mapped weight pages and initializes native kernels. PDF imports stay resident once requested. A long-lived workload, many slow clients, large uploads, cold starts and Linux page cache can put more pressure on the service. Use the stage logs and watch process RSS, cgroup current, peak and memory.events over a longer mixed soak. Check the actual limit, peak and OOM counters before and after every rollout. A 200 alone is insufficient. Avoid logging request bodies, image data or patient information.

Some inherited static website and browser PDF copy still describes an ensemble or test-time augmentation. The actual live inference path is the single Fold 4 model. No clinical validation or review of medical guidance was performed. Existing Netlify production settings and the website design remain unchanged.

If Linux exceeds the cap, record the last completed stage and cgroup event deltas. Repeat the same workload with a higher temporary local limit to measure the uncapped peak. The current measurements do not establish a Linux minimum. Seek approval before implementing an ONNX Runtime CPU alternative. Export the verified custom evaluation model at fixed 1 × 3 × 192 × 192 input and check Conv3d, attention softmax, concatenation, pooling and logits. Compare original logits, nine probabilities, top class and threshold decisions on representative and near-threshold inputs. Standard ONNX inference does not supply the gradients used here. A possible separate design exposes the backbone activation and evaluates the exact trained head with independently validated gradients. Keeping PyTorch loaded for explanations could erase the savings. Any explanation limitation must be explicit and approved. No retraining is indicated.

## Deployment and rollback runbook

### Local verification

Use the repository root. Create an isolated Python 3.11.9 environment or activate the existing local `.venv`. The following commands are for PowerShell. Existing training packages are separate.

```powershell
# First setup only, with Python 3.11.9 available
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --no-cache-dir -r requirements-render.txt
python -m pip check
$env:MODEL_WEIGHTS_URL = "https://github.com/AnshMeshram/Skin-Disease-Detection_Project/releases/download/v1-model/best.pth"
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = "1"
$env:WEB_CONCURRENCY = $env:PYTHONUNBUFFERED = "1"
$env:MALLOC_ARENA_MAX = "2"
python -m compileall -q src tests
python -m unittest discover -s tests -p test_render.py -v
python -m uvicorn src.render_api:app --host 127.0.0.1 --port 8000 --workers 1
```

In a second terminal, run `Invoke-RestMethod http://127.0.0.1:8000/health` and open [the local docs](http://127.0.0.1:8000/docs). A healthy running model returns the following JSON.

```json
{"status":"ok","backend_ready":true,"model_loaded":true,"model_loading":false,"model_error":null,"classes":9}
```

To repeat the original independent checks in the original training environment, run `python -m pytest -p no:cacheprovider tests/test_pipeline.py -q -k "not dataset_all_classes and not csv_column_detection"`. The production environment intentionally excludes training dependencies.

### Existing Render service

Use repository root (leave Root Directory blank) and health path `/health`. Keep [the backend](https://skinai-backend-o4dm.onrender.com) and [Netlify frontend](https://twacharakshak.netlify.app/) as configured. Keep `VITE_API_URL=https://skinai-backend-o4dm.onrender.com` in Netlify. The build steps below passed locally on Windows with the exact CPU pair already installed in the isolated environment. The Linux build is pending verification.

**Build command**

```sh
python -m pip install --no-cache-dir -r requirements-render.txt && python -m pip check
```

**Start command**

```sh
uvicorn src.render_api:app --host 0.0.0.0 --port $PORT --workers 1
```

**Environment variables**

```dotenv
MALLOC_ARENA_MAX=2
MKL_NUM_THREADS=1
OMP_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
NUMEXPR_NUM_THREADS=1
PYTHON_VERSION=3.11.9
PYTHONUNBUFFERED=1
WEB_CONCURRENCY=1
CUDA_VISIBLE_DEVICES=-1
MODEL_WEIGHTS_URL=https://github.com/AnshMeshram/Skin-Disease-Detection_Project/releases/download/v1-model/best.pth
```

### Pending Linux gate

On a Docker-capable test host, build from a minimal context to avoid copying training outputs and local environments. These instructions are unexecuted here. Save the variables above as an ignored `.env.render-test` file. Run from the repository root in a POSIX shell.

```sh
context=$(mktemp -d)
cp -R src config.yaml requirements-render.txt "$context/"
cat > "$context/Dockerfile" <<'EOF'
FROM python:3.11.9-slim
WORKDIR /app
COPY requirements-render.txt .
RUN python -m pip install --no-cache-dir -r requirements-render.txt && python -m pip check
COPY config.yaml .
COPY src ./src
CMD ["sh","-c","exec uvicorn src.render_api:app --host 0.0.0.0 --port $PORT --workers 1"]
EOF
docker build -t twacharakshak-memory "$context"
docker run -d --name twacha-check --memory=512m --memory-swap=512m --env-file .env.render-test -e PORT=8000 -p 127.0.0.1:8000:8000 twacharakshak-memory
docker logs twacha-check
curl -fsS http://127.0.0.1:8000/health
docker exec twacha-check cat /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory.peak /sys/fs/cgroup/memory.events
docker inspect -f '{{.State.OOMKilled}} {{.RestartCount}}' twacha-check
```

Use the external browser or an HTTP client on the host for predictions and PDFs. Repeat the stress sequence in the matrix, read counters again and check logs. Avoid running the test client or loading a second model inside the constrained worker. For cgroup v1 inspect memory.usage_in_bytes, memory.max_usage_in_bytes, memory.limit_in_bytes and memory.failcnt under the memory controller. Require zero new OOM events, no restarts, a working cached restart and successful real predictions. Record the observed peak and leave operational room below the actual service limit.

### Controlled branch test and release procedure

The approved Git scope is a single commit on `fix/render-memory` and a push to origin. The commands below record that workflow. Leave main unchanged during testing.

```sh
git status --short --branch
git diff --check
git add src/api.py src/render_api.py src/dataset.py src/efficientnet_b3.py src/gradcam.py src/live_detection.py src/model_factory.py src/pdf_generator.py src/preprocessing.py src/checkpoint.py src/images.py src/inference.py src/memory.py requirements-render.txt tests/test_render.py docs/render-memory.md skinai-frontend/src/api.js skinai-frontend/src/components/ClinicalReportCard.jsx skinai-frontend/src/pages/Home.jsx
git diff --cached --check
git diff --cached --stat
git commit -m "Optimize TwachaRakshak inference backend for Render memory limits"
git push -u origin fix/render-memory
```

For a controlled test, first record the current Render service revision, branch, auto-deploy setting, build and start commands, environment and frontend deploy ID. Selecting a different branch on the existing service can affect the live URL. Use `fix/render-memory` for the test and verify the deployed SHA. Verify loading, readiness, CORS, representative predictions, PDFs, Grad-CAM, a cold restart and memory counters. Confirm the frontend build uses the existing URL. No checkpoint upload is required.

Review [the branch comparison](https://github.com/AnshMeshram/Skin-Disease-Detection_Project/compare/main...fix/render-memory) with the Linux measurements and any frontend preview. Obtain separate approval before merging into main.

### Rollback

After a branch test, restore the prior Render branch, revision, commands, environment and auto-deploy setting if needed. Restore the corresponding Netlify deploy if changed. If an approved merge later requires rollback, revert it through a new PR with `git revert <commit-sha>` or `git revert -m 1 <merge-sha>` for a merge commit. Avoid history rewrites. Recheck readiness, real prediction and memory events. Returning to the original incident revision may restore the original OOM. Never replace the release asset or overwrite an invalid local best.pth.
