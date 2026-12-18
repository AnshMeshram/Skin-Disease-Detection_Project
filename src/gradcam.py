from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import torch

from src.memory import log_memory


def _resolve_module(root: torch.nn.Module, path: str) -> torch.nn.Module:
    parts = path.split(".")
    mod = root
    for p in parts:
        if p.isdigit():
            mod = mod[int(p)]
        else:
            mod = getattr(mod, p)
    return mod


def get_target_layer(model_name: str, model) -> str:
    model_name = model_name.lower()
    if "efficientnet" in model_name:
        # Check if it's our SkinEfficientNetB3 wrapper
        if hasattr(model, "backbone"):
            trunk = model.backbone
            if hasattr(trunk, "blocks"): # Timm variant
                return "backbone.blocks"
            if hasattr(trunk, "features"): # Torchvision variant
                return "backbone.features"
        return "backbone"
    if "inception" in model_name:
        return "backbone.Mixed_7c"
    if "convnext" in model_name:
        return "backbone.features.7"
    return "backbone"


class GradCAM:
    def __init__(self, model, target_layer_name: str):
        self.model = model
        self.model.eval()
        self.target_layer_name = target_layer_name
        self.target_layer = _resolve_module(self.model, target_layer_name)
        self._lock = Lock()

    def remove_hooks(self):
        """Compatibility for research callers. Hooks now live for one forward only."""

    def generate(self, input_tensor, class_idx=None) -> np.ndarray:
        return self.generate_with_logits(input_tensor, class_idx)[1]

    def generate_with_logits(self, input_tensor, class_idx=None):
        """Differentiate the class score only with respect to the target output."""
        with self._lock, torch.enable_grad():
            log_memory("before Grad-CAM")
            activation = None

            def capture(_module, _inputs, output):
                nonlocal activation
                # The derivative of the head needs no graph through earlier layers.
                activation = output.detach().requires_grad_(True)
                return activation

            handle = self.target_layer.register_forward_hook(capture)
            try:
                logits = self.model(input_tensor)
                if activation is None:
                    raise RuntimeError("Grad-CAM target did not run")
                if class_idx is None:
                    class_idx = int(logits.argmax(dim=1).item())
                (gradient,) = torch.autograd.grad(logits[:, class_idx].sum(), activation)
                with torch.no_grad():
                    weights = gradient.mean(dim=(2, 3), keepdim=True)
                    cam = (weights * activation).sum(dim=1).relu_()[0].cpu().numpy()
                    cam -= cam.min()
                    cam /= cam.max() + 1e-8
                    h, w = input_tensor.shape[-2:]
                    heat = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
                    return logits.detach(), np.clip(heat, 0, 1).astype(np.float32)
            finally:
                handle.remove()
                activation = None
                log_memory("after Grad-CAM")

    def overlay(self, img_np, heatmap, alpha=0.4) -> np.ndarray:
        img = np.asarray(img_np)
        if img.ndim == 3 and img.shape[-1] != 3 and img.shape[0] in (1, 3):
            img = np.transpose(img, (1, 2, 0))

        if img.dtype != np.uint8:
            if img.max() <= 1.0:
                img = (img * 255.0).astype(np.uint8)
            else:
                img = np.clip(img, 0, 255).astype(np.uint8)

        if heatmap.shape[:2] != img.shape[:2]:
            heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)

        heat_u8 = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
        heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
        heat_rgb = cv2.cvtColor(heat_color, cv2.COLOR_BGR2RGB)

        overlay = cv2.addWeighted(img, 1.0 - alpha, heat_rgb, alpha, 0)
        return overlay.astype(np.uint8)


def _tensor_to_rgb_uint8(x: torch.Tensor) -> np.ndarray:
    arr = x.detach().cpu().numpy().transpose(1, 2, 0)
    # Inverse ImageNet normalization (dataset uses mean/std normalize).
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = arr * std + mean
    arr = np.clip(arr, 0, 1)
    return (arr * 255.0).astype(np.uint8)


def generate_gradcam_grid(model, dataloader, class_names, out_dir, n_per_class=3, model_name="model"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = next(model.parameters()).device
    target_layer = get_target_layer(model_name, model)
    cam = GradCAM(model, target_layer)

    collected = defaultdict(list)

    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            inputs, labels = batch[0], batch[1]
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(inputs)
            preds = logits.argmax(dim=1)

            for i in range(inputs.size(0)):
                true_cls = int(labels[i].item())
                pred_cls = int(preds[i].item())
                if pred_cls != true_cls:
                    continue
                if len(collected[true_cls]) >= n_per_class:
                    continue
                collected[true_cls].append((inputs[i].detach().cpu(), true_cls, pred_cls))

            done = all(len(collected[c]) >= n_per_class for c in range(len(class_names)))
            if done:
                break

    out_root = Path(out_dir) / "gradcam"
    out_root.mkdir(parents=True, exist_ok=True)

    # Save per-sample 3-panel images.
    for cls_idx in range(len(class_names)):
        for j, (inp_cpu, true_cls, pred_cls) in enumerate(collected.get(cls_idx, []), start=1):
            x = inp_cpu.unsqueeze(0).to(device)
            heat = cam.generate(x, class_idx=pred_cls)
            img_rgb = _tensor_to_rgb_uint8(inp_cpu)
            ov = cam.overlay(img_rgb, heat, alpha=0.4)

            fig, axes = plt.subplots(1, 3, figsize=(10, 3))
            axes[0].imshow(img_rgb)
            axes[0].set_title("Original")
            axes[1].imshow(heat, cmap="jet")
            axes[1].set_title("Heatmap")
            axes[2].imshow(ov)
            axes[2].set_title("Overlay")
            for ax in axes:
                ax.axis("off")

            img_out = out_root / f"{model_name}_class{cls_idx}_{j}.png"
            fig.tight_layout()
            fig.savefig(img_out, dpi=250)
            plt.close(fig)
            print(f"Saved GradCAM sample: {img_out}")

    # Save class grid: 9 rows x n_per_class cols (overlay thumbnails).
    rows = len(class_names)
    cols = n_per_class
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 2.7 * rows))
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)
    if cols == 1:
        axes = np.expand_dims(axes, axis=1)

    for r in range(rows):
        samples = collected.get(r, [])
        for c in range(cols):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(samples):
                inp_cpu, true_cls, pred_cls = samples[c]
                x = inp_cpu.unsqueeze(0).to(device)
                heat = cam.generate(x, class_idx=pred_cls)
                img_rgb = _tensor_to_rgb_uint8(inp_cpu)
                ov = cam.overlay(img_rgb, heat, alpha=0.4)
                ax.imshow(ov)
            if c == 0:
                ax.set_ylabel(class_names[r], rotation=0, labelpad=30, va="center")

    grid_out = out_root / f"{model_name}_gradcam_grid.png"
    fig.tight_layout()
    fig.savefig(grid_out, dpi=300)
    plt.close(fig)
    print(f"Saved GradCAM grid: {grid_out}")

    cam.remove_hooks()
    return grid_out


if __name__ == "__main__":
    import yaml
    from src.dataset import build_dataframe, create_fold_dataloaders
    from src.model_factory import build_model

    cfg_path = Path("config.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    model_name = str(config.get("model", "efficientnet_b3"))
    class_names = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "Healthy"]

    df = build_dataframe(config, prefer_preprocessed=bool(config.get("preprocessing", {}).get("use_preprocessed", False)))
    _tr_dl, val_dl, _w = create_fold_dataloaders(df, config, fold_idx=0, preprocess_fn=None)

    model = build_model(model_name, num_classes=9, pretrained=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    ckpt_path = Path("outputs") / model_name / "fold_0" / "best.pth"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        state = ckpt.get("model_state", ckpt)
        model.load_state_dict(state, strict=False)

    out = generate_gradcam_grid(
        model=model,
        dataloader=val_dl,
        class_names=class_names,
        out_dir="outputs",
        n_per_class=3,
        model_name=model_name,
    )
    print("GradCAM saved to outputs/gradcam/")
    print(f"Grid: {out}")
