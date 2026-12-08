"""Grad-CAM visualization on selected confident correct predictions and top errors."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.data.dataset import CLASS_TO_IDX, CLASSES, FetalPlanesDataset
from src.models.factory import build_model


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Grad-CAM generation."""
    p = argparse.ArgumentParser(description="Generate Grad-CAM galleries from saved predictions.")
    p.add_argument("--run-name", required=True)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--eval-dir", type=Path, default=Path("results/eval"))
    return p.parse_args()


def get_target_layer(model: torch.nn.Module, model_name: str) -> torch.nn.Module:
    """Return the final convolutional block for Grad-CAM."""
    if model_name == "efficientnet_b0":
        return model.features[-1]
    if model_name == "densenet121":
        return model.features.norm5
    raise ValueError(f"Unsupported model for Grad-CAM: {model_name}")


def compute_gradcam(model: torch.nn.Module, target_layer: torch.nn.Module, xb: torch.Tensor, class_idx: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Compute normalized [0, 1] Grad-CAM heatmap and verify non-zero gradients."""
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    fwd_h = target_layer.register_forward_hook(lambda _m, _inp, out: activations.append(out.detach()))
    bwd_h = target_layer.register_full_backward_hook(lambda _m, _gin, gout: gradients.append(gout[0].detach()))
    try:
        model.zero_grad(set_to_none=True)
        logits = model(xb)
        logits[0, class_idx].backward()
    finally:
        fwd_h.remove()
        bwd_h.remove()

    act = activations[0]
    grad = gradients[0]
    grad_norm = float(grad.abs().sum().item())
    assert grad_norm > 0.0, f"Zero Grad-CAM gradient encountered for class_idx={class_idx}"
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * act).sum(dim=1, keepdim=True))
    cam_max = float(cam.max().item())
    if cam_max > 0.0:
        cam = cam / cam_max
    return cam.squeeze().cpu().numpy(), grad_norm, (int(act.shape[2]), int(act.shape[3]))


def save_cam_grid(rows_df: pd.DataFrame, name_to_pos: dict[str, int], ds: FetalPlanesDataset, cache: np.ndarray, model: torch.nn.Module, target_layer: torch.nn.Module, title: str, out_path: Path, is_error: bool) -> None:
    """Render a 2x3 Grad-CAM overlay grid for 6 selected rows."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.2))
    for ax, (_, row) in zip(axes.ravel(), rows_df.iterrows()):
        pos = name_to_pos[row["Image_name"]]
        xb, _ = ds[pos]
        cam, grad_norm, grid_hw = compute_gradcam(model, target_layer, xb.unsqueeze(0), CLASS_TO_IDX[row["pred"]])
        cam_t = torch.from_numpy(cam)[None, None, ...].float()
        cam_up = F.interpolate(cam_t, size=cache.shape[1:], mode="bilinear", align_corners=False).squeeze().numpy()

        img_u8 = cache[int(ds.indices[pos])]
        ax.imshow(img_u8, cmap="gray", vmin=0, vmax=255)
        ax.imshow(cam_up, cmap="jet", alpha=0.42, vmin=0.0, vmax=1.0)
        ax.axis("off")
        if is_error:
            ax.set_title(f"{row['true']} -> {row['pred']} ({row['confidence']:.3f})\n{row['US_Machine']} | {row['Image_name']}", fontsize=8.5, pad=6)
        else:
            ax.set_title(f"{row['true']} (conf={row['confidence']:.4f})\n{row['US_Machine']} | {row['Image_name']}", fontsize=8.5, pad=6)
        print(f"  CAM {row['Image_name']}: true={row['true']} pred={row['pred']} grid={grid_hw} |grad|={grad_norm:.3f}")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94], h_pad=2.4)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    ckpt_path = args.checkpoint or (Path("models") / args.run_name / "best.pt")
    run_eval_dir = args.eval_dir / args.run_name / args.split
    pred_df = pd.read_csv(run_eval_dir / "predictions.csv")
    err_df = pd.read_csv(run_eval_dir / "errors.csv")
    split_df = pd.read_csv("results/split/split.csv")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_name = ckpt["args"]["model"]
    model = build_model(model_name, num_classes=len(CLASSES), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    target_layer = get_target_layer(model, model_name)

    ds = FetalPlanesDataset(args.split, train=False)
    split_names = split_df.iloc[ds.indices]["Image_name"].tolist()
    name_to_pos = {name: i for i, name in enumerate(split_names)}
    cache = np.load("data/processed/cache_240x336.npy", mmap_mode="r")

    correct_df = pred_df[pred_df["true"] == pred_df["pred"]].sort_values("confidence", ascending=False)
    rep_correct = pd.concat([correct_df[correct_df["true"] == cls].head(1) for cls in CLASSES], ignore_index=True)

    print("Generating Grad-CAM for 6 confident correct predictions (1 per class):")
    save_cam_grid(rep_correct, name_to_pos, ds, cache, model, target_layer, f"Grad-CAM: Confident Correct Predictions ({args.run_name}, {args.split})", run_eval_dir / "gradcam_correct.png", is_error=False)
    print("Generating Grad-CAM for top 6 most confident errors (target=predicted class):")
    save_cam_grid(err_df.head(6), name_to_pos, ds, cache, model, target_layer, f"Grad-CAM: Top 6 Most Confident Errors ({args.run_name}, {args.split})", run_eval_dir / "gradcam_errors.png", is_error=True)


if __name__ == "__main__":
    main()
