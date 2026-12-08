"""Standalone ONNX Runtime inference CLI (no PyTorch dependency required)."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

DEFAULT_CLASSES = [
    "Fetal abdomen",
    "Fetal brain",
    "Fetal femur",
    "Fetal thorax",
    "Maternal cervix",
    "Other",
]
DEFAULT_MEAN = [0.485, 0.456, 0.406]
DEFAULT_STD = [0.229, 0.224, 0.225]
CACHE_W, CACHE_H = 336, 240
INPUT_W, INPUT_H = 320, 224
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for standalone ONNX ultrasound plane prediction."""
    p = argparse.ArgumentParser(description="Predict fetal ultrasound planes using exported ONNX model.")
    p.add_argument("--input", type=Path, required=True, help="Path to an image file or directory of images.")
    p.add_argument("--model", type=Path, default=Path("models/fetal_planes_effb0.onnx"), help="Path to ONNX model.")
    p.add_argument("--provider", choices=["cpu", "cuda", "auto"], default="cpu", help="ONNX Runtime execution provider.")
    p.add_argument("--top-k", type=int, default=3, help="Number of top classes to display per image.")
    p.add_argument("--out-csv", type=Path, default=None, help="Optional path to save predictions CSV.")
    return p.parse_args()


def select_providers(choice: str) -> list[str]:
    """Build ordered ONNX Runtime execution provider list."""
    if choice == "cpu":
        return ["CPUExecutionProvider"]
    if choice == "cuda":
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    avail = ort.get_available_providers()
    return ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]


def preprocess_image(path: Path, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Match training/validation preprocessing: L -> 240x336 bicubic -> 224x320 bilinear -> RGB ImageNet norm."""
    with Image.open(path) as img:
        gray = img.convert("L").resize((CACHE_W, CACHE_H), resample=Image.Resampling.BICUBIC)
        resized = gray.resize((INPUT_W, INPUT_H), resample=Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
    rgb = np.repeat(arr[None, ...], 3, axis=0)
    norm = (rgb - mean[:, None, None]) / std[:, None, None]
    return norm[None, ...].astype(np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable 1D softmax."""
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def collect_images(input_path: Path) -> list[Path]:
    """Return sorted list of image paths from a single file or directory."""
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        files = sorted(p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if not files:
            raise FileNotFoundError(f"No image files found in directory: {input_path}")
        return files
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def main() -> None:
    args = parse_args()
    if not args.model.exists():
        raise FileNotFoundError(f"ONNX model not found: {args.model}")

    sess = ort.InferenceSession(str(args.model), providers=select_providers(args.provider))
    meta = sess.get_modelmeta().custom_metadata_map
    classes = json.loads(meta["classes"]) if "classes" in meta else DEFAULT_CLASSES
    mean = np.asarray(json.loads(meta["mean"]) if "mean" in meta else DEFAULT_MEAN, dtype=np.float32)
    std = np.asarray(json.loads(meta["std"]) if "std" in meta else DEFAULT_STD, dtype=np.float32)
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    images = collect_images(args.input)
    rows: list[dict[str, str]] = []
    for img_path in images:
        x = preprocess_image(img_path, mean, std)
        logits = sess.run([out_name], {in_name: x})[0][0]
        probs = softmax(logits)
        order = np.argsort(-probs)
        pred_cls = classes[int(order[0])]
        pred_conf = float(probs[int(order[0])])

        top_str = ", ".join(f"{classes[int(i)]}: {float(probs[int(i)]):.4f}" for i in order[: args.top_k])
        print(f"{img_path.name} -> {pred_cls} ({pred_conf:.4f}) | [{top_str}]")

        row = {"image": img_path.name, "pred": pred_cls, "confidence": f"{pred_conf:.6f}"}
        for idx, cls in enumerate(classes):
            row[f"p_{cls.replace(' ', '_')}"] = f"{float(probs[idx]):.6f}"
        rows.append(row)

    if args.out_csv is not None:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved predictions CSV: {args.out_csv}")


if __name__ == "__main__":
    main()
