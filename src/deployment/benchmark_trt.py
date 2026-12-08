"""Benchmark PyTorch GPU, ONNX Runtime GPU, and TensorRT (FP32 & FP16) on Tesla T4."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import onnxruntime as ort
import tensorrt as trt
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader

from src.data.dataset import CLASSES, FetalPlanesDataset
from src.models.factory import build_model

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for GPU TensorRT benchmarking."""
    p = argparse.ArgumentParser(description="Build TRT FP32/FP16 engines and benchmark GPU inference.")
    p.add_argument("--checkpoint", type=Path, default=Path("models/effb0_cw_s42/best.pt"))
    p.add_argument("--onnx", type=Path, default=Path("models/fetal_planes_effb0.onnx"))
    p.add_argument("--engine-dir", type=Path, default=Path("models/trt_engines"))
    p.add_argument("--out-dir", type=Path, default=Path("results/benchmark"))
    p.add_argument("--warmup-b1", type=int, default=50)
    p.add_argument("--iters-b1", type=int, default=500)
    p.add_argument("--warmup-b32", type=int, default=20)
    p.add_argument("--iters-b32", type=int, default=100)
    p.add_argument("--max-batch", type=int, default=64)
    p.add_argument("--workspace-mb", type=int, default=1024)
    return p.parse_args()


def get_git_info() -> tuple[str, bool]:
    """Return current HEAD SHA and dirty flag if inside a git repository."""
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        return sha, dirty
    except Exception:
        return "unknown", False


def softmax_np(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax on last axis."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def make_fp16_onnx(src_onnx: Path, dst_onnx: Path) -> str:
    """Convert FP32 ONNX graph to FP16 for strongly-typed TensorRT 11+."""
    for extra in (["--keep_io_types"], []):
        cmd = [
            sys.executable, "-m", "modelopt.onnx.autocast",
            "--onnx_path", str(src_onnx),
            "--output_path", str(dst_onnx),
            "--low_precision_type", "fp16",
            *extra,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and dst_onnx.exists():
            return "modelopt.onnx.autocast"
    try:
        import onnx
        from onnxconverter_common import float16

        model_fp16 = float16.convert_float_to_float16(onnx.load(str(src_onnx)), keep_io_types=True)
        onnx.save(model_fp16, str(dst_onnx))
        return "onnxconverter_common.float16"
    except Exception as exc:
        raise RuntimeError(f"Failed to convert ONNX to FP16 via modelopt or onnxconverter_common: {exc}") from exc


def build_trt_engine(onnx_path: Path, engine_path: Path, fp16: bool, max_batch: int, workspace_mb: int) -> tuple[trt.ICudaEngine, float, int, str]:
    """Parse ONNX and serialize a dynamic-batch TensorRT engine (FP32 or FP16)."""
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, TRT_LOGGER)
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb << 20)

    precision_mode = "fp32"
    parse_path = onnx_path
    tmp_fp16_path: Path | None = None

    if fp16:
        if hasattr(trt.BuilderFlag, "FP16"):
            config.set_flag(trt.BuilderFlag.FP16)
            precision_mode = "trt.BuilderFlag.FP16"
        else:
            # TensorRT 11+ uses strongly typed networks: cast the ONNX graph to FP16 before parsing.
            tmp_fp16_path = Path(tempfile.gettempdir()) / f"{onnx_path.stem}_fp16.onnx"
            if tmp_fp16_path.exists():
                tmp_fp16_path.unlink()
            precision_mode = make_fp16_onnx(onnx_path, tmp_fp16_path)
            parse_path = tmp_fp16_path

    try:
        if not parser.parse(parse_path.read_bytes()):
            msgs = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f"ONNX parse failed for {parse_path}:\n{msgs}")

        profile = builder.create_optimization_profile()
        profile.set_shape("image", (1, 3, 224, 320), (32, 3, 224, 320), (max_batch, 3, 224, 320))
        config.add_optimization_profile(profile)

        t0 = time.perf_counter()
        serialized = builder.build_serialized_network(network, config)
        build_sec = time.perf_counter() - t0
        if serialized is None:
            raise RuntimeError(f"Failed to build TensorRT {'FP16' if fp16 else 'FP32'} engine.")
    finally:
        if tmp_fp16_path is not None and tmp_fp16_path.exists():
            tmp_fp16_path.unlink()

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = bytes(serialized)
    engine_path.write_bytes(raw_bytes)
    runtime = trt.Runtime(TRT_LOGGER)
    engine = runtime.deserialize_cuda_engine(raw_bytes)
    return engine, build_sec, len(raw_bytes), precision_mode


def trt_to_torch_dtype(trt_dtype: trt.DataType) -> torch.dtype:
    """Map TensorRT tensor DataType to PyTorch dtype."""
    if trt_dtype == trt.float32:
        return torch.float32
    if trt_dtype == trt.float16:
        return torch.float16
    raise TypeError(f"Unsupported TensorRT I/O dtype: {trt_dtype}")


class TrtRunner:
    """Thin TensorRT execution wrapper using PyTorch CUDA device buffers."""

    def __init__(self, engine: trt.ICudaEngine, max_batch: int) -> None:
        self.engine = engine
        self.context = engine.create_execution_context()
        self.in_dtype = trt_to_torch_dtype(engine.get_tensor_dtype("image"))
        self.out_dtype = trt_to_torch_dtype(engine.get_tensor_dtype("logits"))
        self.in_buf = torch.empty((max_batch, 3, 224, 320), device="cuda", dtype=self.in_dtype)
        self.out_buf = torch.empty((max_batch, len(CLASSES)), device="cuda", dtype=self.out_dtype)

    def run_gpu(self, x_gpu: torch.Tensor) -> torch.Tensor:
        bs = int(x_gpu.shape[0])
        self.in_buf[:bs].copy_(x_gpu if x_gpu.dtype == self.in_dtype else x_gpu.to(self.in_dtype))
        self.context.set_input_shape("image", (bs, 3, 224, 320))
        self.context.set_tensor_address("image", self.in_buf.data_ptr())
        self.context.set_tensor_address("logits", self.out_buf.data_ptr())
        stream = torch.cuda.current_stream().cuda_stream
        if not self.context.execute_async_v3(stream_handle=stream):
            raise RuntimeError("TensorRT execute_async_v3 failed.")
        out = self.out_buf[:bs]
        return out if self.out_dtype == torch.float32 else out.float()

    def run_e2e(self, x_np: np.ndarray) -> np.ndarray:
        x_gpu = torch.from_numpy(x_np).cuda(non_blocking=False)
        return self.run_gpu(x_gpu).cpu().numpy()


def bench_latency(fn, warmup: int, iters: int, batch_size: int) -> dict:
    """Measure synchronized latency percentiles and throughput over fixed iterations."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=float)
    mean_ms = float(arr.mean())
    return {
        "batch_size": batch_size,
        "mean_batch_ms": mean_ms,
        "median_batch_ms": float(np.median(arr)),
        "p95_batch_ms": float(np.percentile(arr, 95)),
        "p99_batch_ms": float(np.percentile(arr, 99)),
        "per_img_ms": mean_ms / batch_size,
        "throughput_img_s": (batch_size * 1000.0) / mean_ms,
    }


def make_ort_gpu_runner(sess: ort.InferenceSession, max_batch: int):
    """Create both E2E and pre-bound CUDA-IOBinding runners for ONNX Runtime GPU."""
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    in_buf = torch.empty((max_batch, 3, 224, 320), device="cuda", dtype=torch.float32)
    out_buf = torch.empty((max_batch, len(CLASSES)), device="cuda", dtype=torch.float32)
    iob_cache: dict[int, ort.IOBinding] = {}

    def run_e2e(x_np: np.ndarray) -> np.ndarray:
        return sess.run([out_name], {in_name: x_np})[0]

    def run_gpu(x_gpu: torch.Tensor) -> torch.Tensor:
        bs = int(x_gpu.shape[0])
        in_buf[:bs].copy_(x_gpu)
        if bs not in iob_cache:
            iob = sess.io_binding()
            iob.bind_input(in_name, "cuda", 0, np.float32, (bs, 3, 224, 320), in_buf.data_ptr())
            iob.bind_output(out_name, "cuda", 0, np.float32, (bs, len(CLASSES)), out_buf.data_ptr())
            iob_cache[bs] = iob
        sess.run_with_iobinding(iob_cache[bs])
        return out_buf[:bs]

    return run_e2e, run_gpu


def main() -> None:
    args = parse_args()
    assert torch.cuda.is_available(), "CUDA GPU is required for TensorRT benchmarking."
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name} | torch={torch.__version__} | ort={ort.__version__} | trt={trt.__version__}")

    ckpt_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    onnx_sha = hashlib.sha256(args.onnx.read_bytes()).hexdigest()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_model(ckpt["args"]["model"], num_classes=len(CLASSES), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval().cuda()

    sess = ort.InferenceSession(str(args.onnx), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert sess.get_providers()[0] == "CUDAExecutionProvider", f"CUDAExecutionProvider not active: {sess.get_providers()}"
    ort_e2e, ort_gpu = make_ort_gpu_runner(sess, args.max_batch)

    fp32_path = args.engine_dir / "fetal_planes_effb0_fp32.engine"
    fp16_path = args.engine_dir / "fetal_planes_effb0_fp16.engine"
    eng_fp32, build_fp32_s, size_fp32, mode_fp32 = build_trt_engine(args.onnx, fp32_path, False, args.max_batch, args.workspace_mb)
    eng_fp16, build_fp16_s, size_fp16, mode_fp16 = build_trt_engine(args.onnx, fp16_path, True, args.max_batch, args.workspace_mb)
    trt32 = TrtRunner(eng_fp32, args.max_batch)
    trt16 = TrtRunner(eng_fp16, args.max_batch)
    print(f"TRT FP32 ({mode_fp32}): {build_fp32_s:.2f}s ({size_fp32/1048576:.2f} MiB, I/O={trt32.in_dtype}/{trt32.out_dtype})")
    print(f"TRT FP16 ({mode_fp16}): {build_fp16_s:.2f}s ({size_fp16/1048576:.2f} MiB, I/O={trt16.in_dtype}/{trt16.out_dtype})")

    # Evaluate parity & metrics on VAL ONLY (1,845 images); never touch test here.
    val_ds = FetalPlanesDataset("val", train=False)
    loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    x_batches_np, y_true_list = [], []
    for xb, yb in loader:
        x_batches_np.append(np.ascontiguousarray(xb.numpy(), dtype=np.float32))
        y_true_list.extend(yb.tolist())
    y_true = np.asarray(y_true_list)

    def eval_backend(fn) -> np.ndarray:
        return np.vstack([fn(xb_np) for xb_np in x_batches_np])

    with torch.no_grad():
        pt_logits = eval_backend(lambda x: model(torch.from_numpy(x).cuda()).cpu().numpy())
    ort_logits = eval_backend(ort_e2e)
    trt32_logits = eval_backend(trt32.run_e2e)
    trt16_logits = eval_backend(trt16.run_e2e)

    pt_probs, pt_pred = softmax_np(pt_logits), pt_logits.argmax(axis=1)
    parity_rows = []
    for label, logits in [("PyTorch FP32 (GPU)", pt_logits), ("ONNX Runtime GPU", ort_logits), ("TensorRT FP32", trt32_logits), ("TensorRT FP16", trt16_logits)]:
        probs, pred = softmax_np(logits), logits.argmax(axis=1)
        parity_rows.append({
            "backend": label,
            "val_macro_f1": float(f1_score(y_true, pred, average="macro")),
            "val_balanced_acc": float(balanced_accuracy_score(y_true, pred)),
            "val_accuracy": float(accuracy_score(y_true, pred)),
            "max_abs_logit_diff_vs_pt": float(np.max(np.abs(logits - pt_logits))),
            "mean_abs_logit_diff_vs_pt": float(np.mean(np.abs(logits - pt_logits))),
            "max_abs_prob_diff_vs_pt": float(np.max(np.abs(probs - pt_probs))),
            "class_disagreements_vs_pt": int(np.sum(pred != pt_pred)),
        })

    x1_np = np.ascontiguousarray(x_batches_np[0][:1], dtype=np.float32)
    x32_np = np.ascontiguousarray(x_batches_np[0], dtype=np.float32)
    x1_gpu = torch.from_numpy(x1_np).cuda()
    x32_gpu = torch.from_numpy(x32_np).cuda()

    with torch.no_grad():
        backends_bench = [
            ("PyTorch FP32 (GPU)", lambda: model(torch.from_numpy(x1_np).cuda()).cpu().numpy(), lambda: model(torch.from_numpy(x32_np).cuda()).cpu().numpy(), lambda: model(x1_gpu), lambda: model(x32_gpu)),
            ("ONNX Runtime GPU", lambda: ort_e2e(x1_np), lambda: ort_e2e(x32_np), lambda: ort_gpu(x1_gpu), lambda: ort_gpu(x32_gpu)),
            ("TensorRT FP32", lambda: trt32.run_e2e(x1_np), lambda: trt32.run_e2e(x32_np), lambda: trt32.run_gpu(x1_gpu), lambda: trt32.run_gpu(x32_gpu)),
            ("TensorRT FP16", lambda: trt16.run_e2e(x1_np), lambda: trt16.run_e2e(x32_np), lambda: trt16.run_gpu(x1_gpu), lambda: trt16.run_gpu(x32_gpu)),
        ]
        latency_rows = []
        for name, e2e1, e2e32, g1, g32 in backends_bench:
            b1_e2e = bench_latency(e2e1, args.warmup_b1, args.iters_b1, 1)
            b32_e2e = bench_latency(e2e32, args.warmup_b32, args.iters_b32, 32)
            b1_gpu = bench_latency(g1, args.warmup_b1, args.iters_b1, 1)
            b32_gpu = bench_latency(g32, args.warmup_b32, args.iters_b32, 32)
            latency_rows.append({
                "backend": name,
                "e2e_b1_mean_ms": b1_e2e["mean_batch_ms"],
                "e2e_b1_p50_ms": b1_e2e["median_batch_ms"],
                "e2e_b1_p95_ms": b1_e2e["p95_batch_ms"],
                "e2e_b1_fps": b1_e2e["throughput_img_s"],
                "e2e_b32_img_s": b32_e2e["throughput_img_s"],
                "e2e_b32_ms_per_img": b32_e2e["per_img_ms"],
                "gpu_b1_mean_ms": b1_gpu["mean_batch_ms"],
                "gpu_b1_p50_ms": b1_gpu["median_batch_ms"],
                "gpu_b1_fps": b1_gpu["throughput_img_s"],
                "gpu_b32_img_s": b32_gpu["throughput_img_s"],
            })

    git_sha, git_dirty = get_git_info()
    payload = {
        "git_commit": git_sha,
        "git_dirty": git_dirty,
        "gpu_name": gpu_name,
        "versions": {"torch": torch.__version__, "onnxruntime": ort.__version__, "tensorrt": trt.__version__},
        "checkpoint_sha256": ckpt_sha,
        "onnx_sha256": onnx_sha,
        "engines": {
            "fp32": {"build_seconds": build_fp32_s, "size_bytes": size_fp32, "mode": mode_fp32},
            "fp16": {"build_seconds": build_fp16_s, "size_bytes": size_fp16, "mode": mode_fp16},
        },
        "val_parity": parity_rows,
        "latency": latency_rows,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "trt_gpu_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        f"GPU: `{gpu_name}` | `torch={torch.__version__}` | `onnxruntime-gpu={ort.__version__}` | `tensorrt={trt.__version__}`",
        "",
        "### Validation Parity (`val`, n=1845)",
        "| Backend | val macro-F1 | val bal_acc | Max Logit Diff | Mean Logit Diff | Disagreements |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in parity_rows:
        md.append(f"| {r['backend']} | {r['val_macro_f1']:.6f} | {r['val_balanced_acc']:.6f} | {r['max_abs_logit_diff_vs_pt']:.3e} | {r['mean_abs_logit_diff_vs_pt']:.3e} | {r['class_disagreements_vs_pt']} |")
    md += [
        "",
        "### Latency & Throughput (`batch=1` E2E / GPU-only and `batch=32` throughput)",
        "| Backend | E2E b=1 mean (ms) | E2E b=1 p95 (ms) | E2E b=1 FPS | E2E b=32 img/s | GPU-only b=1 mean (ms) | GPU-only b=32 img/s |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in latency_rows:
        md.append(f"| {r['backend']} | {r['e2e_b1_mean_ms']:.3f} | {r['e2e_b1_p95_ms']:.3f} | {r['e2e_b1_fps']:.1f} | {r['e2e_b32_img_s']:.1f} | {r['gpu_b1_mean_ms']:.3f} | {r['gpu_b32_img_s']:.1f} |")

    md_text = "\n".join(md) + "\n"
    (args.out_dir / "trt_gpu_benchmark.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text)


if __name__ == "__main__":
    main()
