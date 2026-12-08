"""Export the final PyTorch classifier checkpoint to a self-contained ONNX file."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import onnx
import torch

from src.data.dataset import CLASSES, IMAGENET_MEAN, IMAGENET_STD
from src.models.factory import build_model


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for ONNX export."""
    p = argparse.ArgumentParser(description="Export trained fetal ultrasound classifier to ONNX.")
    p.add_argument("--checkpoint", type=Path, default=Path("models/effb0_cw_s42/best.pt"))
    p.add_argument("--out", type=Path, default=Path("models/fetal_planes_effb0.onnx"))
    p.add_argument("--opset", type=int, default=17)
    return p.parse_args()


def format_shape(tensor_type: onnx.TypeProto.Tensor) -> list[int | str]:
    """Extract human-readable dimension list from an ONNX tensor ValueInfoProto."""
    dims: list[int | str] = []
    for d in tensor_type.shape.dim:
        dims.append(d.dim_param if d.dim_param else int(d.dim_value))
    return dims


def main() -> None:
    args = parse_args()
    ckpt_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    run_args = ckpt["args"]
    model = build_model(run_args["model"], num_classes=len(CLASSES), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Keep preprocessing OUTSIDE the ONNX graph so PIL bicubic/TorchVision resize+antialias
    # behavior stays exact across runtimes, TensorRT gets a fixed [N,3,224,320] float tensor,
    # and the engine can run pure conv/linear math without custom resize ops.
    dummy = torch.randn(1, 3, 224, 320, dtype=torch.float32)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sidecar = Path(f"{args.out}.data")
    if sidecar.exists():
        sidecar.unlink()

    export_kwargs = dict(
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=args.opset,
        do_constant_folding=True,
    )
    exporter_used = "torch.onnx.export(dynamo=False)"
    try:
        torch.onnx.export(model, dummy, str(args.out), dynamo=False, **export_kwargs)
    except TypeError as exc:
        print(f"dynamo=False rejected ({exc}); falling back to default exporter.")
        exporter_used = "torch.onnx.export(default)"
        torch.onnx.export(model, dummy, str(args.out), **export_kwargs)

    # Reload with any external weights, strip external data if emitted, attach metadata, and save as one file.
    onnx_model = onnx.load(str(args.out), load_external_data=True)
    if sidecar.exists():
        sidecar.unlink()
    meta = {
        "classes": json.dumps(CLASSES),
        "mean": json.dumps(list(IMAGENET_MEAN)),
        "std": json.dumps(list(IMAGENET_STD)),
        "input_size": "224x320",
        "run_name": str(run_args.get("run_name", args.checkpoint.parent.name)),
        "checkpoint_sha256": ckpt_sha,
        "preprocessing": "grayscale -> PIL bicubic resize to 240x336 -> bilinear resize to 224x320 -> /255 -> repeat to 3 channels -> ImageNet normalize",
    }
    del onnx_model.metadata_props[:]
    for k, v in meta.items():
        p = onnx_model.metadata_props.add()
        p.key = k
        p.value = v

    onnx.save_model(onnx_model, str(args.out), save_as_external_data=False)
    onnx.checker.check_model(str(args.out))
    assert not sidecar.exists(), f"Unexpected external data file created: {sidecar}"

    verified_model = onnx.load(str(args.out), load_external_data=False)
    opsets = [f"{imp.domain or 'ai.onnx'}:{imp.version}" for imp in verified_model.opset_import]
    inputs_info = [(vi.name, onnx.TensorProto.DataType.Name(vi.type.tensor_type.elem_type), format_shape(vi.type.tensor_type)) for vi in verified_model.graph.input]
    outputs_info = [(vo.name, onnx.TensorProto.DataType.Name(vo.type.tensor_type.elem_type), format_shape(vo.type.tensor_type)) for vo in verified_model.graph.output]
    out_bytes = args.out.read_bytes()
    out_sha = hashlib.sha256(out_bytes).hexdigest()

    print(f"Exporter used: {exporter_used}")
    print(f"Opset imports: {opsets}")
    print(f"Graph inputs:  {inputs_info}")
    print(f"Graph outputs: {outputs_info}")
    print(f"Metadata keys: {[(p.key, p.value) for p in verified_model.metadata_props]}")
    print(f"Single file:   {args.out} ({len(out_bytes)} bytes / {len(out_bytes) / 1048576:.2f} MiB), sidecar_exists={sidecar.exists()}")
    print(f"ONNX sha256:   {out_sha}")


if __name__ == "__main__":
    main()
