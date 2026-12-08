GPU: `Tesla T4` | `torch=2.11.0+cu130` | `onnxruntime-gpu=1.32.0` | `tensorrt=11.5.0.63`

### Validation Parity (`val`, n=1845)
| Backend | val macro-F1 | val bal_acc | Max Logit Diff | Mean Logit Diff | Disagreements |
| --- | --- | --- | --- | --- | --- |
| PyTorch FP32 (GPU) | 0.950926 | 0.961751 | 0.000e+00 | 0.000e+00 | 0 |
| ONNX Runtime GPU | 0.950926 | 0.961751 | 5.054e-05 | 4.524e-06 | 0 |
| TensorRT FP32 | 0.950926 | 0.961751 | 5.341e-05 | 4.524e-06 | 0 |
| TensorRT FP16 | 0.950926 | 0.961751 | 2.222e-01 | 1.382e-02 | 0 |

### Latency & Throughput (`batch=1` E2E / GPU-only and `batch=32` throughput)
| Backend | E2E b=1 mean (ms) | E2E b=1 p95 (ms) | E2E b=1 FPS | E2E b=32 img/s | GPU-only b=1 mean (ms) | GPU-only b=32 img/s |
| --- | --- | --- | --- | --- | --- | --- |
| PyTorch FP32 (GPU) | 9.086 | 9.895 | 110.1 | 523.8 | 8.859 | 546.6 |
| ONNX Runtime GPU | 2.352 | 2.500 | 425.1 | 531.3 | 2.260 | 554.8 |
| TensorRT FP32 | 3.283 | 3.352 | 304.6 | 744.5 | 2.957 | 825.2 |
| TensorRT FP16 | 1.706 | 1.782 | 586.1 | 1628.8 | 1.348 | 2086.5 |
