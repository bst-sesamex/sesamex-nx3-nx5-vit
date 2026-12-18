# ViT · `vit_base_patch16_224-c1200`

Image classification · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `vit_base_patch16_224`

## Test environment

| Item | Value |
|---|---|
| Board | Aura · NX-5 (C1200) |
| System | BST OS `V2.1.1_20261210-224245_391612`, kernel `6.1.64-rt17` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.2.3`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **68.955 ms** (rounds: 68.948, 68.960, 68.955 ms, 20 inferences per round) |
| Equivalent rate | **14.50 FPS** |
| Probe latency | 69.030 ms |
| NPU memory | 209.9 MiB (weights 114.5 MiB, internal 95.2 MiB, I/O 0.2 MiB) |
| Stability | 73 inferences in 5.04 s, 0 failures |
| Model UID | `0x3d70dcbf` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

### Previously reported accuracy

| Metric | Value |
|---|---|
| Accuracy (whole model, INT8) | Top-1 / Top-5 (%) 81.0 / 95.0 on ImageNet-1k val (100 images) |
| FP32 reference (ONNX Runtime, same images) | Top-1 / Top-5 (%) 82.0 / 94.0 |

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `image` | 1x3x224x224 | UINT8 | RGB888P | WHD |
| outputs | 1 tensor | | | |

## Package

Directory `model/c1200/vit_base_patch16_224-c1200/`, compiled from [`conversion/configs/c1200/vit_base_patch16_224-c1200/classify.yaml`](../../../conversion/configs/c1200/vit_base_patch16_224-c1200/classify.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `vit.ModelGraph.bin` | 1,940 | `110baa57e1bae10eebe37a748a49cb4672529b4deb91926d3a6009f135af66d2` |
| `vit.ModelGraph.bin.txt` | 34,263 | `079b6dfcfaf665206128b7c2f89f4f9e8dded3b78d207184c66975745597a8b2` |
| `vit.meta` | 1,543 | `768ae19435717d5c70758a60a98aaa2528a0c96ac71f4caf10632789d3cbb15b` |
| `vit.sdag.bin` | 312,576 | `5cab08733cc9a79f8255644ea4afc9d43f3c21ea59e29bb10b6c47a4c91a53ab` |
| `weights.bin` | 120,096,896 | `39c11f1d4246e92ede27c31553a432268a793c976ff769a8b5708f8fbfd0c9a4` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 vit_base_patch16_224
sh tools/benchmark.sh vit_base_patch16_224 --chip c1200
```
