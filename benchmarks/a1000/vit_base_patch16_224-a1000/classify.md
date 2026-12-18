# ViT · `vit_base_patch16_224-a1000`

Image classification · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `vit_base_patch16_224`

## Test environment

| Item | Value |
|---|---|
| Board | Kalos · NX-3 (A1000) |
| System | BST OS `2.1.0_20261117-001338_371859`, kernel `5.10.59+2.0.0-rt52` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.1.5`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **101.277 ms** (rounds: 101.277, 101.366, 101.276 ms, 8 inferences per round) |
| Equivalent rate | **9.87 FPS** |
| Probe latency | 101.314 ms |
| NPU memory | 222.1 MiB (weights 115.6 MiB, internal 106.3 MiB, I/O 0.2 MiB) |
| Stability | 50 inferences in 5.08 s, 0 failures |
| Model UID | `0x9a90ba83` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

### Previously reported accuracy

| Metric | Value |
|---|---|
| Accuracy (whole model, INT8) | Top-1 / Top-5 (%) 82.0 / 94.0 on ImageNet-1k val (100 images) |
| FP32 reference (ONNX Runtime, same images) | Top-1 / Top-5 (%) 82.0 / 94.0 |

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `image` | 1x3x224x224 | UINT8 | RGB888P | WHD |
| outputs | 1 tensor | | | |

## Package

Directory `model/a1000/vit_base_patch16_224-a1000/`, compiled from [`conversion/configs/a1000/vit_base_patch16_224-a1000/classify.yaml`](../../../conversion/configs/a1000/vit_base_patch16_224-a1000/classify.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `vit.ModelGraph.bin` | 2,036 | `2d9b2d14b2fed19e4507eaedbdfab58bd639ae1810250abde99a1144da97138f` |
| `vit.ModelGraph.bin.txt` | 36,007 | `ac474f07169856a34c57558e68c8139aa7cd299698a50ed2a471962eb0ad1a8a` |
| `vit.meta` | 1,546 | `e3ae45a3532d2d4bfc0a09b879af202f18e652a8195d8aa2a4f03875877f7f95` |
| `vit.sdag.bin` | 423,168 | `4aa0195dffe5619b36f4794a3895fcb854d18c991f468b567d59b5546f01588d` |
| `weights.bin` | 121,204,544 | `f7983cd585104cb44b6befa211ea5834d9217cf2d45d775ff517e193d0b78d3f` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 vit_base_patch16_224
sh tools/benchmark.sh vit_base_patch16_224 --chip a1000
```
