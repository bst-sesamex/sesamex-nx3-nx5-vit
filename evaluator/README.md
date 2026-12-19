English | [简体中文](./README_cn.md)

# ViT evaluation

This document describes how the performance and accuracy figures of this repository are produced.

## Prerequisites

- Board: NX-3000-D008-M or NX-5000-D016-M with libbsnnrt 0.13.0 and PyBSNN.
- Model packages under `model/<chip>/` checked with `sh tools/verify.sh --chip <chip>`.
- For accuracy: Python 3 with numpy and opencv-python on the board; onnxruntime (FP32 reference) on a host PC.

## NPU inference benchmark

2026-12-18 · libbsnnrt 0.13.0 · firmware master-v8.0.0 · automatic engine selection.

| Board | System | Kernel | bstnpu driver |
|---|---|---|---|
| NX-3000-D008-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D016-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. Equivalent FPS is 1000 divided by latency in milliseconds.

An independent two-call probe sets N to 50 below 15 ms, 20 from 15 to under 80 ms, 8 from 80 to under 300 ms, or 3 at 300 ms and above. Single-package rates use unrounded latency. Split estimates add the reported millisecond values. A separate stability test runs for at least five seconds and counts calls by completion status. Numbered links lead to the reports. Timing does not verify accuracy.

| Model | Packages | NX-3000-D008-M (ms / FPS) | NX-5000-D016-M (ms / FPS) |
|---|---:|---:|---:|
| `vit_base_patch16_224` | 1 | 101.277 / 9.87 ([1](../benchmarks/a1000/vit_base_patch16_224-a1000/classify.md)) | 68.955 / 14.50 ([1](../benchmarks/c1200/vit_base_patch16_224-c1200/classify.md)) |

### Reproduce on the board

Install g++ with C++17 support and the libbsnnrt and libbsrpc development files on the board. Start Bash at the repository root and select the target platform.

```bash
CHIP=c1200  # NX-5000-D016-M: c1200, NX-3000-D008-M: a1000
sh tools/bench/build.sh
sh tools/verify.sh --chip "$CHIP" vit_base_patch16_224
sh tools/benchmark.sh vit_base_patch16_224 --chip "$CHIP"
```

## Accuracy

| Model | Dataset | Metric | FP32 (ONNX Runtime) | NX-3000-D008-M (INT8) | NX-5000-D016-M (INT8) |
|-|-|-|-:|-:|-:|
| `vit_base_patch16_224` | ImageNet-1k val (100 images) | Top-1 / Top-5 (%) | 82.0 / 94.0 | 82.0 / 94.0 | 81.0 / 95.0 |

### Datasets

- ImageNet-1k: the 100 validation images listed in [imagenet_val100.txt](./imagenet_val100.txt) (file name and class index). Put them in one directory and keep the synset prefix of the file names.

Datasets are not included in this repository; obtain them from their official sources under their licenses.

### Usage

```bash
read -r -p "IMAGES directory: " IMAGES
python3 evaluator/eval_vit_cls_imagenet.py --backend pybsnn --model model/c1200/vit_base_patch16_224-c1200 --images "$IMAGES"
```

Run this FP32 example on the host from the repository root using the same data.

```bash
read -r -p "IMAGES directory: " IMAGES
python3 evaluator/eval_vit_cls_imagenet.py --backend onnx --model conversion/assets/vit_base_patch16_224/vit_base_patch16_224_augreg2_in21k_ft_in1k_opt.onnx --images "$IMAGES"
```

## Files

- [`eval_vit_cls_imagenet.py`](./eval_vit_cls_imagenet.py): ImageNet Top-1/Top-5 for ViT-B/16.
