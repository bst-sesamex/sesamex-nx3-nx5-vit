English | [简体中文](./README_cn.md)

# ViT

Target platforms are NX-3 (Kalos board, A1000 chip) and NX-5 (Aura board, C1200 chip).

ImageNet-1k image classification with ViT-B/16 (`vit_base_patch16_224.augreg2_in21k_ft_in1k`). The models are compiled with BSTNNX 8.3.1 for Black Sesame NX-3 (A1000) and NX-5 (C1200); this repository provides the compiled packages, Python and C++ samples, conversion configs and test reports.

## Overview

- **Task**: Image classification
- **Paper**: https://arxiv.org/abs/2010.11929 / https://arxiv.org/abs/2106.10270
- **Upstream**: [timm](https://github.com/huggingface/pytorch-image-models)
- **Toolchain**: BSTNNX 8.3.1 (`8.3.1-de1720ad`)
- **Board runtime**: libbsnnrt 0.13.0
Training code is not part of this repository.

### Deployment notes

- Input: 224x224, preprocessing as in `runtime/python/vit_cls.py`.
- Output: 1000 logits; softmax and Top-K run on the CPU.
- `conversion/optimize_vit_onnx.py` rewrites the exported ONNX for the NPU before compilation.

### Upstream pretrained weights

- Official `timm` ViT-Base weights (`vit_base_patch16_224`): https://huggingface.co/timm/vit_base_patch16_224.augreg2_in21k_ft_in1k (source: https://github.com/huggingface/pytorch-image-models)

## Supported models

| Model | Task | Input | Parts | NX-3 (A1000) equivalent FPS | NX-5 (C1200) equivalent FPS |
|-|-|-|-:|-:|-:|
| `vit_base_patch16_224` | Image classification | 1x3x224x224 | 1 | [9.87](benchmarks/a1000/vit_base_patch16_224-a1000/classify.md) | [14.50](benchmarks/c1200/vit_base_patch16_224-c1200/classify.md) |

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. Equivalent FPS is 1000 divided by latency in milliseconds. Single-package rates use the unrounded latency. Split-model sums use the displayed millisecond values. Stability is measured separately. [Method](./evaluator/README.md)

## Accuracy

| Model | Dataset | Metric | FP32 (ONNX Runtime) | NX-3 (A1000) INT8 | NX-5 (C1200) INT8 |
|-|-|-|-:|-:|-:|
| `vit_base_patch16_224` | ImageNet-1k val (100 images) | Top-1 / Top-5 (%) | 82.0 / 94.0 | 82.0 / 94.0 | 81.0 / 95.0 |

INT8 results are measured on the boards; the FP32 reference runs the float ONNX model in ONNX Runtime on the same images. Where the dataset column names a subset, the figures compare INT8 with FP32 and are not comparable with full-set results published upstream. Image lists and commands are in [evaluator/README.md](./evaluator/README.md).

## Model packages

| Chip | Model | Package directories (execution order) | Size | Config | Report |
|-|-|-|-:|-|-|
| A1000 | `vit_base_patch16_224` | `vit_base_patch16_224-a1000` | 116.0 MiB | [1](conversion/configs/a1000/vit_base_patch16_224-a1000/classify.yaml) | [1](benchmarks/a1000/vit_base_patch16_224-a1000/classify.md) |
| C1200 | `vit_base_patch16_224` | `vit_base_patch16_224-c1200` | 114.9 MiB | [1](conversion/configs/c1200/vit_base_patch16_224-c1200/classify.yaml) | [1](benchmarks/c1200/vit_base_patch16_224-c1200/classify.md) |

The model packages are stored in this repository under `model/<chip>/<package>/` and can be used on the board right after cloning. Run `sh tools/verify.sh --chip <chip> <model>` to check every file against the SHA256 in `manifest.yaml`.

## Layout

```text
.
├── README.md / README_cn.md
├── LICENSE                                # MIT
├── manifest.yaml                          # model index and per-file SHA256
├── model/<chip>/<package>/                # compiled model packages
├── conversion/                            # export scripts and compile configs
├── benchmarks/<chip>/<package>/<task>.md  # per-package test report
├── runtime/{common,cpp,python}/           # Python and C++ samples, shared headers
├── evaluator/                             # benchmark and accuracy instructions
├── test_data/                             # sample inputs and reference outputs
├── tools/                                 # zoo.py, verify / run / benchmark scripts, bsnn_bench
```

## Quick start

Requirements on the board: libbsnnrt 0.13.0 with PyBSNN, Python 3 with numpy, opencv-python and PyYAML, and g++ / CMake for the C++ sample.

Check the board installation with `python3 -c "import pybsnn"`. To install PyBSNN, obtain a wheel matching the board image, Python ABI and libbsnnrt from the corresponding SDK release. Copy it to the board. The repository does not include a wheel.

```bash
read -r -p "PyBSNN wheel path: " PYBSNN_WHEEL
sh tools/install_pybsnn.sh "$PYBSNN_WHEEL"
```

```bash
# On the board, from the repository root (use --chip a1000 on NX-3)
python3 tools/zoo.py list
sh tools/verify.sh --chip c1200 vit_base_patch16_224
sh tools/run.sh vit_base_patch16_224 --chip c1200
sh tools/benchmark.sh vit_base_patch16_224 --chip c1200

# Python sample (PyBSNN)
(cd runtime/python && python3 pybsnn_demo.py)

# C++ sample (native build on the board)
sh tools/build.sh
(cd runtime/cpp && bash run_demo.sh)
```

To compile the models yourself, see [conversion/README.md](./conversion/README.md).

## License

The code and documentation in this repository are licensed under the MIT License, see [LICENSE](./LICENSE).

The models are derived from the third-party projects and datasets below. Use and redistribution of the compiled models must also follow their licenses:

| Component | Source | License |
|-|-|-|
| Model code and weights | [huggingface/pytorch-image-models (timm)](https://github.com/huggingface/pytorch-image-models) | Apache-2.0 |
| Training data | [ImageNet-21k / ImageNet-1k (non-commercial research use)](https://image-net.org/download) | Non-commercial research |
