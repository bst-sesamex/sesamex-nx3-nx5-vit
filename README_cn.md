[English](./README.md) | 简体中文

# ViT

适用平台为 **NX-3000-D008-M** 和 **NX-5000-D016-M**。

ViT-B/16 ImageNet-1k 图像分类（`vit_base_patch16_224.augreg2_in21k_ft_in1k`）。模型由 BSTNNX 8.3.1 为这两个平台编译。本仓库提供编译后的模型包、Python 与 C++ 示例、转换配置和测试报告。

## 概述

- **任务**：图像分类
- **论文**：https://arxiv.org/abs/2010.11929 / https://arxiv.org/abs/2106.10270
- **上游实现**：[timm](https://github.com/huggingface/pytorch-image-models)
- **工具链**：BSTNNX 8.3.1 (`8.3.1-de1720ad`)
- **板端运行时**：libbsnnrt 0.13.0
训练代码不包含在本仓库中。

### 部署说明

- 输入：224x224，预处理见 `runtime/python/vit_cls.py`。
- 输出：1000 维 logits，softmax 与 Top-K 在 CPU 上计算。
- 编译前用 `conversion/optimize_vit_onnx.py` 将导出的 ONNX 改写为适合 NPU 的结构。

### 上游预训练权重下载

- 官方 `timm` ViT-Base 预训练权重（`vit_base_patch16_224`）：https://huggingface.co/timm/vit_base_patch16_224.augreg2_in21k_ft_in1k （仓库：https://github.com/huggingface/pytorch-image-models ）

## 支持的模型

| 模型 | 任务 | 输入 | 段数 | NX-3000-D008-M (FPS) | NX-5000-D016-M (FPS) |
|-|-|-|-:|-:|-:|
| `vit_base_patch16_224` | 图像分类 | 1x3x224x224 | 1 | [9.87](benchmarks/a1000/vit_base_patch16_224-a1000/classify.md) | [14.50](benchmarks/c1200/vit_base_patch16_224-c1200/classify.md) |

每个模型包使用随机输入，batch 为 1。首次预热后，在板端用单调时钟仅测量 `bsnn_run` 和 `bsnn_wait`，不计输入复制、显式内存同步及 CPU 前后处理。每轮执行 N 次并计算平均时延，取 3 轮平均时延的中位数。折算 FPS 为 1000 除以时延（毫秒）。单包速率采用工具未舍入的时延换算，分段合计采用报告中各段的毫秒值。稳定性测试独立计数。 [测试方法](./evaluator/README_cn.md)

## 精度

| 模型 | 评测集 | 指标 | FP32（ONNX Runtime） | NX-3000-D008-M (INT8) | NX-5000-D016-M (INT8) |
|-|-|-|-:|-:|-:|
| `vit_base_patch16_224` | ImageNet-1k val（100 张） | Top-1 / Top-5 (%) | 82.0 / 94.0 | 82.0 / 94.0 | 81.0 / 95.0 |

INT8 结果为板端实测；FP32 参考为浮点 ONNX 模型在 ONNX Runtime 上对同一批图像的结果。评测集为子集时，数据用于比较 INT8 与 FP32，不能与上游发布的全量结果直接比较。图像列表与命令见 [evaluator/README_cn.md](./evaluator/README_cn.md)。

## 模型包

| 平台 | 模型 | 包目录（按执行顺序） | 大小 | 编译配置 | 测试报告 |
|-|-|-|-:|-|-|
| NX-3000-D008-M | `vit_base_patch16_224` | `vit_base_patch16_224-a1000` | 116.0 MiB | [1](conversion/configs/a1000/vit_base_patch16_224-a1000/classify.yaml) | [1](benchmarks/a1000/vit_base_patch16_224-a1000/classify.md) |
| NX-5000-D016-M | `vit_base_patch16_224` | `vit_base_patch16_224-c1200` | 114.9 MiB | [1](conversion/configs/c1200/vit_base_patch16_224-c1200/classify.yaml) | [1](benchmarks/c1200/vit_base_patch16_224-c1200/classify.md) |

模型包在本仓库 `model/<芯片>/<包目录>/` 下，克隆后可直接在板端使用。执行 `sh tools/verify.sh --chip <芯片> <模型>` 按 `manifest.yaml` 校验每个文件的 SHA256。

## 目录结构

```text
.
├── README.md / README_cn.md
├── LICENSE                                # MIT 许可
├── manifest.yaml                          # 模型索引与逐文件 SHA256
├── model/<chip>/<package>/                # 编译后的模型包
├── conversion/                            # 导出脚本与编译配置
├── benchmarks/<chip>/<package>/<task>.md  # 逐包测试报告
├── runtime/{common,cpp,python}/           # Python 与 C++ 示例、公共头文件
├── evaluator/                             # 性能与精度评测说明
├── test_data/                             # 示例输入与参考输出
├── tools/                                 # zoo.py、校验 / 运行 / 测速脚本、bsnn_bench
```

## 快速开始

板端需要：libbsnnrt 0.13.0 与 PyBSNN，Python 3 及 numpy、opencv-python、PyYAML，C++ 示例需要 g++ / CMake。

在板端执行 `python3 -c "import pybsnn"` 检查依赖。若未安装，请从目标板系统镜像配套的 SDK 发布包获取匹配 Python ABI 和 libbsnnrt 的 wheel，复制到板端后执行以下命令。仓库不含 wheel。

```bash
read -r -p "PyBSNN wheel path: " PYBSNN_WHEEL
sh tools/install_pybsnn.sh "$PYBSNN_WHEEL"
```

```bash
# 板端，在仓库根目录执行（在 NX-3000-D008-M 平台上使用 --chip a1000）
python3 tools/zoo.py list
sh tools/verify.sh --chip c1200 vit_base_patch16_224
sh tools/run.sh vit_base_patch16_224 --chip c1200
sh tools/benchmark.sh vit_base_patch16_224 --chip c1200

# Python 示例（PyBSNN）
(cd runtime/python && python3 pybsnn_demo.py)

# C++ 示例（板端原生编译）
sh tools/build.sh
(cd runtime/cpp && bash run_demo.sh)
```

自行转换与编译模型见 [conversion/README_cn.md](./conversion/README_cn.md)。

## 许可

本仓库的代码与文档采用 MIT 许可，见 [LICENSE](./LICENSE)。

模型源自下列第三方项目与数据集，使用、再分发编译后的模型时须同时遵守其许可：

| 组件 | 来源 | 许可 |
|-|-|-|
| 模型代码与权重 | [huggingface/pytorch-image-models (timm)](https://github.com/huggingface/pytorch-image-models) | Apache-2.0 |
| 训练数据 | [ImageNet-21k / ImageNet-1k (non-commercial research use)](https://image-net.org/download) | Non-commercial research |
