[English](./README.md) | 简体中文

# ViT 模型转换

`model/` 下的模型包由 `configs/` 中的配置经 BSTNNX 8.3.1 工具链（`bstnnx_run`，编译器版本 `8.3.1-de1720ad`）编译得到。训练代码不包含在本仓库中。

## 上游预训练权重下载

- 官方 `timm` ViT-Base 预训练权重（`vit_base_patch16_224`）：https://huggingface.co/timm/vit_base_patch16_224.augreg2_in21k_ft_in1k （仓库：https://github.com/huggingface/pytorch-image-models ）

## 步骤

1. **浮点模型**：每个发布模型包所用的浮点 ONNX 都在 `assets/` 下，配置中的 `model_path` 指向它。需要时可用下列脚本从上游权重重新导出。
2. **校准数据**：校准数据不随仓库提供，请自行准备，放到配置中 `input_data_set_path` 指定的目录（见下表“校准输入”列）：`image_folder_data_reader` 用图像，`npy_folder_data_reader` 用 `.npy` 文件。标为“随机”的配置使用 `random_data_reader`，不需要数据。分段模型的后续段，校准数据是前一段对同一批输入的量化输出。
3. **编译**　在已安装 BSTNNX 8.3.1 的主机环境中，从仓库根目录执行以下命令。

```bash
cd conversion
bstnnx_run --config configs/a1000/vit_base_patch16_224-a1000/classify.yaml
bstnnx_run --config configs/c1200/vit_base_patch16_224-c1200/classify.yaml
```

4. **验证产物**　将新生成的模型包保存在独立目录中验证，保留发布包及原始校验值。维护者发布新版本时再一起更新模型、配置、校验清单和测试报告。

脚本与配置中的路径均相对于 `conversion/`；导出脚本默认上游代码、权重与中间文件位于 `./work/`，请按实际环境调整。

## 脚本

- [`calibration_list.txt`](./calibration_list.txt)
- [`export_onnx_vit.py`](./export_onnx_vit.py)：ViT ONNX export script。
- [`optimize_vit_onnx.py`](./optimize_vit_onnx.py)：Rewrite a ViT 16x16/stride-16 patch embedding as two exact 4x4 convolutions。

## 编译配置

| 平台 | 包目录 | 配置 | 浮点模型（`model_path`） | 随附 | 校准输入 |
|-|-|-|-|-|-|
| NX-3000-D008-M | `vit_base_patch16_224-a1000` | [configs/a1000/vit_base_patch16_224-a1000/classify.yaml](configs/a1000/vit_base_patch16_224-a1000/classify.yaml) | `./assets/vit_base_patch16_224/vit_base_patch16_224_augreg2_in21k_ft_in1k_opt.onnx` | 是 | 图像 `./calibration_images/vit_base_patch16_224` |
| NX-5000-D016-M | `vit_base_patch16_224-c1200` | [configs/c1200/vit_base_patch16_224-c1200/classify.yaml](configs/c1200/vit_base_patch16_224-c1200/classify.yaml) | `./assets/vit_base_patch16_224/vit_base_patch16_224_augreg2_in21k_ft_in1k_opt.onnx` | 是 | 图像 `./calibration_images/vit_base_patch16_224` |

## 输入格式

各配置中的 `Quant.inputs[].image_process_config` 定义了编译后模型在 NPU 上执行的颜色转换、均值与缩放。运行时按包内 `.meta` 描述送入原始的平面 uint8 图像，不能重复这些步骤。
