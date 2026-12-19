English | [简体中文](./README_cn.md)

# ViT model conversion

The packages under `model/` are compiled from the configs in `configs/` with the BSTNNX 8.3.1 toolchain (`bstnnx_run`, compiler version `8.3.1-de1720ad`). Training code is not part of this repository.

## Upstream pretrained weights

- Official `timm` ViT-Base weights (`vit_base_patch16_224`): https://huggingface.co/timm/vit_base_patch16_224.augreg2_in21k_ft_in1k (source: https://github.com/huggingface/pytorch-image-models)

## Steps

1. **Float model.** The float ONNX used for every released package is included under `assets/` and referenced by `model_path` in its config. The scripts below export it again from the upstream checkpoint if needed.
2. **Calibration data.** Calibration data is not included. Place the calibration data in the directory specified by `input_data_set_path` (column *Calibration input* below): images for `image_folder_data_reader`, `.npy` files for `npy_folder_data_reader`. Configs marked *random* use `random_data_reader` and need no data. For split models, the calibration data of a later part is the quantized output of the previous part on the same inputs.
3. **Compile**　Run the following commands from the repository root on a host with BSTNNX 8.3.1.

```bash
cd conversion
bstnnx_run --config configs/a1000/vit_base_patch16_224-a1000/classify.yaml
bstnnx_run --config configs/c1200/vit_base_patch16_224-c1200/classify.yaml
```

4. **Verify the output**　Test the new package in a separate directory. Keep the distributed files and checksums intact. When publishing a new version, update the packages, configs, checksum records and test reports together.

Paths in the scripts and configs are relative to `conversion/`; the export scripts expect the upstream code, checkpoints and intermediate files under `./work/`. Adjust them to your environment.

## Scripts

- [`calibration_list.txt`](./calibration_list.txt)
- [`export_onnx_vit.py`](./export_onnx_vit.py): ViT ONNX export script.
- [`optimize_vit_onnx.py`](./optimize_vit_onnx.py): Rewrite a ViT 16x16/stride-16 patch embedding as two exact 4x4 convolutions.

## Configs

| Platform | Package | Config | Float model (`model_path`) | Shipped | Calibration input |
|-|-|-|-|-|-|
| NX-3000-D008-M | `vit_base_patch16_224-a1000` | [configs/a1000/vit_base_patch16_224-a1000/classify.yaml](configs/a1000/vit_base_patch16_224-a1000/classify.yaml) | `./assets/vit_base_patch16_224/vit_base_patch16_224_augreg2_in21k_ft_in1k_opt.onnx` | yes | images `./calibration_images/vit_base_patch16_224` |
| NX-5000-D016-M | `vit_base_patch16_224-c1200` | [configs/c1200/vit_base_patch16_224-c1200/classify.yaml](configs/c1200/vit_base_patch16_224-c1200/classify.yaml) | `./assets/vit_base_patch16_224/vit_base_patch16_224_augreg2_in21k_ft_in1k_opt.onnx` | yes | images `./calibration_images/vit_base_patch16_224` |

## Input format

`Quant.inputs[].image_process_config` in each config defines the color conversion, mean and scale that the compiled model applies on the NPU. The runtimes feed the raw planar uint8 image described by the package `.meta`; they must not repeat these steps.
