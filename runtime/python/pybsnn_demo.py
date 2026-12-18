# Copyright (c) 2026, Black Sesame Technologies Inc.
#
# SPDX-License-Identifier: MIT
"""ViT-B/16 ImageNet-1k classification demo (PyBSNN, on board)."""
import glob
import os
import sys
import time

import cv2
import numpy as np
from pybsnn import BSNNLite

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(BASE_DIR, "../.."))
sys.path.insert(0, os.path.join(REPO_ROOT, "runtime/common"))
sys.path.insert(0, BASE_DIR)

from pybsnn_paths import get_platform, resolve_model_dir, resolve_prebuild_asset  # noqa: E402
import vit_cls  # noqa: E402

VARIANT = "vit_base_patch16_224"
CLASSES_TXT = os.path.join(REPO_ROOT, "runtime/common/imagenet_classes.txt")


def main() -> int:
    model_dir = resolve_model_dir(BASE_DIR, VARIANT)
    if not glob.glob(os.path.join(model_dir, "*.meta")):
        print(f"Error: no ViT model package for platform '{get_platform()}' ({model_dir}); "
              "this release ships an A1000 package only.")
        return 1
    image_path = sys.argv[1] if len(sys.argv) > 1 else resolve_prebuild_asset(BASE_DIR, "bus.jpg")
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        print(f"Error: could not read image {image_path}")
        return 1
    _, names = vit_cls.load_classes(CLASSES_TXT)

    print("Running ViT-B/16 Classification Demo...")
    model = BSNNLite(model_dir)
    x = vit_cls.preprocess(img)
    model.inference([x])  # warmup
    t0 = time.perf_counter()
    outputs = model.inference([x])  # float32 logits (already dequantized), shape (1, 1, 1000)
    infer_ms = (time.perf_counter() - t0) * 1000
    print(f"-> bsnn model inference time : {infer_ms:.3f} ms")

    preds = vit_cls.top_k(np.asarray(outputs[0]), 5)
    print("Top-5 Predictions:")
    for i, (cls, p) in enumerate(preds, 1):
        print(f"  {i}: [{cls:3d}] {names[cls]} ({p:.4f})")

    cv2.imwrite("pybsnn_result.jpg", vit_cls.draw_result(img, names[preds[0][0]], preds[0][1]))
    print("Saved result to pybsnn_result.jpg")
    print("Test Passed: Predictions generated successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
