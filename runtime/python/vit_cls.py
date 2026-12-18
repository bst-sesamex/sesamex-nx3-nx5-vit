# Copyright (c) 2026, Black Sesame Technologies Inc.
#
# SPDX-License-Identifier: MIT
"""ViT-B/16 ImageNet-1k pre/post-processing shared by the demo and the evaluator.

Matches runtime/cpp/src/vit_process.cpp pixel for pixel:
OpenCV BGR -> short edge 248 (INTER_LINEAR) -> center crop 224 -> RGB CHW uint8.
The compiled model normalizes (x - 128) / 128 internally.
"""
from pathlib import Path

import cv2
import numpy as np

INPUT_SIZE = 224
RESIZE_SHORT = 248  # 224 / crop_pct (0.9), timm eval recipe
NUM_CLASSES = 1000


def preprocess(bgr: np.ndarray) -> np.ndarray:
    """OpenCV BGR HWC uint8 -> RGB CHW uint8 [3, 224, 224]."""
    h, w = bgr.shape[:2]
    s = RESIZE_SHORT / min(w, h)
    rw, rh = max(RESIZE_SHORT, int(w * s)), max(RESIZE_SHORT, int(h * s))
    resized = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)
    x0 = int(round((rw - INPUT_SIZE) / 2.0))
    y0 = int(round((rh - INPUT_SIZE) / 2.0))
    crop = resized[y0:y0 + INPUT_SIZE, x0:x0 + INPUT_SIZE, ::-1]  # BGR -> RGB
    return np.ascontiguousarray(crop.transpose(2, 0, 1), dtype=np.uint8)


def to_float_input(chw_rgb: np.ndarray) -> np.ndarray:
    """Model-internal normalization, for running the float ONNX on a PC."""
    return ((chw_rgb.astype(np.float32) - 128.0) / 128.0)[None]


def top_k(logits: np.ndarray, k: int = 5):
    """Softmax Top-K; ties broken by the larger class id (same as the C++ demo)."""
    flat = np.asarray(logits, dtype=np.float64).reshape(-1)[:NUM_CLASSES]
    prob = np.exp(flat - flat.max())
    prob /= prob.sum()
    order = np.lexsort((-np.arange(flat.size), -flat))[:k]
    return [(int(i), float(prob[i])) for i in order]


def load_classes(path):
    """datasets/imagenet/imagenet_classes.txt -> (synsets, first names)."""
    synsets, names = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        synset, _, label = line.partition("\t")
        synsets.append(synset)
        names.append(label.split(",")[0].strip() or synset)
    if len(synsets) != NUM_CLASSES:
        raise ValueError(f"expected {NUM_CLASSES} classes in {path}, got {len(synsets)}")
    return synsets, names


def draw_result(bgr: np.ndarray, name: str, prob: float) -> np.ndarray:
    out = bgr.copy()
    text = f"{name}  {prob * 100:.1f}%"
    scale = max(0.6, out.shape[1] / 900.0)
    thick = max(1, int(scale * 2))
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad = int(8 * scale)
    cv2.rectangle(out, (0, 0), (tw + 2 * pad, th + base + 2 * pad), (0, 0, 0), cv2.FILLED)
    cv2.putText(out, text, (pad, pad + th), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 255, 255), thick, cv2.LINE_AA)
    return out
