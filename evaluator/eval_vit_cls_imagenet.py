# Copyright (c) 2026, Black Sesame Technologies Inc.
#
# SPDX-License-Identifier: MIT
"""ImageNet Top-1/Top-5 for ViT-B/16.

Two backends share runtime/python/vit_cls.py preprocessing:
  --backend pybsnn  quantized model package on the board (default)
  --backend onnx    float ONNX on a PC (onnxruntime), the float baseline

Labels are taken from, in order: --labels "<file name> <class id>" lines,
a synset parent directory (val/n01440764/x.JPEG), or a synset file-name
prefix (n01440764_x.JPEG).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE.parent / "runtime" / "python"))
sys.path.insert(0, str(REPO_ROOT / "runtime" / "common"))
import vit_cls  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def list_images(root: Path):
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in EXTS)


def label_of(path: Path, sid: dict, table: dict):
    if table:
        return table.get(path.name)
    if path.parent.name in sid:
        return sid[path.parent.name]
    return sid.get(path.name.split("_")[0])


def make_runner(args):
    if args.backend == "onnx":
        import onnxruntime as ort
        sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        return lambda x: sess.run(None, {name: vit_cls.to_float_input(x)})[0]
    from pybsnn import BSNNLite
    from pybsnn_paths import resolve_model_dir
    model = BSNNLite(args.model or resolve_model_dir(str(HERE.parent / "runtime" / "python"),
                                                     "vit_base_patch16_224"))
    return lambda x: model.inference([x])[0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, required=True, help="image directory (searched recursively)")
    ap.add_argument("--labels", type=Path, help='optional "<file name> <class id>" per line')
    ap.add_argument("--backend", choices=("pybsnn", "onnx"), default="pybsnn")
    ap.add_argument("--model", help="model package dir (pybsnn); default: this sample's package")
    ap.add_argument("--onnx", type=Path, help="float ONNX (onnx backend)")
    ap.add_argument("--classes", type=Path, default=REPO_ROOT / "runtime/common/imagenet_classes.txt")
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N labeled images")
    ap.add_argument("--json", type=Path, help="write per-image Top-5 here")
    args = ap.parse_args()
    if args.backend == "onnx" and not args.onnx:
        ap.error("--onnx is required for the onnx backend")

    synsets, _ = vit_cls.load_classes(args.classes)
    sid = {s: i for i, s in enumerate(synsets)}
    table = {}
    if args.labels:
        for line in args.labels.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                table[os.path.basename(parts[0])] = int(parts[1])

    items = [(p, label_of(p, sid, table)) for p in list_images(args.images)]
    items = [(p, y) for p, y in items if y is not None]
    if args.limit:
        items = items[:args.limit]
    if not items:
        print(f"No labeled images under {args.images}")
        return 1

    run = make_runner(args)
    top1 = top5 = 0
    records = []
    t0 = time.time()
    for n, (path, label) in enumerate(items, 1):
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            print(f"Skip unreadable image: {path}")
            continue
        preds = vit_cls.top_k(np.asarray(run(vit_cls.preprocess(img))), 5)
        ids = [c for c, _ in preds]
        top1 += int(ids[0] == label)
        top5 += int(label in ids)
        records.append({"image": path.name, "label": label, "top5": ids,
                        "prob": [round(p, 6) for _, p in preds]})
        if n % 50 == 0 or n == len(items):
            print(f"[{n}/{len(items)}] top1 {top1 / n:.2%}  top5 {top5 / n:.2%}", flush=True)

    n = len(records)
    print(f"backend={args.backend} images={n} top1={top1}/{n}={top1 / n:.2%} "
          f"top5={top5}/{n}={top5 / n:.2%} wall={time.time() - t0:.1f}s")
    if args.json:
        args.json.write_text(json.dumps(records, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
