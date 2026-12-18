#!/usr/bin/env python3
"""Model repository helper for SesameX Model Zoo branches (stdlib + PyYAML).

Reads ./manifest.yaml of the model directory (branch bstnnx-<version>).

Commands
  list                                   models, tasks, chips, package directories
  verify [--chip C] [MODEL...]           check model/<chip>/<pkg>/ files against the manifest SHA256
  smoke MODEL --chip C                   load every part with PyBSNN and run one forward pass
  bench MODEL --chip C                   tools/bench/bsnn_bench: 3 rounds x N run+wait, median latency per part
  chain MODEL --chip C                   multi-part model: whole-frame NPU latency incl. inter-part re-quantisation
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = Path(os.environ.get("BSNN_BENCH_BIN", str(ROOT / "tools" / "bench" / "bsnn_bench")))


def load_manifest() -> dict:
    try:
        import yaml
    except ImportError:
        sys.exit("PyYAML is required: pip3 install pyyaml")
    p = ROOT / "manifest.yaml"
    if not p.is_file():
        sys.exit(f"no manifest.yaml under {ROOT}")
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(8 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def chip_entry(man: dict, model: str, chip: str) -> dict:
    m = man["models"].get(model)
    if m is None:
        sys.exit(f"unknown model '{model}'; run: python3 tools/zoo.py list")
    e = m["chips"].get(chip)
    if e is None:
        sys.exit(f"model '{model}' has no {chip} build in this branch")
    return e


def cmd_list(man: dict, args) -> int:
    print(f"# {man.get('repo', '')}  BSTNNX {man['bstnnx']['comp_version']}")
    print(f"{'model':32s} {'task':14s} {'chip':6s} {'parts':>5s} {'size':>10s}  packages")
    for mid, m in sorted(man["models"].items()):
        for chip, e in sorted(m["chips"].items()):
            size = sum(p.get("size", 0) for p in e["parts"]) / 1048576
            print(f"{mid:32s} {m['task']:14s} {chip:6s} {len(e['parts']):5d} {size:8.1f} MiB  "
                  f"{', '.join(p['package'] for p in e['parts'])}")
    return 0


def iter_parts(man: dict, chip: str | None, models):
    for mid in sorted(models or man["models"]):
        for c, e in sorted(man["models"][mid]["chips"].items()):
            if chip and c != chip:
                continue
            for part in e["parts"]:
                yield mid, c, part


def cmd_verify(man: dict, args) -> int:
    ok = bad = missing = 0
    for mid, chip, part in iter_parts(man, args.chip, args.models):
        d = ROOT / part["path"]
        if not d.is_dir():
            missing += 1
            print(f"[miss] {mid} {chip} {part['package']}: directory missing")
            continue
        for fn, want in part["files"].items():
            f = d / fn
            if not f.is_file() or sha256(f) != want:
                bad += 1
                print(f"[BAD ] {mid} {chip} {part['package']}/{fn}")
            else:
                ok += 1
    print(f"verify: {ok} files ok, {bad} bad, {missing} packages missing")
    return 1 if (bad or missing) else 0


# ---------------------------------------------------------------- smoke
def _input_bytes(t: dict) -> int:
    import numpy as np  # noqa: F401
    # PyBSNN takes planar (WHD) image inputs compact (it applies the row pitch itself) and
    # DWH feature-map inputs with the channel pitch already applied.
    esize = 2 if "16" in (t.get("dtype") or "") else 4 if "32" in (t.get("dtype") or "") else 1
    dims = t["shape"] if (t.get("dorder") or "").upper() == "WHD" else t["pitch"]
    n = 1
    for v in dims:
        n *= int(v)
    return n * esize


def _image_input(t: dict):
    import numpy as np
    try:
        import cv2
    except ImportError:
        return None
    ctype = (t.get("ctype") or "").upper()
    if t.get("dtype", "").upper() != "UINT8" or not ctype.endswith("888P"):
        return None
    imgs = sorted([p for p in (ROOT / "test_data").glob("*") if p.suffix.lower() in (".jpg", ".png")])
    if not imgs:
        return None
    _, c, h, w = t["shape"]
    img = cv2.imread(str(imgs[0]), cv2.IMREAD_COLOR)
    if img is None or c != 3:
        return None
    img = cv2.resize(img, (w, h))
    if ctype.startswith("RGB"):
        img = img[:, :, ::-1]
    return np.ascontiguousarray(img.transpose(2, 0, 1)).reshape(-1)


def cmd_smoke(man: dict, args) -> int:
    import numpy as np
    from pybsnn import BSNNLite
    e = chip_entry(man, args.model, args.chip)
    rng = np.random.default_rng(0)
    res = {"model": args.model, "chip": args.chip, "parts": []}
    status = "PASS"
    skip = set(filter(None, (args.skip or "").split(",")))
    for part in e["parts"]:
        d = ROOT / part["path"]
        rec = {"package": part["package"]}
        if part["package"] in skip:
            rec["skipped"] = True
            res["parts"].append(rec)
            continue
        t0 = time.perf_counter()
        try:
            net = BSNNLite(str(d))
            rec["load_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            bufs, kinds = [], []
            for t in part["inputs"]:
                img = _image_input(t)
                nbytes = _input_bytes(t)
                if img is not None and img.size == nbytes:
                    bufs.append(img.astype(np.uint8))
                    kinds.append("test_image")
                else:
                    bufs.append(rng.integers(0, 256, size=nbytes, dtype=np.uint8))
                    kinds.append("random")
            outs = net.inference(bufs)
            t1 = time.perf_counter()
            for _ in range(args.loops):
                outs = net.inference(bufs)
            rec["infer_ms"] = round((time.perf_counter() - t1) * 1000 / max(args.loops, 1), 3)
            arrs = [np.asarray(o, dtype=np.float64).reshape(-1) for o in outs]
            rec["inputs"] = kinds
            rec["n_out"] = len(arrs)
            rec["out_expected"] = part.get("n_outputs")
            rec["finite"] = bool(all(np.isfinite(a).all() for a in arrs))
            rec["nonconst"] = int(sum(1 for a in arrs if a.size and float(a.max() - a.min()) > 0))
            net.destroy()
            if not rec["finite"] or (part.get("n_outputs") and rec["n_out"] != part["n_outputs"]):
                status = "FAIL"
        except Exception as ex:  # noqa: BLE001
            rec["error"] = f"{type(ex).__name__}: {ex}"
            status = "FAIL"
        res["parts"].append(rec)
    res["status"] = status
    print("SMOKE_RESULT:" + json.dumps(res, ensure_ascii=False))
    return 0 if status == "PASS" else 1


def _meta_tensors(pkg_dir: Path, key: str):
    meta = json.loads(next(pkg_dir.glob("*.meta")).read_text())
    raw = meta.get(key, {})
    return [raw[f"tensor_{i}"] for i in range(raw.get("num", 0))]


def _chain_plans(dirs):
    """Stage k inputs are taken from outputs of any earlier stage (matched by tensor name, then shape),
    re-quantised to the stage's input scale / dtype / channel pitch."""
    import numpy as np
    pool, plans = [], []
    for st, d in enumerate(dirs):
        if st:
            plan = []
            for t in _meta_tensors(d, "in_tensors"):
                c, w, h = t["Dim"]["size"][:3]
                name = t.get("tensor_name", "")
                cand = [m for m in pool if m[2] == name] or [m for m in pool if m[3] == (h, w, c)]
                if not cand:
                    raise ValueError(f"stage {st} input {name} {(c, h, w)} has no producer (CPU op between parts)")
                s = t.get("dequant_scale", [1.0])
                s = float(s[0]) if isinstance(s, list) else float(s)
                i16 = "16" in t.get("dtype", "INT8")
                plan.append((cand[-1][0], cand[-1][1], (h, w, c), t["Dim"].get("pitch", [c])[0],
                             t.get("dorder", "DWH").upper(), s, np.int16 if i16 else np.int8,
                             (-32768, 32767) if i16 else (-128, 127)))
            plans.append(plan)
        for oi, o in enumerate(_meta_tensors(d, "out_tensors")):
            c, w, h = o["Dim"]["size"][:3]
            pool.append((st, oi, o.get("tensor_name", ""), (h, w, c)))
    return plans


def _apply(outs, plan):
    import numpy as np
    bufs = []
    for st, oi, (h, w, c), pc, dorder, s, dt, (lo, hi) in plan:
        a = np.asarray(outs[st][oi], dtype=np.float32)
        if a.size == h * w * c:
            a = a.reshape(h, w, c)
        q = np.clip(np.floor(a / s + 0.5), lo, hi).astype(dt)
        if dorder == "WHD" and q.shape == (h, w, c):
            q = np.transpose(q, (2, 0, 1))
        elif pc > c and q.ndim == 3:
            pad = np.zeros((h, w, pc), dtype=dt)
            pad[:, :, :c] = q
            q = pad
        bufs.append(np.ascontiguousarray(q).reshape(-1).view(np.uint8))
    return bufs


def cmd_chain(man: dict, args) -> int:
    """Whole-frame latency of a multi-part model: part1 -> re-quantise -> part2 -> ... on the NPU."""
    import numpy as np
    from pybsnn import BSNNLite
    e = chip_entry(man, args.model, args.chip)
    dirs = [ROOT / p["path"] for p in e["parts"]]
    res = {"model": args.model, "chip": args.chip, "parts": [p["package"] for p in e["parts"]]}
    try:
        plans = _chain_plans(dirs)
    except ValueError as ex:
        res.update(status="NOT_CHAINABLE", reason=str(ex))
        print("CHAIN_RESULT:" + json.dumps(res, ensure_ascii=False))
        return 0
    t0 = e["parts"][0]["inputs"][0]
    img = _image_input(t0)
    x = img.astype(np.uint8) if img is not None and img.size == _input_bytes(t0) else \
        np.random.default_rng(0).integers(0, 256, size=_input_bytes(t0), dtype=np.uint8)
    nets = [BSNNLite(str(d)) for d in dirs]

    def frame():
        outs = [nets[0].inference([x])]
        for i, pl in enumerate(plans):
            outs.append(nets[i + 1].inference(_apply(outs, pl)))
        return outs
    try:
        frame()
        rounds = []
        for _ in range(3):
            t = time.perf_counter()
            for _ in range(args.loops):
                frame()
            rounds.append((time.perf_counter() - t) * 1000 / args.loops)
        med = statistics.median(rounds)
        res.update(status="PASS", round_ms=[round(r, 3) for r in rounds], median_ms=round(med, 3),
                   fps=round(1000 / med, 2), loops=args.loops)
    except Exception as ex:  # noqa: BLE001
        res.update(status="FAIL", reason=f"{type(ex).__name__}: {ex}")
    finally:
        for n in nets:
            n.destroy()
    print("CHAIN_RESULT:" + json.dumps(res, ensure_ascii=False))
    return 0 if res["status"] != "FAIL" else 1


def _bench_kv(out: str) -> dict:
    kv = {}
    for ln in out.splitlines():
        k, sep, v = ln.partition("=")
        if sep and k.isupper():
            kv[k] = v.strip()
    return kv


def cmd_bench(man: dict, args) -> int:
    """Per-part NPU latency with tools/bench/bsnn_bench (built on first use).

    Method: a probe run estimates the latency and picks N (50 / 20 / 8 / 3 frames for
    < 15 / < 80 / < 300 / >= 300 ms); then 3 rounds x N synchronous bsnn_run + bsnn_wait calls,
    the median round mean is reported; finally back-to-back inferences for --stress-sec seconds.
    """
    if not BENCH.is_file():
        if subprocess.run(["sh", str(BENCH.parent / "build.sh")]).returncode != 0:
            sys.exit("failed to build tools/bench/bsnn_bench (needs g++ and libbsnnrt 0.13.0 on the board)")
    e = chip_entry(man, args.model, args.chip)
    total, failed = 0.0, False
    skip = set(filter(None, (args.skip or "").split(",")))
    for part in e["parts"]:
        if part["package"] in skip:
            print(f"{part['package']:40s} skipped")
            continue
        d = str(ROOT / part["path"])
        loops = args.loops
        if not loops:
            probe = _bench_kv(subprocess.run([str(BENCH), d, "--loops", "2", "--rounds", "1", "--stress-sec", "0"],
                                             capture_output=True, text=True).stdout)
            est = float(probe.get("MEDIAN_MS", "1000"))
            loops = 50 if est < 15 else 20 if est < 80 else 8 if est < 300 else 3
        r = subprocess.run([str(BENCH), d, "--loops", str(loops), "--rounds", "3", "--stress-sec", str(args.stress_sec)],
                           capture_output=True, text=True)
        kv = _bench_kv(r.stdout)
        if r.returncode != 0 or "MEDIAN_MS" not in kv:
            failed = True
            print(f"{part['package']:40s} FAILED (rc={r.returncode}) {r.stdout.strip()[-200:]}")
            continue
        med = float(kv["MEDIAN_MS"])
        total += med
        print(f"{part['package']:40s} median {med:8.3f} ms  ({float(kv['FPS']):8.2f} FPS)  rounds [{kv.get('ROUND_MS')}] x {loops}  "
              f"stress {kv.get('STRESS_FRAMES')} frames / {kv.get('STRESS_SEC')} s, {kv.get('STRESS_FAIL')} failures  "
              f"memory {int(kv.get('MEM_BYTES', 0)) / 1048576:.1f} MiB")
    if len(e["parts"]) > 1 and not failed and total > 0:
        print(f"{'sum of parts':40s} {total:8.3f} ms  ({1000.0 / total:8.2f} FPS)")
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    v = sub.add_parser("verify")
    v.add_argument("models", nargs="*")
    v.add_argument("--chip", choices=("a1000", "c1200"))
    s = sub.add_parser("smoke")
    s.add_argument("model")
    s.add_argument("--chip", required=True, choices=("a1000", "c1200"))
    s.add_argument("--loops", type=int, default=3)
    s.add_argument("--skip", help="comma-separated package names not to run")
    b = sub.add_parser("bench")
    b.add_argument("model")
    b.add_argument("--chip", required=True, choices=("a1000", "c1200"))
    b.add_argument("--loops", type=int, default=0, help="frames per round (0 = choose from a probe run)")
    b.add_argument("--stress-sec", type=float, default=5.0, help="stability run length in seconds (0 = off)")
    b.add_argument("--skip", help="comma-separated package names not to run")
    ch = sub.add_parser("chain")
    ch.add_argument("model")
    ch.add_argument("--chip", required=True, choices=("a1000", "c1200"))
    ch.add_argument("--loops", type=int, default=10)
    args = ap.parse_args()
    man = load_manifest()
    return {"list": cmd_list, "verify": cmd_verify,
            "smoke": cmd_smoke, "bench": cmd_bench, "chain": cmd_chain}[args.cmd](man, args)


if __name__ == "__main__":
    sys.exit(main())
