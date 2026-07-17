"""
Benchmark fusion preprocessing: runtime + memory per image.

For ~N sample pairs, measures for each fusion method (stack_4ch excluded):
  - runtime to fuse one image       -> mean / median ms, throughput (img/s)
  - peak working memory during fuse -> MB/image (process RSS, captures cv2 + numpy)
  - output representation size       -> MB/image (the 1-ch vs 3-ch difference)

Notes
-----
* Timing covers the pure fusion compute on pre-decoded images; disk reads are
  excluded. The timed path is each method's production `fuse()` -- no debug
  drawing.
* Each method runs in its own subprocess so its RSS baseline is clean (freed
  memory is not returned to the OS on Windows, which would corrupt later methods
  if they shared a process).

Run from the project root:
    python evaluation/benchmark_fusion.py --limit 100
"""

import argparse
import gc
import importlib.util
import json
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

_ROOT = Path(__file__).resolve().parent.parent

METHODS = ("med_bright_v2", "otsu_v2", "lwavg", "stack_4ch")

# Method label (also the data/runs suffix) -> source code folder.
CODE_DIR = {"med_bright_v2": "methods/med_bright_merge", "otsu_v2": "methods/otsu_merge"}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def gather_pairs(limit):
    """Return up to `limit` (visible, infrared) path pairs that both exist."""
    vis_root = _ROOT / "data" / "visible"
    ir_root = _ROOT / "data" / "infrared"
    exts = (".jpg", ".jpeg", ".png")
    pairs = []
    if not vis_root.exists():
        return pairs
    for vp in sorted(vis_root.rglob("*")):
        if vp.suffix.lower() not in exts:
            continue
        ip = ir_root / vp.relative_to(vis_root)
        if ip.exists():
            pairs.append((vp, ip))
            if len(pairs) >= limit:
                break
    return pairs


class RSSPeakSampler:
    """Track peak process RSS (bytes) in a background thread."""

    def __init__(self, interval=0.0005):
        self.interval = interval
        self.proc = psutil.Process()
        self.peak = self.proc.memory_info().rss
        self._run = False

    def _loop(self):
        while self._run:
            rss = self.proc.memory_info().rss
            if rss > self.peak:
                self.peak = rss
            time.sleep(self.interval)

    def __enter__(self):
        self._run = True
        self.peak = self.proc.memory_info().rss
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._run = False
        self._t.join()


# --------------------------------------------------------------------------- #
# Per-method input decoding + fusion callables (the timed unit)
# --------------------------------------------------------------------------- #
def build_method(method):
    """Return (decode_fn, fuse_fn, channels_desc).

    decode_fn(vis_path, ir_path) -> tuple of raw uint8 inputs (disk read; not timed)
    fuse_fn(inputs)              -> fused output array (this is what we time/measure)
    """
    if method in ("med_bright_v2", "otsu_v2"):
        mod = _load_module(f"{method}_merge", _ROOT / CODE_DIR[method] / "merge2.py")

        def decode(vp, ip):
            vis = cv2.imread(str(vp), cv2.IMREAD_GRAYSCALE)
            ir = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
            if vis is None or ir is None:
                return None
            if vis.shape[:2] != ir.shape[:2]:
                vis = cv2.resize(vis, (ir.shape[1], ir.shape[0]))
            return (vis, ir)

        def fuse(inp):
            return mod.fuse(inp[0], inp[1])

        return decode, fuse, "1 (grayscale)"

    if method == "lwavg":
        sys.path.insert(0, str(_ROOT / "methods" / "lwavg_fusion"))
        from luminance_weighted_avg import fuse_luminance_weighted

        def decode(vp, ip):
            vis_bgr = cv2.imread(str(vp), cv2.IMREAD_COLOR)
            ir_raw = cv2.imread(str(ip), cv2.IMREAD_UNCHANGED)
            if vis_bgr is None or ir_raw is None:
                return None
            if ir_raw.ndim == 3:
                ir_raw = ir_raw[:, :, 0]
            if vis_bgr.shape[:2] != ir_raw.shape[:2]:
                ir_raw = cv2.resize(ir_raw, (vis_bgr.shape[1], vis_bgr.shape[0]))
            return (vis_bgr, ir_raw)

        def fuse(inp):
            # Full production preprocessing: uint8 -> float prep -> fuse -> uint8.
            vis_bgr, ir_raw = inp
            rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            ir = ir_raw.astype(np.float32)
            ir = (ir - ir.min()) / (ir.max() - ir.min() + 1e-7)
            fused = fuse_luminance_weighted(rgb, ir)
            return (fused * 255.0).astype(np.uint8)

        return decode, fuse, "3 (color)"

    if method == "stack_4ch":
        sys.path.insert(0, str(_ROOT / "methods" / "stack_4ch_fusion"))
        from channel_stack_4ch import stack_4ch as _stack, DEFAULT_IR_MEAN, DEFAULT_IR_STD
        import json as _json

        ir_mean, ir_std = DEFAULT_IR_MEAN, DEFAULT_IR_STD
        stats_path = _ROOT / "methods" / "stack_4ch_fusion" / "ir_stats.json"
        if stats_path.exists():
            s = _json.loads(stats_path.read_text())
            ir_mean, ir_std = s["ir_mean"], s["ir_std"]

        def decode(vp, ip):
            vis_bgr = cv2.imread(str(vp), cv2.IMREAD_COLOR)
            ir_raw = cv2.imread(str(ip), cv2.IMREAD_UNCHANGED)
            if vis_bgr is None or ir_raw is None:
                return None
            if ir_raw.ndim == 3:
                ir_raw = ir_raw[:, :, 0]
            if vis_bgr.shape[:2] != ir_raw.shape[:2]:
                ir_raw = cv2.resize(ir_raw, (vis_bgr.shape[1], vis_bgr.shape[0]))
            rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
            return (rgb, ir_raw)

        def fuse(inp):
            return _stack(inp[0], inp[1], ir_mean, ir_std)

        return decode, fuse, "4 (float32)"

    raise ValueError(f"unknown method: {method}")


# --------------------------------------------------------------------------- #
# Worker: benchmark a single method (clean process)
# --------------------------------------------------------------------------- #
def run_one(method, limit):
    decode, fuse, ch_desc = build_method(method)
    pairs = gather_pairs(limit)

    inputs = []
    for vp, ip in pairs:
        d = decode(vp, ip)
        if d is not None:
            inputs.append(d)
    if not inputs:
        return {"method": method, "error": "no decodable pairs found"}

    h, w = inputs[0][0].shape[:2]

    # Warmup (stabilize cv2 thread pools / allocator).
    for inp in inputs[:5]:
        fuse(inp)

    # --- Runtime ---
    times_ms = []
    for inp in inputs:
        t0 = time.perf_counter()
        out = fuse(inp)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    out_bytes = int(out.nbytes)
    out_ch = 1 if out.ndim == 2 else out.shape[2]

    # --- Memory (peak working RSS above baseline, processing one image at a time) ---
    gc.collect()
    proc = psutil.Process()
    baseline = proc.memory_info().rss
    with RSSPeakSampler() as sampler:
        for inp in inputs:
            _ = fuse(inp)          # discard output -> only transient buffers persist
            del _
    peak_working = max(0, sampler.peak - baseline)

    return {
        "method": method,
        "channels": ch_desc,
        "n_images": len(inputs),
        "resolution": f"{w}x{h}",
        "ms_mean": round(statistics.mean(times_ms), 3),
        "ms_median": round(statistics.median(times_ms), 3),
        "img_per_s": round(1000.0 / statistics.mean(times_ms), 1),
        "out_mb_per_img": round(out_bytes / 1e6, 3),
        "out_channels": out_ch,
        "peak_working_mb_per_img": round(peak_working / 1e6, 2),
    }


# --------------------------------------------------------------------------- #
# Driver: spawn one subprocess per method, then print the table
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Benchmark fusion runtime + memory")
    ap.add_argument("--limit", type=int, default=100, help="number of images (default 100)")
    ap.add_argument("--method", default=None, help="(internal) run a single method in-process")
    args = ap.parse_args()

    # Worker mode.
    if args.method:
        res = run_one(args.method, args.limit)
        print("RESULT_JSON " + json.dumps(res))
        return

    # Driver mode: isolate each method in its own process for a clean RSS baseline.
    results = []
    for m in METHODS:
        print(f"Benchmarking {m} (limit={args.limit}) ...")
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--method", m, "--limit", str(args.limit)],
            capture_output=True, text=True,
        )
        line = next((l for l in proc.stdout.splitlines() if l.startswith("RESULT_JSON ")), None)
        if line is None:
            print(f"  FAILED -- no result. stderr tail:\n{proc.stderr[-500:]}")
            continue
        res = json.loads(line[len("RESULT_JSON "):])
        if "error" in res:
            print(f"  {res['error']}")
            continue
        results.append(res)
        print(f"  {res['ms_mean']} ms/img | {res['peak_working_mb_per_img']} MB/img peak "
              f"| out {res['out_mb_per_img']} MB ({res['out_channels']}ch)")

    if not results:
        print("No results.")
        return

    res0 = results[0]
    print(f"\n=== Fusion preprocessing benchmark "
          f"({res0['n_images']} imgs @ {res0['resolution']}) ===\n")
    hdr = "{:<14} {:<12} {:>9} {:>11} {:>9} {:>14} {:>13}".format(
        "method", "channels", "ms/img", "ms median", "img/s", "peak MB/img", "out MB/img")
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print("{:<14} {:<12} {:>9} {:>11} {:>9} {:>14} {:>13}".format(
            r["method"], r["channels"], r["ms_mean"], r["ms_median"],
            r["img_per_s"], r["peak_working_mb_per_img"], r["out_mb_per_img"]))

    # CSV next to the script.
    import csv
    out_csv = Path(__file__).resolve().parent / "benchmark.csv"
    fields = ["method", "channels", "n_images", "resolution", "ms_mean", "ms_median",
              "img_per_s", "peak_working_mb_per_img", "out_mb_per_img", "out_channels"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow({k: r.get(k, "") for k in fields})
    print(f"\nSaved -> {out_csv}")


if __name__ == "__main__":
    main()
