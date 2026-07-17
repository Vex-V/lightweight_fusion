"""
Fast, safe smoke test for all four fusion pipelines.

Validates the core of each method on tiny SYNTHETIC data so it runs in seconds
and never touches (or clobbers) the real data/ directories:

  * med_bright / otsu : per-tile segmented Canny produces an edge map
  * lwavg             : luminance-weighted fusion -> 3-channel image in [0,1]
  * stack_4ch         : normalized 4-channel stack -> (H, W, 4)
  * stack_4ch (train) : the custom 4-channel model builds, ingests a 4ch batch,
                        and completes a forward/backward/step (run via --smoke)

Run from the project root:
    python smoke_test.py

Exit code is 0 only if every non-skipped check passes. The 4-channel training
check is SKIPPED (not failed) if torch / ultralytics are not installed.
"""

import importlib.util
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent

results = []  # (name, status)  status in {"PASS", "FAIL", "SKIP"}


def record(name, status, detail=""):
    results.append((name, status))
    mark = {"PASS": "PASS", "FAIL": "FAIL", "SKIP": "skip"}[status]
    print(f"  [{mark}] {name}" + (f" -- {detail}" if detail else ""))


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_canny(folder, label):
    try:
        mod = load_module(_ROOT / folder / "merge2.py", f"{folder}_merge2")
        gray = (np.random.rand(128, 160) * 255).astype(np.uint8)
        edges = mod.process_segmented_canny(gray, mod.GRID_ROWS, mod.GRID_COLS)
        assert edges.shape == gray.shape, f"edge shape {edges.shape} != {gray.shape}"
        assert edges.dtype == np.uint8
        record(label, "PASS", f"edges {edges.shape}")
    except Exception as e:
        record(label, "FAIL", repr(e))
        traceback.print_exc()


def check_lwavg():
    try:
        mod = load_module(_ROOT / "methods" / "lwavg_fusion" / "luminance_weighted_avg.py", "lwavg_core")
        rgb = np.random.rand(64, 80, 3).astype(np.float32)
        ir = np.random.rand(64, 80).astype(np.float32)
        out = mod.fuse_luminance_weighted(rgb, ir)
        assert out.shape == (64, 80, 3), f"bad shape {out.shape}"
        assert out.min() >= 0.0 and out.max() <= 1.0, "out of [0,1]"
        # zero-IR -> graceful fallback close to the visible image
        out0 = mod.fuse_luminance_weighted(rgb, np.zeros_like(ir))
        assert np.abs(out0 - rgb).max() < 0.02, "zero-IR fallback drifted"
        record("lwavg fusion core", "PASS", f"out {out.shape}, zero-IR fallback ok")
    except Exception as e:
        record("lwavg fusion core", "FAIL", repr(e))
        traceback.print_exc()


def check_stack():
    try:
        mod = load_module(_ROOT / "methods" / "stack_4ch_fusion" / "channel_stack_4ch.py", "stack_core")
        rgb = (np.random.rand(64, 80, 3) * 255).astype(np.uint8)
        ir = (np.random.rand(64, 80) * 255).astype(np.uint8)
        out = mod.stack_4ch(rgb, ir)
        assert out.shape == (64, 80, 4), f"bad shape {out.shape}"
        assert out.dtype == np.float32
        record("stack_4ch fusion core", "PASS", f"out {out.shape}")
    except Exception as e:
        record("stack_4ch fusion core", "FAIL", repr(e))
        traceback.print_exc()


def check_4ch_train():
    # Skip cleanly if the heavy deps are absent.
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("ultralytics") is None:
        record("stack_4ch training step", "SKIP", "torch/ultralytics not installed")
        return
    try:
        proc = subprocess.run(
            [sys.executable, str(_ROOT / "methods" / "stack_4ch_fusion" / "train_4ch.py"),
             "--smoke", "--device", "cpu"],
            capture_output=True, text=True, timeout=600,
        )
        ok = proc.returncode == 0 and "PASS" in proc.stdout
        if ok:
            record("stack_4ch training step", "PASS", "model builds + 4ch fwd/bwd/step")
        else:
            tail = (proc.stdout + proc.stderr).strip().splitlines()[-3:]
            record("stack_4ch training step", "FAIL", " | ".join(tail))
    except Exception as e:
        record("stack_4ch training step", "FAIL", repr(e))


def main():
    print("Running fusion smoke tests (synthetic data)...\n")
    check_canny("methods/med_bright_merge", "med_bright Canny core")
    check_canny("methods/otsu_merge", "otsu Canny core")
    check_lwavg()
    check_stack()
    check_4ch_train()

    n_pass = sum(s == "PASS" for _, s in results)
    n_fail = sum(s == "FAIL" for _, s in results)
    n_skip = sum(s == "SKIP" for _, s in results)
    print(f"\nSummary: {n_pass} passed, {n_fail} failed, {n_skip} skipped")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
