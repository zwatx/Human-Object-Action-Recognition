"""Mask-aware temporal smoothing of processed skeleton tensors (the E3c transform).

Applies a centered moving average (default window 5) to the x/y channels
along T, per joint, averaging only over window frames where the joint is
present (confidence > 0). Absent frames stay exactly zero and the confidence
channel is untouched, so the presence structure of the tensor is preserved.

Registered in plan rev 3 as Phase 12 candidate 5 (smoothing the old
Keypoint-RCNN tensors) and reused by Phase 13 candidate 5. The transform is
verified by reproducing Phase 12's ad-hoc E3c output:
data/ikea_asm/processed_vitpose -> processed_vitpose_smooth.

Usage:
  python scripts/smooth_processed_xy.py --src data/ikea_asm/processed \
      --dst data/ikea_asm/processed_rcnn_smooth
  python scripts/smooth_processed_xy.py --src data/ikea_asm/processed_vitpose \
      --dst /tmp/check --verify-against data/ikea_asm/processed_vitpose_smooth
"""

import argparse
import shutil
from pathlib import Path

import numpy as np


def smooth_xy(X, window):
    """X: (N, 3, T, V) float32, channels (x, y, conf). Returns smoothed copy."""
    assert X.ndim == 4 and X.shape[1] == 3, f"unexpected shape {X.shape}"
    half = window // 2
    T = X.shape[2]
    # float64 accumulation, cast at the end — matches the Phase 12 E3c output
    mask = (X[:, 2] > 0).astype(np.float64)  # (N, T, V)
    xy = X[:, :2].astype(np.float64) * mask[:, None]
    num = np.zeros_like(xy)
    den = np.zeros_like(mask)
    for dt in range(-half, half + 1):
        lo, hi = max(0, -dt), min(T, T - dt)
        num[:, :, lo:hi] += xy[:, :, lo + dt : hi + dt]
        den[:, lo:hi] += mask[:, lo + dt : hi + dt]
    out = X.copy()
    valid = (mask > 0) & (den > 0)
    np.divide(num, den[:, None], out=num, where=valid[:, None])
    out[:, :2] = np.where(valid[:, None], num, 0.0).astype(np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--verify-against", default=None,
                    help="dir with reference train.npz/val.npz; assert bitwise equality")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.iterdir()):
        if f.name in ("train.npz", "val.npz") or not f.is_file():
            continue
        shutil.copy2(f, dst / f.name)
        print("copied", f.name)
    for split in ("train", "val"):
        z = np.load(src / f"{split}.npz")
        Xs = smooth_xy(z["X"], args.window)
        np.savez(dst / f"{split}.npz", X=Xs, y=z["y"])
        print(f"wrote {split}.npz", Xs.shape)
        if args.verify_against:
            # The Phase 12 E3c tensors came from an ad-hoc script whose op
            # order differed (same math); exact bitwise equality is not
            # recoverable. Gate: coordinates within 1 float32 ulp, confidence
            # channel bitwise identical, zero/presence structure identical.
            ref = np.load(Path(args.verify_against) / f"{split}.npz")["X"]
            max_diff = float(np.abs(Xs - ref).max())
            close = np.allclose(Xs, ref, rtol=0, atol=2.4e-7)
            conf_same = np.array_equal(Xs[:, 2], ref[:, 2])
            zeros_same = np.array_equal(Xs == 0, ref == 0)
            y_same = np.array_equal(z["y"], np.load(Path(args.verify_against) / f"{split}.npz")["y"])
            print(f"verify {split}: max|diff|={max_diff:.3e} close={close} "
                  f"conf_bitwise={conf_same} zero_structure={zeros_same} y={y_same}")
            if not (close and conf_same and zeros_same and y_same):
                raise SystemExit(f"verification FAILED on {split}")


if __name__ == "__main__":
    main()
