"""Phase 9 group B efficiency variants of the cached RGB embeddings.

Emits, next to the source npz (train/val keys, float32):
  - <stem>_fp16q.npz   : values round-tripped through float16, stored float32
                         (isolates the quantization accuracy cost; the storage
                         win is exactly 2x and is reported, not re-measured)
  - <stem>_pca{D}.npz  : PCA to D dims, fit on the train split only
                         (cross-subject/env boundary is not crossed), stored
                         float32, optional L2 re-normalization

Usage:
  python scripts/make_efficiency_features.py --src data/ikea_asm/processed/rgb_dinov2.npz \
      --dims 384 256 128 [--l2]
"""

import argparse
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA


def save(path, train, val):
    np.savez(path, train=train.astype(np.float32), val=val.astype(np.float32))
    mb = path.stat().st_size / 1e6
    print(f"wrote {path} ({mb:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dims", type=int, nargs="*", default=[384, 256, 128])
    ap.add_argument("--l2", action="store_true")
    args = ap.parse_args()

    src = Path(args.src)
    z = np.load(src)
    train, val = z["train"], z["val"]
    print(f"src {src}: train {train.shape} val {val.shape} "
          f"({src.stat().st_size / 1e6:.1f} MB fp32; fp16 storage would be exactly half)")

    fp16q = src.with_name(src.stem + "_fp16q.npz")
    save(fp16q, train.astype(np.float16), val.astype(np.float16))

    for d in args.dims:
        pca = PCA(n_components=d, random_state=0).fit(train)
        tr, va = pca.transform(train), pca.transform(val)
        evr = float(pca.explained_variance_ratio_.sum())
        if args.l2:
            tr = tr / np.linalg.norm(tr, axis=1, keepdims=True).clip(min=1e-12)
            va = va / np.linalg.norm(va, axis=1, keepdims=True).clip(min=1e-12)
        out = src.with_name(src.stem + f"_pca{d}{'_l2' if args.l2 else ''}.npz")
        save(out, tr, va)
        print(f"  pca{d}: explained variance {evr:.4f}")


if __name__ == "__main__":
    main()
