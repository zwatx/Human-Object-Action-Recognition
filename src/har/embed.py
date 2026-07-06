"""Frozen image embeddings for InHARD overhead hand crops (Phase 3).

Reads data/rgb_crops/<recording>/row<csv_row>_f<j>.jpg produced by
`har.rgb hand-crops`, embeds every crop with a frozen encoder, mean-pools the
K frames of each segment, and writes one .npz per recording:

  data/rgb_features/<model>/<recording>.npz
    rows: (S,) int64 CSV data-row indices (the cross-modality key)
    feats: (S, D) float32 L2-normalized segment embeddings

`align` then assembles those per-recording files into a single npz aligned
with a processed split's sample order (via the "row" key in *_meta.json),
ready for `har.train --rgb-features`:

  data/processed/rgb_<model>.npz  with  train: (Ntr, D), val: (Nva, D)

Usage:
  PYTHONPATH=src .venv/bin/python -m har.embed extract --model clip
  PYTHONPATH=src .venv/bin/python -m har.embed extract --model dinov2 --recordings P06_R01
  PYTHONPATH=src .venv/bin/python -m har.embed align --model dinov2 --data data/processed
"""

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .train import get_device

MODELS = {
    "clip": "openai/clip-vit-base-patch16",
    "dinov2": "facebook/dinov2-base",
    # Phase 9 group B candidate 6 (sweep up); gated license, accepted 2026-07-05
    "dinov3": "facebook/dinov3-vitb16-pretrain-lvd1689m",
}


def load_encoder(name, device):
    from transformers import AutoImageProcessor, AutoModel, CLIPVisionModelWithProjection

    hf_id = MODELS[name]
    if name == "clip":
        model = CLIPVisionModelWithProjection.from_pretrained(hf_id)
    else:
        model = AutoModel.from_pretrained(hf_id)
    processor = AutoImageProcessor.from_pretrained(hf_id, backend="torchvision")
    model.eval().to(device)

    @torch.no_grad()
    def encode(images):
        inputs = processor(images=images, return_tensors="pt").to(device)
        out = model(**inputs)
        if name == "clip":
            emb = out.image_embeds  # (B, 512)
        else:
            emb = out.last_hidden_state[:, 0]  # CLS token (B, 768)
        return torch.nn.functional.normalize(emb, dim=-1).cpu().numpy()

    return encode


def embed_recording(rec_dir, encode, batch_size=64):
    """Return (rows, feats): mean-pooled, re-normalized embedding per segment."""
    files = sorted(rec_dir.glob("row*_f*.jpg"))
    by_row = defaultdict(list)
    for f in files:
        m = re.match(r"row(\d+)_f\d+\.jpg", f.name)
        by_row[int(m.group(1))].append(f)
    rows, feats = [], []
    flat = [(r, f) for r in sorted(by_row) for f in by_row[r]]
    if not flat:  # recording with zero decodable segments
        return np.zeros(0, np.int64), np.zeros((0, 0), np.float32)
    embs = []
    for i in range(0, len(flat), batch_size):
        images = [Image.open(f) for _, f in flat[i : i + batch_size]]
        embs.append(encode(images))
    embs = np.concatenate(embs) if embs else np.zeros((0, 1), np.float32)
    cursor = 0
    for r in sorted(by_row):
        k = len(by_row[r])
        seg = embs[cursor : cursor + k].mean(axis=0)
        seg /= max(np.linalg.norm(seg), 1e-8)
        rows.append(r)
        feats.append(seg)
        cursor += k
    return np.array(rows, np.int64), np.stack(feats).astype(np.float32)


def cmd_extract(args):
    crops = Path(args.crops)
    recs = args.recordings or sorted(
        d.name for d in crops.iterdir() if (d / "index.json").exists()
    )
    out_dir = Path(args.out) / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    encode = load_encoder(args.model, device)
    for rec in recs:
        out = out_dir / f"{rec}.npz"
        if out.exists():
            print(f"{rec}: exists, skipping")
            continue
        rows, feats = embed_recording(crops / rec, encode, args.batch_size)
        np.savez_compressed(out, rows=rows, feats=feats)
        print(f"{rec}: {feats.shape} -> {out}")


def cmd_align(args):
    import json

    feat_dir = Path(args.features) / args.model
    lookup = {}  # (recording, csv_row) -> embedding
    have_rec = set()
    dim = None
    for f in sorted(feat_dir.glob("*.npz")):
        z = np.load(f)
        have_rec.add(f.stem)
        for r, e in zip(z["rows"], z["feats"]):
            lookup[(f.stem, int(r))] = e
            dim = len(e)
    out = {}
    missing = []
    for split in ("train", "val"):
        meta = json.load(open(Path(args.data) / f"{split}_meta.json"))
        # IKEA scan keys contain '/', flattened to '__' in crop/feature dirs
        rec_keys = [m["file"].replace("/", "__") for m in meta]
        # a whole recording without features means extract never ran on it:
        # that is pipeline drift, not a legitimate gap -- hard fail
        absent = set(rec_keys) - have_rec
        if absent:
            raise SystemExit(f"no feature file for recordings: {sorted(absent)} "
                             f"(run har.embed extract first)")
        feats = np.zeros((len(meta), dim), np.float32)
        for i, m in enumerate(meta):
            e = lookup.get((rec_keys[i], m["row"]))
            if e is None:
                # zero vector: segment genuinely had no decodable RGB frames
                missing.append((split, m["file"], m["row"]))
            else:
                feats[i] = e
        out[split] = feats
    dest = Path(args.data) / f"rgb_{args.model}.npz"
    np.savez_compressed(dest, **out)
    print(f"wrote {dest}: train {out['train'].shape} val {out['val'].shape}, "
          f"{len(missing)} samples missing RGB (zeroed): {missing[:10]}")
    if len(missing) > len(out["train"]) * 0.02:
        raise SystemExit(f"too many missing RGB features: {len(missing)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("extract")
    p.add_argument("--model", choices=list(MODELS), required=True)
    p.add_argument("--crops", default="data/rgb_crops")
    p.add_argument("--out", default="data/rgb_features")
    p.add_argument("--recordings", nargs="*", default=None,
                   help="default: every recording directory under --crops")
    p.add_argument("--batch-size", type=int, default=64)
    p.set_defaults(func=cmd_extract)

    p = sub.add_parser("align")
    p.add_argument("--model", choices=list(MODELS), required=True)
    p.add_argument("--features", default="data/rgb_features")
    p.add_argument("--data", required=True, help="processed split dir")
    p.set_defaults(func=cmd_align)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
