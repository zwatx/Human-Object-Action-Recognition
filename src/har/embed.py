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
import hashlib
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

DINOV2_BASE_REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
DINOV2_BASE_FILE_HASHES = {
    "model.safetensors": "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841",
    "config.json": "f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70",
    "preprocessor_config.json": "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828",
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


def dinov2_spatial_provenance():
    """Validate and describe the exact frozen DINOv2 spatial encoder files."""

    from transformers.utils import cached_file

    hf_id = MODELS["dinov2"]
    resolved_hashes = {}
    for filename, expected in DINOV2_BASE_FILE_HASHES.items():
        path = Path(
            cached_file(
                hf_id,
                filename,
                revision=DINOV2_BASE_REVISION,
                local_files_only=True,
            )
        )
        hasher = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                hasher.update(chunk)
        digest = hasher.hexdigest()
        if digest != expected:
            raise ValueError(f"registered DINOv2 artifact drifted: {filename}")
        resolved_hashes[filename] = digest
    return {
        "model_id": hf_id,
        "revision": DINOV2_BASE_REVISION,
        "file_sha256": resolved_hashes,
        "processor_backend": "torchvision",
        "input_size": 224,
        "patch_grid": [16, 16],
        "pooled_grid": [3, 3],
        "hidden_dim": 768,
        "normalization": "l2_per_cls_and_grid_cell_float32",
    }


def load_dinov2_spatial_encoder(device):
    """Return frozen DINOv2 CLS and normalized 3x3 patch-grid features."""

    from transformers import AutoImageProcessor, AutoModel

    provenance = dinov2_spatial_provenance()
    hf_id = provenance["model_id"]
    processor = AutoImageProcessor.from_pretrained(
        hf_id,
        revision=DINOV2_BASE_REVISION,
        local_files_only=True,
        backend="torchvision",
    )
    model = AutoModel.from_pretrained(
        hf_id,
        revision=DINOV2_BASE_REVISION,
        local_files_only=True,
    )
    model.eval().to(device)

    @torch.no_grad()
    def encode(images):
        inputs = processor(images=images, return_tensors="pt").to(device)
        tokens = model(**inputs).last_hidden_state
        if tokens.ndim != 3 or tokens.shape[1:] != (257, 768):
            raise ValueError(
                "DINOv2-base must return one CLS plus a 16x16 patch grid, "
                f"got {tuple(tokens.shape)}"
            )
        cls = torch.nn.functional.normalize(tokens[:, 0].float(), dim=-1)
        # MPS adaptive pooling currently rejects 16 -> 3 because the sizes are
        # not divisible. Pool the frozen token grid on CPU; this is a small
        # deterministic post-processing step, not part of model inference.
        patches = tokens[:, 1:].float().cpu().reshape(-1, 16, 16, 768)
        patches = patches.permute(0, 3, 1, 2)
        patches = torch.nn.functional.adaptive_avg_pool2d(patches, (3, 3))
        patches = patches.permute(0, 2, 3, 1)
        patches = torch.nn.functional.normalize(patches, dim=-1)
        return cls.cpu().numpy(), patches.cpu().numpy()

    encode.provenance = provenance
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
