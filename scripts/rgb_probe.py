"""RGB-only diagnostic: linear probe on frozen hand-crop embeddings.

Trains multinomial logistic regression on the aligned RGB features alone
(no skeleton) and reports val accuracy + the pooled object-identity metric.
Two uses: (a) how much object signal does the embedding carry, (b) an
official-vs-xsubject gap in RGB-only accuracy flags worker-appearance leakage.

Usage:
  PYTHONPATH=src .venv/bin/python scripts/rgb_probe.py --model dinov2
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from har.evaluate import object_identity_metrics  # noqa: E402

SPLITS = {"official": "data/processed", "xsubject": "data/processed_xsubject"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=["clip", "dinov2"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--splits", nargs="*", default=None,
                    help="name=processed_dir pairs (default: InHARD official+xsubject)")
    args = ap.parse_args()

    splits = SPLITS if not args.splits else dict(s.split("=", 1) for s in args.splits)
    results = {}
    for split, data_dir in splits.items():
        data = Path(data_dir)
        z = np.load(data / f"rgb_{args.model}.npz")
        ytr = np.load(data / "train.npz")["y"]
        yva = np.load(data / "val.npz")["y"]
        labels = [c["label"] for c in json.load(open(data / "classes.json"))]
        groups_path = data / "verb_groups.json"
        groups = json.load(open(groups_path)) if groups_path.exists() else None
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit(z["train"], ytr)
        pred = clf.predict(z["val"])
        acc = float((pred == yva).mean())
        f1 = float(f1_score(yva, pred, average="macro"))
        obj = object_identity_metrics(yva, pred, labels, groups=groups)
        results[split] = {"val_accuracy": acc, "macro_f1": f1,
                          "object_identity": obj}
        p = obj["pooled"]
        print(f"{args.model} rgb-only [{split}]: acc {acc:.4f} macro-F1 {f1:.4f}  "
              f"pooled obj_acc|verb {p['object_acc_given_verb']:.4f} "
              f"confusion {p['object_confusion_rate']:.4f} (n={p['n']})")
    out = args.out or f"outputs/phase3/rgb_probe_{args.model}.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(out, "w"), indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
