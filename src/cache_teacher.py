"""Cache the frozen teacher's logits for every record, so distilled runs never re-run the teacher.

    python src/cache_teacher.py              # teacher E1_s0 -> data/teacher_logits_s0.npy
    python src/cache_teacher.py --seed 1     # teacher E1_s1 -> data/teacher_logits_s1.npy

Loads the best fold-9 checkpoint of results/E1_s<seed>, runs it in eval mode on all 12 leads of
every record and saves float32 (records, 5) in X.npy and meta.csv row order. That is the order
train.py's teacher_logits[idx] expects. There is no cropping or augmentation, so one pass is enough.

Checks: the fold-9 and fold-10 rows must match the logits train.py saved for the same run. It also
prints how confident the teacher is on its own training folds (1-8) compared with fold 9.
It writes data/teacher_logits_s<seed>.json next to the logits, naming the teacher run, its setting and
a fingerprint of its best.pt, so train.py can refuse logits cached from an earlier teacher.
"""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from datasets import CLASSES, ECGRows
from models import resnet1d_wang

p = argparse.ArgumentParser()
p.add_argument("--data", default="data")
p.add_argument("--results", default="results")
p.add_argument("--seed", type=int, default=0, help="which teacher run: E1_s<seed>")
a = p.parse_args()

run = f"E1_s{a.seed}"
ckpt = os.path.join(a.results, run, "best.pt")
if not os.path.exists(ckpt):
    raise SystemExit(f"Missing {ckpt}. Train the teacher first (see the README).")
out = os.path.join(a.data, f"teacher_logits_s{a.seed}.npy")
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

meta = pd.read_csv(f"{a.data}/meta.csv")
fold = meta.strat_fold.values
Y = meta[CLASSES].values

model = resnet1d_wang(12).to(device)
model.load_state_dict(torch.load(ckpt, map_location=device))
model.eval()

z = np.full((len(meta), len(CLASSES)), np.nan, dtype=np.float32)
loader = DataLoader(ECGRows(a.data, np.arange(len(meta))), batch_size=256)
with torch.no_grad():
    for x, _, rows in loader:
        z[rows.numpy()] = model(x.to(device)).cpu().numpy()
np.save(out, z)
cfg = json.load(open(os.path.join(a.results, run, "config.json")))
picked = os.path.join(a.results, run, "picked.json")
source = {"teacher_run": run,
          "picked_from": json.load(open(picked))["picked_from"] if os.path.exists(picked) else None,
          "max_lr": cfg.get("max_lr"), "weight_decay": cfg.get("weight_decay", 0.01), "epochs": cfg.get("epochs"),
          "best_pt_sha1": hashlib.sha1(open(ckpt, "rb").read()).hexdigest()}
json.dump(source, open(out[:-len(".npy")] + ".json", "w"), indent=1)
print(f"{run} on {device}: saved {out} {z.shape} float32 (teacher setting: max_lr {source['max_lr']}, "
      f"weight_decay {source['weight_decay']})")


def check(ok, text):
    print(f"{'OK      ' if ok else 'MISMATCH'} {text}")
    return ok


ok = [check(z.shape == (len(meta), len(CLASSES)) and np.isfinite(z).all(), "every record has 5 finite logits")]
for f in (9, 10):
    saved = np.load(os.path.join(a.results, run, f"fold{f}_L12_logits.npy"))
    diff = float(np.abs(z[fold == f] - saved).max())
    ok.append(check(diff < 1e-3, f"fold {f} rows match {run}/fold{f}_L12_logits.npy (largest difference {diff:.1e})"))

# How confident is the teacher where it was trained? Lower loss and more outputs near 0 or 1 on
# folds 1-8 than on fold 9 mean the soft targets carry less extra information than on new data.
print("\nTeacher confidence, training folds 1-8 against validation fold 9:")
print("  folds   macro-AUC   BCE loss   share of probabilities below 0.05 or above 0.95 at T = 1, 2, 4")
for name, rows in (("1-8", fold <= 8), ("9", fold == 9)):
    zt, yt = torch.from_numpy(z[rows]), torch.from_numpy(Y[rows].astype(np.float32))
    bce = torch.nn.functional.binary_cross_entropy_with_logits(zt, yt).item()
    auc = roc_auc_score(Y[rows], z[rows], average="macro")
    sure = [float(((torch.sigmoid(zt / T) < 0.05) | (torch.sigmoid(zt / T) > 0.95)).float().mean()) for T in (1, 2, 4)]
    print(f"  {name:5s}   {auc:.3f}       {bce:.3f}      " + "   ".join(f"{s:.2f}" for s in sure))
print("\nPASS" if all(ok) else "\nFAIL: do not use this file; check the run name and the data folder")
