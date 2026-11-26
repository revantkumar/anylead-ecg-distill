"""One training script for every run (plan: Models and training settings, train.py task).

    teacher (E1):      python src/train.py --run E1_lr0.03_wd0.1_s0 --kind teacher --max_lr 0.03 --weight_decay 0.1
    specialist (E2):   python src/train.py --run E2_L2_lr0.01_wd0.01_s0 --kind specialist --lead_set L2
    distilled L1 (E3): ... --kind specialist --lead_set L1 --alpha 0.7 --T 2 --teacher_logits data/teacher_logits_s0.npy
    any-lead (E4/E5):  ... --kind anylead [--alpha ... --T ... --teacher_logits ...] --epochs 80
    no-mask (E6):      ... --kind anylead_nomask --alpha ... --T ... --teacher_logits ...
    a tuned setting:   ... $(python src/evaluate.py --flags E2_L1_s0)   # its learning rate, weight decay, epochs (and alpha, T)

Quick test on 512 training records: add --n_train 512 --epochs 2.
Each run writes results/<run>/: config.json, history.json, best.pt, last.pt (for --resume),
and fold9_<set>_logits.npy and fold10_<set>_logits.npy for each lead set it is scored on,
float32 (records in that fold, 5), rows in meta.csv order. Fold 10 is only scored at the end,
with the best fold-9 checkpoint.

Safety checks: a run folder that already holds a run is never trained over by accident (add --resume
to continue it, or --overwrite to train it again from scratch). Student seed s learns from teacher seed s,
so --seed must match the _s<seed> of --teacher_logits, and the cached logits must come from the current
results/E1_s<seed> (cache_teacher.py records which checkpoint it used).
"""
import argparse
import hashlib
import json
import os
import random
import re
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from datasets import CLASSES, LEAD_SETS, ECGRows, fixed_mask, random_masks, student_input
from losses import distill_loss, teacher_kl
from models import resnet1d_wang

p = argparse.ArgumentParser()
p.add_argument("--data", default="data")
p.add_argument("--results", default="results")
p.add_argument("--run", required=True, help="e.g. E1_s0, E2_L2_s1, E3_a0.7_T2_s0, E5_s1")
p.add_argument("--kind", choices=["teacher", "specialist", "anylead", "anylead_nomask"], required=True)
p.add_argument("--lead_set", default=None, choices=list(LEAD_SETS), help="required for specialists")
p.add_argument("--alpha", type=float, default=0.0, help="weight on the teacher term; 0 = labels only")
p.add_argument("--T", type=float, default=1.0, help="temperature")
p.add_argument("--teacher_logits", default=None, help="data/teacher_logits_s0.npy, needed when alpha > 0")
p.add_argument("--max_lr", type=float, default=0.01, help="peak learning rate of the one-cycle schedule")
p.add_argument("--weight_decay", type=float, default=0.01, help="AdamW weight decay (0.01 in the benchmark)")
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--bs", type=int, default=128)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--n_train", type=int, default=0, help="quick test: use only this many training records")
p.add_argument("--resume", action="store_true", help="continue from results/<run>/last.pt")
p.add_argument("--overwrite", action="store_true", help="train again in a folder that already holds a run")
a = p.parse_args()
if a.alpha > 0 and not a.teacher_logits:
    raise SystemExit("--alpha > 0 needs --teacher_logits")
if a.kind == "specialist" and a.lead_set is None:
    raise SystemExit("--kind specialist needs --lead_set (L1, L2, L3 or L12)")
if a.resume and a.overwrite:
    raise SystemExit("choose --resume or --overwrite, not both")


def file_sha1(path):
    with open(path, "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()


# Student seed s learns from teacher seed s, and only from logits cached from the current teacher
teacher_source = None
if a.alpha > 0:
    m = re.search(r"_s(\d+)\.npy$", os.path.basename(a.teacher_logits))
    if m is None or int(m.group(1)) != a.seed:
        raise SystemExit(f"--seed {a.seed} with {a.teacher_logits}: student seed s learns from teacher seed s, "
                         f"so use {a.data}/teacher_logits_s{a.seed}.npy")
    sidecar = a.teacher_logits[:-len(".npy")] + ".json"
    if not os.path.exists(sidecar):
        raise SystemExit(f"{sidecar} is missing, so it is not known which teacher made {a.teacher_logits}. "
                         f"Run python src/cache_teacher.py --seed {a.seed} again.")
    teacher_source = json.load(open(sidecar))
    ckpt = os.path.join(a.results, teacher_source["teacher_run"], "best.pt")
    if not os.path.exists(ckpt) or file_sha1(ckpt) != teacher_source["best_pt_sha1"]:
        raise SystemExit(f"{a.teacher_logits} was cached from an earlier {teacher_source['teacher_run']}. "
                         f"Run python src/cache_teacher.py --seed {a.seed} again.")

# Never train over a finished or half-finished run by accident
out = os.path.join(a.results, a.run)
earlier = [f for f in ("best.pt", "last.pt", "history.json") if os.path.exists(os.path.join(out, f))]
if earlier and not (a.resume or a.overwrite):
    raise SystemExit(f"{out} already holds a run ({', '.join(earlier)}). Skipping it: use another --run name, "
                     "--resume to continue it, or --overwrite to train it again from scratch.")
if a.overwrite and os.path.exists(os.path.join(out, "picked.json")):
    raise SystemExit(f"{out} is a copy made by evaluate.py --pick. Pick again instead of training over it.")
if a.overwrite and os.path.isdir(out):
    for f in os.listdir(out):                       # drop the old run's outputs so none can be mistaken for new
        if f.endswith((".pt", ".npy")) or f == "history.json":
            os.remove(os.path.join(out, f))

# Seeds: Python's random (lead masks), NumPy and PyTorch
random.seed(a.seed)
np.random.seed(a.seed)
torch.manual_seed(a.seed)
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
os.makedirs(out, exist_ok=True)
json.dump(vars(a) | {"device": device, "torch": torch.__version__, "numpy": np.__version__,
                     "teacher_source": teacher_source},
          open(f"{out}/config.json", "w"), indent=1)
print(f"run {a.run} on {device}")

meta = pd.read_csv(f"{a.data}/meta.csv")
fold = meta.strat_fold.values
Y = meta[CLASSES].values
train_rows = np.where(fold <= 8)[0]
if a.n_train:
    train_rows = np.random.default_rng(a.seed).choice(train_rows, a.n_train, replace=False)
train_loader = DataLoader(ECGRows(a.data, train_rows), batch_size=a.bs, shuffle=True)
eval_loaders = {f: DataLoader(ECGRows(a.data, np.where(fold == f)[0]), batch_size=256) for f in (9, 10)}

model = resnet1d_wang(12 if a.kind in ("teacher", "anylead_nomask") else 24).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=a.max_lr, betas=(0.9, 0.99), weight_decay=a.weight_decay)
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=a.max_lr, epochs=a.epochs,
                                                steps_per_epoch=len(train_loader))   # stepped once per batch
teacher_logits = None
if a.alpha > 0:
    teacher_logits = torch.from_numpy(np.load(a.teacher_logits)).to(device)
    if tuple(teacher_logits.shape) != (len(meta), len(CLASSES)):   # one row per meta.csv row (cache_teacher.py)
        raise SystemExit(f"{a.teacher_logits} has shape {tuple(teacher_logits.shape)}, expected ({len(meta)}, {len(CLASSES)})")
eval_sets = {"teacher": ["L12"], "specialist": [a.lead_set]}.get(a.kind, list(LEAD_SETS))


def make_input(x, set_name=None):
    """Training (set_name None): a random lead set per record for any-lead runs. Evaluation: a fixed set."""
    if a.kind == "teacher":
        return x
    if set_name is None and a.kind.startswith("anylead"):
        m = random_masks(x.size(0)).to(x.device)   # built on the CPU, then moved: faster on the Mac GPU
    else:
        m = fixed_mask(set_name or a.lead_set, x.size(0), x.device)
    return x * m[:, :, None] if a.kind == "anylead_nomask" else student_input(x, m)


@torch.no_grad()
def predict(f, set_name):
    model.eval()
    z = torch.cat([model(make_input(x.to(device), set_name)).cpu() for x, _, _ in eval_loaders[f]])
    model.train()                                   # back to train mode after every evaluation
    return z.numpy().astype(np.float32)


start, best, hist = 0, -1.0, []
last = f"{out}/last.pt"
if a.resume and os.path.exists(last):
    s = torch.load(last, map_location=device, weights_only=False)
    model.load_state_dict(s["model"])
    optimizer.load_state_dict(s["optimizer"])
    scheduler.load_state_dict(s["scheduler"])        # same epochs and steps, so the one-cycle schedule continues
    start, best, hist = s["epoch"] + 1, s["best"], s["hist"]
    random.setstate(s["py_rng"]); np.random.set_state(s["np_rng"]); torch.set_rng_state(s["torch_rng"])
    print(f"resumed at epoch {start}")

model.train()
for epoch in range(start, a.epochs):
    t0, losses, kls = time.time(), [], []
    for x, y, idx in train_loader:                  # idx = X.npy row number
        x, y = x.to(device), y.to(device)
        z_s = model(make_input(x))
        z_t = teacher_logits[idx.to(device)] if teacher_logits is not None else torch.zeros_like(z_s)
        loss = distill_loss(z_s, z_t, y, alpha=a.alpha, T=a.T)   # alpha = 0: plain BCE
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())
        if teacher_logits is not None:
            kls.append(teacher_kl(z_s.detach(), z_t, a.T).item())
    aucs = {S: float(roc_auc_score(Y[fold == 9], predict(9, S), average="macro")) for S in eval_sets}
    score = float(np.mean(list(aucs.values())))     # any-lead: mean over the four lead sets
    hist.append({"epoch": epoch, "loss": float(np.mean(losses)), "kl": float(np.mean(kls)) if kls else None,
                 "fold9_macro_auc": aucs, "score": score, "lr": scheduler.get_last_lr()[0],
                 "seconds": round(time.time() - t0)})
    if score > best:
        best = score
        torch.save(model.state_dict(), f"{out}/best.pt")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "epoch": epoch, "best": best, "hist": hist, "py_rng": random.getstate(),
                "np_rng": np.random.get_state(), "torch_rng": torch.get_rng_state()}, last)
    print(json.dumps(hist[-1]), flush=True)

json.dump(hist, open(f"{out}/history.json", "w"), indent=1)
model.load_state_dict(torch.load(f"{out}/best.pt", map_location=device))   # best fold-9 checkpoint, not the last
for f in (9, 10):
    for S in eval_sets:
        np.save(f"{out}/fold{f}_{S}_logits.npy", predict(f, S))
print(f"done: best fold-9 score {best:.4f}; saved logits for {eval_sets} on folds 9 and 10")
