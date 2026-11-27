"""The batch-norm check (plan: Loss functions, section 3), for an any-lead model that trails a
specialist on fold 9. A diagnostic only: it scores fold 9 and changes no saved result.

    python src/bn_check.py E4_s0 E5_s0

An any-lead model's batch-norm layers keep running averages of statistics from training batches that
mix all four lead sets, and use them at test time even when every input has one lead set. For each run
and lead set, this script recomputes those averages on a copy of the model from one pass over folds
1-8 with only that lead set (batch-norm layers in training mode with momentum None, so a plain average
over the pass; dropout off; no gradients), then scores fold 9 with that lead set. A clear rise on a lead
set means part of its gap comes from the shared statistics. Writes results/bn_check_fold9.csv.
"""
import argparse
import copy
import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from datasets import CLASSES, LEAD_SETS, ECGRows, fixed_mask, student_input
from models import resnet1d_wang


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="any-lead runs, e.g. E4_s0 E5_s0")
    p.add_argument("--data", default="data")
    p.add_argument("--results", default="results")
    p.add_argument("--bs", type=int, default=256)
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    meta = pd.read_csv(os.path.join(a.data, "meta.csv"))
    fold = meta.strat_fold.values
    y9 = meta[CLASSES].values[fold == 9]
    train = DataLoader(ECGRows(a.data, np.where(fold <= 8)[0]), batch_size=a.bs)
    val = DataLoader(ECGRows(a.data, np.where(fold == 9)[0]), batch_size=a.bs)

    rows = []
    for run in a.runs:
        folder = os.path.join(a.results, run)
        cfg = json.load(open(os.path.join(folder, "config.json")))
        if not cfg["kind"].startswith("anylead"):
            raise SystemExit(f"{run} is a {cfg['kind']} run; the check is for any-lead runs")
        nomask = cfg["kind"] == "anylead_nomask"
        model = resnet1d_wang(12 if nomask else 24).to(device)
        model.load_state_dict(torch.load(os.path.join(folder, "best.pt"), map_location=device))
        logged = max(json.load(open(os.path.join(folder, "history.json"))), key=lambda e: e["score"])["fold9_macro_auc"]

        def make_input(x, s):
            m = fixed_mask(s, x.size(0), x.device)
            return x * m[:, :, None] if nomask else student_input(x, m)

        @torch.no_grad()
        def fold9(net, s):
            net.eval()
            z = torch.cat([net(make_input(x.to(device), s)).cpu() for x, _, _ in val]).numpy()
            return float(roc_auc_score(y9, z, average="macro"))

        print(f"{run} ({cfg['kind']}) on {device}: fold-9 macro-AUC as trained, then with batch-norm statistics "
              "recomputed on that lead set alone")
        for s in LEAD_SETS:
            before = fold9(model, s)
            if abs(before - logged[s]) > 2e-3:
                print(f"  note: {s} scores {before:.4f} now but {logged[s]:.4f} in history.json")
            net = copy.deepcopy(model)
            norms = [m for m in net.modules() if isinstance(m, torch.nn.BatchNorm1d)]
            for bn in norms:
                bn.reset_running_stats()
                bn.momentum = None                  # a plain average over the pass
            net.eval()                              # dropout off ...
            for bn in norms:
                bn.train()                          # ... batch norm collecting statistics
            with torch.no_grad():
                for x, _, _ in train:
                    net(make_input(x.to(device), s))
            after = fold9(net, s)
            rows.append({"run": run, "set": s, "as_trained": before, "recomputed": after, "change": after - before})
            print(f"  {s:4s} {before:.4f} -> {after:.4f} ({after - before:+.4f})")
    out = os.path.join(a.results, "bn_check_fold9.csv")
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.4f")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
