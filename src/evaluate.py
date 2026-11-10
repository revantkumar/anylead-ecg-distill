"""Score saved predictions (plan: Evaluation and error analysis). The bootstrap is added in week 4.

    python src/evaluate.py E1_s0 E2_L1_s0 E2_L2_s0 E2_L3_s0             # fold 9 (validation), the default
    python src/evaluate.py E1_s0 E2_L1_s0 E2_L2_s0 E2_L3_s0 --fold 10   # fold 10 (test): finished runs only
    python src/evaluate.py --pick E2_L1_lr0.003_s0 E2_L1_lr0.01_s0 E2_L1_lr0.03_s0 --as E2_L1_s0

For each run and each lead set it was scored on: macro-AUC (the headline number), AUC per class,
average precision (AP) per class, and the MI output's AUC for inferior (IMI) and anteroseptal (ASMI)
MI, where the negatives are the labeled ECGs with no MI (plan: The MI deep dive).
Reads results/<run>/fold<f>_<set>_logits.npy and writes results/scores_fold<f>.csv.
--pick chooses a sweep winner by fold-9 macro-AUC only, never fold 10, and copies its folder
to the seed-0 name, so every seed-0 run name exists.
"""
import argparse
import glob
import json
import os
import re
import shutil

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]   # column order of every saved logits file
SET_ORDER = ["L1", "L2", "L3", "L12"]


def labels(data_dir, fold):
    """The meta.csv rows of one fold, in the same order as the saved logits."""
    meta = pd.read_csv(os.path.join(data_dir, "meta.csv"))
    return meta[meta.strat_fold == fold].reset_index(drop=True)


def lead_sets(results_dir, run, fold):
    """The lead sets a run saved logits for, in L1, L2, L3, L12 order."""
    found = {re.fullmatch(rf"fold{fold}_(L\d+)_logits\.npy", os.path.basename(p)).group(1)
             for p in glob.glob(os.path.join(results_dir, run, f"fold{fold}_L*_logits.npy"))}
    return [s for s in SET_ORDER if s in found]


def load_logits(results_dir, run, fold, lead_set, n_rows):
    z = np.load(os.path.join(results_dir, run, f"fold{fold}_{lead_set}_logits.npy"))
    if z.shape != (n_rows, len(CLASSES)) or not np.isfinite(z).all():
        raise SystemExit(f"{run} fold {fold} {lead_set}: logits of shape {z.shape} (expected ({n_rows}, 5), all finite)")
    return z


def score(meta_f, z):
    """Every metric for one set of logits. AUC and AP depend only on the order of the scores,
    so logits give the same values as probabilities."""
    y = meta_f[CLASSES].values
    out = {"macro_auc": roc_auc_score(y, z, average="macro")}
    for i, c in enumerate(CLASSES):
        out[f"auc_{c}"] = roc_auc_score(y[:, i], z[:, i])
    for i, c in enumerate(CLASSES):
        out[f"ap_{c}"] = average_precision_score(y[:, i], z[:, i])
    no_mi = meta_f.MI.values == 0
    for loc in ("IMI", "ASMI"):            # positives: ECGs with that MI code; negatives: no MI at all
        keep = (meta_f[loc].values == 1) | no_mi
        out[f"auc_{loc}"] = roc_auc_score(meta_f[loc].values[keep], z[keep, CLASSES.index("MI")])
    return out


def score_runs(data_dir, results_dir, runs, fold):
    """One row per (run, lead set) with every metric."""
    meta_f = labels(data_dir, fold)
    rows = []
    for run in runs:
        sets = lead_sets(results_dir, run, fold)
        if not sets:
            raise SystemExit(f"No fold-{fold} logits in {os.path.join(results_dir, run)} (has the run finished?)")
        for s in sets:
            rows.append({"run": run, "set": s, **score(meta_f, load_logits(results_dir, run, fold, s, len(meta_f)))})
    return pd.DataFrame(rows), meta_f


def pick(data_dir, results_dir, runs, as_name):
    """Choose a sweep winner by fold-9 macro-AUC and copy its folder to the seed-0 name."""
    meta_f = labels(data_dir, 9)
    found = []
    for run in runs:
        sets = lead_sets(results_dir, run, 9)
        if len(sets) != 1:
            raise SystemExit(f"{run}: expected fold-9 logits for one lead set, found {sets or 'none'}")
        auc = roc_auc_score(meta_f[CLASSES].values, load_logits(results_dir, run, 9, sets[0], len(meta_f)),
                            average="macro")
        found.append((auc, run))
        print(f"  {run}: fold-9 macro-AUC {auc:.4f}")
    best_auc, best = max(found)
    dest = os.path.join(results_dir, as_name)
    if os.path.exists(dest):
        raise SystemExit(f"{dest} already exists. Delete it first if you really mean to pick again.")
    shutil.copytree(os.path.join(results_dir, best), dest)
    json.dump({"picked_from": best, "chosen_by": "fold-9 macro-AUC", "candidates": {r: a for a, r in found}},
              open(os.path.join(dest, "picked.json"), "w"), indent=1)
    print(f"Winner: {best} ({best_auc:.4f}), copied to {dest}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*", help="run folders under results/, e.g. E1_s0 E2_L2_s0")
    p.add_argument("--fold", type=int, default=9, choices=[9, 10], help="9 = validation (default), 10 = test")
    p.add_argument("--data", default="data")
    p.add_argument("--results", default="results")
    p.add_argument("--pick", nargs="+", metavar="RUN", help="sweep runs to choose between, by fold-9 macro-AUC")
    p.add_argument("--as", dest="as_name", help="seed-0 name for the --pick winner, e.g. E2_L1_s0")
    a = p.parse_args()
    if a.pick:
        if not a.as_name:
            p.error("--pick needs --as, e.g. --as E2_L1_s0")
        return pick(a.data, a.results, a.pick, a.as_name)
    if not a.runs:
        p.error("name at least one run, e.g. E1_s0")
    if a.fold == 10:
        print("Fold 10 is the test set: score finished runs only, and do not re-choose or retrain anything "
              "after seeing these numbers.\n")

    df, meta_f = score_runs(a.data, a.results, a.runs, a.fold)
    name = "validation" if a.fold == 9 else "test"
    print(f"Fold {a.fold} ({name}): {len(meta_f):,} ECGs. AUC is 0.5 for guessing and 1 for perfect.\n")
    auc = df[["run", "set", "macro_auc"] + [f"auc_{c}" for c in CLASSES] + ["auc_IMI", "auc_ASMI"]]
    auc.columns = ["run", "set", "macro-AUC"] + CLASSES + ["IMI", "ASMI"]
    print("AUC (macro, then per class; IMI and ASMI use the MI output):")
    print(auc.to_string(index=False, float_format=lambda v: f"{v:.3f}"), "\n")
    ap = df[["run", "set"] + [f"ap_{c}" for c in CLASSES]]
    ap.columns = ["run", "set"] + CLASSES
    print("Average precision per class (a model that guesses scores the class's share of ECGs:",
          ", ".join(f"{c} {meta_f[c].mean():.2f}" for c in CLASSES) + "):")
    print(ap.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    out = os.path.join(a.results, f"scores_fold{a.fold}.csv")
    df.to_csv(out, index=False, float_format="%.4f")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
