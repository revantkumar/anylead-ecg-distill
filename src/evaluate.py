"""Score saved predictions, pick tuned winners and compare models (plan: Evaluation and error analysis).

    python src/evaluate.py E1_s0 E2_L1_s0 E2_L2_s0 E2_L3_s0             # fold 9 (validation), the default
    python src/evaluate.py E1_s0 E2_L1_s0 E2_L2_s0 E2_L3_s0 --fold 10   # fold 10 (test): finished runs only
    python src/evaluate.py --pick "E2_L1_lr*_wd*_s0" --as E2_L1_s0 --replace
    python src/evaluate.py --flags E2_L1_s0          # prints that run's setting as train.py flags
    python src/evaluate.py --curve E4_lr0.01_wd0.01_s0
    python src/evaluate.py --bootstrap E3 E2_L1 --set L1 --fold 10
    python src/evaluate.py --bootstrap E1 --set L12   # one model's own interval

For each run and each lead set it was scored on: macro-AUC (the headline number), AUC per class,
average precision (AP) per class, and the MI output's AUC for inferior (IMI) and anteroseptal (ASMI)
MI, where the negatives are the labeled ECGs with no MI (plan: The MI deep dive).
Reads results/<run>/fold<f>_<set>_logits.npy and writes results/scores_fold<f>.csv.

--pick chooses a tuning winner by fold-9 macro-AUC only, never fold 10, and copies its folder to the
seed-0 name, so every seed-0 run name exists. Runs scored on several lead sets (the any-lead models)
are ranked by their mean fold-9 macro-AUC over those sets. Patterns such as "E1_lr*_wd*_s0" are
matched against the folders in results/. --replace swaps out an existing seed-0 folder, but only if it
is an earlier pick or one of the candidates is a copy of it, so no training run is lost.

--bootstrap compares model A with model B (or gives one model's own interval) by a paired bootstrap over
patients: the same resamples of the fold's patients are used for every model, drawn once with a fixed
seed and saved in results/. Each model name is a run name without its seed (E5 means E5_s0, E5_s1,
E5_s2). Seed k of A is paired with seed k of B, and the differences are averaged over the seeds within
each resample. The 95% interval is the 2.5th to 97.5th percentile over the resamples. Each test adds a
row to results/bootstrap_fold<f>.csv, or to the file --csv names (README step 6 uses this).
"""
import argparse
import filecmp
import glob
import json
import os
import re
import shutil

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]   # column order of every saved logits file
SET_ORDER = ["L1", "L2", "L3", "L12"]
METRICS = ["macro"] + CLASSES + ["IMI", "ASMI"]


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
    path = os.path.join(results_dir, run, f"fold{fold}_{lead_set}_logits.npy")
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing (has {run} finished, and was it scored on {lead_set}?)")
    z = np.load(path)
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


# ---------------------------------------------------------------- picking a tuning winner

def expand(results_dir, names):
    """Run names, with patterns such as E1_lr*_wd*_s0 matched against the folders in results/."""
    runs = []
    for n in names:
        if any(ch in n for ch in "*?["):
            hits = sorted(os.path.basename(p) for p in glob.glob(os.path.join(results_dir, n)) if os.path.isdir(p))
            if not hits:
                raise SystemExit(f"No run folders match {n} in {results_dir}")
            runs += hits
        else:
            runs.append(n)
    return list(dict.fromkeys(runs))


def pick(data_dir, results_dir, names, as_name, replace=False):
    """Choose a tuning winner by fold-9 macro-AUC (the mean over lead sets for any-lead runs) and copy
    its folder to the seed-0 name."""
    runs = expand(results_dir, names)
    if as_name in runs:
        raise SystemExit(f"{as_name} is one of the candidates; give the candidates their own names")
    meta_f = labels(data_dir, 9)
    y = meta_f[CLASSES].values
    found, sets0 = [], None
    for run in runs:
        sets = lead_sets(results_dir, run, 9)
        if not sets:
            raise SystemExit(f"{run}: no fold-9 logits (has the run finished?)")
        if sets0 is None:
            sets0 = sets
        elif sets != sets0:
            raise SystemExit(f"{run} was scored on {sets}, but {runs[0]} on {sets0}: compare like with like")
        aucs = {s: roc_auc_score(y, load_logits(results_dir, run, 9, s, len(meta_f)), average="macro") for s in sets}
        mean = float(np.mean(list(aucs.values())))
        found.append((mean, run))
        detail = "" if len(sets) == 1 else "  (" + ", ".join(f"{s} {v:.4f}" for s, v in aucs.items()) + ")"
        print(f"  {run}: fold-9 macro-AUC {mean:.4f}{detail}")
    if len(runs) != 9:
        print(f"  Note: {len(runs)} candidate{'' if len(runs) == 1 else 's'}; every model gets 9 settings.")
    best_auc, best = max(found)
    dest = os.path.join(results_dir, as_name)
    if os.path.exists(dest):
        if not replace:
            raise SystemExit(f"{dest} already exists. Add --replace to swap in the new winner.")
        earlier_pick = os.path.exists(os.path.join(dest, "picked.json"))
        kept = any(os.path.exists(os.path.join(results_dir, r, "best.pt")) and os.path.exists(os.path.join(dest, "best.pt"))
                   and filecmp.cmp(os.path.join(results_dir, r, "best.pt"), os.path.join(dest, "best.pt"), shallow=False)
                   for r in runs)
        if not (earlier_pick or kept):
            raise SystemExit(f"{dest} is a training run, and no candidate is a copy of it. Copy it to a candidate "
                             "name first (README, step 0), so it is not lost.")
        shutil.rmtree(dest)
    shutil.copytree(os.path.join(results_dir, best), dest)
    chosen_by = "fold-9 macro-AUC" if len(sets0) == 1 else f"mean fold-9 macro-AUC over {', '.join(sets0)}"
    json.dump({"picked_from": best, "chosen_by": chosen_by, "candidates": {r: a for a, r in found}},
              open(os.path.join(dest, "picked.json"), "w"), indent=1)
    print(f"Winner: {best} ({best_auc:.4f}), copied to {dest}")


def flags(results_dir, run):
    """A run's setting as train.py flags, to train more seeds or a distilled model at that setting."""
    path = os.path.join(results_dir, run, "config.json")
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing")
    cfg = json.load(open(path))
    parts = [f"--max_lr {cfg['max_lr']:g}", f"--weight_decay {cfg.get('weight_decay', 0.01):g}",
             f"--epochs {cfg['epochs']}"]
    if cfg.get("alpha", 0) > 0:
        parts += [f"--alpha {cfg['alpha']:g}", f"--T {cfg['T']:g}"]
    print(" ".join(parts))


def curve(results_dir, run):
    """Fold-9 macro-AUC by epoch, to see whether a run was still improving at its last epoch."""
    path = os.path.join(results_dir, run, "history.json")
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing (has the run finished?)")
    hist = json.load(open(path))
    sets = list(hist[0]["fold9_macro_auc"])
    print("epoch  " + "  ".join(f"{s:>6}" for s in sets) + ("    mean" if len(sets) > 1 else ""))
    for e in hist:
        row = "  ".join(f"{e['fold9_macro_auc'][s]:.4f}" for s in sets)
        print(f"{e['epoch']:5d}  {row}" + (f"  {e['score']:.4f}" if len(sets) > 1 else ""))
    # The one-cycle schedule ends with a tiny learning rate, so the curve should be flat by then.
    # Still rising = the last three epochs beat everything before the final fifth by more than 0.002.
    cut = int(round(0.8 * (len(hist) - 1)))
    for name, key in [("mean" if len(sets) > 1 else sets[0], lambda e: e["score"])] + \
                     ([("L1", lambda e: e["fold9_macro_auc"]["L1"])] if len(sets) > 1 and "L1" in sets else []):
        vals = [key(e) for e in hist]
        gain = max(vals[-3:]) - max(vals[:cut + 1])
        if gain > 0.002:
            verdict = "still rising: consider more epochs"
        elif gain < -0.002:
            verdict = "peaked earlier and fell: the epoch count is enough"
        else:
            verdict = "flat: the epoch count is enough"
        print(f"{name}: the last three epochs gain {gain:+.4f} over epochs 0 to {cut}, {verdict}.")


# ---------------------------------------------------------------- paired patient bootstrap

def fast_auc(y, s):
    """AUC from ranks (Mann-Whitney U), equal to sklearn's roc_auc_score with ties averaged.
    None when y holds only one class, as can happen in a resample."""
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return None
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def metric(meta_f, z, rows, name):
    """macro-AUC, one class's AUC, or the MI output's AUC for IMI or ASMI, on the given rows (repeats kept)."""
    if name in ("IMI", "ASMI"):
        loc = meta_f[name].values[rows]
        keep = (loc == 1) | (meta_f.MI.values[rows] == 0)
        return fast_auc(loc[keep], z[rows][keep, CLASSES.index("MI")])
    y, zz = meta_f[CLASSES].values[rows], z[rows]
    if name == "macro":
        aucs = [fast_auc(y[:, i], zz[:, i]) for i in range(len(CLASSES))]
        return None if any(v is None for v in aucs) else float(np.mean(aucs))
    i = CLASSES.index(name)
    return fast_auc(y[:, i], zz[:, i])


def resamples(meta_f, results_dir, fold, n_boot, boot_seed):
    """n_boot resamples of the fold's patients with replacement, each keeping all ECGs of every drawn
    patient (repeats included). Drawn once and saved, so every model and comparison uses the same ones."""
    path = os.path.join(results_dir, f"bootstrap_fold{fold}_n{n_boot}_seed{boot_seed}.npz")
    if os.path.exists(path):
        with np.load(path) as d:                            # read each array once, not once per resample
            rows, offsets, n_ecgs = d["rows"], d["offsets"], int(d["n_ecgs"])
        if n_ecgs == len(meta_f):
            return [rows[offsets[i]:offsets[i + 1]] for i in range(n_boot)]
    groups = meta_f.groupby("patient_id").indices          # patient -> row positions, sorted by patient
    pids = list(groups)
    rng = np.random.default_rng(boot_seed)
    out = []
    for _ in range(n_boot):
        drawn = rng.integers(0, len(pids), len(pids))
        out.append(np.concatenate([groups[pids[j]] for j in drawn]))
    np.savez(path, rows=np.concatenate(out), offsets=np.cumsum([0] + [len(r) for r in out]), n_ecgs=len(meta_f))
    print(f"Drew {n_boot} resamples of the {len(pids):,} fold-{fold} patients (seed {boot_seed}), saved {path}")
    return out


def bootstrap(data_dir, results_dir, models, sets, seeds, fold, name, margin, n_boot, boot_seed, csv=None):
    meta_f = labels(data_dir, fold)
    rs = resamples(meta_f, results_dir, fold, n_boot, boot_seed)
    everything = np.arange(len(meta_f))
    full, boot = [], []                                     # per model: (seeds,) and (resamples, seeds)
    for m, s in zip(models, sets):
        zs = [load_logits(results_dir, f"{m}_s{k}", fold, s, len(meta_f)) for k in seeds]
        full.append(np.array([metric(meta_f, z, everything, name) for z in zs]))
        boot.append(np.array([[metric(meta_f, z, r, name) for z in zs] for r in rs], dtype=object))
    ok = np.array([all(v is not None for b in boot for v in b[i]) for i in range(n_boot)])
    boot = [b[ok].astype(float) for b in boot]
    what = "macro-AUC" if name == "macro" else (f"AUC of {name}" if name in CLASSES else f"MI-output AUC for {name}")
    label = lambda m, s: f"{m} on {s}"
    print(f"\n{what}, fold {fold}, seeds {' '.join(map(str, seeds))}, {ok.sum()} resamples used, {(~ok).sum()} skipped "
          "(a class with no positives or no negatives)")
    for m, s, f in zip(models, sets, full):
        print(f"  {label(m, s):<16} {f.mean():.4f}" + (f" ± {f.std(ddof=1):.4f} (mean ± SD over seeds)" if len(f) > 1 else ""))
    if len(models) == 1:
        point, dist = full[0].mean(), boot[0].mean(axis=1)
    else:
        point, dist = (full[0] - full[1]).mean(), (boot[0] - boot[1]).mean(axis=1)
    lo, hi = np.percentile(dist, [2.5, 97.5])
    row = {"model_a": models[0], "set_a": sets[0], "model_b": models[1] if len(models) > 1 else "",
           "set_b": sets[1] if len(models) > 1 else "", "metric": name, "fold": fold,
           "seeds": " ".join(map(str, seeds)), "estimate": point, "ci_low": lo, "ci_high": hi,
           "margin": "", "lower_end_above_margin": "", "resamples": int(ok.sum()), "skipped": int((~ok).sum())}
    if len(models) == 1:
        print(f"  95% interval: {lo:.4f} to {hi:.4f}")
    else:
        holds = lo > margin
        row |= {"margin": margin, "lower_end_above_margin": "yes" if holds else "no"}
        print(f"  {label(models[0], sets[0])} minus {label(models[1], sets[1])}: {point:+.4f}, "
              f"95% interval {lo:+.4f} to {hi:+.4f}")
        print(f"  Lower end above {margin:+.2f}: {'yes' if holds else 'no'}")
    out = csv or os.path.join(results_dir, f"bootstrap_fold{fold}.csv")
    pd.DataFrame([row]).to_csv(out, mode="a", header=not os.path.exists(out), index=False, float_format="%.4f")
    print(f"  added to {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*", help="run folders under results/, e.g. E1_s0 E2_L2_s0")
    p.add_argument("--fold", type=int, default=9, choices=[9, 10], help="9 = validation (default), 10 = test")
    p.add_argument("--data", default="data")
    p.add_argument("--results", default="results")
    p.add_argument("--pick", nargs="+", metavar="RUN", help="tuning runs or patterns to choose between, by fold-9 macro-AUC")
    p.add_argument("--as", dest="as_name", help="seed-0 name for the --pick winner, e.g. E2_L1_s0")
    p.add_argument("--replace", action="store_true", help="let --pick swap out an existing seed-0 folder")
    p.add_argument("--flags", metavar="RUN", help="print RUN's setting as train.py flags")
    p.add_argument("--curve", metavar="RUN", help="print RUN's fold-9 macro-AUC by epoch")
    p.add_argument("--bootstrap", nargs="+", metavar="MODEL", help="one or two models, as run names without _s<seed>")
    p.add_argument("--set", dest="lead_set", choices=SET_ORDER, help="lead set to compare on")
    p.add_argument("--set_b", choices=SET_ORDER, help="lead set for the second model, if different")
    p.add_argument("--metric", default="macro", choices=METRICS, help="macro (default), a class, IMI or ASMI")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--margin", type=float, default=0.0, help="the difference must have its lower end above this")
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--boot_seed", type=int, default=0)
    p.add_argument("--csv", help="the file --bootstrap adds its row to (default results/bootstrap_fold<fold>.csv)")
    a = p.parse_args()
    if a.flags:
        return flags(a.results, a.flags)
    if a.curve:
        return curve(a.results, a.curve)
    if a.pick:
        if not a.as_name:
            p.error("--pick needs --as, e.g. --as E2_L1_s0")
        return pick(a.data, a.results, a.pick, a.as_name, a.replace)
    if a.fold == 10:
        print("Fold 10 is the test set: score finished runs only, and do not re-choose or retrain anything "
              "after seeing these numbers.\n")
    if a.bootstrap:
        if len(a.bootstrap) > 2 or not a.lead_set:
            p.error("--bootstrap takes one or two models and needs --set, e.g. --bootstrap E3 E2_L1 --set L1")
        sets = [a.lead_set, a.set_b or a.lead_set][:len(a.bootstrap)]
        return bootstrap(a.data, a.results, a.bootstrap, sets, a.seeds, a.fold, a.metric, a.margin,
                         a.n_boot, a.boot_seed, a.csv)
    if not a.runs:
        p.error("name at least one run, e.g. E1_s0")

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
