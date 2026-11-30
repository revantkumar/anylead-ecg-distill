"""The preregistered check of the two MI-gain findings on fold 9 (plan: Results; written before it ran).

    python src/mi_confirm.py              # fold 9, seeds 0-2 (a few seconds)
    python src/mi_confirm.py --fold 10    # the same two contrasts on fold 10, where they were found

mi_gain.py found two contrasts on fold 10 after H3 was known. Among the ECGs with no MI, those with ST/T
changes gain more from the teacher (E5 minus E4, the MI output's AUC on lead I) than those without, and
those with a conduction disturbance gain less. This script tests only those two, as written down before
it ran:
    C1  no-MI ECGs with ST/T changes (STTC) minus those without: above 0
    C2  no-MI ECGs with a conduction disturbance (CD) minus those without: below 0
Each no-MI ECG's gain is the share of MI ECGs ranked above it by E5 minus the same for E4, seed k paired
with seed k and averaged over seeds; a group's change is its mean (mi_gain.py explains the split). The
intervals use 1,000 patient resamples of the fold drawn with seed 0, the seeds averaged within each
resample. With a Bonferroni correction for the two tests, a finding is confirmed only if its 97.5% interval
(1.25th to 98.75th percentile) lies wholly on the predicted side of 0. The 95% interval is shown too, and
the whole MI gain on the fold is given as context.

Fold 9 did not produce these findings, but it was used to tune the models and choose their checkpoints,
so a confirmation there supports them without being fully independent.
Writes figures/mi_confirm_fold<fold>.csv.
"""
import argparse
import os

import numpy as np
import pandas as pd

from evaluate import labels, load_logits, resamples
from mi_gain import gains

MI = 1                                                       # the MI column of every logits file
TESTS = [("C1", "STTC", "ST/T changes", "above 0"), ("C2", "CD", "a conduction disturbance", "below 0")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="figures")
    p.add_argument("--fold", type=int, default=9)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    meta = labels(a.data, a.fold)
    n = len(meta)
    pos, neg = meta.MI.values == 1, meta.MI.values == 0
    z4 = [load_logits(a.results, f"E4_s{k}", a.fold, "L1", n)[:, MI] for k in a.seeds]
    z5 = [load_logits(a.results, f"E5_s{k}", a.fold, "L1", n)[:, MI] for k in a.seeds]
    rs = resamples(meta, a.results, a.fold, 1000, 0)
    full = gains(z4, z5, pos, neg, np.arange(n))
    boot = [gains(z4, z5, pos, neg, r) for r in rs]

    whole = np.array([b[0].mean() for b in boot])
    rows = [{"test": "context", "comparison": "whole MI gain on lead I, E5 minus E4", "prediction": "",
             "n_with": int(pos.sum()), "n_without": int(neg.sum()), "change_with": np.nan, "change_without": np.nan,
             "difference": full[0].mean(),
             "ci95_low": np.percentile(whole, 2.5), "ci95_high": np.percentile(whole, 97.5),
             "ci975_low": np.percentile(whole, 1.25), "ci975_high": np.percentile(whole, 98.75), "confirmed": ""}]
    for name, col, label, prediction in TESTS:
        has = meta[col].values == 1
        g_with, g_without = has & neg, ~has & neg
        diff = np.array([b[1][g_with[r[neg[r]]]].mean() - b[1][g_without[r[neg[r]]]].mean()
                         for b, r in zip(boot, rs)])
        lo, hi = np.percentile(diff, [1.25, 98.75])
        rows.append({"test": name, "comparison": f"no-MI ECGs with {label} minus without", "prediction": prediction,
                     "n_with": int(g_with.sum()), "n_without": int(g_without.sum()),
                     "change_with": full[1][g_with[neg]].mean(), "change_without": full[1][g_without[neg]].mean(),
                     "difference": full[1][g_with[neg]].mean() - full[1][g_without[neg]].mean(),
                     "ci95_low": np.percentile(diff, 2.5), "ci95_high": np.percentile(diff, 97.5),
                     "ci975_low": lo, "ci975_high": hi,
                     "confirmed": "yes" if (lo > 0 if prediction == "above 0" else hi < 0) else "no"})
    df = pd.DataFrame(rows)
    out = os.path.join(a.out, f"mi_confirm_fold{a.fold}.csv")
    df.to_csv(out, index=False, float_format="%.4f")

    print(f"Fold {a.fold}, seeds {' '.join(map(str, a.seeds))}: {n:,} ECGs, {int(pos.sum())} with MI and "
          f"{int(neg.sum()):,} without.")
    c = rows[0]
    print(f"Context: the whole MI gain on lead I (E5 minus E4) is {c['difference']:+.4f} "
          f"(95% interval {c['ci95_low']:+.4f} to {c['ci95_high']:+.4f}).")
    for r in rows[1:]:
        print(f"{r['test']}: {r['comparison']} ({r['n_with']:,} against {r['n_without']:,}): "
              f"{r['change_with']:+.4f} against {r['change_without']:+.4f}, difference {r['difference']:+.4f}")
        print(f"    95% interval {r['ci95_low']:+.4f} to {r['ci95_high']:+.4f}; corrected 97.5% interval "
              f"{r['ci975_low']:+.4f} to {r['ci975_high']:+.4f}; predicted {r['prediction']}: "
              f"confirmed {r['confirmed']}")
    if a.fold != 9:
        print(f"Fold {a.fold} is not the preregistered check: on fold 10, where the two contrasts were found, "
              "'confirmed' only repeats them.")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
