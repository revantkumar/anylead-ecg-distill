"""Numbers the report may cite that the other scripts do not print, all from the saved predictions.

    python src/extra_tests.py              # after README step 6 (a few minutes)

Fold 10 is read only for finished runs, and nothing is re-chosen. Writes to figures/:
    extra_tests.csv        H1, H2 and H3 on seeds 0-2 (the preregistered tests), on seeds 0-4 and on
                           seeds 3-4 alone (both post hoc): the difference, each seed's difference, the
                           95% interval and the interval corrected for testing three hypotheses
                           (Bonferroni, 98.3%), from the same saved patient resamples as evaluate.py,
                           with the seeds averaged within each resample
    extra_settings.csv     every tuning setting of E3 and E5 scored on fold 10 against the seed-0 run
                           without the teacher: E3 against the L1 specialist on macro-AUC, E5 against
                           E4 on the MI output's AUC on lead I (a check made after the results)
    extra_curves.csv       the curve rule of evaluate.py --curve for every run: the gain of the last
                           three epochs over the best before the final fifth, flagged above 0.002, and
                           the best epoch counted from 1; a folder that copies another run (a seed-0
                           winner, or a run kept under a second name) is marked as a copy
    extra_hypertrophy.csv  among no-MI ECGs without ST/T changes, those with hypertrophy minus those
                           without, measured as in mi_gain.py (E5 minus E4, MI on lead I, seeds 0-2)
"""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd

from evaluate import expand, labels, load_logits, metric, resamples
from mi_gain import gains

MI = 1
TESTS = [("H1", "E3", "L1", "E2_L1", "L1", "macro", 0.0),
         ("H2", "E5", "L1", "E2_L1", "L1", "macro", -0.01),
         ("H2", "E5", "L2", "E2_L2", "L2", "macro", -0.01),
         ("H2", "E5", "L3", "E2_L3", "L3", "macro", -0.01),
         ("H2", "E5", "L12", "E1", "L12", "macro", -0.01),
         ("H3", "E5", "L1", "E4", "L1", "MI", 0.0)]
SEED_SETS = [("preregistered", [0, 1, 2]), ("post hoc", [0, 1, 2, 3, 4]), ("post hoc, new seeds only", [3, 4])]
CORRECTED = 100 * 0.05 / 3 / 2                               # two-sided, three hypotheses: 0.83rd percentile


def hypothesis_tests(a, meta, rs):
    n, everything = len(meta), np.arange(len(meta))
    cache = {}

    def scores(model, s, name, k):
        """(full-fold value, one value per resample) for one run, cached."""
        key = (model, s, name, k)
        if key not in cache:
            z = load_logits(a.results, f"{model}_s{k}", 10, s, n)
            cache[key] = (metric(meta, z, everything, name), [metric(meta, z, r, name) for r in rs])
        return cache[key]

    rows = []
    for kind, seeds in SEED_SETS:
        for hyp, ma, sa, mb, sb, name, margin in TESTS:
            per_seed, boot = [], []
            for k in seeds:
                fa, ba = scores(ma, sa, name, k)
                fb, bb = scores(mb, sb, name, k)
                per_seed.append(fa - fb)
                boot.append([None if x is None or y is None else x - y for x, y in zip(ba, bb)])
            ok = [all(b[i] is not None for b in boot) for i in range(len(rs))]
            dist = np.array([np.mean([b[i] for b in boot]) for i in range(len(rs)) if ok[i]])
            lo, hi = np.percentile(dist, [2.5, 97.5])
            clo, chi = np.percentile(dist, [CORRECTED, 100 - CORRECTED])
            rows.append({"seeds": " ".join(map(str, seeds)), "status": kind, "hypothesis": hyp,
                         "comparison": f"{ma} on {sa} minus {mb} on {sb}", "metric": name, "margin": margin,
                         "difference": float(np.mean(per_seed)),
                         "per_seed": " ".join(f"{d:+.4f}" for d in per_seed),
                         "ci95_low": lo, "ci95_high": hi, "ci_corrected_low": clo, "ci_corrected_high": chi,
                         "holds_95": "yes" if lo > margin else "no",
                         "holds_corrected": "yes" if clo > margin else "no",
                         "resamples": int(sum(ok))})
    return pd.DataFrame(rows)


def settings(a, meta):
    everything = np.arange(len(meta))
    score = lambda run, s, name: metric(meta, load_logits(a.results, run, 10, s, len(meta)), everything, name)
    rows = []
    for pattern, base, s, name in [("E3_a*_T*_s0", "E2_L1_s0", "L1", "macro"), ("E5_a*_T*_s0", "E4_s0", "L1", "MI")]:
        b = score(base, s, name)
        for run in expand(a.results, [pattern]):
            v = score(run, s, name)
            rows.append({"setting": run, "against": base, "lead_set": s, "metric": name,
                         "value": v, "baseline": b, "difference": v - b})
    return pd.DataFrame(rows)


def curves(a):
    rows, seen = [], {}
    for run in sorted(os.listdir(a.results)):
        path = os.path.join(a.results, run, "history.json")
        if not os.path.exists(path):
            continue
        digest = hashlib.md5(open(path, "rb").read()).hexdigest()
        hist = json.load(open(path))
        sets = list(hist[0]["fold9_macro_auc"])
        cut = int(round(0.8 * (len(hist) - 1)))
        gain = lambda key: max(key(e) for e in hist[-3:]) - max(key(e) for e in hist[:cut + 1])
        g_mean = gain(lambda e: e["score"])
        g_l1 = gain(lambda e: e["fold9_macro_auc"]["L1"]) if len(sets) > 1 and "L1" in sets else np.nan
        best = max(range(len(hist)), key=lambda i: hist[i]["score"]) + 1
        rows.append({"run": run, "epochs": len(hist), "best_epoch": best, "gain_mean": g_mean, "gain_L1": g_l1,
                     "flagged": "yes" if max(g_mean, np.nan_to_num(g_l1, nan=-1)) > 0.002 else "no",
                     "picked": os.path.exists(os.path.join(a.results, run, "picked.json")), "digest": digest})
    df = pd.DataFrame(rows)
    # Copies share a history: a seed-0 winner (it has picked.json) or a run kept under a second name.
    df["copy_of"] = ""
    for digest, group in df.groupby("digest"):
        if len(group) > 1:
            originals = group[~group.picked].run.tolist() or group.run.tolist()
            for i, r in group.iterrows():
                if r.run != originals[0]:
                    df.loc[i, "copy_of"] = originals[0]
    return df.drop(columns=["digest", "picked"])


def hypertrophy(a, meta, rs):
    pos, neg = meta.MI.values == 1, meta.MI.values == 0
    seeds = [0, 1, 2]
    z4 = [load_logits(a.results, f"E4_s{k}", 10, "L1", len(meta))[:, MI] for k in seeds]
    z5 = [load_logits(a.results, f"E5_s{k}", 10, "L1", len(meta))[:, MI] for k in seeds]
    full = gains(z4, z5, pos, neg, np.arange(len(meta)))
    boot = [gains(z4, z5, pos, neg, r) for r in rs]
    calm = neg & (meta.STTC.values == 0)                       # no MI and no ST/T changes
    has_hyp = meta.HYP.values == 1
    g_with, g_without = calm & has_hyp, calm & ~has_hyp
    diff = [b[1][g_with[r[neg[r]]]].mean() - b[1][g_without[r[neg[r]]]].mean() for b, r in zip(boot, rs)]
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return pd.DataFrame([{"comparison": "no-MI ECGs without ST/T changes: with hypertrophy minus without",
                          "n_with": int(g_with.sum()), "n_without": int(g_without.sum()),
                          "change_with": full[1][g_with[neg]].mean(),
                          "change_without": full[1][g_without[neg]].mean(),
                          "difference": full[1][g_with[neg]].mean() - full[1][g_without[neg]].mean(),
                          "ci95_low": lo, "ci95_high": hi,
                          "n_hypertrophy_with_sttc": int((neg & has_hyp & (meta.STTC.values == 1)).sum()),
                          "n_hypertrophy": int((neg & has_hyp).sum())}])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="figures")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = labels(a.data, 10)
    rs = resamples(meta, a.results, 10, 1000, 0)
    pd.set_option("display.width", 200)
    fmt = lambda v: f"{v:+.4f}"

    t = hypothesis_tests(a, meta, rs)
    t.to_csv(os.path.join(a.out, "extra_tests.csv"), index=False, float_format="%.4f")
    print("Hypothesis tests on fold 10 (corrected = Bonferroni for three hypotheses, 98.3%):")
    cols = ["seeds", "hypothesis", "comparison", "metric", "difference", "ci95_low", "ci95_high",
            "ci_corrected_low", "ci_corrected_high", "holds_95", "holds_corrected"]
    print(t[cols].to_string(index=False, float_format=fmt))
    print("\nEach seed's difference:")
    print(t[["seeds", "hypothesis", "comparison", "per_seed"]].to_string(index=False))

    s = settings(a, meta)
    s.to_csv(os.path.join(a.out, "extra_settings.csv"), index=False, float_format="%.4f")
    print("\nEvery tuning setting on fold 10 against the seed-0 run without the teacher (after the results):")
    for base, g in s.groupby("against", sort=False):
        print(f"  {g.setting.iloc[0].split('_')[0]} against {base} ({g.metric.iloc[0]} on {g.lead_set.iloc[0]}): "
              f"{(g.difference > 0).sum()} of {len(g)} settings above it, {g.difference.min():+.4f} to "
              f"{g.difference.max():+.4f}")

    c = curves(a)
    c.to_csv(os.path.join(a.out, "extra_curves.csv"), index=False, float_format="%.5f")
    trained = c[c.copy_of == ""]
    late = trained.run.str.endswith(("_s3", "_s4"))
    short = trained.epochs == 20
    print("\nCurve rule (flagged = the last three epochs gain more than 0.002), each trained run counted once:")
    print(f"  20-epoch runs, seeds 0-2 and tuning: {(trained[short & ~late].flagged == 'yes').sum()} of "
          f"{(short & ~late).sum()} flagged; seeds 3-4: {(trained[short & late].flagged == 'yes').sum()} of "
          f"{(short & late).sum()}")
    final = c[c.run.isin([f"{m}_s{k}" for m in ("E4", "E5") for k in range(5)] + ["E6_s0"])]
    for _, r in final.iterrows():
        print(f"  {r.run:<7} best epoch {r.best_epoch:>2}, gain {r.gain_mean:+.4f} (mean), {r.gain_L1:+.4f} (L1)"
              + ("  flagged" if r.flagged == "yes" else ""))
    for pattern in ("E4_lr*_wd*_s0", "E5_a*_T*_s0"):
        g = c[c.run.isin(expand(a.results, [pattern]))]
        f = g[g.flagged == "yes"]
        span = f"{f.gain_L1.min():+.4f}" + (f" to {f.gain_L1.max():+.4f}" if len(f) > 1 else "")
        detail = f" ({', '.join(f.run)}; gain on L1 {span})" if len(f) else ""
        print(f"  {pattern}: {len(f)} of {len(g)} flagged{detail}")

    h = hypertrophy(a, meta, rs)
    h.to_csv(os.path.join(a.out, "extra_hypertrophy.csv"), index=False, float_format="%.4f")
    r = h.iloc[0]
    print(f"\n{r.comparison} ({r.n_with} against {r.n_without}): {r.change_with:+.4f} against "
          f"{r.change_without:+.4f}, difference {r.difference:+.4f} (95% interval {r.ci95_low:+.4f} to "
          f"{r.ci95_high:+.4f}); {r.n_hypertrophy_with_sttc} of the {r.n_hypertrophy} no-MI ECGs with "
          "hypertrophy also have ST/T changes")
    print(f"\nsaved to {a.out}/: extra_tests.csv, extra_settings.csv, extra_curves.csv, extra_hypertrophy.csv")


if __name__ == "__main__":
    main()
