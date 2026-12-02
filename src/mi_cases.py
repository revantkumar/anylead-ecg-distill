"""Error analysis: the MI ECGs the any-lead model misses on lead I (plan: The MI deep dive).

    python src/mi_cases.py
    python src/mi_cases.py --strip 12345 --window 1:5 --mark "III:2.3:Q wave" --mark "aVF:2.3:Q wave"

Run it after README step 5; it reads finished runs only. It takes the fold-10 ECGs labeled MI that
E5 seed 0 scores lowest on lead I, as the plan says, and writes to figures/:

    mi_cases.csv           one row per case: its MI codes with the cardiologist's likelihood (0 to 100),
                           PTB-XL's MI location, E5's MI probability on each lead set, E4 and the L1
                           specialist on lead I, the teacher on 12 leads, the signal-quality notes,
                           the infarction stage and the report
    mi_cases.png           each case's lead I, which is all the model saw, next to a lead that shows
                           its MI location
    mi_strip_<ecg_id>.png  one case on the leads of its MI location, for annotating (--strip, --mark);
                           by default the lowest-scored inferior MI that E5 catches once lead II is added
    mi_by_location.csv     by MI location (inferior, anterior, both, or lateral or posterior only, which
                           together cover every MI ECG once): the MI output's AUC on lead I for E4 and E5 and their
                           difference (how the teacher's MI gain splits by location), and the share of MI
                           ECGs that E5 flags on each lead set at a 10% false-alarm rate set on fold 9
    mi_thresholds.csv      those thresholds for each seed and lead set, as an MI logit and as a probability

The likely reason for each miss (location, weak label, or hard even with 12 leads) is a judgement made
by looking at the strips; the table holds the evidence. PTB-XL groups the MI codes into four locations
(inferior, anterior, lateral, posterior). Inferior MI shows mainly in II, III and aVF, which lead I does
not see. The noise notes are ptbxl_database.csv's baseline_drift, static_noise, burst_noise and
electrodes_problems. The AUCs use the 1,608 fold-10 ECGs with no MI as negatives and the saved
patient resamples for 95% intervals, with the three seeds averaged within each resample.
"""
import argparse
import ast
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from evaluate import fast_auc, labels, load_logits, resamples
from prepare_data import LEADS, find_raw

SETS = ["L1", "L2", "L3", "L12"]
NAMES = {"L1": "lead I", "L2": "I + II", "L3": "I + II + V2", "L12": "all 12"}
MI = 1                                                       # the MI column of every logits file
SEEDS = [0, 1, 2]
NOISE = ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]
LOCATION = {"IMI": "inferior", "AMI": "anterior", "LMI": "lateral", "PMI": "posterior"}
# The leads that show each location: inferior II, III, aVF; anterior V1-V3; lateral aVL, V5, V6;
# posterior shows as mirror-image changes in V1-V3
LOCATION_LEADS = {"IMI": ["II", "III", "AVF"], "AMI": ["V1", "V2", "V3"], "LMI": ["AVL", "V5", "V6"],
                  "PMI": ["V1", "V2", "V3"]}
SHOWN = {"IMI": "AVF", "AMI": "V2", "LMI": "V6", "PMI": "V2"}   # one lead per location for the case grid
INK, MUTED, BLUE, PAPER_MAJOR, PAPER_MINOR = "#191919", "#666666", "#257de0", "#efc9c9", "#f8e8e8"


def lead_label(name):
    return {"AVR": "aVR", "AVL": "aVL", "AVF": "aVF"}.get(name, name)


def display(signal):
    """A lead for display only: baseline wander removed by the usual two median filters (0.2 s, then
    0.6 s, at 100 Hz). The models saw the raw signal."""
    baseline = median_filter(median_filter(signal, size=21, mode="nearest"), size=61, mode="nearest")
    return signal - baseline


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def ecg_paper(ax, seconds=10.0, minor=True):
    """ECG paper: 0.2 s and 0.5 mV major lines, 0.04 s and 0.1 mV minor lines."""
    lo, hi = ax.get_ylim()
    if minor:
        for t in np.arange(0, seconds + 1e-9, 0.04):
            ax.axvline(t, color=PAPER_MINOR, lw=0.4, zorder=0)
        for v in np.arange(np.floor(lo * 10) / 10, hi, 0.1):
            ax.axhline(v, color=PAPER_MINOR, lw=0.4, zorder=0)
    for t in np.arange(0, seconds + 1e-9, 0.2):
        ax.axvline(t, color=PAPER_MAJOR, lw=0.6, zorder=0)
    for v in np.arange(np.floor(lo * 2) / 2, hi, 0.5):
        ax.axhline(v, color=PAPER_MAJOR, lw=0.6, zorder=0)
    ax.set_xlim(0, seconds)
    ax.set_ylim(lo, hi)
    ax.tick_params(labelsize=7, colors=MUTED, labelcolor=INK)
    for side in ax.spines.values():
        side.set_visible(False)


def main_location(subclasses):
    """The location shown for a case: inferior first, as lead I sees it least."""
    for s in ("IMI", "AMI", "LMI", "PMI"):
        if s in subclasses:
            return s
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10, help="how many of the lowest-scored MI ECGs to review")
    p.add_argument("--seed", type=int, default=0, help="the E5 seed whose lead-I scores pick the cases")
    p.add_argument("--data", default="data")
    p.add_argument("--raw", default="data/raw", help="the PTB-XL folder (or its parent), for the metadata")
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="figures")
    p.add_argument("--strip", type=int, help="ecg_id of the case to draw on its own (default: the lowest-scored "
                                             "inferior MI that E5 catches once lead II is added)")
    p.add_argument("--mark", action="append", default=[], metavar="LEAD:SECONDS:TEXT",
                   help='an arrow on the strip, e.g. "III:2.3:Q wave" (repeat for more)')
    p.add_argument("--window", default="0:10", metavar="START:END", help="seconds of the strip to draw, e.g. 1:5")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    meta = pd.read_csv(os.path.join(a.data, "meta.csv"))
    meta_f, meta_9 = labels(a.data, 10), labels(a.data, 9)
    rows_x = np.where(meta.strat_fold.values == 10)[0]        # fold 10's rows in X.npy, in logits order
    n = len(meta_f)
    raw = find_raw(a.raw)
    db = pd.read_csv(os.path.join(raw, "ptbxl_database.csv"), index_col="ecg_id")
    scp = pd.read_csv(os.path.join(raw, "scp_statements.csv"), index_col=0)
    mi_codes = scp[scp.diagnostic_class == "MI"].diagnostic_subclass.to_dict()   # code -> IMI, AMI, LMI or PMI
    codes = db.loc[meta_f.ecg_id, "scp_codes"].apply(ast.literal_eval).values
    subclasses = [sorted({mi_codes[c] for c in d if c in mi_codes}) for d in codes]

    def logits(run, s, fold=10):
        return load_logits(a.results, run, fold, s, n if fold == 10 else len(meta_9))

    is_mi, no_mi = meta_f.MI.values == 1, meta_f.MI.values == 0
    e5 = {s: logits(f"E5_s{a.seed}", s)[:, MI] for s in SETS}
    order = np.argsort(e5["L1"][is_mi])[:a.n]
    cases = np.where(is_mi)[0][order]                         # positions in fold 10, lowest lead-I score first

    # 1. The cases
    out_rows = []
    for rank, i in enumerate(cases, 1):
        eid = int(meta_f.ecg_id[i])
        info = db.loc[eid]
        mi_list = ", ".join(f"{c} {v:.0f}" for c, v in codes[i].items() if c in mi_codes)
        other = [c for c in ("NORM", "STTC", "CD", "HYP") if meta_f[c][i] == 1]
        row = {"rank": rank, "ecg_id": eid, "patient_id": int(meta_f.patient_id[i]), "age": info.age,
               "sex": "male" if info.sex == 0 else "female", "mi_codes": mi_list,
               "location": ", ".join(LOCATION[s] for s in subclasses[i]) or "none listed",
               "other_classes": ", ".join(other) or "none"}
        for s in SETS:
            row[f"E5_p_{s}"] = sigmoid(e5[s][i])
            row[f"E5_pct_{s}"] = (e5[s][no_mi] < e5[s][i]).mean()    # share of no-MI ECGs scored lower
        row["E4_p_L1"] = sigmoid(logits(f"E4_s{a.seed}", "L1")[i, MI])
        row["E2_L1_p"] = sigmoid(logits(f"E2_L1_s{a.seed}", "L1")[i, MI])
        row["teacher_p_L12"] = sigmoid(logits(f"E1_s{a.seed}", "L12")[i, MI])
        row["noise"] = "; ".join(f"{c} {str(info[c]).strip(' ,')}".strip() for c in NOISE
                                 if isinstance(info[c], str)) or "none"
        row["extra_beats"] = info.extra_beats if isinstance(info.extra_beats, str) else ""
        row["infarction_stage"] = info.infarction_stadium1 if isinstance(info.infarction_stadium1, str) else ""
        row["heart_axis"] = info.heart_axis if isinstance(info.heart_axis, str) else ""
        row["report"] = " ".join(str(info.report).split())
        out_rows.append(row)
    cases_df = pd.DataFrame(out_rows)
    cases_df.to_csv(os.path.join(a.out, "mi_cases.csv"), index=False, float_format="%.3f")

    # 2. By MI location: how the teacher's gain on lead I splits, and what each lead set catches
    rs = resamples(meta_f, a.results, 10, 1000, 0)
    sub = [set(s) for s in subclasses]
    groups = {"inferior, not anterior": np.array(["IMI" in s and "AMI" not in s for s in sub]),   # together these
              "anterior, not inferior": np.array(["AMI" in s and "IMI" not in s for s in sub]),   # four cover every
              "inferior and anterior": np.array([{"IMI", "AMI"} <= s for s in sub]),             # MI ECG once
              "lateral or posterior only": np.array([bool(s) and not s & {"IMI", "AMI"} for s in sub]),
              "every MI": is_mi.copy()}
    zs = {(m, k): logits(f"{m}_s{k}", "L1")[:, MI] for m in ("E4", "E5") for k in SEEDS}
    # Thresholds at a 10% false-alarm rate: the 90th percentile of fold 9's no-MI scores, per seed and lead set
    no_mi_9 = meta_9.MI.values == 0
    thr = {(s, k): np.quantile(logits(f"E5_s{k}", s, fold=9)[no_mi_9, MI], 0.9) for s in SETS for k in SEEDS}
    pd.DataFrame([{"seed": k, "lead_set": NAMES[s], "logit": thr[s, k], "probability": sigmoid(thr[s, k])}
                  for k in SEEDS for s in SETS]).to_csv(os.path.join(a.out, "mi_thresholds.csv"), index=False,
                                                       float_format="%.4f")
    z5 = {(s, k): logits(f"E5_s{k}", s)[:, MI] for s in SETS for k in SEEDS}
    loc_rows = []
    for name, pos in groups.items():
        pos = pos & is_mi

        def auc(z, r, pos=pos):
            keep = pos[r] | no_mi[r]
            return fast_auc(pos[r][keep].astype(int), z[r][keep])
        full = {m: np.array([auc(zs[m, k], np.arange(n)) for k in SEEDS]) for m in ("E4", "E5")}
        diff = np.array([np.mean([auc(zs["E5", k], r) - auc(zs["E4", k], r) for k in SEEDS]) for r in rs])
        lo, hi = np.percentile(diff, [2.5, 97.5])
        row = {"location": name, "n_ecgs": int(pos.sum()), "E4_auc_L1": full["E4"].mean(),
               "E5_auc_L1": full["E5"].mean(), "E5_minus_E4": (full["E5"] - full["E4"]).mean(),
               "ci_low": lo, "ci_high": hi}
        for s in SETS:
            row[f"E5_flagged_{s}"] = np.mean([(z5[s, k][pos] > thr[s, k]).mean() for k in SEEDS])
        loc_rows.append(row)
    loc_df = pd.DataFrame(loc_rows)
    loc_df.to_csv(os.path.join(a.out, "mi_by_location.csv"), index=False, float_format="%.4f")

    # 3. The case grid: lead I next to one lead of the case's MI location
    X = np.load(os.path.join(a.data, "X.npy"), mmap_mode="r")
    t = np.arange(1000) / 100
    fig, axes = plt.subplots(len(cases), 2, figsize=(13, 1.55 * len(cases)), sharex=True, squeeze=False)
    for r, (i, row) in enumerate(zip(cases, out_rows)):
        sig = np.asarray(X[rows_x[i]])
        loc = main_location(subclasses[i])
        shown = ["I", SHOWN[loc] if loc else "II"]
        traces = [display(sig[:, LEADS.index(name)]) for name in shown]
        lim = max(1.0, np.ceil(2 * max(np.abs(tr).max() for tr in traces)) / 2 + 0.25)   # no beat clipped
        for c, (name, tr) in enumerate(zip(shown, traces)):
            ax = axes[r, c]
            ax.set_ylim(-lim, lim)
            ax.plot(t, tr, color=BLUE if name == "I" else INK, lw=0.8, zorder=2)
            ecg_paper(ax, minor=False)
            ax.text(0.05, lim * 0.92, lead_label(name), va="top", fontsize=8, fontweight="bold", color=INK)
        noise = "" if row["noise"] == "none" else "  ·  noise noted"
        axes[r, 0].set_title(f"{row['rank']}. ecg_id {row['ecg_id']}: {row['location']} ({row['mi_codes']}){noise}",
                             loc="left", fontsize=8.5, color=INK)
        axes[r, 1].set_title("E5's MI probability: " + ", ".join(f"{NAMES[s]} {row[f'E5_p_{s}']:.2f}" for s in SETS),
                             loc="left", fontsize=8.5, color=INK)
    for ax in axes[-1]:
        ax.set_xlabel("seconds", fontsize=8)
    fig.suptitle(f"The {len(cases)} fold-10 MI ECGs that E5 (seed {a.seed}) scores lowest on lead I: lead I (blue) "
                 "and a lead that shows the MI location (mV; baseline wander removed for display)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "mi_cases.png"), dpi=170)
    plt.close(fig)

    # 4. One case on its own, for annotating
    if a.strip is None:   # default: the lowest-scored inferior MI that E5 catches once lead II is added
        caught = [row["ecg_id"] for i, row in zip(cases, out_rows) if "IMI" in subclasses[i] and row["E5_p_L2"] >= 0.5]
        a.strip = caught[0] if caught else out_rows[0]["ecg_id"]
    where = np.where(meta_f.ecg_id.values == a.strip)[0]
    if len(where) == 0:
        raise SystemExit(f"ecg_id {a.strip} is not in fold 10")
    i = int(where[0])
    sig = np.asarray(X[rows_x[i]])
    loc = main_location(subclasses[i])
    shown = ["I"] + (LOCATION_LEADS[loc] if loc else ["II", "III", "AVF"])
    traces = {name: display(sig[:, LEADS.index(name)]) for name in shown}
    try:
        start, end = (float(v) for v in a.window.split(":"))
    except ValueError:
        raise SystemExit(f'--window "{a.window}" should look like "1:5" (seconds)')
    span = (t >= start) & (t < end)
    lim = max(1.0, np.ceil(2 * max(np.percentile(np.abs(tr[span]), 99.5) for tr in traces.values())) / 2 + 0.25,
              max(np.abs(tr[span]).max() for tr in traces.values()) + 0.1)   # no beat clipped
    # ECG paper proportions: 1 mV as tall as 0.4 s is wide, so each 0.2 s by 0.5 mV box is square
    width = max(9.0, 3 + 1.0 * (end - start))
    row = (width - 1.3) * (2 * lim * 0.4) / (end - start) + 0.45
    fig, axes = plt.subplots(len(shown), 1, figsize=(width, row * len(shown) + 1.0), sharex=True)
    for ax, name in zip(axes, shown):
        ax.set_ylim(-lim, lim)
        ax.plot(t[span], traces[name][span], color=BLUE if name == "I" else INK, lw=1, zorder=2)
        ecg_paper(ax, seconds=end)
        ax.tick_params(labelsize=11)     # the strip prints at about 0.6 times its drawn size
        ax.set_xlim(start, end)
        ax.set_aspect(0.4, adjustable="box")
        ax.text(start + 0.05, lim * 0.92, lead_label(name), va="top", fontsize=14, fontweight="bold", color=INK)
        ax.set_ylabel("mV", fontsize=12, color=MUTED)
    for m in a.mark:
        try:
            name, sec, text = m.split(":", 2)
            sec = float(sec)
        except ValueError:
            raise SystemExit(f'--mark "{m}" should look like "III:2.3:Q wave"')
        key = {"aVR": "AVR", "aVL": "AVL", "aVF": "AVF"}.get(name, name.upper())
        if key not in traces:
            raise SystemExit(f"--mark {m}: lead {name} is not on this strip ({', '.join(map(lead_label, shown))})")
        ax = axes[shown.index(key)]
        y = traces[key][min(int(round(sec * 100)), 999)]
        ax.annotate(text, (sec, y), xytext=(sec + 0.15, lim * 0.75), fontsize=13, color=INK, zorder=4,
                    arrowprops={"arrowstyle": "->", "color": INK, "lw": 1})
    probs = ", ".join(f"{NAMES[s]} {sigmoid(e5[s][i]):.2f}" for s in SETS)
    codes_text = ", ".join(f"{c} {v:.0f}" for c, v in codes[i].items() if c in mi_codes)
    axes[0].set_title(f"ecg_id {a.strip}: {', '.join(LOCATION[s] for s in subclasses[i]) or 'MI'} MI "
                      f"(code and likelihood: {codes_text})\nE5's MI probability: {probs}", loc="left", fontsize=14,
                      color=INK)
    axes[-1].set_xlabel("seconds\nsmall box 0.04 s and 0.1 mV, large box 0.2 s and 0.5 mV\n"
                        "baseline wander removed for display", fontsize=13)
    fig.tight_layout()
    strip_path = os.path.join(a.out, f"mi_strip_{a.strip}.png")
    fig.savefig(strip_path, dpi=200)
    plt.close(fig)

    # Summary
    print(f"The {len(cases)} fold-10 MI ECGs that E5 seed {a.seed} scores lowest on lead I:")
    for row in out_rows:
        print(f"  {row['rank']:2d}. ecg_id {row['ecg_id']:5d}  {row['location']:20s} {row['mi_codes']:22s} "
              f"E5 p(MI) " + " ".join(f"{row[f'E5_p_{s}']:.2f}" for s in SETS) +
              f"  teacher {row['teacher_p_L12']:.2f}  noise: {row['noise']}")
        print(f"      report: {row['report'][:110]}")
    share_noise = np.mean([any(isinstance(db.loc[e, c], str) for c in NOISE) for e in meta_f.ecg_id[is_mi]])
    print(f"Noise notes: {sum(r['noise'] != 'none' for r in out_rows)} of these {len(cases)}, against "
          f"{share_noise:.0%} of all {is_mi.sum()} fold-10 MI ECGs")
    print("\nBy MI location (fold 10; AUC of the MI output against the ECGs with no MI; flagged = share above "
          "a 10% false-alarm threshold set on fold 9; means over 3 seeds):")
    for r in loc_df.itertuples():
        print(f"  {r.location:26s} n={r.n_ecgs:3d}  lead-I AUC E4 {r.E4_auc_L1:.3f}  E5 {r.E5_auc_L1:.3f}  "
              f"difference {r.E5_minus_E4:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}]  flagged by E5: " +
              ", ".join(f"{NAMES[s]} {getattr(r, f'E5_flagged_{s}'):.0%}" for s in SETS))
    if a.seed in SEEDS:
        print(f"E5 seed {a.seed}'s 10% false-alarm thresholds (MI probability, set on fold 9): " +
              ", ".join(f"{NAMES[s]} {sigmoid(thr[s, a.seed]):.2f}" for s in SETS))
    print(f"\nsaved {a.out}/mi_cases.csv, mi_cases.png, mi_by_location.csv, mi_thresholds.csv and {strip_path}")


if __name__ == "__main__":
    main()
