"""The lead-reduction gap figure (plan: Experiments, E1 and E2).

    python src/plot_gap.py              # fold 10, seed 0: E1_s0 for 12 leads, E2_L1_s0, E2_L2_s0, E2_L3_s0
    python src/plot_gap.py --fold 9     # the same on the validation fold

Saves figures/gap_fold<f>_s<seed>.png and a .csv with the numbers behind it.
Left: macro-AUC by lead set, next to the public replication (a separate small CNN per lead set,
gray dots) and the PTB-XL benchmark's resnet1d_wang with 12 leads (open circle; PTB-XL v1.0.1).
Right: AUC per class, with MI highlighted. Fold 10 is the test set: draw it from finished runs only.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from evaluate import CLASSES, labels, load_logits, score

SETS = ["L1", "L2", "L3", "L12"]
NAMES = ["Lead I\n(watch)", "I + II", "I + II + V2", "All 12\n(hospital)"]
REPLICATION = {"L1": 0.830, "L2": 0.891, "L12": 0.920}   # macro-AUC (plan: Prior work)
REPLICATION_MI = {"L1": 0.777, "L12": 0.920}             # MI AUC (plan: ECG basics)
BENCHMARK = 0.930                                          # resnet1d_wang, 12 leads, PTB-XL v1.0.1
BLUE, GREY, DARK = "#2a78d6", "#9b9a95", "#262626"
MARKERS = {"NORM": "s", "MI": "o", "STTC": "^", "CD": "D", "HYP": "v"}


def run_name(lead_set, seed):
    return f"E1_s{seed}" if lead_set == "L12" else f"E2_{lead_set}_s{seed}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fold", type=int, default=10, choices=[9, 10])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data", default="data")
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="figures")
    a = p.parse_args()

    meta_f = labels(a.data, a.fold)
    rows = []
    for s in SETS:
        run = run_name(s, a.seed)
        if not os.path.exists(os.path.join(a.results, run, f"fold{a.fold}_{s}_logits.npy")):
            hint = " Pick the L1 sweep winner first (see the README)." if s == "L1" else ""
            raise SystemExit(f"Missing {a.results}/{run}/fold{a.fold}_{s}_logits.npy.{hint}")
        rows.append({"set": s, "run": run, **score(meta_f, load_logits(a.results, run, a.fold, s, len(meta_f)))})
    df = pd.DataFrame(rows)
    df["gap_to_L12"] = df.macro_auc - df.macro_auc.iloc[-1]

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    x = range(len(SETS))
    left.plot(x, df.macro_auc, "-o", color=DARK, lw=2, ms=7, label="ours: E2 specialists, E1 teacher (L12)", zorder=3)
    for i, v in enumerate(df.macro_auc):   # lead I's label goes to the left, clear of the line and the gray dot
        left.annotate(f"{v:.3f}", (i, v), textcoords="offset points", xytext=(-9, 0) if i == 0 else (0, 9),
                      ha="right" if i == 0 else "center", va="center" if i == 0 else "bottom", fontsize=9)
    left.set_xlim(-0.45, 3.3)
    rx = [SETS.index(s) for s in REPLICATION]
    left.scatter(rx, list(REPLICATION.values()), s=45, color=GREY, zorder=2, label="replication: small CNN per lead set")
    left.scatter([3], [BENCHMARK], s=70, facecolors="none", edgecolors=DARK, lw=1.5, zorder=2,
                 label="benchmark resnet1d_wang (v1.0.1)")
    left.set_title(f"Macro-AUC by lead set (fold {a.fold}, seed {a.seed})", fontsize=10)
    left.set_ylabel("macro-AUC")
    left.legend(fontsize=8, loc="lower right", frameon=False)

    # Each class has its own marker shape, named in the legend. Labels at the line ends cannot work
    # here: classes often finish within 0.001 of each other (MI and STTC do at 12 leads). The gray
    # markers are drawn over the MI line so a class that coincides with MI stays visible.
    handles = []
    for c in CLASSES:
        mi = c == "MI"
        ys = df[f"auc_{c}"].values
        right.plot(x, ys, color=BLUE if mi else GREY, lw=2.4 if mi else 1.3, zorder=3 if mi else 2)
        right.plot(x, ys, ls="none", marker=MARKERS[c], ms=6.5 if mi else 5, color=BLUE if mi else GREY,
                   mec="white" if mi else GREY, mew=0.8, zorder=3 if mi else 4)
        handles.append(Line2D([], [], color=BLUE if mi else GREY, lw=2.4 if mi else 1.3, marker=MARKERS[c],
                              ms=6.5 if mi else 5, mec="white" if mi else GREY, mew=0.8, label=c))
    right.scatter([SETS.index(s) for s in REPLICATION_MI], list(REPLICATION_MI.values()), s=40,
                  facecolors="none", edgecolors=BLUE, lw=1.2, zorder=2)
    handles.append(Line2D([], [], ls="none", marker="o", ms=6, mfc="none", mec=BLUE, mew=1.2,
                          label="MI, replication (small CNN)"))
    right.legend(handles=handles, ncol=2, fontsize=8, loc="lower right", frameon=False, columnspacing=1.2)
    right.set_title("AUC by class, same runs (MI highlighted)", fontsize=10)
    right.set_ylabel("AUC")

    for ax in (left, right):
        ax.set_xticks(list(x), NAMES, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e5e1", lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, f"gap_fold{a.fold}_s{a.seed}")
    fig.savefig(out + ".png", dpi=150)
    df.to_csv(out + ".csv", index=False, float_format="%.4f")

    print(f"Fold {a.fold}, seed {a.seed}: macro-AUC and MI AUC by lead set")
    for _, r in df.iterrows():
        print(f"  {r.set:4s} {r.run:9s} macro-AUC {r.macro_auc:.3f} ({r.gap_to_L12:+.3f} vs 12 leads)   MI {r.auc_MI:.3f}")
    gap, gap_mi = -df.gap_to_L12.iloc[0], df.auc_MI.iloc[-1] - df.auc_MI.iloc[0]
    print(f"12 leads minus lead I: {gap:.3f} macro-AUC (replication {REPLICATION['L12'] - REPLICATION['L1']:.3f}), "
          f"{gap_mi:.3f} MI AUC (replication {REPLICATION_MI['L12'] - REPLICATION_MI['L1']:.3f})")
    print(f"saved {out}.png and {out}.csv")


if __name__ == "__main__":
    main()
