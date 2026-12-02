"""The dataset figures for the report and poster (plan: Data pipeline).

    python src/plot_dataset.py

figures/ecg_normal_vs_imi.png: a normal ECG (record 04553) next to an old inferior MI (record 14094),
all 12 leads on one millivolt scale with lead I in blue. Both come from the training folds, have
labels reviewed by a person and no noise notes, carry one diagnosis each, and match on age (55), sex
and recording device. The MI's changes are small and sit in II, III and aVF, which is the project's
challenge: lead I alone sees little of the inferior wall. Backups if a trace looks off: 2286
(normal, age 55) and 4106 (inferior MI, age 60).

figures/folds.png: ECGs per fold once the 411 unlabeled ECGs are dropped, by role.
"""
import argparse
import ast
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wfdb

from prepare_data import find_raw

INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e6e5e1", "#257de0"
ROLE = {"train (folds 1-8)": "#9b9a95", "validation (fold 9)": "#f47230", "test (fold 10)": BLUE}


def ecg_figure(raw, norm, imi, out):
    db = pd.read_csv(os.path.join(raw, "ptbxl_database.csv"), index_col="ecg_id")
    db.scp_codes = db.scp_codes.apply(ast.literal_eval)
    for ecg_id in (norm, imi):
        row = db.loc[ecg_id]
        if row.strat_fold > 8:
            raise SystemExit(f"ecg_id {ecg_id} is in fold {row.strat_fold}; the dataset figure uses training folds only")
        print(f"ecg_id {ecg_id}: fold {row.strat_fold}, age {row.age:.0f}, codes {row.scp_codes}, report: {row.report.strip()}")

    fig, axes = plt.subplots(12, 2, figsize=(6.8, 8.4), sharex=True, sharey=True)   # prints at about 0.7 times this size
    for col, ecg_id in enumerate([norm, imi]):
        signal, info = wfdb.rdsamp(os.path.join(raw, db.loc[ecg_id, "filename_lr"]))
        t = np.arange(signal.shape[0]) / info["fs"]
        for row, name in enumerate(info["sig_name"]):                  # the files' own lead order
            ax = axes[row, col]
            ax.plot(t, signal[:, row] - np.median(signal[:, row]), lw=0.8, color=BLUE if name == "I" else "0.35")
            ax.set_ylabel({"AVR": "aVR", "AVL": "aVL", "AVF": "aVF"}.get(name, name), rotation=0, labelpad=14,
                          fontsize=11, color=INK)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.tick_params(labelsize=10)
        axes[0, col].set_title(["Normal ECG", "Old inferior MI"][col] + f" (ecg_id {ecg_id})", color=INK)
    axes[0, 0].set_yticks([-1, 0, 1])                                   # one mV scale for every panel
    fig.supylabel("mV (each lead centered on its median)", fontsize=11)
    for ax in axes[-1]:
        ax.set_xlabel("seconds", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def folds_figure(meta, out):
    counts = meta.strat_fold.value_counts().sort_index()
    roles = ["train (folds 1-8)"] * 8 + ["validation (fold 9)", "test (fold 10)"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for f, n in counts.items():
        role = roles[f - 1]
        ax.bar(f, n, width=0.8, color=ROLE[role], label=role if f in (1, 9, 10) else None, zorder=2)
        ax.text(f, n + 25, f"{n:,}", ha="center", va="bottom", fontsize=8, color=INK)
    n10 = meta[meta.strat_fold == 10]
    ax.set_title(f"PTB-XL ECGs per fold after dropping the 411 unlabeled ones ({len(meta):,} in all)\ntrain "
                 f"{(meta.strat_fold <= 8).sum():,}, validation {(meta.strat_fold == 9).sum():,}, test {len(n10):,} "
                 f"from {n10.patient_id.nunique():,} patients", loc="left", fontsize=9, color=INK)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("fold (each patient's ECGs stay in one fold)")
    ax.set_ylabel("ECGs")
    ax.set_ylim(0, counts.max() * 1.4)
    ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw", help="the PTB-XL folder (or its parent)")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="figures")
    p.add_argument("--normal", type=int, default=4553)
    p.add_argument("--imi", type=int, default=14094)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ecg_figure(find_raw(a.raw), a.normal, a.imi, os.path.join(a.out, "ecg_normal_vs_imi.png"))
    folds_figure(pd.read_csv(os.path.join(a.data, "meta.csv")), os.path.join(a.out, "folds.png"))
    print(f"saved {a.out}/ecg_normal_vs_imi.png and {a.out}/folds.png")


if __name__ == "__main__":
    main()
