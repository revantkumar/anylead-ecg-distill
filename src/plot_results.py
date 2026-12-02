"""Figures and tables for the report from the frozen fold-10 results (plan: Evaluation and error analysis).

    python src/plot_results.py

Run it after README step 5, including the reference and exploratory tests. It reads
results/bootstrap_fold10.csv, the final runs' fold-10 logits, the saved patient resamples and the
runs' history.json, and writes to figures/:

    results_main.png        a: macro-AUC by lead set with 95% intervals; b: each model minus the
                            separate model for that lead set, with the H2 margin (H1 and H2)
    results_table.csv/.tex  macro-AUC of every model on every lead set: mean, SD over seeds, 95% interval
    tests.csv/.tex          every test in bootstrap_fold10.csv, named and in the order the report uses
    ap_L1.png/.csv          average precision per class on lead I: L1 specialist, E4 and E5
    mi_location.png/.csv    the MI output's AUC for inferior and anteroseptal MI on each lead set
    training_curves.png     fold-9 macro-AUC and training loss by epoch for the teacher and E5 (seed 0)
    per_class.csv/.tex      AUC and average precision per class for every model and lead set: mean and SD
                            over seeds (the .tex holds the AUC rows)

The .tex files hold table rows only (columns separated by &), so they drop into the report's own
table environment. They keep 4 decimals, as bootstrap_fold10.csv does, so no number is rounded twice.
Intervals that bootstrap_fold10.csv does not hold (average precision, and MI by
location for one model) come from the same saved resamples, with the three seeds averaged within
each resample. Fold 10 is the test set: this script only reads finished runs and re-chooses nothing.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from evaluate import CLASSES, labels, load_logits, metric, resamples

SETS = ["L1", "L2", "L3", "L12"]
NAMES = ["Lead I", "I + II", "I + II + V2", "All 12"]
SEPARATE = {"L1": "E2_L1", "L2": "E2_L2", "L3": "E2_L3", "L12": "E1"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e5e1"
# The separate models are the neutral reference; the three methods take the first three
# categorical slots of the default palette, which pass the colour-blind checks as a set.
COLOR = {"sep": "#4d4d4d", "E5": "#257de0", "E4": "#f47230", "E3": "#00b894"}
MARKER = {"sep": "s", "E5": "o", "E4": "^", "E3": "D"}
LABEL = {"sep": "Separate models (E2; teacher E1 at 12 leads)", "E3": "Distilled lead-I student (E3)",
         "E4": "Any-lead, no teacher (E4)", "E5": "Any-lead + teacher (E5)"}
SHORT = {"sep": "Separate models (E2, E1)", "E3": "Distilled lead I (E3)", "E4": "Any-lead, no teacher (E4)",
         "E5": "Any-lead + teacher (E5)"}                    # short labels for the figure legends, so they fit a panel
TABLE_ROWS = [("Separate models (E2; E1 at 12 leads)", "sep", "0 1 2"), ("Distilled lead-I student (E3)", "E3", "0 1 2"),
              ("Any-lead, no teacher (E4)", "E4", "0 1 2"), ("Any-lead + teacher (E5)", "E5", "0 1 2"),
              ("E5 without masks (E6, seed 0)", "E6", "0")]


def model_for(key, s):
    """Run name without its seed for a model key on a lead set (None if it is not scored there)."""
    if key == "sep":
        return SEPARATE[s]
    if key == "E3":
        return "E3" if s == "L1" else None
    return key


def tex_num(v, digits=4):
    """A number for LaTeX, with a true minus sign. A value that rounds to zero keeps its sign, so a lower
    end just below 0 prints as -0.0000 and one just above as 0.0000."""
    return f"{v:.{digits}f}".replace("-", "$-$")


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelcolor=INK)


# ---------------------------------------------------------------- the bootstrap table

class Tests:
    """Rows of results/bootstrap_fold10.csv, looked up by what they compare."""

    def __init__(self, results_dir):
        path = os.path.join(results_dir, "bootstrap_fold10.csv")
        if not os.path.exists(path):
            raise SystemExit(f"Missing {path}. Run README step 5 first.")
        self.t = pd.read_csv(path, dtype={"seeds": str, "model_b": str, "set_b": str}).fillna(
            {"model_b": "", "set_b": ""})
        self.missing = []

    def get(self, a, sa, b="", sb="", name="macro", seeds="0 1 2", margin=None):
        t = self.t
        hit = t[(t.model_a == a) & (t.set_a == sa) & (t.model_b == b) & (t.set_b == (sb if b else "")) &
                (t.metric == name) & (t.seeds == seeds)]
        if margin is not None:                  # the same comparison with another margin is another test
            hit = hit[(hit.margin - margin).abs() < 1e-9]
        if hit.empty:
            cmd = f"python src/evaluate.py --bootstrap {a}" + (f" {b}" if b else "") + f" --set {sa}"
            cmd += (f" --set_b {sb}" if b and sb != sa else "") + ("" if name == "macro" else f" --metric {name}")
            cmd += ("" if seeds == "0 1 2" else f" --seeds {seeds}") + (f" --margin {margin}" if margin else "") + " --fold 10"
            self.missing.append(cmd)
            return None
        return hit.iloc[-1]                     # the latest row if a test was run twice


# ---------------------------------------------------------------- scores on the saved resamples

def fast_ap(y, s):
    """Average precision as sklearn's average_precision_score computes it, with tied scores grouped."""
    n1 = int(y.sum())
    if n1 == 0:
        return None
    o = np.argsort(-s, kind="mergesort")
    y, s = y[o], s[o]
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]          # the end of each run of tied scores
    precision, recall = tp[last] / (tp[last] + fp[last]), tp[last] / n1
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def seed_mean(fn, logits, rows_list):
    """fn(z, rows) averaged over seeds, on the full fold and on each resample."""
    everything = np.arange(len(logits[0]))
    full = [fn(z, everything) for z in logits]
    boot = np.array([[fn(z, r) for z in logits] for r in rows_list], dtype=object)
    ok = np.array([all(v is not None for v in b) for b in boot])
    return np.array(full, float), boot[ok].astype(float).mean(axis=1)


def summary(full, dist):
    lo, hi = np.percentile(dist, [2.5, 97.5])
    return {"mean": full.mean(), "sd": full.std(ddof=1) if len(full) > 1 else np.nan, "ci_low": lo, "ci_high": hi}


# ---------------------------------------------------------------- figures

def main_figure(tests, table, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.55))    # about the printed size, so text stays readable
    x = np.arange(len(SETS))
    off = {"sep": -0.21, "E3": -0.07, "E4": 0.07, "E5": 0.21}   # wide enough that no marker hides another
    for key in ("sep", "E4", "E5", "E3"):
        sub = table[table.key == key].set_index("set").reindex(SETS)
        keep = sub["mean"].notna().values
        xs, m = x[keep] + off[key], sub["mean"].values[keep]
        err = np.vstack([m - sub.ci_low.values[keep], sub.ci_high.values[keep] - m])
        a.errorbar(xs, m, yerr=err, fmt="none", ecolor=COLOR[key], elinewidth=1.3, capsize=0, zorder=2)
        a.plot(xs, m, ls="none", color=COLOR[key], marker=MARKER[key], ms=7,   # no lines: they would run
               mec="white", mew=1, zorder=3, label=SHORT[key])           # through the shifted markers
    a.set_xticks(x, NAMES)
    a.set_ylabel("macro-AUC, test fold")
    a.set_title("a  Test macro-AUC (mean of 3 seeds)", loc="left", fontsize=9, color=INK)
    a.legend(fontsize=7.5, loc="lower right", frameon=False)

    pieces = [("E3", "L1", "E3", "E2_L1"), *[("E4", s, "E4", SEPARATE[s]) for s in SETS],
              *[("E5", s, "E5", SEPARATE[s]) for s in SETS]]
    off = {"E3": -0.16, "E4": -0.05, "E5": 0.06}
    for key, s, m_a, m_b in pieces:
        r = tests.get(m_a, s, m_b, s, margin=-0.01 if key != "E3" else None)
        if r is None:
            continue
        xi = SETS.index(s) + off[key]
        b.errorbar([xi], [r.estimate], yerr=[[r.estimate - r.ci_low], [r.ci_high - r.estimate]], fmt=MARKER[key],
                   color=COLOR[key], ms=7, mec="white", mew=1, elinewidth=1.6, capsize=0, zorder=3)
    b.axhline(0, color=MUTED, lw=1, zorder=1)
    b.axhline(-0.01, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    b.text(-0.4, -0.0097, "H2 margin: lower end must stay above −0.01", fontsize=7.5, color=MUTED, va="bottom")
    b.set_xlim(-0.45, 3.35)
    b.set_xticks(x, NAMES)
    b.set_ylabel("difference in macro-AUC")
    b.set_title("b  Minus the separate model", loc="left", fontsize=9, color=INK)
    b.legend(handles=[Line2D([], [], ls="none", marker=MARKER[k], ms=7, color=COLOR[k], mec="white", label=lab)
                      for k, lab in (("E3", "E3 (H1)"), ("E4", "E4, for reference"), ("E5", "E5 (H2)"))],
             fontsize=7.5, loc="lower right", bbox_to_anchor=(1.0, 0.08), frameon=False)
    for ax in (a, b):
        style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def ap_figure(ap, prevalence, out):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    keys = [("sep", "L1 specialist (E2)"), ("E4", LABEL["E4"]), ("E5", LABEL["E5"])]
    w, x = 0.26, np.arange(len(CLASSES))
    for j, (key, lab) in enumerate(keys):
        sub = ap[ap.key == key].set_index("class").reindex(CLASSES)
        xs = x + (j - 1) * (w + 0.01)                   # a small gap between neighbouring bars
        ax.bar(xs, sub["mean"], width=w, color=COLOR[key], label=lab, zorder=2)
        ax.errorbar(xs, sub["mean"], yerr=[sub["mean"] - sub.ci_low, sub.ci_high - sub["mean"]], fmt="none",
                    ecolor=INK, elinewidth=1, capsize=0, zorder=3)
    for i, c in enumerate(CLASSES):
        ax.plot([i - 0.42, i + 0.42], [prevalence[c]] * 2, color=MUTED, lw=1.2, ls=(0, (3, 2)), zorder=4)
    ax.plot([], [], color=MUTED, lw=1.2, ls=(0, (3, 2)), label="a model that guesses (class share)")
    ax.set_xticks(x, CLASSES)
    ax.set_ylim(0, 1)
    ax.set_ylabel("average precision, lead I")
    ax.set_title("Average precision per class on lead I (mean of 3 seeds, 95% interval)", loc="left", fontsize=10)
    ax.legend(fontsize=8, ncol=2, loc="upper right", frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def mi_figure(mi, counts, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), sharey=True)
    x = np.arange(len(SETS))
    off = {"sep": -0.1, "E4": 0.0, "E5": 0.1}
    titles = {"IMI": f"Inferior MI ({counts['IMI']} ECGs)", "ASMI": f"Anteroseptal MI ({counts['ASMI']} ECGs)"}
    for ax, loc in zip(axes, ("IMI", "ASMI")):
        for key in ("sep", "E4", "E5"):
            sub = mi[(mi.key == key) & (mi.location == loc)].set_index("set").reindex(SETS)
            m = sub["mean"].values
            ax.errorbar(x + off[key], m, yerr=[m - sub.ci_low.values, sub.ci_high.values - m], fmt="none",
                        ecolor=COLOR[key], elinewidth=1.3, capsize=0, zorder=2)
            ax.plot(x + off[key], m, ls="none", color=COLOR[key], marker=MARKER[key], ms=7, mec="white", mew=1,
                    zorder=3, label=SHORT[key])
        ax.set_xticks(x, NAMES)
        ax.set_title(titles[loc], loc="left", fontsize=9.5)
        style(ax)
    axes[0].set_ylabel(f"AUC of the MI output\n(against the {counts['none']:,} ECGs with no MI)")
    axes[1].legend(fontsize=8.5, loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def curves_figure(results_dir, out):
    teacher = json.load(open(os.path.join(results_dir, "E1_s0", "history.json")))
    student = json.load(open(os.path.join(results_dir, "E5_s0", "history.json")))
    blues = {"L1": "#9cc4f2", "L2": "#5c9ee8", "L3": "#257de0", "L12": "#14467f"}   # one hue, light to dark
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.0), sharex="col")
    for col, (h, name) in enumerate(((teacher, "Teacher (E1, seed 0)"), (student, "Any-lead + teacher (E5, seed 0)"))):
        ep = [e["epoch"] + 1 for e in h]
        best = max(h, key=lambda e: e["score"])["epoch"] + 1
        top, bottom = axes[0, col], axes[1, col]
        if col == 0:
            top.plot(ep, [e["fold9_macro_auc"]["L12"] for e in h], color=COLOR["sep"], lw=2)
        else:
            for s in SETS:
                v = [e["fold9_macro_auc"][s] for e in h]
                top.plot(ep, v, color=blues[s], lw=2, label=NAMES[SETS.index(s)])
                top.annotate(NAMES[SETS.index(s)], (ep[-1], v[-1]), xytext=(4, 0), textcoords="offset points",
                             va="center", fontsize=8.5, color=INK,
                             bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})   # hides the gridline
        bottom.plot(ep, [e["loss"] for e in h], color=COLOR["sep"] if col == 0 else blues["L3"], lw=2)
        for ax in (top, bottom):
            ax.axvline(best, color=MUTED, lw=1, ls=(0, (2, 2)))
            style(ax)
        top.set_title(f"{name}: best epoch {best}", loc="left", fontsize=9)
        bottom.set_xlabel("epoch")
        bottom.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0, 0].set_ylabel("fold-9 macro-AUC")
    axes[1, 0].set_ylabel("training loss")
    axes[1, 1].set_ylabel("training loss\n(labels + teacher term)")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="figures")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta_f = labels(a.data, 10)
    n = len(meta_f)
    rs = resamples(meta_f, a.results, 10, 1000, 0)
    tests = Tests(a.results)

    def logits(model, s, seeds=(0, 1, 2)):
        return [load_logits(a.results, f"{model}_s{k}", 10, s, n) for k in seeds]

    # 1. Main table: each model on each lead set
    rows = []
    for label, key, seeds in TABLE_ROWS:
        for s in SETS:
            model = model_for(key, s)
            if model is None:
                continue
            ks = [int(k) for k in seeds.split()]
            full = np.array([metric(meta_f, z, np.arange(n), "macro") for z in logits(model, s, ks)])
            r = tests.get(model, s, seeds=seeds)
            rows.append({"model": label, "key": key, "set": s, "run": model, "mean": full.mean(),
                         "sd": full.std(ddof=1) if len(full) > 1 else np.nan,
                         "ci_low": r.ci_low if r is not None else np.nan, "ci_high": r.ci_high if r is not None else np.nan})
            if r is not None and abs(r.estimate - full.mean()) > 1e-4:
                raise SystemExit(f"{model} on {s}: bootstrap_fold10.csv says {r.estimate:.4f}, the logits give "
                                 f"{full.mean():.4f}. Were the runs changed after step 5?")
    table = pd.DataFrame(rows)

    # 2. Every test, named, in report order
    spec = [("H1", "E3 vs L1 specialist", "E3", "L1", "E2_L1", "L1", "macro", "0 1 2", 0.0)]
    spec += [("H2", f"E5 vs {'teacher' if s == 'L12' else s + ' specialist'}", "E5", s, SEPARATE[s], s, "macro", "0 1 2", -0.01)
             for s in SETS]
    spec += [("H3", "E5 vs E4, MI AUC on lead I", "E5", "L1", "E4", "L1", "MI", "0 1 2", 0.0)]
    spec += [("Mask ablation", f"E5 vs E6 on {s}", "E5", s, "E6", s, "macro", "0", 0.0) for s in SETS]
    for who, (i1, i2, a2, a3) in (("Specialists", ("E2_L2", "E2_L1", "E2_L2", "E2_L3")), ("E4", ("E4",) * 4), ("E5", ("E5",) * 4)):
        spec += [("MI location", f"{who}: IMI, I + II vs lead I", i1, "L2", i2, "L1", "IMI", "0 1 2", 0.0),
                 ("MI location", f"{who}: ASMI, I + II + V2 vs I + II", a3, "L3", a2, "L2", "ASMI", "0 1 2", 0.0)]
    spec += [("Reference", f"E4 vs {'teacher' if s == 'L12' else s + ' specialist'}", "E4", s, SEPARATE[s], s, "macro", "0 1 2", -0.01)
             for s in SETS]
    spec += [("Exploratory", f"E5 vs E4 on {s}" + ("" if c == "macro" else f", {c} AUC"), "E5", s, "E4", s, c, "0 1 2", 0.0)
             for s in SETS for c in ["macro"] + CLASSES if not (s == "L1" and c == "MI")]
    test_rows = []
    for group, name, m_a, s_a, m_b, s_b, c, seeds, margin in spec:
        r = tests.get(m_a, s_a, m_b, s_b, c, seeds, margin=margin or None)
        if r is not None:
            test_rows.append({"group": group, "test": name, "metric": c, "seeds": seeds, "estimate": r.estimate,
                              "ci_low": r.ci_low, "ci_high": r.ci_high, "lower_end_above": margin,
                              "holds": r.lower_end_above_margin})   # decided by evaluate.py before rounding
    if tests.missing:
        raise SystemExit("bootstrap_fold10.csv is missing these tests. Run them (README step 5), then this "
                         "script again:\n  " + "\n  ".join(tests.missing))
    tests_df = pd.DataFrame(test_rows)

    # 3. Average precision on lead I, per class
    ap_rows = []
    for key, model in (("sep", "E2_L1"), ("E4", "E4"), ("E5", "E5")):
        zs = logits(model, "L1")
        for i, c in enumerate(CLASSES):
            y = meta_f[c].values
            full, dist = seed_mean(lambda z, r, i=i, y=y: fast_ap(y[r], z[r, i]), zs, rs)
            ap_rows.append({"key": key, "model": model, "class": c, **summary(full, dist)})
    ap = pd.DataFrame(ap_rows)
    prevalence = {c: meta_f[c].mean() for c in CLASSES}

    # 4. MI by location on every lead set
    mi_rows = []
    for key in ("sep", "E4", "E5"):
        for s in SETS:
            zs = logits(model_for(key, s), s)
            for loc in ("IMI", "ASMI"):
                full, dist = seed_mean(lambda z, r, loc=loc: metric(meta_f, z, r, loc), zs, rs)
                mi_rows.append({"key": key, "model": model_for(key, s), "set": s, "location": loc, **summary(full, dist)})
    mi = pd.DataFrame(mi_rows)
    counts = {"IMI": int(meta_f.IMI.sum()), "ASMI": int(meta_f.ASMI.sum()), "none": int((meta_f.MI == 0).sum())}

    # 5. Per class, for every model and lead set: AUC and average precision, mean and SD over seeds
    pc_rows = []
    for label, key, seeds in TABLE_ROWS:
        ks = [int(k) for k in seeds.split()]
        for s in SETS:
            model = model_for(key, s)
            if model is None:
                continue
            zs = logits(model, s, ks)
            for i, c in enumerate(CLASSES):
                for kind, vals in (("auc", [metric(meta_f, z, np.arange(n), c) for z in zs]),
                                   ("ap", [fast_ap(meta_f[c].values, z[:, i]) for z in zs])):
                    vals = np.array(vals)
                    pc_rows.append({"model": label, "key": key, "set": s, "metric": kind, "class": c,
                                    "mean": vals.mean(), "sd": vals.std(ddof=1) if len(vals) > 1 else np.nan})
    per_class = pd.DataFrame(pc_rows)

    # Write everything
    main_figure(tests, table, os.path.join(a.out, "results_main.png"))
    ap_figure(ap, prevalence, os.path.join(a.out, "ap_L1.png"))
    mi_figure(mi, counts, os.path.join(a.out, "mi_location.png"))
    curves_figure(a.results, os.path.join(a.out, "training_curves.png"))
    table.to_csv(os.path.join(a.out, "results_table.csv"), index=False, float_format="%.4f")
    tests_df.to_csv(os.path.join(a.out, "tests.csv"), index=False, float_format="%.4f")
    ap.to_csv(os.path.join(a.out, "ap_L1.csv"), index=False, float_format="%.4f")
    mi.to_csv(os.path.join(a.out, "mi_location.csv"), index=False, float_format="%.4f")
    per_class.to_csv(os.path.join(a.out, "per_class.csv"), index=False, float_format="%.4f")
    with open(os.path.join(a.out, "per_class.tex"), "w") as f:
        f.write("% Model & Lead set & " + " & ".join(CLASSES) + ": AUC, mean of the seeds\n")
        auc = per_class[per_class.metric == "auc"]
        for label, key, _ in TABLE_ROWS:
            for s in SETS:
                cells = auc[(auc.key == key) & (auc.set == s)].set_index("class")
                if cells.empty:
                    continue
                f.write(f"{label} & {NAMES[SETS.index(s)]} & " + " & ".join(tex_num(cells.loc[c, 'mean']) for c in CLASSES)
                        + " \\\\\n")

    with open(os.path.join(a.out, "results_table.tex"), "w") as f:
        f.write("% Model & Lead I & I + II & I + II + V2 & All 12: mean of the seeds [95% interval]\n")
        for label, key, _ in TABLE_ROWS:
            sub = table[table.key == key].set_index("set")
            cells = [f"{tex_num(sub.loc[s, 'mean'])} [{tex_num(sub.loc[s, 'ci_low'])}, {tex_num(sub.loc[s, 'ci_high'])}]"
                     if s in sub.index else "--" for s in SETS]
            f.write(f"{label} & " + " & ".join(cells) + " \\\\\n")
    with open(os.path.join(a.out, "tests.tex"), "w") as f:
        f.write("% Group & Test & Difference & 95% interval & Lower end above & Holds\n")
        for r in tests_df.itertuples():
            f.write(f"{r.group} & {r.test} & {tex_num(r.estimate)} & [{tex_num(r.ci_low)}, {tex_num(r.ci_high)}] & "
                    f"{tex_num(r.lower_end_above, 2)} & {r.holds} \\\\\n")

    print("Macro-AUC on fold 10 (mean ± SD over seeds [95% interval]):")
    for label, key, _ in TABLE_ROWS:
        sub = table[table.key == key].set_index("set")
        cells = [f"{sub.loc[s, 'mean']:.4f}" + ("" if np.isnan(sub.loc[s, "sd"]) else f" ± {sub.loc[s, 'sd']:.4f}")
                 + f" [{sub.loc[s, 'ci_low']:.4f}, {sub.loc[s, 'ci_high']:.4f}]" if s in sub.index else "-" for s in SETS]
        print(f"  {label:38s} " + " | ".join(cells))
    print("\nTests (difference [95% interval], lower end above the margin):")
    for r in tests_df.itertuples():
        print(f"  {r.group:13s} {r.test:40s} {r.estimate:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}]  "
              f"> {r.lower_end_above:+.2f}: {r.holds}")
    print(f"\nsaved to {a.out}/: results_main.png, results_table.csv/.tex, tests.csv/.tex, ap_L1.png/.csv, "
          "mi_location.png/.csv, training_curves.png, per_class.csv/.tex")


if __name__ == "__main__":
    main()
