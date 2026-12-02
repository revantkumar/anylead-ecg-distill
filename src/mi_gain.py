"""How the teacher's MI gain on lead I (H3) splits over the test ECGs, and what it changes in the model.

    python src/mi_gain.py                  # the split of the gain, from the saved predictions (seconds)
    python src/mi_gain.py --saliency       # also where on the heartbeat E4 and E5 look (a few minutes)
    python src/mi_gain.py --seeds 3 4 --saliency --out figures/seeds34   # the same on other seeds, in another folder

Run it after README step 5; it reads finished runs only. H3 compares the any-lead model with the
teacher (E5) and without it (E4) on lead I by the MI output's AUC: the 550 fold-10 ECGs with MI against
the 1,608 with no MI. An AUC is the share of (MI, no-MI) pairs put in the right order, so its gain splits
exactly over the ECGs. An MI ECG gains the share of no-MI ECGs it now outranks, a no-MI ECG the share of
MI ECGs that now outrank it, and on either side the average over all its ECGs is the whole gain. A
group's sum, divided by the size of its side, is its contribution, so the groups of one split add up to
the whole gain. A group's mean is its own AUC change: the group against every ECG of the other side.
E5 seed k is paired with E4 seed k and the seeds are averaged; the 95% intervals use the saved patient
resamples, with the seeds averaged within each resample, as everywhere else.

The splits were chosen after H3 was known, so they are exploratory:
    MI ECGs     the cardiologist's likelihood of the ECG's MI code (the highest if it has several), whether
                the 12-lead teacher flags it, its MI location, and whether it also has ST/T changes
                (STTC), a conduction disturbance (CD) or hypertrophy (HYP)
    no-MI ECGs  whether the teacher flags it (a false alarm of the teacher), and each of its classes
"The teacher flags it" uses the MI logits of the teacher seeds that match the seeds analyzed, averaged,
above the 90th percentile of the same on fold 9's no-MI ECGs, so a 10% false-alarm rate set on fold 9;
these groups therefore differ a little between seed sets.

Writes to figures/ (or the folder given by --out):
    mi_gain_split.csv    one row per group of each split: its ECGs and share of its side, E4's and E5's
                         AUC for the group, the change with its 95% interval, and the group's
                         contribution to the whole gain with its interval
    mi_gain_split.png    each group's own change for the main splits; the whole gain is their average
                         weighted by group size
    mi_gain_contrasts.csv every pair of groups within a split: the difference of their changes on the
                         same resamples, with its 95% interval and the interval corrected for testing
                         every contrast in the file (Bonferroni). Compare groups this way, not by
                         which group's interval includes 0.
    mi_gain_teacher.csv  how closely each lead-I model's MI scores follow its own teacher seed's 12-lead
                         MI scores (Spearman rank correlation over the fold-10 ECGs)
    mi_saliency.csv/.png with --saliency: gradient times input of the MI output on lead I, lined up on
                         each beat's R peak; the share of its size in four parts of the beat, for MI
                         ECGs and for no-MI ECGs with ST/T changes. The parts are fixed windows at
                         100 Hz, not adjusted for heart rate, and differ in width, so compare E4 with
                         E5 within a part. One more row covers the end of the QRS and the J point
                         (+0.03 to +0.08 s), a window chosen after seeing the figure. Each seed's share
                         is listed too.
"""
import argparse
import ast
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator
from scipy.stats import spearmanr

from evaluate import labels, load_logits, resamples
from mi_cases import display
from plot_results import COLOR, GRID, INK, MUTED, style
from prepare_data import find_raw

MI = 1                                                       # the MI column of every logits file
OTHER = {"STTC": "ST/T changes", "CD": "conduction disturbance", "HYP": "hypertrophy", "NORM": "normal"}
WINDOW = np.arange(-30, 51)                                  # samples around the R peak: -0.30 s to +0.50 s
PARTS = [("P wave and PR", -30, -7), ("QRS", -6, 6), ("ST segment", 7, 20), ("T wave", 21, 50)]
JPOINT = ("end of QRS and J point (window chosen after seeing the figure)", 3, 8)   # in the table only


def ranks_won(z, mine, theirs):
    """For each ECG in `mine`: the share of `theirs` it is ranked on the right side of, ties counting half.
    MI ECGs should score above no-MI ECGs, so pass mine=MI for them and flip the sign of z for no-MI."""
    other = np.sort(z[theirs])
    return (np.searchsorted(other, z[mine], "left") + np.searchsorted(other, z[mine], "right")) / 2 / len(other)


def gains(z4, z5, pos, neg, rows):
    """Per ECG instance of `rows` (repeats kept): E5's minus E4's share won, averaged over seeds.
    Returns (MI side, no-MI side); each side's mean is the AUC gain on those rows."""
    p, q = rows[pos[rows]], rows[neg[rows]]
    gp = np.mean([ranks_won(b, p, q) - ranks_won(a, p, q) for a, b in zip(z4, z5)], axis=0)
    gq = np.mean([ranks_won(-b, q, p) - ranks_won(-a, q, p) for a, b in zip(z4, z5)], axis=0)
    return gp, gq


def auc_side(zs, pos, neg, mask, side):
    """The AUC of one group against every ECG of the other side, averaged over seeds."""
    if side == "MI":
        return np.mean([ranks_won(z, pos & mask, neg).mean() for z in zs])
    return np.mean([ranks_won(-z, neg & mask, pos).mean() for z in zs])


SHOWN_AS = {("MI", "100"): "label likelihood 100", ("MI", "50 or 80"): "likelihood 50 or 80",
            ("MI", "15 or 35"): "likelihood 15 or 35", ("no MI", "teacher flags it"): "teacher flags it (false alarm)",
            ("no MI", "with STTC"): "with ST/T changes", ("no MI", "without STTC"): "without ST/T changes",
            ("no MI", "with HYP"): "with hypertrophy", ("no MI", "without HYP"): "without hypertrophy",
            ("no MI", "with CD"): "with conduction disturbance", ("no MI", "without CD"): "without conduction dist."}


def split_figure(df, total, counts, n_seeds, out):
    shown = [("MI", "label likelihood"), ("MI", "teacher on 12 leads"),
             ("no MI", "teacher on 12 leads"), ("no MI", "ST/T changes"), ("no MI", "hypertrophy"),
             ("no MI", "conduction disturbance")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True)
    titles = {"MI": "a  ECGs with MI ({n:,}): E5 ranks them higher",
              "no MI": "b  ECGs with no MI ({n:,}): E5 ranks them lower"}
    for ax, side in zip(axes, ("MI", "no MI")):
        y, ticks, names = 0, [], []
        for s, split in shown:
            if s != side:
                continue
            sub = df[(df.side == side) & (df.split == split)]
            for _, r in sub.iterrows():
                ax.barh(y, r.change, height=0.62, color=COLOR["E5"], zorder=2)
                ax.errorbar(r.change, y, xerr=[[r.change - r.change_ci_low], [r.change_ci_high - r.change]],
                            fmt="none", ecolor=INK, elinewidth=1, capsize=0, zorder=3)
                ticks.append(y)
                names.append(f"{SHOWN_AS.get((side, r.group), r.group)} ({r.n_ecgs:,})")
                y += 1
            y += 0.6                                         # a gap between splits
        ax.axvline(0, color=INK, lw=0.8, zorder=1)
        ax.axvline(total, color=MUTED, lw=1.2, ls=(0, (3, 2)), zorder=1)
        ax.text(total, -0.9, f" whole gain {total:+.4f}", color=MUTED, fontsize=8, va="center")
        ax.set_yticks(ticks, names, fontsize=8)
        ax.set_ylim(y - 0.4, -1.4)
        ax.set_title(titles[side].format(n=counts[side]), loc="left", fontsize=10, color=INK)
        ax.set_xlabel("the group's change in MI AUC (95% interval)")
        ax.xaxis.set_major_locator(MultipleLocator(0.01))
        ax.xaxis.set_major_formatter(lambda v, _: "0" if abs(v) < 1e-12 else f"{v:+.2f}".replace("-", "\u2212"))
        style(ax)
        ax.grid(False, axis="y")
        ax.grid(axis="x", color=GRID, lw=0.8)
    fig.text(0.01, 0.01, "Each bar is E5's minus E4's MI AUC on lead I for one group, against every ECG of the "
             "other side; the dashed line is the whole gain, the average over each side.\nGroups chosen after "
             f"the result, so exploratory; compare groups with mi_gain_contrasts.csv. Mean of {n_seeds} seeds.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def saliency(a, meta, meta_f, groups):
    """Gradient times input of the MI logit on lead I, lined up on each beat's R peak."""
    import torch
    from scipy.signal import find_peaks
    from datasets import fixed_mask, student_input
    from models import resnet1d_wang

    rows_x = np.where(meta.strat_fold.values == 10)[0]
    sig = np.asarray(np.load(os.path.join(a.data, "X.npy"), mmap_mode="r")[rows_x])     # (n, 1000, 12)
    stats = np.load(os.path.join(a.data, "norm_stats.npz"))
    x = torch.from_numpy(((sig - stats["mean"]) / stats["std"]).transpose(0, 2, 1).astype(np.float32))
    lead_i = np.array([display(s) for s in sig[:, :, 0]])                # baseline wander removed
    peaks = []
    for d in lead_i:                                         # R peaks: tall, at least 0.3 s apart
        pk, _ = find_peaks(np.abs(d), distance=30, prominence=0.5 * np.percentile(np.abs(d), 99))
        peaks.append(pk[(pk + WINDOW[0] >= 0) & (pk + WINDOW[-1] < len(d))])

    def per_ecg(values, keep):
        """Mean over each ECG's beats, then over ECGs, so every ECG counts once."""
        out = [np.mean([values[i][p + WINDOW] for p in peaks[i]], axis=0)
               for i in np.where(keep)[0] if len(peaks[i])]
        return np.mean(out, axis=0)

    rows, profiles = [], {}
    for m in ("E4", "E5"):
        for k in a.seeds:
            net = resnet1d_wang(24)
            ckpt = os.path.join(a.results, f"{m}_s{k}", "best.pt")
            net.load_state_dict(torch.load(ckpt, map_location="cpu"))
            net.eval()
            att = []
            for i in range(0, len(x), 128):
                xb = student_input(x[i:i + 128], fixed_mask("L1", len(x[i:i + 128]))).requires_grad_(True)
                net(xb)[:, MI].sum().backward()
                att.append((xb.grad[:, 0] * xb[:, 0]).abs().detach().numpy())
            att = np.concatenate(att)
            for g, keep in groups.items():
                prof = per_ecg(att, keep)
                profiles[m, k, g] = prof / prof.sum()
    upright = np.array([np.sign(d[p[0]]) if len(p) else 1.0 for d, p in zip(lead_i, peaks)])   # R peak up
    for g, keep in groups.items():
        profiles["beat", g] = per_ecg(lead_i * upright[:, None], keep)
        n_g = sum(1 for i in np.where(keep)[0] if len(peaks[i]))
        for m in ("E4", "E5"):
            shares = np.array([[profiles[m, k, g][(WINDOW >= lo) & (WINDOW <= hi)].sum()
                                for _, lo, hi in PARTS + [JPOINT]] for k in a.seeds])
            for j, (part, lo, hi) in enumerate(PARTS + [JPOINT]):
                rows.append({"model": m, "ecgs": g, "n_ecgs": n_g, "part": part,
                             "seconds": f"{lo / 100:+.2f} to {hi / 100:+.2f}", "share": shares[:, j].mean(),
                             "sd_over_seeds": shares[:, j].std(ddof=1) if len(a.seeds) > 1 else np.nan,
                             "per_seed": " ".join(f"{v:.4f}" for v in shares[:, j])})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "mi_saliency.csv"), index=False, float_format="%.4f")

    fig, axes = plt.subplots(2, len(groups), figsize=(11, 4.8), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
    t = WINDOW / 100
    for j, g in enumerate(groups):
        top, bot = axes[0, j], axes[1, j]
        top.plot(t, profiles["beat", g], color=MUTED, lw=1.5)
        top.set_title(f"{'ab'[j]}  {g}: average lead-I beat (mV)", loc="left", fontsize=10, color=INK)
        for m in ("E4", "E5"):
            mean = np.mean([profiles[m, k, g] for k in a.seeds], axis=0)
            bot.plot(t, 100 * mean, color=COLOR[m], lw=2, label={"E4": "Any-lead, no teacher (E4)",
                                                                  "E5": "Any-lead + teacher (E5)"}[m])
        for ax in (top, bot):
            for n_part, (part, lo, hi) in enumerate(PARTS):
                if n_part % 2:
                    ax.axvspan(lo / 100 - 0.005, hi / 100 + 0.005, color="#f3f2ee", zorder=0, lw=0)
            style(ax)
        ymax = bot.get_ylim()[1]
        for part, lo, hi in PARTS:
            bot.text((lo + hi) / 200, ymax, part, ha="center", va="top", fontsize=8, color=MUTED)
        bot.set_xlabel("seconds from the R peak")
        bot.set_ylabel("share of |gradient × input| (%)" if j == 0 else "")
    axes[1, -1].legend(fontsize=8, loc="center right", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "mi_saliency.png"), dpi=200)
    plt.close(fig)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--raw", default="data/raw", help="the PTB-XL folder (or its parent), for the metadata")
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="figures")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--saliency", action="store_true", help="also where on the beat E4 and E5 look (needs best.pt)")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    meta = pd.read_csv(os.path.join(a.data, "meta.csv"))
    meta_f, meta_9 = labels(a.data, 10), labels(a.data, 9)
    n = len(meta_f)
    raw = find_raw(a.raw)
    db = pd.read_csv(os.path.join(raw, "ptbxl_database.csv"), index_col="ecg_id")
    scp = pd.read_csv(os.path.join(raw, "scp_statements.csv"), index_col=0)
    mi_codes = scp[scp.diagnostic_class == "MI"].diagnostic_subclass.to_dict()   # code -> IMI, AMI, LMI or PMI
    codes = db.loc[meta_f.ecg_id, "scp_codes"].apply(ast.literal_eval).values
    sub = [{mi_codes[c] for c in d if c in mi_codes} for d in codes]
    likelihood = np.array([max([v for c, v in d.items() if c in mi_codes], default=-1) for d in codes])

    def logits(run, s, fold=10):
        return load_logits(a.results, run, fold, s, n if fold == 10 else len(meta_9))[:, MI]

    pos, neg = meta_f.MI.values == 1, meta_f.MI.values == 0
    z4 = [logits(f"E4_s{k}", "L1") for k in a.seeds]
    z5 = [logits(f"E5_s{k}", "L1") for k in a.seeds]
    teacher = np.mean([logits(f"E1_s{k}", "L12") for k in a.seeds], axis=0)
    teacher_9 = np.mean([logits(f"E1_s{k}", "L12", fold=9) for k in a.seeds], axis=0)
    flagged = teacher > np.quantile(teacher_9[meta_9.MI.values == 0], 0.9)

    has = {c: meta_f[c].values == 1 for c in OTHER}
    splits = [  # (side, split, {group: mask}); the groups of a split cover its side once
        ("MI", "label likelihood", {"100": likelihood == 100, "50 or 80": (likelihood >= 50) & (likelihood < 100),
                                    "15 or 35": (likelihood >= 15) & (likelihood < 50)}),
        ("MI", "teacher on 12 leads", {"teacher flags it": flagged, "teacher misses it": ~flagged}),
        ("MI", "MI location", {"inferior, not anterior": np.array(["IMI" in s and "AMI" not in s for s in sub]),
                               "anterior, not inferior": np.array(["AMI" in s and "IMI" not in s for s in sub]),
                               "inferior and anterior": np.array([{"IMI", "AMI"} <= s for s in sub]),
                               "lateral or posterior only": np.array([bool(s) and not s & {"IMI", "AMI"} for s in sub])}),
    ] + [("MI", OTHER[c], {f"with {c}": has[c], f"without {c}": ~has[c]}) for c in ("STTC", "CD", "HYP")] + [
        ("no MI", "teacher on 12 leads", {"teacher flags it": flagged, "teacher clears it": ~flagged}),
    ] + [("no MI", OTHER[c], {f"with {c}": has[c], f"without {c}": ~has[c]}) for c in ("NORM", "STTC", "CD", "HYP")]
    for side, split, groups in splits:
        keep = pos if side == "MI" else neg
        cover = np.sum([g & keep for g in groups.values()], axis=0)
        if not (cover[keep] == 1).all():
            raise SystemExit(f"{side}, {split}: the groups do not cover every ECG once")

    rs = resamples(meta_f, a.results, 10, 1000, 0)
    everything = np.arange(n)
    full = gains(z4, z5, pos, neg, everything)
    boot = [gains(z4, z5, pos, neg, r) for r in rs]
    total = full[0].mean()
    if abs(total - full[1].mean()) > 1e-9:
        raise SystemExit("the two sides should give the same gain")
    out_rows = [{"side": "both", "split": "whole gain", "group": "every ECG", "n_ecgs": n, "share_of_side": 1.0,
                 "E4_auc": auc_side(z4, pos, neg, pos, "MI"), "E5_auc": auc_side(z5, pos, neg, pos, "MI"),
                 "change": total, "change_ci_low": np.percentile([b[0].mean() for b in boot], 2.5),
                 "change_ci_high": np.percentile([b[0].mean() for b in boot], 97.5),
                 "contribution": total, "contribution_ci_low": np.nan, "contribution_ci_high": np.nan}]
    for side, split, groups in splits:
        j, keep = (0, pos) if side == "MI" else (1, neg)
        for name, mask in groups.items():
            g = mask & keep
            member = lambda rows: g[rows[keep[rows]]]           # group membership of a side's instances
            change = [b[j][member(r)].mean() for b, r in zip(boot, rs)]
            contrib = [b[j][member(r)].sum() / len(b[j]) for b, r in zip(boot, rs)]
            out_rows.append({"side": side, "split": split, "group": name, "n_ecgs": int(g.sum()),
                             "share_of_side": g.sum() / keep.sum(),
                             "E4_auc": auc_side(z4, pos, neg, g, side), "E5_auc": auc_side(z5, pos, neg, g, side),
                             "change": full[j][g[keep]].mean(),
                             "change_ci_low": np.percentile(change, 2.5), "change_ci_high": np.percentile(change, 97.5),
                             "contribution": full[j][g[keep]].sum() / keep.sum(),
                             "contribution_ci_low": np.percentile(contrib, 2.5),
                             "contribution_ci_high": np.percentile(contrib, 97.5)})
    df = pd.DataFrame(out_rows)
    for (side, split), part in df[df.side != "both"].groupby(["side", "split"]):
        if abs(part.contribution.sum() - total) > 1e-9:
            raise SystemExit(f"{side}, {split}: the contributions do not add up to the whole gain")
    df.to_csv(os.path.join(a.out, "mi_gain_split.csv"), index=False, float_format="%.4f")
    split_figure(df, total, {"MI": int(pos.sum()), "no MI": int(neg.sum())}, len(a.seeds),
                 os.path.join(a.out, "mi_gain_split.png"))

    # Every pair of groups within a split, compared directly on the same resamples
    c_rows, c_boot = [], []
    for side, split, groups in splits:
        j, keep = (0, pos) if side == "MI" else (1, neg)
        names = list(groups)
        for x in range(len(names)):
            for y in range(x + 1, len(names)):
                ga, gb = groups[names[x]] & keep, groups[names[y]] & keep
                diff = [bt[j][ga[r[keep[r]]]].mean() - bt[j][gb[r[keep[r]]]].mean() for bt, r in zip(boot, rs)]
                c_rows.append({"side": side, "split": split, "group_a": names[x], "group_b": names[y],
                               "difference": full[j][ga[keep]].mean() - full[j][gb[keep]].mean(),
                               "ci_low": np.percentile(diff, 2.5), "ci_high": np.percentile(diff, 97.5)})
                c_boot.append(diff)
    q = 100 * 0.05 / len(c_rows) / 2                       # Bonferroni over every contrast, two-sided
    for row, diff in zip(c_rows, c_boot):
        row["ci_low_corrected"], row["ci_high_corrected"] = np.percentile(diff, [q, 100 - q])
    c_df = pd.DataFrame(c_rows)
    c_df.to_csv(os.path.join(a.out, "mi_gain_contrasts.csv"), index=False, float_format="%.4f")

    # How closely each lead-I model's MI scores follow its own teacher seed's (E2 and E4 never saw it)
    t_rows = []
    for m in ("E2_L1", "E3", "E4", "E5"):
        rho = [spearmanr(logits(f"{m}_s{k}", "L1"), logits(f"E1_s{k}", "L12"))[0] for k in a.seeds]
        t_rows.append({"model": m, **{f"seed_{k}": r for k, r in zip(a.seeds, rho)}, "mean": np.mean(rho)})
    t_df = pd.DataFrame(t_rows)
    t_df.to_csv(os.path.join(a.out, "mi_gain_teacher.csv"), index=False, float_format="%.4f")

    pd.set_option("display.width", 200)
    print(f"E5 minus E4, MI output's AUC on lead I, seeds {' '.join(map(str, a.seeds))}: {total:+.4f} "
          f"(95% interval {out_rows[0]['change_ci_low']:+.4f} to {out_rows[0]['change_ci_high']:+.4f}).")
    print("How it splits over the ECGs (the contributions of each split add up to it; exploratory):")
    cols = ["side", "split", "group", "n_ecgs", "change", "change_ci_low", "change_ci_high", "contribution"]
    print(df[df.side != "both"][cols].to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    print("\nGroup against group within a split (a minus b, change in MI AUC, same resamples; exploratory):")
    print(c_df.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    print(f"\nThe teacher flags {int((flagged & pos).sum())} of {int(pos.sum())} MI ECGs and "
          f"{int((flagged & neg).sum())} of {int(neg.sum())} no-MI ECGs at a 10% false-alarm rate set on fold 9.")
    print("\nSpearman correlation of each lead-I model's MI scores with its teacher seed's 12-lead MI scores:")
    print(t_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    saved = "mi_gain_split.csv/.png, mi_gain_contrasts.csv, mi_gain_teacher.csv"
    if a.saliency:
        sal = saliency(a, meta, meta_f, {"ECGs with MI": pos, "ECGs with ST/T changes, no MI": neg & has["STTC"]})
        print("\nShare of |gradient × input| of the MI output on lead I, by part of the beat (mean over seeds):")
        print(sal.pivot_table(index=["ecgs", "part"], columns="model", values="share", sort=False)
              .to_string(float_format=lambda v: f"{v:.3f}"))
        saved += ", mi_saliency.csv/.png"
    print(f"\nsaved to {a.out}/: {saved}")


if __name__ == "__main__":
    main()
