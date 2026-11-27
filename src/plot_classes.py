"""Class counts and the number of classes per ECG (plan: Class balance).

    python src/plot_classes.py            # reads data/label_counts.json (--data and --out to change)
Saves figures/class_counts.png. The per-class bars should match the plan's
class-balance chart: NORM 9,514, MI 5,469, STTC 5,235, CD 4,898, HYP 2,649.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--data", default="data")
p.add_argument("--out", default="figures")
args = p.parse_args()
counts = json.load(open(os.path.join(args.data, "label_counts.json")))
per_class, per_ecg = counts["per_class"], counts["classes_per_ecg"]

fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [5, 3]})
names = list(per_class)
a.bar(names, [per_class[c] for c in names], color=["#2a78d6" if c == "MI" else "#9b9a95" for c in names])
for i, c in enumerate(names):
    a.text(i, per_class[c], f"{per_class[c]:,}", ha="center", va="bottom", fontsize=9)
a.set_title("ECGs per class (21,388 labeled; an ECG can have several)", fontsize=10)
a.set_ylabel("ECGs")
a.set_ylim(0, 1.12 * max(per_class.values()))   # room for the labels

keys = ["0", "1", "2+"]
b.bar(keys, [per_ecg[k] for k in keys], color="#9b9a95")
for i, k in enumerate(keys):
    b.text(i, per_ecg[k], f"{per_ecg[k]:,}", ha="center", va="bottom", fontsize=9)
b.set_title("Classes per ECG (all 21,799; 0 = dropped)", fontsize=10)
b.set_xlabel("number of classes")
b.set_ylim(0, 1.12 * max(per_ecg[k] for k in keys))

for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
os.makedirs(args.out, exist_ok=True)
out = os.path.join(args.out, "class_counts.png")
fig.savefig(out, dpi=150)
print("saved", out, per_class, per_ecg)
