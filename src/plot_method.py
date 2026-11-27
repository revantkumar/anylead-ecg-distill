"""The method diagram for the report and poster (plan: Method at a glance).

    python src/plot_method.py

Saves figures/method.pdf (vector, for LaTeX) and figures/method.png: one training step of the
any-lead model with the teacher (E5). The frozen teacher sees all 12 leads and its logits are
computed once and cached; a random lead mask keeps L1, L2, L3 or L12 for the student, which also
gets the mask channels; the loss mixes the labels with the teacher's softened outputs, and only the
student is updated. A footnote says how the other experiments differ. The title belongs in the
report's caption, so the figure has none.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42                # TrueType fonts in the PDF, so its text stays crisp
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, QUIET, EDGE, ACCENT = "#191919", "#666666", "#9b9a95", "#257de0"
NAME, LINE = 9.5, 8.3                                   # font sizes in points


def box(ax, x, y, w, h, lines, main=False, dashed=False):
    """A rounded box at (x, y) of size (w, h) in diagram units, y pointing down; first line in bold."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8",
                                facecolor="none",
                                edgecolor=ACCENT if main else EDGE, lw=1.8 if main else 1.1,
                                ls=(0, (4, 3)) if dashed else "-", zorder=2))
    if main:                                            # a light fill behind the main box only
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8",
                                    facecolor=ACCENT, alpha=0.12, edgecolor="none", zorder=1))
    top = y + h / 2 - 8 * (len(lines) - 1)              # centre the block of lines in the box
    for i, text in enumerate(lines):
        ax.text(x + w / 2, top + 16 * i, text, ha="center", va="center", color=INK,
                fontsize=NAME if i == 0 else LINE, fontweight="bold" if i == 0 else "normal", zorder=3)


def connector(ax, points, color=EDGE, dashed=False):
    """An orthogonal line through the points with an arrowhead at the last one."""
    xs, ys = zip(*points)
    ls = (0, (4, 3)) if dashed else "-"
    ax.plot(xs[:-1], ys[:-1], color=color, lw=1.1, ls=ls, solid_capstyle="butt", zorder=1)
    ax.annotate("", xy=points[-1], xytext=points[-2], zorder=1,
                arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.1, "ls": ls,
                            "shrinkA": 0, "shrinkB": 0, "mutation_scale": 9})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="figures")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    left, right, top, bottom = 14, 750, 58, 372         # diagram units: 100 per inch
    fig = plt.figure(figsize=((right - left) / 100, (bottom - top) / 100))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)                            # y grows downwards, as in the plan's drawing
    ax.axis("off")

    box(ax, 24, 144, 128, 72, ["ECG record", "12 leads", "10 s at 100 Hz"])
    box(ax, 180, 66, 150, 88, ["Teacher (frozen)", "1D ResNet", "sees all 12 leads", "logits cached once"], dashed=True)
    box(ax, 180, 214, 150, 72, ["Lead mask", "keeps a random set:", "L1, L2, L3 or L12"])
    box(ax, 358, 74, 150, 72, ["Teacher outputs", r"softened by $T$", r"$\sigma(z_t\,/\,T)$"])
    box(ax, 358, 206, 150, 88, ["Student", "1D ResNet on signal", "+ mask channels", r"outputs $z_s$"], main=True)
    box(ax, 556, 74, 180, 44, [r"True labels $y$"])
    box(ax, 556, 160, 180, 72, ["Distillation loss", r"$(1-\alpha)$ × label loss", r"+ $\alpha T^2$ × teacher loss"])

    connector(ax, [(152, 162), (166, 162), (166, 110), (180, 110)])
    connector(ax, [(152, 198), (166, 198), (166, 250), (180, 250)])
    connector(ax, [(330, 110), (358, 110)])
    connector(ax, [(330, 250), (358, 250)])
    connector(ax, [(508, 110), (532, 110), (532, 180), (556, 180)])
    connector(ax, [(508, 250), (532, 250), (532, 215), (556, 215)])
    connector(ax, [(646, 118), (646, 160)])
    connector(ax, [(646, 232), (646, 316), (433, 316), (433, 294)], color=QUIET, dashed=True)
    ax.text(540, 330, "gradients update the student only", ha="center", va="center", fontsize=LINE, color=QUIET)

    ax.text(24, 356, "Shown: E5. E3 trains on lead I only, E4 uses α = 0 (labels only), and E6 drops the mask "
            "channels.\nThe teacher (E1) and the specialists (E2) train on labels alone. At test time the student "
            "runs alone on any lead set, at T = 1.", ha="left", va="center", fontsize=7.6, color=QUIET, linespacing=1.35)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"method.{ext}"), dpi=200,   # no build date in the PDF
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)
    print(f"saved {a.out}/method.pdf and {a.out}/method.png")


if __name__ == "__main__":
    main()
