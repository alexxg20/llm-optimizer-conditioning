"""Figure 1 of the 4-page report: lambda_max of G for lm_head at the 11 checkpoints.

Run from analysis/:  python -m figures.make_report_figure [--root .] [--out figures]
Reads gd_l2/L/results/checkpoints/summary.csv (committed; no GPU or checkpoints needed) and writes
figures/lambda_over_training.pdf, the file the report includes.
"""
import argparse, csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--root", default=".", help="analysis/ directory")
p.add_argument("--out", default="figures", help="output directory")
args = p.parse_args()

rows = list(csv.DictReader(open(Path(args.root) / "gd_l2/L/results/checkpoints/summary.csv")))
step = [int(r["step"]) for r in rows]
lam = [float(r["lambda_max"]) for r in rows]

plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#888", "axes.linewidth": 0.6})
fig, ax = plt.subplots(figsize=(3.4, 1.4))                  # one IEEE column
ax.axvspan(930, 1530, color="#eeeeee", lw=0, zorder=0)      # learning-rate cooldown
ax.text(1230, 1.2, "learning-rate\ncooldown", ha="center", va="bottom", fontsize=7, color="#555")
ax.plot(step, lam, color="#257de0", lw=2, marker="o", ms=4, zorder=3)
for s in (765, 1530):
    i = step.index(s)
    ax.annotate(f"{lam[i]:.2f}", (s, lam[i]), xytext=(0, 5), textcoords="offset points",
                ha="center", fontsize=7)
ax.set_xlabel("training step")
ax.set_ylabel(r"$\lambda_{\max}$ of the unembedding")
ax.set_ylim(0, 14.5)
ax.set_xlim(-40, 1580)
ax.grid(axis="y", color="#e5e5e5", lw=0.5)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout(pad=0.3)
out = Path(args.out) / "lambda_over_training.pdf"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out)
print("wrote", out)
