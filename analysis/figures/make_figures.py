"""Figures of the analysis, from the result files: figures/fig*.png (200 dpi) and .pdf.

Run from analysis/:  python -m figures.make_figures [--root .] [--out figures]
Checkpoints without a result are left out, so it can be rerun as results arrive; the figures over training need
at least two checkpoints. Gradient descent (blue), Adam (orange) and sign descent (green) keep one colour in every
figure; the three stay distinguishable under the common colour-vision deficiencies, and the green, low in contrast
on the background, always has a visible label.
"""
import argparse, csv, glob, json, math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Polygon

SURFACE, INK, INK2, MUTED, GRID, AXIS, WASH = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#f0efec"
COL = {"gd": "#2a78d6", "adam": "#eb6834", "sign": "#1baf7a"}
NAME = {"gd": "Gradient descent", "adam": "Adam", "sign": "Sign descent"}
LR_ADAM, COOLDOWN, LAST = 0.008, 600, 1530          # lm_head's Adam lr and schedule, pretraining/train_feasibility.py
SIZE, RECT = (8, 4.6), [0.085, 0.25, 0.80, 0.52]    # inches; axes position leaving room for title and note
MINUS = "−"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.labelcolor": INK2, "axes.labelsize": 9, "xtick.color": AXIS, "ytick.color": AXIS,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 8.5, "mathtext.default": "regular", "axes.unicode_minus": True,
})
LINE = dict(lw=1.6, solid_capstyle="round", solid_joinstyle="round", marker="o", ms=6.5, mec=SURFACE, mew=1.5)


def lr_at(step):
    """lm_head's Adam lr for the step after checkpoint `step` (constant, then linear cooldown to 0)."""
    return LR_ADAM * min(1.0, (LAST - step) / COOLDOWN)


def figure(title, subtitle, note, rect=RECT):
    fig = plt.figure(figsize=SIZE)
    ax = fig.add_axes(rect)
    fig.text(0.04, 0.955, title, fontsize=12, fontweight="bold", color=INK, va="top")
    fig.text(0.04, 0.89, subtitle, fontsize=9, color=INK2, va="top")
    fig.text(0.04, 0.105, note, fontsize=7.5, color=MUTED, va="top", wrap=True)
    return fig, ax


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print(f"wrote {out / name}.png/.pdf")


def per_pt(ax):
    """Data units per typographic point along x and y (linear axes, limits already set)."""
    pos, (w, h) = ax.get_position(), ax.figure.get_size_inches()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    return abs(x1 - x0) / (pos.width * w * 72), abs(y1 - y0) / (pos.height * h * 72)


def bar(ax, base, end, mid, thick, color, vertical=True, r_pt=3):
    """One patch from base to end, thick data units wide, with rounded corners at the data end only."""
    if end == base:
        return
    ux, uy = per_pt(ax)
    ul, ut = (uy, ux) if vertical else (ux, uy)
    s, length, half = (1 if end > base else -1), abs(end - base), thick / 2
    r = min(r_pt, length / ul, half / ut)
    rl, rt = r * ul, r * ut
    a = np.linspace(0, np.pi / 2, 9)
    u = [base, *(end - s * rl + s * rl * np.sin(a)), *(end - s * rl + s * rl * np.cos(a)), base]
    v = [-half, *(-half + rt - rt * np.cos(a)), *(half - rt + rt * np.sin(a)), half]
    xy = [(mid + vv, uu) if vertical else (uu, mid + vv) for uu, vv in zip(u, v)]
    ax.add_patch(Polygon(xy, closed=True, fc=color, ec="none", zorder=3))


def floor_sig(x, digits=2):
    """x rounded down to `digits` significant digits (for lower bounds)."""
    e = math.floor(math.log10(abs(x))) - digits + 1
    return math.floor(x / 10 ** e) * 10 ** e


def sci(x):
    """A lower bound as 1.4×10¹⁰ (mathtext), rounded down."""
    v = floor_sig(x)
    e = math.floor(math.log10(v))
    return rf"${v / 10 ** e:.1f}\times10^{{{e}}}$"


def nice(x):
    """20, 5,700: two significant digits with thousands separators."""
    return f"{float(f'{x:.2g}'):,.0f}"


def pct(v):
    return (f"{v:.0f}%" if abs(v) >= 1 else f"{v:.1f}%").replace("-", MINUS)


def load(path):
    return json.loads(Path(path).read_text())


def sweep(root):
    with open(Path(root) / "gd_l2" / "L" / "results" / "checkpoints" / "summary.csv") as f:
        return dict(sorted((int(r["step"]), float(r["lambda_max"])) for r in csv.DictReader(f)))


def cooldown(ax, ytop, x=None, text="learning-rate cooldown"):
    ax.axvspan(LAST - COOLDOWN, LAST + 60, color=WASH, lw=0, zorder=0)
    ax.text(LAST - COOLDOWN + 15 if x is None else x, ytop, text, color=MUTED, fontsize=8, va="top",
            ha="left" if x is None else "center")


# ---------------------------------------------------------------- figures
def fig_smoothness(root, out):
    lam = sweep(root)
    steps, vals = np.array(list(lam)), np.array(list(lam.values()))
    data = [c["lambda_max"] for c in (load(p)["config"] for p in glob.glob(f"{root}/gd_l2/L/results/data_*/*.json"))
            if c["step"] == LAST]
    k = int(np.argmax(vals))
    fig, ax = figure(
        f"GD's curvature of lm_head peaks mid-training, then falls {100 * (1 - vals[-1] / vals[k]):.0f}%",
        "λ_max of the Gauss–Newton matrix of lm_head (the smoothness L of gradient descent) at each checkpoint",
        "Validation text, 128 windows × 4,096 tokens. Step 0 is degenerate: lm_head starts at zero. Changing the "
        "number of windows (from 16 on) or the random start moves λ_max by less than 1.5%; the bar at step 1530 "
        f"spans {len(data)} runs: two sets of windows from each of 5 training shards and from validation.")
    cooldown(ax, 14.7)
    ax.plot(steps, vals, color=COL["gd"], **LINE, zorder=3)
    ax.annotate(f"{vals[k]:.2f} at step {steps[k]}", (steps[k], vals[k]), xytext=(0, 9), textcoords="offset points",
                ha="center", color=INK2, fontsize=8.5)
    ax.annotate(f"{vals[-1]:.2f}", (steps[-1], vals[-1]), xytext=(-8, -6), textcoords="offset points", ha="right",
                va="top", color=INK2, fontsize=8.5)
    if data:
        x = LAST + 32
        ax.plot([x, x], [min(data), max(data)], color=INK2, lw=1, marker="_", ms=6, mew=1, zorder=2)
        ax.text(x + 14, max(data) + 0.25, f"{min(data):.2f}–{max(data):.2f}", color=MUTED, fontsize=7.5,
                va="bottom", ha="center")
    ax.set(xlim=(-30, LAST + 90), ylim=(0, 15), xlabel="training step", ylabel="λ_max")
    ax.set_xticks(steps[::2])
    save(fig, out, "fig1_smoothness_over_training")


def fig_blocks(root, out, step=1530):
    lm = sweep(root)[step]
    label = {"attn.c_q": "attention c_q", "attn.c_k": "attention c_k", "attn.c_v": "attention c_v",
             "attn.c_proj": "attention c_proj", "mlp.c_fc": "MLP c_fc", "mlp.c_proj": "MLP c_proj"}
    mats = []
    for p in glob.glob(f"{root}/gd_l2/L/results/groups/step{step:06d}_L11_*/summary.json"):
        s = load(p)
        key = s["param"].replace(".weight", "").split("h.11.")[-1]
        mats.append((f"layer 11 {label.get(key, key)}", s["L"]["lambda_max"]))
    mats.sort(key=lambda m: -m[1])
    ratios = [lm / v for _, v in mats]
    fig, ax = figure(
        f"lm_head's curvature is {nice(min(ratios))}× to {nice(max(ratios))}× that of any layer-11 matrix",
        f"λ_max of G for one weight matrix at a time, step {step}, log scale "
        + ("(all 6 matrices of layer 11)" if len(mats) == 6 else f"({len(mats)} of the 6 matrices of layer 11)"),
        "Each value is a lower bound on the smoothness L of the full model, so lm_head alone caps the step size of "
        f"gradient descent at 2/λ_max = {2 / lm:.3f}. Other layers, embeddings and joint blocks were not measured.",
        rect=[0.25, 0.25, 0.68, 0.52])
    names, vals = ["lm_head"] + [m[0] for m in mats], [lm] + [m[1] for m in mats]
    logs = np.log10(vals)
    lo, hi = math.floor(logs.min()) - 0.4, logs.max() + 0.8
    ax.set(xlim=(lo, hi), ylim=(len(vals) - 0.4, -0.6))
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ux, uy = per_pt(ax)
    for i, (v, lg) in enumerate(zip(vals, logs)):
        bar(ax, lo, lg, i, min(0.6, 16 * uy), COL["gd"] if i == 0 else MUTED, vertical=False)
        txt = f"{v:.4g}" if v >= 0.01 else f"{v:.4g}".replace("e-0", "e-").replace("-", MINUS)
        ax.text(lg + 5 * ux, i, txt, va="center", color=INK if i == 0 else INK2, fontsize=8.5)
    ax.set_yticks(range(len(vals)), names)
    ax.tick_params(axis="y", length=0)
    ticks = range(math.ceil(lo), math.floor(hi) + 1)
    ax.set_xticks(ticks, [{0: "1", 1: "10"}.get(t, rf"$10^{{{t}}}$") for t in ticks])
    ax.spines["bottom"].set_visible(False)
    save(fig, out, "fig2_curvature_by_block")


def fig_kappa_918(root, out, step=918):
    if not Path(f"{root}/adam/results/adam_conditioning/step{step:06d}/adam_conditioning.json").exists():
        print(f"fig3 skipped: no Adam result at step {step}")
        return
    a = load(f"{root}/adam/results/adam_conditioning/step{step:06d}/adam_conditioning.json")["cutoffs"]
    m = load(f"{root}/sign_linf/results/linf_bounds/step{step:06d}/muinf_rows.json")["cutoffs"]
    cut = [c["min_count"] for c in a]
    kap = {"gd": [c["kappa_2_lower_bound"] for c in a], "adam": [c["kappa_adam_lower_bound"] for c in a],
           "sign": [next(r["kappa_inf_lower_bound"] for r in m if r["min_count"] == c) for c in cut]}
    ratio = [g / d for g, d in zip(kap["gd"], kap["adam"])]
    fig, ax = figure(
        f"At step {step}, Adam's κ bound is {floor_sig(min(ratio)):,.0f}× to {nice(max(ratio))}× below GD's",
        "Lower bounds on the condition number κ = λ_max/μ of lm_head in each method's geometry, by token frequency",
        "All values are lower bounds (λ_max from below, μ from above), so they do not prove the ordering. GD: κ₂ of "
        "G. Sign descent: κ∞ in the ℓ∞ geometry. Adam: κ₂ of G rescaled by Adam's denominator √v̂ + ε. m counts "
        "target positions in the 524,288 evaluation tokens.")
    x = np.arange(len(cut))
    for key in ("sign", "gd", "adam"):
        ax.plot(x, kap[key], color=COL[key], label=NAME[key], **LINE, zorder=3)
        ax.annotate(sci(kap[key][-1]), (x[-1], kap[key][-1]), xytext=(9, 0), textcoords="offset points",
                    va="center", color=INK2, fontsize=8.5)
    ax.set_yscale("log")
    ax.set(xlim=(-0.25, len(cut) - 0.4), ylabel="κ (lower bound)",
           xlabel="rows kept: tokens seen as a target at least m times")
    ax.set_xticks(x, ["all rows" if c == 0 else f"m = {c:,}" for c in cut])
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, handlelength=1.6, borderaxespad=0.2)
    save(fig, out, "fig3_condition_numbers_step918")


def latest_split(root, step):
    runs = [r for r in (load(p) for p in sorted(glob.glob(f"{root}/one_step/results/direction_curvature/step{step:06d}_*.json")))
            if r.get("split")]
    return runs[-1] if runs else None


def fig_who_learns(root, out, step=918):
    r = latest_split(root, step)
    if r is None:
        print(f"fig4 skipped: no direction_curvature --split result at step {step}")
        return
    best = {x["direction"]: x["predicted_decrease"] for x in r["rows"] if x["step"] == "best"}
    groups = list(dict.fromkeys(s["group"] for s in r["split"]))
    share = {k: [100 * next(s["predicted"] for s in r["split"] if s["direction"] == k and s["group"] == g) / best[k]
                 for g in groups] for k in ("gd", "adam", "sign")}
    nrows = [next(s["rows"] for s in r["split"] if s["group"] == g) for g in groups]
    fig, ax = figure(
        "One step of GD improves frequent tokens; Adam and sign descent, rare ones",
        f"Share of each method's one-step decrease of the quadratic model, by token frequency (best step, step {step})",
        "Split additively over the rows of lm_head: each row takes its own linear and curvature terms, so a "
        "negative share means those rows raise the loss. Token frequency counts target positions in the 524,288 "
        "evaluation tokens. One step from one checkpoint, at each method's best step size.")
    ax.set(xlim=(-0.6, len(groups) - 0.4), ylim=(-32, 100))
    ux, uy = per_pt(ax)
    w, gap = min(0.24, 17 * ux), 2 * ux
    for j, key in enumerate(("gd", "adam", "sign")):
        for i, v in enumerate(share[key]):
            mid = i + (j - 1) * (w + gap)
            bar(ax, 0, v, mid, w, COL[key])
            ax.text(mid, v + (3 if v >= 0 else -3), pct(v), ha="center", va="bottom" if v >= 0 else "top",
                    color=INK2, fontsize=7.5)
    ax.axhline(0, color=AXIS, lw=0.8, zorder=2)
    names = {"count 0": "never a target", "count 1-9": "1–9 times", "count 10-99": "10–99 times",
             "count >=100": "100 times or more"}
    ax.set_xticks(range(len(groups)), [f"{names.get(g, g)}\n{n:,} tokens" for g, n in zip(groups, nrows)])
    ax.tick_params(axis="x", length=0)
    ax.spines["bottom"].set_visible(False)
    ax.set_ylabel("share of the decrease (%)")
    ax.legend(handles=[Patch(color=COL[k], label=NAME[k]) for k in ("gd", "adam", "sign")], loc="lower left",
              bbox_to_anchor=(0, 1.0), ncol=3, handlelength=1.2, borderaxespad=0.2)
    save(fig, out, "fig4_who_learns_what_step918")


def adam_runs(root):
    runs = [load(p) for p in glob.glob(f"{root}/adam/results/adam_conditioning/step*/adam_conditioning.json")]
    runs = [a for a in runs if "partial" not in a]          # a run stopped during Lanczos leaves a partial file
    return sorted(runs, key=lambda a: a["config"]["step"])


def fig_edge_of_stability(root, out):
    runs = [a for a in adam_runs(root) if a["adam"]["lr"] > 0]
    if len(runs) < 2:
        print("fig5 skipped: needs Adam results at two checkpoints with lr > 0")
        return
    b1 = runs[0]["adam"]["betas"][0]
    for a in runs:
        assert abs(a["adam"]["lr"] - lr_at(a["config"]["step"])) < 1e-9, "the lr schedule here differs from training"
    steps = np.array([a["config"]["step"] for a in runs])
    sharp = np.array([a["hessian_at_ritz_direction"]["hessian"] for a in runs])
    limit = lambda s, mom: (2 + 2 * b1) / ((1 - b1) * lr_at(s)) if mom else 2 / lr_at(s)
    share = [100 * h / limit(s, True) for s, h in zip(steps, sharp)]
    k = int(np.argmax(share))
    fig, ax = figure(
        f"Adam's curvature on lm_head reaches at least {math.floor(share[k])}% of its stability limit",
        "Curvature along Adam's sharpest direction (Hessian, in Adam's coordinates) against Adam's stability limits",
        "Each point is a lower bound on Adam's preconditioned sharpness: one direction, lm_head alone, Adam's "
        "denominator frozen, full batch. The limits are those of full-batch Adam on a quadratic at the learning "
        "rate of the next step (Cohen et al., 2022); at step 1530 the learning rate is 0 and no limit applies.")
    ymax = 1.35 * max(limit(0, True), sharp.max())
    s = np.linspace(0, LAST - 1, 600)
    # label between the steps where the limit curves leave the top of the plot
    exit_mom = next(t for t in s if limit(t, True) > 0.97 * ymax)
    exit_no = next(t for t in s if limit(t, False) > 0.9 * ymax)
    cooldown(ax, ymax * 0.98, x=(exit_mom + exit_no) / 2, text="cooldown")
    for mom, txt in ((True, f"limit with momentum (β₁ = {b1})"), (False, "limit without momentum")):
        ax.plot(s, [limit(t, mom) for t in s], color=INK2 if mom else MUTED, lw=1, ls=(0, (4, 3)), zorder=2,
                label=txt)
    ax.plot(steps, sharp, color=COL["adam"], **LINE, zorder=3, label="Adam")
    above = sharp[k] >= limit(steps[k], True)             # the label goes on the side away from the limit line
    ax.annotate(f"{math.floor(share[k])}% of the limit", (steps[k], sharp[k]), xytext=(0, 11 if above else -12),
                textcoords="offset points", ha="center", va="bottom" if above else "top", color=INK2, fontsize=8.5)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, handlelength=2.2,
              borderaxespad=0.2, columnspacing=1.4)
    ax.set(xlim=(0, LAST + 60), ylim=(0, ymax), xlabel="training step", ylabel="curvature in Adam's coordinates")
    save(fig, out, "fig5_adam_stability_over_training")


def fig_kappa_training(root, out):
    gd = {}
    for p in glob.glob(f"{root}/gd_l2/mu/results/mu_structure/step*/summary.json"):
        s = load(p)
        gd[s["config"]["step"]] = s["kappa_lower_bound"]
    ad = {a["config"]["step"]: next(c["kappa_adam_lower_bound"] for c in a["cutoffs"] if c["min_count"] == 0)
          for a in adam_runs(root)}
    if len(ad) < 2:
        print("fig6 skipped: needs Adam results at two checkpoints")
        return
    ratio = [gd[t] / ad[t] for t in sorted(set(gd) & set(ad))]
    fig, ax = figure(
        f"Over training, Adam's κ bound stays {floor_sig(min(ratio)):,.0f}× to {nice(max(ratio))}× below GD's",
        "Lower bounds on the condition number κ = λ_max/μ of lm_head, all rows, at each checkpoint",
        "Lower bounds (λ_max from below, μ from above), so they do not prove the ordering. GD: κ₂ of the "
        "Gauss–Newton matrix G. Adam: κ₂ of G rescaled by Adam's denominator √v̂ + ε at that checkpoint.")
    for key, d in (("gd", gd), ("adam", ad)):
        t = sorted(d)
        ax.plot(t, [d[i] for i in t], color=COL[key], label=NAME[key], **LINE, zorder=3)
        ax.annotate(sci(d[t[-1]]), (t[-1], d[t[-1]]), xytext=(9, 0), textcoords="offset points", va="center",
                    color=INK2, fontsize=8.5)
    ax.set_yscale("log")
    ax.set(xlim=(0, LAST + 230), xlabel="training step", ylabel="κ (lower bound)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handlelength=1.6, borderaxespad=0.2)
    save(fig, out, "fig6_condition_numbers_over_training")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".", help="the analysis/ folder; result paths are relative to it")
    p.add_argument("--out", default="figures")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in (fig_smoothness, fig_blocks, fig_kappa_918, fig_who_learns, fig_edge_of_stability, fig_kappa_training):
        f(args.root, out)
