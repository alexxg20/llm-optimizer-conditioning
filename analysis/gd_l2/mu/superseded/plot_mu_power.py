"""Plot the power-iteration trajectory from mu_block.py --solver power.

Shows that the shifted power-iteration route does not reach mu:
  left   the mu estimate vs iteration, against the structural bound
  right  the residual relative to the estimate, against the convergence target

Reads the live state file (works mid-run) or a finished results JSON.

  python -m gd_l2.mu.superseded.plot_mu_power --state gd_l2/mu/superseded/results/mu_block/lm_head_step001530_W128_state.npz
  python -m gd_l2.mu.superseded.plot_mu_power --json  'gd_l2/mu/superseded/results/mu_block/lm_head_step001530_W128_power_*.json'
"""
import argparse, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--state", default=None)
p.add_argument("--json", default=None)
p.add_argument("--bound", type=float, default=2.5855e-14, help="structural upper bound on mu")
p.add_argument("--tol", type=float, default=1e-3, help="the convergence target that was used")
p.add_argument("--secs", type=float, default=25.0, help="seconds per product, for the extrapolation")
p.add_argument("--out", default="gd_l2/mu/superseded/mu_power_nonconvergence.png")
p.add_argument("--title", default="Power iteration on $2\\lambda_{max}I-G$, lm_head, step 1530")
args = p.parse_args()

if args.state:
    st = np.load(args.state)
    lam_B, resid = np.asarray(st["lam"], float), np.asarray(st["res"], float)
    c, lam_max, elapsed = float(st["c"]), float(st["lam_max"]), float(st["elapsed"])
elif args.json:
    d = json.load(open(sorted(glob.glob(args.json))[-1]))
    lam_B = np.array(d["history"]["lam_B"], float)
    resid = np.array(d["history"]["rel_resid"], float)
    c, lam_max, elapsed = float(d["shift_c"]), float(d["lam_max"]), float(d.get("seconds", np.nan))
else:
    raise SystemExit("give --state or --json")

mu = c - lam_B
it = np.arange(1, len(mu) + 1)

print(f"{len(it)} iterations, {elapsed / 3600:.2f} h")
print(f"mu estimate: first {mu[0]:.6e}, last {mu[-1]:.6e}, min {mu.min():.6e}")
print(f"resid/mu:    first {resid[0]:.3e}, last {resid[-1]:.3e}")
print(f"structural bound {args.bound:.4e}: the last estimate is {mu[-1] / args.bound:.3e}x above it")

# honest extrapolation on the tail
k = max(20, len(mu) // 3)
t, m = it[-k:], mu[-k:]
if (m > 0).all():
    s, b = np.polyfit(np.log(t), np.log(m), 1)
    if s < -0.05:
        need = np.exp((np.log(args.bound) - b) / s)
        print(f"tail slope {s:.2f} (log-log): reaching the bound would need ~{need:.2e} iterations "
              f"= {need * args.secs / 3600 / 24 / 365:.2e} years at {args.secs:.0f} s each")
    else:
        print(f"tail slope {s:.2f}: flat, the iteration has stalled; nothing to extrapolate")
else:
    print("the estimate went non-positive: rounding error dominates")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))

pos = mu > 0
ax[0].semilogy(it[pos], mu[pos], ".-", lw=1, ms=3, label="power iteration estimate")
if (~pos).any():
    ax[0].semilogy(it[~pos], np.abs(mu[~pos]), "x", color="tab:red", ms=5,
                   label="estimate went negative (rounding)")
ax[0].axhline(args.bound, color="tab:green", ls="--", label=f"structural bound = {args.bound:.3g}")
ax[0].axhline(1.19e-7 * lam_max, color="tab:gray", ls=":",
              label=r"float32 floor $\approx \epsilon\,\lambda_{max}$")
ax[0].set_xlabel("power iteration")
ax[0].set_ylabel(r"estimate of $\mu=\lambda_{\min}(G)$")
ax[0].set_title("the estimate stalls far above the true value")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=.3)

ax[1].semilogy(it, resid, ".-", lw=1, ms=3, label=r"$\|Gv-\hat\mu v\|/\hat\mu$")
ax[1].axhline(1.0, color="tab:orange", ls="--", label="residual = estimate")
ax[1].axhline(args.tol, color="tab:green", ls="--", label=f"convergence target = {args.tol:g}")
ax[1].set_xlabel("power iteration")
ax[1].set_ylabel("residual / estimate")
ax[1].set_title("the residual never approaches the target")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=.3)

fig.suptitle(args.title)
fig.tight_layout()
fig.savefig(args.out, dpi=150)
print("saved", args.out)