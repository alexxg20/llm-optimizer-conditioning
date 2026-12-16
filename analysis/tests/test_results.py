"""The committed results are complete and internally consistent (CPU, under a second).

These do not rerun the GPU computations; they check that what the READMEs quote from the result files holds
together: every listed run exists and converged, every bound is on the right side of the others, and every
derived number follows from the stored inputs by the formula the README gives.
"""
import csv
import json
import math
from pathlib import Path

import pytest

from common.power_method import kw_eps

ANALYSIS = Path(__file__).resolve().parents[1]
LM_HEAD = 50304 * 768                                      # coordinates of the unembedding


def rows(csv_path):
    with open(ANALYSIS / csv_path, newline="") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("index", ["gd_l2/L/results/index.csv", "gd_l2/L/results/checkpoints/summary.csv"])
def test_every_lambda_max_run_is_present_and_converged(index):
    runs = rows(index)
    assert runs
    for r in runs:
        assert (ANALYSIS / r["json"]).is_file(), r["json"]
        assert r["converged"] == "True", r["json"]
        assert float(r["final_resid"]) < 1e-3, r["json"]    # the power method's stopping tolerance


def test_lambda_max_sweep_covers_all_eleven_checkpoints():
    steps = sorted(int(r["step"]) for r in rows("gd_l2/L/results/checkpoints/summary.csv"))
    assert steps == list(range(0, 1531, 153))


@pytest.mark.parametrize("step, quoted", [(918, (4963, 28974, 26932)), (1530, (6328, 29480, 26892))])
def test_linf_bounds_are_consistent(step, quoted):
    d = json.loads((ANALYSIS / f"sign_linf/results/linf_bounds/step{step:06d}/linf_bounds.json").read_text())
    lower, upper, structural = d["lower_bound"]["value"], d["upper_bound"], d["structural_bound"]
    assert d["trace_G"] <= lower <= upper <= structural     # tr G = mean over random signs <= best sign vector
    eps = kw_eps(LM_HEAD, d["lanczos"]["steps"], d["lanczos"]["delta"])
    assert d["lanczos"]["eps"] == pytest.approx(eps)
    for c in d["certificates"]:                              # bound = sum(c) * theta / (1 - eps), eq. (16)
        assert c["bound"] == pytest.approx(c["sum_d"] * c["theta"] / (1 - eps), rel=1e-12), c["name"]
        assert c["bound"] >= lower, c["name"]
    assert upper == min(c["bound"] for c in d["certificates"])
    # the floor of 1e-3 of the mean raises sum(c) only slightly above the rigorous structural bound
    s = next(c for c in d["certificates"] if c["name"] == "structural")
    assert 0 <= s["sum_d"] / structural - 1 < 1e-3
    # quoted, rounded outward: L_inf in [lower, structural], upper with probability 0.999
    assert (int(lower), -int(-structural // 1), -int(-upper // 1)) == quoted


def outward(x, digits, up):
    """x rounded to `digits` significant digits, up or down, as the READMEs quote bounds."""
    q = 10.0 ** (math.floor(math.log10(x)) - digits + 1)
    return (math.ceil if up else math.floor)(x / q) * q


def layer11_run(tag):
    run = ANALYSIS / f"sign_linf/results/linf_block/step001530_L11_{tag}"
    d = json.loads((run / "linf_block.json").read_text())
    # c_q ran before linf_block.py recorded the gradient; a short run gave it (gradient_check.json)
    grad = d.get("gradient") or json.loads((run / "gradient_check.json").read_text())["gradient"]
    muon = json.loads((ANALYSIS / f"muon_op/results/opnorm/step001530_L11_{tag}/full.json").read_text())
    return run, d, grad, muon


# tag, shape, unconverged restarts, source of the lower bound, quoted: L_inf in [lower, upper], upper / lower, phi,
# sign descent's guaranteed decrease over GD's (rounded outward)
LAYER11 = [
    ("attn-c-q", (768, 768), 0, "sign ascent from a random start", (245.9, 3188), 12.96, 0.0408, (0.62, 8.14)),
    ("attn-c-k", (768, 768), 0, "sign ascent from a random start", (162.8, 1391), 8.54, 0.0993, (0.91, 7.82)),
    ("attn-c-v", (768, 768), 4, "rounding of the kron certificate", (13.44, 281.7), 20.95, 0.0272, (0.10, 2.14)),
    ("attn-c-proj", (768, 768), 0, "sign ascent from a random start", (3485, 5397), 1.55, 0.505, (0.69, 1.07)),
    ("mlp-c-fc", (3072, 768), 0, "rounding of the diagonal certificate", (2929, 34130), 11.65, 0.0336, (1.14, 13.40)),
    ("mlp-c-proj", (768, 3072), 0, "sign ascent from a random start", (36380, 108100), 2.97, 0.208, (1.27, 3.79)),
]


@pytest.mark.parametrize("tag, shape, unconverged, source, bracket, ratio, phi, sign_over_gd", LAYER11,
                         ids=[r[0] for r in LAYER11])
def test_linf_of_layer11_matrices_is_consistent(tag, shape, unconverged, source, bracket, ratio, phi, sign_over_gd):
    run, d, grad, muon = layer11_run(tag)
    small = json.loads((run / "linf_block_small.json").read_text())["small"]
    assert d["phase"] == "complete" and small["passed"]
    assert tuple(d["config"]["shape"]) == shape
    n = d["config"]["n"]
    assert n == shape[0] * shape[1]
    restarts = d["restarts"]
    assert len(restarts) == d["config"]["restarts"]
    assert sum(not r["converged"] for r in restarts) == unconverged
    certs = {c["name"]: c for c in d["certificates"]}
    assert set(certs) == {"diagonal", "kron"}
    lower = d["lower_bound"]["value"]
    assert d["xstar_value"] == max(r["value"] for r in restarts)
    assert lower == max([d["xstar_value"]] + [c["rounding"]["value"] for c in certs.values()])
    assert d["lower_bound"]["source"] == source
    eps = kw_eps(n, d["lanczos"]["steps"], d["lanczos"]["delta"])
    assert d["lanczos"]["eps"] == pytest.approx(eps)
    # d is floored at 1e-3 of its mean, which raises sum d by at most 0.1%
    assert 0 <= certs["diagonal"]["sum_d"] / d["sampled"]["trace_G_estimate"] - 1 <= 1e-3
    assert 0 <= certs["kron"]["sum_d"] / d["sampled"]["kron_sum_d"] - 1 <= 1e-3
    for c in certs.values():                                 # bound = sum(d) * theta / (1 - eps)
        assert c["bound"] == pytest.approx(c["sum_d"] * c["theta"] / (1 - eps), rel=1e-12), c["name"]
    upper = d["upper_bound"]
    assert upper == min(c["bound"] for c in certs.values())
    assert d["upper_bound_probability"] == pytest.approx(1 - len(certs) * d["lanczos"]["delta"]) == 0.998
    # the gradient is muon_op's, of the same mean loss
    assert grad["loss"] == pytest.approx(muon["gradient"]["loss"], rel=1e-8)
    assert grad["l2"] == pytest.approx(muon["gradient"]["fro"], rel=1e-4)
    # the unit l2 ball lies in the cube, and the cube in the l2 ball of radius sqrt(n)
    lam = muon["power"]["lambda_max"]
    assert max(lam, d["sampled"]["trace_G_estimate"]) <= lower <= upper <= n * lam
    # quoted, rounded outward; sign descent's guarantee ||g||_1^2 / 2 L_inf over GD's ||g||_2^2 / 2 lambda_max
    assert (outward(lower, 4, False), outward(upper, 4, True)) == pytest.approx(bracket, rel=1e-12)
    assert round(upper / lower, 2) == ratio
    g_phi = grad["l1"] ** 2 / (n * grad["l2"] ** 2)
    assert float(f"{g_phi:.3g}") == phi
    gain = g_phi * n * lam
    assert (math.floor(100 * gain / upper) / 100, math.ceil(100 * gain / lower) / 100) == sign_over_gd


def test_linf_of_layer11_summary_holds():
    runs = {tag: layer11_run(tag) for tag, *_ in LAYER11}
    bound = {t: {c["name"]: c["bound"] for c in d["certificates"]} for t, (_, d, _, _) in runs.items()}
    better = {t: min(b, key=b.get) for t, b in bound.items()}
    assert better == {"attn-c-q": "diagonal", "attn-c-k": "diagonal", "attn-c-v": "kron", "attn-c-proj": "kron",
                      "mlp-c-fc": "diagonal", "mlp-c-proj": "diagonal"}
    spread = {t: max(b.values()) / min(b.values()) for t, b in bound.items()}
    assert (round(spread.pop("attn-c-k"), 2), round(spread.pop("attn-c-v"), 2)) == (2.82, 1.22)
    assert max(spread.values()) < 1.03
    share = {}                                               # L_inf / (n lambda_max), from the lower bound
    for t, (_, d, _, muon) in runs.items():
        share[t] = d["lower_bound"]["value"] / (d["config"]["n"] * muon["power"]["lambda_max"])
    assert min(share, key=share.get) == "mlp-c-fc" and math.floor(1e4 * share["mlp-c-fc"]) / 100 == 0.25
    assert max(share, key=share.get) == "attn-c-proj" and round(100 * share["attn-c-proj"]) == 47
    assert math.ceil(100 / share["attn-c-proj"]) / 100 == 2.12
    _, d, _, _ = runs["attn-c-proj"]                          # the lower bound there is x*, a restart's sign vector
    assert d["lower_bound"]["value"] == d["xstar_value"]
    small = [json.loads((run / "linf_block_small.json").read_text()) for run, *_ in runs.values()]
    assert max(s["sampled"]["grad_vs_hooks"] for s in small) < 5e-7
    ratios = [s["small"]["diag_ratio"] for s in small]
    assert (math.floor(100 * min(ratios)) / 100, math.ceil(100 * max(ratios)) / 100) == (0.97, 1.22)


def muon_over_gd(tag):
    """Muon's guaranteed decrease over GD's, (||g||_*^2 / ||g||_F^2) lambda_max / L_op, over the tightest L_op bracket
    of muon_op: the report's results and the experimental certificates (muon_op/experimental/, e.g. cert2.json)."""
    run = ANALYSIS / f"muon_op/results/opnorm/step001530_L11_{tag}"
    exp = ANALYSIS / f"muon_op/experimental/results/opnorm/step001530_L11_{tag}"
    runs = [json.loads(f.read_text()) for f in [*run.glob("*.json"), *exp.glob("*.json")]]
    lower = max(r["lower"] for r in runs if isinstance(r.get("lower"), float))
    upper = min(r["upper"] for r in runs if isinstance(r.get("upper"), float))
    full = json.loads((run / "full.json").read_text())
    gain = full["gradient"]["nuclear"] ** 2 / full["gradient"]["fro"] ** 2 * full["power"]["lambda_max"]
    return gain / upper, gain / lower


def test_sign_descent_against_gd_and_muon_on_layer11():
    sign, muon = {}, {}
    for tag, *_ in LAYER11:
        _, d, grad, m = layer11_run(tag)
        gain = grad["l1"] ** 2 / grad["l2"] ** 2 * m["power"]["lambda_max"]
        sign[tag] = (gain / d["upper_bound"], gain / d["lower_bound"]["value"])
        muon[tag] = muon_over_gd(tag)
    # as muon_op/README.md quotes them (to nearest)
    assert {t: (round(a, 1), round(b, 1)) for t, (a, b) in muon.items()} == {
        "attn-c-q": (10.0, 17.3), "attn-c-k": (2.2, 25.6), "attn-c-v": (1.7, 7.2), "attn-c-proj": (19.0, 55.1),
        "mlp-c-fc": (11.4, 19.4), "mlp-c-proj": (13.1, 56.2)}
    assert {t for t, (a, _) in sign.items() if a > 1} == {"mlp-c-fc", "mlp-c-proj"}
    assert {t for t in sign if muon[t][0] > sign[t][1]} == {"attn-c-q", "attn-c-proj", "mlp-c-proj"}
    # lm_head at step 1530, with its rigorous upper bound on L_inf
    head = json.loads((ANALYSIS / "muon_op/results/opnorm/step001530_lm-head/lmhead.json").read_text())
    bounds = json.loads((ANALYSIS / "sign_linf/results/linf_bounds/step001530/linf_bounds.json").read_text())
    g = head["gradient"]
    assert math.floor(g["l1"] ** 2 / g["fro"] ** 2 * head["lambda_max"] / bounds["structural_bound"]) == 208


def test_linf_of_layer11_c_q_against_lm_head():
    _, d, _, muon = layer11_run("attn-c-q")
    lower, upper, n, lam = d["lower_bound"]["value"], d["upper_bound"], d["config"]["n"], muon["power"]["lambda_max"]
    assert (math.floor(lower / lam), math.ceil(upper / lam)) == (2959, 38361)
    assert (round(100 * lower / (n * lam), 2), round(100 * upper / (n * lam), 1)) == (0.50, 6.5)
    assert math.ceil(n * lam / lower) == 200
    # lm_head at the same step, from its probabilistic upper bound
    sweep = rows("gd_l2/L/results/checkpoints/summary.csv")
    trivial = LM_HEAD * next(float(r["lambda_max"]) for r in sweep if r["step"] == "1530")
    head = json.loads((ANALYSIS / "sign_linf/results/linf_bounds/step001530/linf_bounds.json").read_text())
    assert (round(100 * head["upper_bound"] / trivial, 4), math.floor(trivial / head["upper_bound"] / 10) * 10) == (
        0.0069, 14590)


@pytest.mark.parametrize("path", sorted((ANALYSIS / "one_step/results/direction_curvature").glob("*.json")),
                         ids=lambda p: p.name)
def test_one_step_predictions_follow_from_the_stored_curvatures(path):
    """The best step on the quadratic lowers it by (g^T d)^2 / (2 d^T G d), at eta = g^T d / d^T G d."""
    for r in json.loads(path.read_text())["rows"]:
        if r["step"] != "best":
            continue
        assert r["eta"] == pytest.approx(r["gTd"] / r["dGd"], rel=1e-9), r["direction"]
        assert r["predicted_decrease"] == pytest.approx(r["gTd"] ** 2 / (2 * r["dGd"]), rel=1e-9), r["direction"]
