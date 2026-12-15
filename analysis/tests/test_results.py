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


def test_linf_of_layer11_c_q_is_consistent():
    run = ANALYSIS / "sign_linf/results/linf_block/step001530_L11_attn-c-q"
    d = json.loads((run / "linf_block.json").read_text())
    small = json.loads((run / "linf_block_small.json").read_text())["small"]
    assert d["phase"] == "complete" and small["passed"]
    n = d["config"]["n"]
    assert n == 768 * 768
    restarts = d["restarts"]
    assert len(restarts) == d["config"]["restarts"]
    assert all(r["converged"] and r["steps"] < d["config"]["iters"] for r in restarts)
    lower = d["lower_bound"]["value"]
    assert lower == d["xstar_value"] == max(r["value"] for r in restarts)
    eps = kw_eps(n, d["lanczos"]["steps"], d["lanczos"]["delta"])
    assert d["lanczos"]["eps"] == pytest.approx(eps)
    certs = {c["name"]: c for c in d["certificates"]}
    assert set(certs) == {"diagonal", "kron"}
    assert certs["diagonal"]["sum_d"] == d["sampled"]["trace_G_estimate"]     # d = sampled diag(G), so sum d ~ tr G
    assert certs["kron"]["sum_d"] == d["sampled"]["kron_sum_d"]
    for c in certs.values():
        assert c["bound"] == pytest.approx(c["sum_d"] * c["theta"] / (1 - eps), rel=1e-12), c["name"]
        assert c["rounding"]["value"] <= lower, c["name"]
    upper = d["upper_bound"]
    assert upper == min(c["bound"] for c in certs.values())
    assert d["upper_bound_probability"] == pytest.approx(1 - len(certs) * d["lanczos"]["delta"]) == 0.998
    # the unit l2 ball lies in the cube, and the cube in the l2 ball of radius sqrt(n)
    lam = json.loads((ANALYSIS / "muon_op/results/opnorm/step001530_L11_attn-c-q/full.json").read_text())
    lam = lam["power"]["lambda_max"]
    assert max(lam, d["sampled"]["trace_G_estimate"]) <= lower <= upper <= n * lam
    # quoted, rounded outward: L_inf in [245.9, 3,188] with probability 0.998
    assert (math.floor(10 * lower) / 10, math.ceil(upper)) == (245.9, 3188)
    assert (round(upper / lower, 2), math.floor(lower / lam), math.ceil(upper / lam)) == (12.96, 2959, 38361)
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
