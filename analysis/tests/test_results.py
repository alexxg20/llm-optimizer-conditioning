"""The committed results are complete and internally consistent (CPU, under a second).

These do not rerun the GPU computations; they check that what the READMEs quote from the result files holds
together: every listed run exists and converged, every bound is on the right side of the others, and every
derived number follows from the stored inputs by the formula the README gives.
"""
import csv
import json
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


def test_linf_bounds_step918_are_consistent():
    d = json.loads((ANALYSIS / "sign_linf/results/linf_bounds/step000918/linf_bounds.json").read_text())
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
    # quoted, rounded outward: L_inf in [4,963, 28,974], 26,932 with probability 0.999
    assert int(lower) == 4963 and -int(-structural // 1) == 28974 and -int(-upper // 1) == 26932


@pytest.mark.parametrize("path", sorted((ANALYSIS / "one_step/results/direction_curvature").glob("*.json")),
                         ids=lambda p: p.name)
def test_one_step_predictions_follow_from_the_stored_curvatures(path):
    """The best step on the quadratic lowers it by (g^T d)^2 / (2 d^T G d), at eta = g^T d / d^T G d."""
    for r in json.loads(path.read_text())["rows"]:
        if r["step"] != "best":
            continue
        assert r["eta"] == pytest.approx(r["gTd"] / r["dGd"], rel=1e-9), r["direction"]
        assert r["predicted_decrease"] == pytest.approx(r["gTd"] ** 2 / (2 * r["dGd"]), rel=1e-9), r["direction"]
