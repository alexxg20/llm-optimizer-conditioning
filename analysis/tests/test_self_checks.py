"""The scripts' own self-tests and the figures, run as a user would run them (CPU, about 30 s in all).

The GPU modes are not run here: they need the checkpoints and hours (README, "Running").
"""
import subprocess
import sys
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[1]


def run(*args, timeout=600):
    return subprocess.run([sys.executable, "-m", *args], cwd=ANALYSIS, capture_output=True, text=True,
                          timeout=timeout)


def test_muinf_closed_form_against_enumeration():
    """sign_linf.muinf_rows --mode small: the closed form for mu_inf against enumerating all active sets."""
    r = run("sign_linf.muinf_rows", "--mode", "small")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "minimizer inside the cube: passed" in r.stdout


def test_opnorm_synthetic_checks(tmp_path):
    """muon_op.opnorm_bounds --mode synthetic: closed forms, matchings and whitened operators of the L_op bounds."""
    r = run("muon_op.opnorm_bounds", "--mode", "synthetic", "--out", str(tmp_path))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "ALL CHECKS PASSED" in r.stdout


def test_figures_from_committed_results(tmp_path):
    """figures.make_figures redraws the six figures from the results in the repository."""
    r = run("figures.make_figures", "--out", str(tmp_path))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert len(list(tmp_path.glob("*.png"))) == 6
