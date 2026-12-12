"""Tests: known scores of a small example, diagnostics, bootstrap determinism and the command line.
Run with:  python -m pytest tests
"""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dea_portfolio import core, diagnostics as dg  # noqa: E402

# one input, one output; units 1-3 lie on the VRS frontier, unit 4 does not
X1 = np.array([[2.0], [4.0], [6.0], [5.0]])
Y1 = np.array([[1.0], [3.0], [4.0], [2.0]])


def test_crs_equals_ratio_to_best():
    th, _ = core.farrell(X1, Y1, "crs")
    ratio = Y1[:, 0] / X1[:, 0]
    np.testing.assert_allclose(th, ratio / ratio.max(), atol=1e-8)


def test_vrs_known_scores():
    th, _ = core.farrell(X1, Y1, "vrs")
    np.testing.assert_allclose(th, [1.0, 1.0, 1.0, 0.6], atol=1e-8)


def test_super_efficiency():
    th, _ = core.farrell(X1, Y1, "crs", super_eff=True)
    assert abs(th[1] - 0.75 / (4.0 / 6.0)) < 1e-8


def test_returns_to_scale_classes():
    tc, _ = core.farrell(X1, Y1, "crs")
    tv, _ = core.farrell(X1, Y1, "vrs")
    tn, _ = core.farrell(X1, Y1, "nirs")
    assert [dg.rts_class(*z) for z in zip(tc, tv, tn)] == ["IRS", "CRS", "DRS", "IRS"]


def test_efficient_by_construction():
    assert dg.efficient_by_construction(X1, Y1) == [0, 2]


def test_dimensionality_rules():
    d = dg.dimensionality(33, 3, 5)
    assert d["required"] == {"2(m+s)": 16, "2ms": 30, "max(ms,3(m+s))": 24} and d["all_met"]
    assert not dg.dimensionality(20, 3, 5)["all_met"]


def test_reconcile_flags_incomplete_total():
    rec = pd.DataFrame({"u": ["a", "a", "b", "b"], "x": [1.0, 2.0, 3.0, 4.0]})
    tot = pd.DataFrame({"u": ["a", "b"], "x": [3.0, 4.0], "name": ["A", "B"]})
    table, corr = dg.reconcile(rec, tot, "u", ["x"])
    assert table.status.tolist() == ["match", "mismatch"]
    assert corr.set_index("u").at["b", "x"] == 7.0 and "name" in corr.columns


def _sample(seed=1, n=25):
    rng = np.random.default_rng(seed)
    X = rng.uniform(1, 10, (n, 2))
    Y = X.sum(1, keepdims=True) * rng.uniform(0.5, 1.0, (n, 1))
    return X, Y


def test_bootstrap_deterministic_across_workers():
    X, Y = _sample()
    a = core.sw98_bootstrap(X, Y, "vrs", B=60, seed=7)
    b = core.sw98_bootstrap(X, Y, "vrs", B=60, seed=7, workers=2)
    np.testing.assert_allclose(a["theta_bc"], b["theta_bc"])
    assert np.all(a["lo"] <= a["hi"] + 1e-12)


def test_rts_test_p_value_in_range():
    X, Y = _sample(2)
    S, p, Sb, h, info = core.rts_test(X, Y, B=40, seed=3)
    assert 0.0 <= p <= 1.0 and 0.0 < S <= 1.0 + 1e-9 and len(Sb) == 40


def test_command_line_on_simulated_data(tmp_path):
    subprocess.run([sys.executable, os.path.join(ROOT, "examples", "make_example_data.py"), str(tmp_path)],
                   check=True)
    out = tmp_path / "results"
    subprocess.run([sys.executable, "-m", "dea_portfolio", str(tmp_path / "portfolios.csv"), "--id", "portfolio",
                    "--inputs", "FUND", "RESEARCHERS", "PARTNERSHIPS",
                    "--outputs", "SUPPORT", "PRE_TECH", "TRL_3_4", "TRL_5_6", "TRL_7_8",
                    "--records", str(tmp_path / "records.csv"), "--out", str(out),
                    "--boot", "50", "--rts-boot", "30"], check=True, cwd=ROOT)
    summary = json.load(open(out / "summary.json", encoding="utf-8"))
    mism = summary["reconciliation"]["mismatches"]
    assert [(r["portfolio"], r["variable"]) for r in mism] == [("P07", "FUND")]
    scores = pd.read_csv(out / "scores.csv")
    assert len(scores) == 30 and scores.vrs.between(0, 1 + 1e-9).all()
    assert (scores.ci_low <= scores.ci_high + 1e-12).all()
