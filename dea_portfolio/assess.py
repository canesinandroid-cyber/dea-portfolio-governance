"""Complete DEA assessment of a set of units, such as the R&D portfolios of an organization.

Steps: optional reconciliation of the reported totals with their records; a check of the number of
units against the numbers of inputs and outputs; input-oriented scores under constant (CRS), variable
(VRS) and non-increasing (NIRS) returns to scale; returns-to-scale class of each unit and the bootstrap
test of constant against variable returns (Simar and Wilson, 2002); phase-II slacks, input excess and
peers; units efficient by construction; leave-one-out influence; and bias-corrected scores with
confidence intervals from the smoothed bootstrap (Simar and Wilson, 1998).

Command line:
    python -m dea_portfolio DATA.csv --id ID --inputs X1 X2 ... --outputs Y1 Y2 ... --out DIR
        [--rts vrs|crs] [--boot 2000] [--rts-boot 1000] [--bw ucv|nrr] [--seed 20261211]
        [--workers 1] [--records RECORDS.csv] [--key KEY]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from . import core
from . import diagnostics as dg

TOL = 1e-6
TABLES = ("scores", "peers", "input_excess_by_unit", "input_excess_total", "leave_one_out")


def _matrix(df, cols, kind, positive):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError("%s not found in the data: %s" % (kind, ", ".join(missing)))
    vals = df[cols].apply(pd.to_numeric, errors="coerce")
    bad = vals.columns[vals.isna().any()].tolist()
    if bad:
        raise ValueError("%s with missing or non-numeric values: %s" % (kind, ", ".join(bad)))
    if positive and (vals <= 0).any().any():
        raise ValueError("inputs must be strictly positive")
    if not positive and (vals < 0).any().any():
        raise ValueError("outputs must be non-negative")
    return vals.to_numpy(float)


def assess(data, inputs, outputs, id_col=None, rts="vrs", boot=2000, rts_boot=1000, bw="ucv",
           seed=20261211, workers=1):
    """Assess the units in `data` (one row per unit). rts: "vrs" or "crs" for the main model.
    boot = 0 skips the bootstrap and rts_boot = 0 the returns-to-scale test. Returns a dict with the
    tables named in TABLES (pandas DataFrames) and a summary (dict)."""
    if rts not in ("vrs", "crs"):
        raise ValueError("rts must be 'vrs' or 'crs'")
    X = _matrix(data, list(inputs), "inputs", True)
    Y = _matrix(data, list(outputs), "outputs", False)
    ids = data[id_col].tolist() if id_col else list(range(1, len(data) + 1))
    n, m, s = X.shape[0], X.shape[1], Y.shape[1]
    tc, _ = core.farrell(X, Y, "crs")
    tv, _ = core.farrell(X, Y, "vrs")
    tn, _ = core.farrell(X, Y, "nirs")
    theta = tv if rts == "vrs" else tc
    eff = theta > 1 - TOL
    S_in, _, L = core.slacks(X, Y, theta, rts)
    peer_table, peer_count = dg.peers(L, eff, ids)
    by_constr = dg.efficient_by_construction(X, Y) if rts == "vrs" else []
    scores = pd.DataFrame({"unit": ids, "crs": tc, "vrs": tv, "nirs": tn, "scale_efficiency": tc / tv,
                           "returns_to_scale": [dg.rts_class(*z) for z in zip(tc, tv, tn)],
                           "efficient": eff, "efficient_by_construction": [i in by_constr for i in range(n)],
                           "peer_count": peer_count})
    ex_unit, ex_total = dg.input_excess(X, theta, S_in, list(inputs), ids)
    loo = dg.leave_one_out(X, Y, rts, ids, theta)
    summary = {"n": n, "inputs": list(inputs), "outputs": list(outputs),
               "model": rts.upper() + ", input orientation",
               "dimensionality": dg.dimensionality(n, m, s),
               "efficient": {"crs": int((tc > 1 - TOL).sum()), "vrs": int((tv > 1 - TOL).sum())},
               "efficient_by_construction": [ids[i] for i in by_constr],
               "influential_units": loo.loc[loo.status_changes > 0, "unit"].tolist()}
    if rts_boot > 0:
        S, p, _, h, _ = core.rts_test(X, Y, B=rts_boot, seed=seed + 1, bw=bw, workers=workers)
        summary["rts_test"] = {"statistic": float(S), "p_value": float(p), "replications": int(rts_boot),
                               "bandwidth": float(h)}
    if boot > 0:
        b = core.sw98_bootstrap(X, Y, rts, B=boot, seed=seed, bw=bw, workers=workers)
        scores["bias_corrected"] = b["theta_bc"]
        scores["ci_low"], scores["ci_high"], scores["boot_sd"] = b["lo"], b["hi"], b["sd"]
        scores["bias_ratio"] = b["bias_ratio"]
        summary["bootstrap"] = {"replications": int(boot), "bandwidth": float(b["h"]),
                                "units_below_one": int(b["bw_info"]["m"]),
                                "mean_bias": float(np.nanmean(b["bias"])),
                                "mean_ci_width": float(np.nanmean(b["hi"] - b["lo"]))}
    out = {"scores": scores, "peers": peer_table, "input_excess_by_unit": ex_unit,
           "input_excess_total": ex_total, "leave_one_out": loo, "summary": summary}
    return out


def _plain(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m dea_portfolio",
                                 description="DEA assessment of a set of units, such as R&D portfolios.")
    ap.add_argument("data", help="CSV file with one row per unit")
    ap.add_argument("--inputs", nargs="+", required=True, help="input columns")
    ap.add_argument("--outputs", nargs="+", required=True, help="output columns")
    ap.add_argument("--id", dest="id_col", help="column that names the units")
    ap.add_argument("--out", default="dea_results", help="folder for the result files")
    ap.add_argument("--rts", choices=["vrs", "crs"], default="vrs", help="returns to scale of the main model")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap replications (0 skips)")
    ap.add_argument("--rts-boot", type=int, default=1000, help="replications of the returns-to-scale test (0 skips)")
    ap.add_argument("--bw", choices=["ucv", "nrr"], default="ucv",
                    help="bandwidth rule: cross-validation (ucv) or robust normal reference (nrr)")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--workers", type=int, default=1, help="processes for the bootstrap")
    ap.add_argument("--records", help="CSV file with the records behind the totals, one row per record")
    ap.add_argument("--key", help="column that links each record to its unit (default: the --id column)")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    data = pd.read_csv(a.data)
    recon = None
    if a.records:
        key = a.key or a.id_col
        if not key:
            ap.error("--records needs --key or --id")
        rec = pd.read_csv(a.records)
        cols = [c for c in list(a.inputs) + list(a.outputs) if c in rec.columns]
        table, data = dg.reconcile(rec, data, key, cols)
        table.to_csv(os.path.join(a.out, "reconciliation.csv"), index=False)
        data.to_csv(os.path.join(a.out, "corrected_data.csv"), index=False)
        mism = table[table.status == "mismatch"]
        recon = {"cells": int(len(table)), "status": table.status.value_counts().to_dict(),
                 "mismatches": mism.drop(columns="status").to_dict("records")}
    res = assess(data, a.inputs, a.outputs, a.id_col, a.rts, a.boot, a.rts_boot, a.bw, a.seed, a.workers)
    if recon is not None:
        res["summary"]["reconciliation"] = recon
    for name in TABLES:
        res[name].to_csv(os.path.join(a.out, name + ".csv"), index=False)
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(res["summary"], f, indent=1, default=_plain)
    S = res["summary"]
    lines = ["units: %d; inputs: %d; outputs: %d; all rules of thumb met: %s"
             % (S["n"], len(S["inputs"]), len(S["outputs"]), S["dimensionality"]["all_met"])]
    if recon is not None:
        lines.append("reconciliation: %d cells, %d mismatches" % (recon["cells"], len(recon["mismatches"])))
    lines.append("efficient units: %d (CRS), %d (VRS)" % (S["efficient"]["crs"], S["efficient"]["vrs"]))
    if "rts_test" in S:
        lines.append("test of constant returns to scale: S = %.4f, p = %.3f" % (S["rts_test"]["statistic"],
                                                                               S["rts_test"]["p_value"]))
    lines.append("efficient by construction: %s" % (", ".join(map(str, S["efficient_by_construction"])) or "none"))
    lines.append("units whose removal changes another unit's status: %s"
                 % (", ".join(map(str, S["influential_units"])) or "none"))
    if "bootstrap" in S:
        lines.append("bootstrap: %d replications, mean interval width %.3f" % (S["bootstrap"]["replications"],
                                                                            S["bootstrap"]["mean_ci_width"]))
    lines.append("results written to " + os.path.abspath(a.out))
    print("\n".join(lines))
    return res
