"""Reproduce the numbers and tables of the study of the thematic R&D portfolios of the Brazilian
Agricultural Research Corporation (Embrapa): 34 portfolios in the records, 33 assessed.
The two input files are Embrapa records. They are not distributed with this package and are
available upon reasonable request, subject to authorization by Embrapa.

Usage
    python replication/reproduce_v1.py DATA_DIR OUT_DIR [--boot 2000] [--workers 2]

Inputs (in DATA_DIR)
    challenge_records.csv   one row per innovation challenge (340 rows, 34 portfolios), 14 variables
    estimation_file.csv     portfolio totals of the file used in the original EMS estimation (34 rows)

Outputs (in OUT_DIR)
    reconciliation.csv, corrected_totals.csv, scores_by_specification.csv, specification_comparison.csv,
    results_by_portfolio.csv, input_excess_by_portfolio.csv, input_excess_aggregate.csv,
    leave_one_out.csv, imputation_log.csv and summary.json

Variables: R_SEG corporate funding (I1), R_CFIN external funding (I2), EE researchers (I3), PAR_I and PAR_E
partnerships (I4, I5), PROJ projects (I6), TRL_AP support results (O1), TRL_PRE pre-technological results (O2),
TRL_3 ... TRL_8 technological results by readiness level (O3-O8). Portfolio 19 (Organizational innovation) is
excluded from all models. The bootstrap and the returns-to-scale test use fixed seeds, so the output is
deterministic for a given number of replications.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dea_portfolio import core as dc  # noqa: E402

V14 = ["R_SEG", "R_CFIN", "EE", "PAR_I", "PAR_E", "PROJ", "TRL_AP", "TRL_PRE",
       "TRL_3", "TRL_4", "TRL_5", "TRL_6", "TRL_7", "TRL_8"]
IN6, OUT8 = V14[:6], V14[6:]
OUT5 = ["TRL_AP", "TRL_PRE", "T34", "T56", "T78"]
TOL = 1e-6


def reconcile(rec, est):
    sums = rec.groupby("pnum")[V14].sum(min_count=1)
    rows = []
    for p in est.index:
        for v in V14:
            a = est.at[p, v]
            b = sums.at[p, v] if p in sums.index else np.nan
            status = "no records" if pd.isna(b) else ("match" if abs(a - b) <= 0.5 else "mismatch")
            rel = np.nan if pd.isna(b) or b == 0 else 100 * (a / b - 1)
            rows.append((p, v, a, b, rel, status))
    table = pd.DataFrame(rows, columns=["dmu", "variable", "estimation_file", "sum_of_records", "difference_pct", "status"])
    corrected = sums.reindex(est.index).copy()
    for v in V14:                                   # variables without challenge records keep the file value
        corrected[v] = corrected[v].fillna(est[v])
    return table, corrected


def aggregate(df):
    out = pd.DataFrame(index=df.index)
    out["FUND"] = (df.R_SEG + df.R_CFIN) / 1e6
    out["EE"] = df.EE
    out["PART"] = df.PAR_I + df.PAR_E
    out["PROJ"] = df.PROJ
    out["TRL_AP"], out["TRL_PRE"] = df.TRL_AP, df.TRL_PRE
    out["T34"], out["T56"], out["T78"] = df.TRL_3 + df.TRL_4, df.TRL_5 + df.TRL_6, df.TRL_7 + df.TRL_8
    return out


def impute(rec):
    """Imputation of missing inputs of active challenges (specification S2i)."""
    r = rec.copy()
    act = (r[OUT8].fillna(0).sum(axis=1) > 0) | (r.EE.fillna(0) > 0)
    nofund = r.R_SEG.isna() & r.R_CFIN.isna()
    r["FUND"] = r.R_SEG.fillna(0) + r.R_CFIN.fillna(0)
    r["PART"] = r.PAR_I.fillna(0) + r.PAR_E.fillna(0)
    nf, ne, npart = act & nofund, act & r.EE.isna(), act & r.PAR_I.isna() & r.PAR_E.isna()
    log = []
    for p, g in r.groupby("pnum"):
        okf = act[g.index] & ~(g.R_SEG.isna() & g.R_CFIN.isna()) & g.EE.notna() & (g.EE > 0)
        r_fe = g.loc[okf, "FUND"].sum() / g.loc[okf, "EE"].sum() if okf.any() else np.nan
        med_f = g.loc[act[g.index] & ~(g.R_SEG.isna() & g.R_CFIN.isna()), "FUND"].median()
        okp = act[g.index] & ~(g.PAR_I.isna() & g.PAR_E.isna()) & g.EE.notna() & (g.EE > 0)
        r_pe = g.loc[okp, "PART"].sum() / g.loc[okp, "EE"].sum() if okp.any() else np.nan
        oke = act[g.index] & g.EE.notna() & ~(g.R_SEG.isna() & g.R_CFIN.isna()) & (g.FUND > 0)
        r_ef = g.loc[oke, "EE"].sum() / g.loc[oke, "FUND"].sum() if oke.any() else np.nan
        for i in g.index:
            if nf[i]:
                v = r.at[i, "EE"] * r_fe if pd.notna(r.at[i, "EE"]) and pd.notna(r_fe) else med_f
                r.at[i, "FUND"] = v
                log.append((p, i, "FUND", v))
            if ne[i] and pd.notna(r_ef) and r.at[i, "FUND"] > 0:
                v = r.at[i, "FUND"] * r_ef
                r.at[i, "EE"] = v
                log.append((p, i, "EE", v))
            if npart[i] and pd.notna(r_pe) and pd.notna(r.at[i, "EE"]):
                v = r.at[i, "EE"] * r_pe
                r.at[i, "PART"] = v
                log.append((p, i, "PART", v))
    agg = r.groupby("pnum").agg(FUND=("FUND", "sum"), EE=("EE", "sum"), PART=("PART", "sum"))
    agg["FUND"] = agg.FUND / 1e6
    return agg, pd.DataFrame(log, columns=["pnum", "row", "variable", "imputed_value"]), act, nofund


def rts_class(tc, tv, tn):
    if abs(tc - tv) < TOL:
        return "CRS"
    return "IRS" if abs(tn - tc) < TOL else "DRS"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rec = pd.read_csv(os.path.join(a.data_dir, "challenge_records.csv"))
    est = pd.read_csv(os.path.join(a.data_dir, "estimation_file.csv")).set_index("dmu")
    S = {}

    # 1. reconciliation and corrected totals
    rtab, corr = reconcile(rec, est)
    rtab.to_csv(os.path.join(a.out_dir, "reconciliation.csv"), index=False)
    corr.to_csv(os.path.join(a.out_dir, "corrected_totals.csv"))
    S["cells"] = len(rtab)
    S["cells_by_status"] = rtab.status.value_counts().to_dict()
    S["mismatches"] = rtab[rtab.status != "match"].to_dict("records")

    keep = [d for d in est.index if d != 19]
    E0, C = est.loc[keep], corr.loc[keep]
    A, A0 = aggregate(C), aggregate(E0)
    n = len(keep)

    # 2. specifications
    specs = {
        "S0": (E0[IN6].to_numpy(float), E0[OUT8].to_numpy(float)),
        "S1": (C[IN6].to_numpy(float), C[OUT8].to_numpy(float)),
        "S2": (A[["FUND", "EE", "PART"]].to_numpy(float), A[OUT5].to_numpy(float)),
        "S2p": (A[["FUND", "EE", "PROJ"]].to_numpy(float), A[OUT5].to_numpy(float)),
    }
    agg_i, implog, act, nofund = impute(rec[rec.pnum != 19])
    implog.to_csv(os.path.join(a.out_dir, "imputation_log.csv"), index=False)
    Xi = agg_i.loc[keep].copy()
    Xi.loc[16, "EE"] = C.loc[16, "EE"]            # no researcher records at the challenge level
    specs["S2i"] = (Xi[["FUND", "EE", "PART"]].to_numpy(float), A[OUT5].to_numpy(float))
    scores = {}
    for k, (X, Y) in specs.items():
        tc, _ = dc.farrell(X, Y, "crs")
        tv, _ = dc.farrell(X, Y, "vrs")
        scores[k + "_crs"], scores[k + "_vrs"] = tc, tv
        if k in ("S0", "S1"):
            scores[k + "_crs_super"], _ = dc.farrell(X, Y, "crs", super_eff=True)
    X2, Y2 = specs["S2"]
    ar = [(1, 2), (2, 3), (3, 4)]                   # u_pre <= u_T34 <= u_T56 <= u_T78
    scores["S3_crs"], _, _ = dc.multiplier_ar(X2, Y2, "crs", ar)
    scores["S3_vrs"], _, _ = dc.multiplier_ar(X2, Y2, "vrs", ar)
    sc = pd.DataFrame(scores, index=keep)
    sc.index.name = "dmu"
    sc.to_csv(os.path.join(a.out_dir, "scores_by_specification.csv"))
    rows = []
    for k in ["S0", "S1", "S2", "S2p", "S2i", "S3"]:
        ev, ec = sc[k + "_vrs"] > 1 - TOL, sc[k + "_crs"] > 1 - TOL
        rows.append({"spec": k, "eff_crs": int(ec.sum()), "eff_vrs": int(ev.sum()),
                     "mean_vrs_ineff": sc.loc[~ev, k + "_vrs"].mean(),
                     "rho_vrs_vs_S2": spearmanr(sc[k + "_vrs"].round(6), sc["S2_vrs"].round(6)).correlation,  # exact ties at 1
                     "status_changes_vs_S2": int((ev != (sc["S2_vrs"] > 1 - TOL)).sum())})
    pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, "specification_comparison.csv"), index=False)
    rob = sum((sc[k + "_vrs"] > 1 - TOL).astype(int) for k in ["S1", "S2", "S2p", "S2i", "S3"])
    S["robust"] = {"all5": int((rob == 5).sum()), "none": int((rob == 0).sum()), "mixed": int(((rob > 0) & (rob < 5)).sum())}
    S["s0_super_biological_inputs"] = float(sc.loc[21, "S0_crs_super"])
    S["s1_super_biological_inputs"] = float(sc.loc[21, "S1_crs_super"])

    # 3. main specification: scale, slacks, peers, influence
    tc, tv = sc["S2_crs"].to_numpy(), sc["S2_vrs"].to_numpy()
    tn, _ = dc.farrell(X2, Y2, "nirs")
    rts = [rts_class(*z) for z in zip(tc, tv, tn)]
    Si, So, L = dc.slacks(X2, Y2, tv, "vrs")
    eff = tv > 1 - TOL
    peer = (L > 1e-6) & ~np.eye(n, dtype=bool)
    peer_count = np.where(eff, peer[~eff].sum(0), np.nan)
    ex = pd.DataFrame(index=keep)
    for j, v in enumerate(["FUND", "EE", "PART"]):
        ex["radial_" + v] = 100 * (1 - tv)
        ex["slack_" + v] = 100 * Si[:, j] / X2[:, j]
    ex[~eff].to_csv(os.path.join(a.out_dir, "input_excess_by_portfolio.csv"))
    agg_rows = []
    for j, v in enumerate(["FUND", "EE", "PART"]):
        rad, slk = ((1 - tv) * X2[:, j]).sum(), Si[:, j].sum()
        agg_rows.append({"input": v, "observed_total": X2[:, j].sum(), "excess": rad + slk,
                         "excess_pct": 100 * (rad + slk) / X2[:, j].sum(), "slack_share_pct": 100 * slk / (rad + slk),
                         "units_with_slack_over_1pct": int(((Si[:, j] / X2[:, j]) > 0.01)[~eff].sum())})
    pd.DataFrame(agg_rows).to_csv(os.path.join(a.out_dir, "input_excess_aggregate.csv"), index=False)
    by_default = sorted({keep[int(np.argmin(X2[:, j]))] for j in range(3)} | {keep[int(np.argmax(Y2[:, r]))] for r in range(5)})
    S["efficient_by_construction"] = by_default
    loo = []
    for k in np.where(eff)[0]:
        m = np.arange(n) != k
        t_k, _ = dc.farrell(X2[m], Y2[m], "vrs")
        loo.append({"dmu": keep[k], "max_rise": float((t_k - tv[m]).max()),
                    "status_changes": int(((tv[m] > 1 - TOL) != (t_k > 1 - TOL)).sum())})
    pd.DataFrame(loo).to_csv(os.path.join(a.out_dir, "leave_one_out.csv"), index=False)

    # 4. inference: returns-to-scale test and bootstrap, with two bandwidth rules
    for bw in ["ucv", "nrr"]:
        Sst, p, _, h, info = dc.rts_test(X2, Y2, B=a.boot, seed=20261212, bw=bw, workers=a.workers)
        S["rts_test_" + bw] = {"S": float(Sst), "p": float(p), "h": float(h), "B": a.boot}
    boots = {bw: dc.sw98_bootstrap(X2, Y2, "vrs", B=a.boot, seed=20261211, bw=bw, workers=a.workers) for bw in ["ucv", "nrr"]}
    b = boots["ucv"]
    S["bootstrap"] = {"h": float(b["h"]), "m": int(b["bw_info"]["m"]), "mean_bias": float(b["bias"].mean()),
                      "mean_ci_width": float((b["hi"] - b["lo"]).mean()), "min_bias_ratio": float(b["bias_ratio"].min()),
                      "max_diff_bc_ucv_nrr": float(np.abs(b["theta_bc"] - boots["nrr"]["theta_bc"]).max())}
    res = pd.DataFrame({"vrs": tv, "bias_corrected": b["theta_bc"], "ci_low": b["lo"], "ci_high": b["hi"],
                        "crs": tc, "scale_eff": tc / tv, "rts": rts, "robust_count": rob.to_numpy(),
                        "peer_count": peer_count}, index=keep)
    res.index.name = "dmu"
    res.to_csv(os.path.join(a.out_dir, "results_by_portfolio.csv"))
    json.dump(S, open(os.path.join(a.out_dir, "summary.json"), "w"), indent=1, default=float)
    print(json.dumps(S, indent=1, default=float))


if __name__ == "__main__":
    main()
