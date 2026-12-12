"""Diagnostics for a DEA assessment of R&D portfolios.

Functions
  dimensionality(n, m, s)                       rules of thumb for the number of units
  reconcile(records, totals, key, columns)      compares reported totals with the sum of their records
  efficient_by_construction(X, Y)               units the VRS model rates efficient whatever the data
  rts_class(theta_crs, theta_vrs, theta_nirs)   returns to scale of a unit (CRS, IRS or DRS)
  peers(L, efficient, ids)                      benchmarks of each inefficient unit and how often each is used
  input_excess(X, theta, S_in, names, ids)      radial and slack excess of each input, by unit and in total
  leave_one_out(X, Y, rts, ids, theta)          influence of each efficient unit on the scores of the others
"""
import numpy as np
import pandas as pd

from . import core

TOL = 1e-6


def dimensionality(n, m, s):
    """Rules of thumb for the number of units n given m inputs and s outputs: n >= 2(m + s)
    (Golany and Roll, 1989), n >= 2ms (Dyson et al., 2001) and n >= max{ms, 3(m + s)} (Cooper,
    Seiford and Tone, 2007). With fewer units, many of them tend to be rated efficient."""
    required = {"2(m+s)": 2 * (m + s), "2ms": 2 * m * s, "max(ms,3(m+s))": max(m * s, 3 * (m + s))}
    met = {k: bool(n >= v) for k, v in required.items()}
    return {"n": int(n), "m": int(m), "s": int(s), "required": required, "met": met, "all_met": all(met.values())}


def reconcile(records, totals, key, columns, rtol=1e-4, atol=1e-9):
    """Compare each unit's reported total with the sum of its records.

    records: one row per record, with a column `key` naming its unit; totals: one row per unit.
    A cell matches when |total - sum| <= max(atol, rtol * |sum|). Returns (table, corrected):
    table has one row per unit and variable with the reported total, the sum of the records, the
    relative difference in percent and a status ("match", "mismatch" or "no records"); corrected is
    `totals` with each variable replaced by the sum of its records where there are records."""
    sums = records.groupby(key)[columns].sum(min_count=1)
    tot = totals.set_index(key)
    rows = []
    for u in tot.index:
        for v in columns:
            a = float(tot.at[u, v])
            b = float(sums.at[u, v]) if u in sums.index and pd.notna(sums.at[u, v]) else np.nan
            if np.isnan(b):
                status = "no records"
            elif abs(a - b) <= max(atol, rtol * abs(b)):
                status = "match"
            else:
                status = "mismatch"
            rel = np.nan if np.isnan(b) or b == 0 else 100.0 * (a / b - 1.0)
            rows.append((u, v, a, b, rel, status))
    table = pd.DataFrame(rows, columns=[key, "variable", "reported_total", "sum_of_records",
                                        "difference_pct", "status"])
    corrected = tot.copy()
    for v in columns:
        corrected[v] = sums[v].reindex(tot.index).fillna(tot[v])
    return table, corrected.reset_index()


def efficient_by_construction(X, Y):
    """Indices of the units with the smallest value of some input or the largest value of some output.
    The input-oriented VRS model gives them a score of one whatever the other data, so their status
    says nothing about their performance."""
    idx = set(np.where(X == X.min(axis=0))[0]) | set(np.where(Y == Y.max(axis=0))[0])
    return sorted(int(i) for i in idx)


def rts_class(theta_crs, theta_vrs, theta_nirs, tol=TOL):
    """Returns to scale of a unit from its CRS, VRS and NIRS scores: CRS when the CRS and VRS scores
    are equal; otherwise IRS when the NIRS score equals the CRS score, and DRS when it does not."""
    if abs(theta_crs - theta_vrs) < tol:
        return "CRS"
    return "IRS" if abs(theta_nirs - theta_crs) < tol else "DRS"


def peers(L, efficient, ids=None, tol=TOL):
    """Benchmarks (peers) of each inefficient unit, from the intensity weights L of the phase-II model.
    Returns a table (unit, peer, lambda) and, for each unit, the number of inefficient units that use
    it as a peer (NaN for inefficient units)."""
    n = L.shape[0]
    ids = list(range(n)) if ids is None else list(ids)
    rows = [(ids[o], ids[j], float(L[o, j])) for o in range(n) if not efficient[o]
            for j in range(n) if j != o and L[o, j] > tol]
    table = pd.DataFrame(rows, columns=["unit", "peer", "lambda"])
    use = table.groupby("peer").size() if len(table) else pd.Series(dtype=int)
    counts = [float(use.get(ids[j], 0)) if efficient[j] else np.nan for j in range(n)]
    return table, counts


def input_excess(X, theta, S_in, names, ids=None):
    """Excess of each input. By unit: the radial part 100 (1 - theta) and the phase-II slack in percent
    of the observed value. In total: observed total, excess (radial plus slack), excess in percent of
    the total, share of the slack in the excess and number of inefficient units with slack over 1 %."""
    n = X.shape[0]
    ids = list(range(n)) if ids is None else list(ids)
    eff = theta > 1 - TOL
    by_unit = pd.DataFrame({"unit": ids})
    for j, v in enumerate(names):
        by_unit["radial_pct_" + v] = 100.0 * (1.0 - theta)
        by_unit["slack_pct_" + v] = 100.0 * S_in[:, j] / X[:, j]
    rows = []
    for j, v in enumerate(names):
        rad, slk = float(((1.0 - theta) * X[:, j]).sum()), float(S_in[:, j].sum())
        tot = float(X[:, j].sum())
        rows.append({"input": v, "observed_total": tot, "excess": rad + slk,
                     "excess_pct": 100.0 * (rad + slk) / tot,
                     "slack_share_pct": 100.0 * slk / (rad + slk) if rad + slk > 0 else np.nan,
                     "units_with_slack_over_1pct": int(((S_in[:, j] / X[:, j]) > 0.01)[~eff].sum())})
    return by_unit[~eff].reset_index(drop=True), pd.DataFrame(rows)


def leave_one_out(X, Y, rts="vrs", ids=None, theta=None, tol=TOL):
    """Influence of each efficient unit: the scores of the other units are estimated again without it.
    Returns, for each efficient unit, the largest rise in another unit's score, the number of units
    whose score rises and the number of units whose efficient or inefficient status changes."""
    n = X.shape[0]
    ids = list(range(n)) if ids is None else list(ids)
    if theta is None:
        theta, _ = core.farrell(X, Y, rts)
    rows = []
    for k in np.where(theta > 1 - tol)[0]:
        keep = np.arange(n) != k
        t_k, _ = core.farrell(X[keep], Y[keep], rts)
        rise = t_k - theta[keep]
        changed = (theta[keep] > 1 - tol) != (t_k > 1 - tol)
        rows.append({"unit": ids[k], "max_rise": float(np.nanmax(rise)), "units_rising": int((rise > tol).sum()),
                     "status_changes": int(changed.sum())})
    return pd.DataFrame(rows, columns=["unit", "max_rise", "units_rising", "status_changes"])
