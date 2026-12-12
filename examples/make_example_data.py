"""Simulated R&D portfolios for trying the package (no real data).

Writes two files to the folder given as argument (default: this script's folder):
  portfolios.csv  one row per portfolio with the reported totals of three inputs (FUND, in millions;
                  RESEARCHERS; PARTNERSHIPS) and five outputs (SUPPORT, PRE_TECH, TRL_3_4, TRL_5_6,
                  TRL_7_8: results by technology readiness level)
  records.csv     the records behind those totals: several innovation challenges per portfolio
The reported FUND of portfolio P07 leaves out one of its records, so reconciliation finds a mismatch.
"""
import os
import sys

import numpy as np
import pandas as pd

INPUTS = ["FUND", "RESEARCHERS", "PARTNERSHIPS"]
OUTPUTS = ["SUPPORT", "PRE_TECH", "TRL_3_4", "TRL_5_6", "TRL_7_8"]


def simulate(seed=2026, n=30):
    rng = np.random.default_rng(seed)
    fund = rng.lognormal(np.log(8.0), 0.7, n)
    researchers = np.maximum(np.round(fund * rng.uniform(12, 30, n)), 5)
    partners = np.maximum(np.round(fund * rng.uniform(4, 12, n)), 2)
    eff = rng.uniform(0.55, 1.0, n)
    eff[rng.choice(n, 6, replace=False)] = 1.0
    level = fund ** 0.4 * researchers ** 0.4 * partners ** 0.2 * eff
    shares = np.array([0.30, 0.20, 0.22, 0.18, 0.10])
    rows = []
    for i in range(n):
        k = int(rng.integers(4, 13))
        f = np.round(fund[i] * rng.dirichlet(np.ones(k)), 3)
        cols = {"FUND": f,
                "RESEARCHERS": rng.multinomial(int(researchers[i]), np.ones(k) / k),
                "PARTNERSHIPS": rng.multinomial(int(partners[i]), np.ones(k) / k)}
        for name, sh in zip(OUTPUTS, shares):
            cols[name] = rng.multinomial(int(rng.poisson(2.0 * level[i] * sh)), np.ones(k) / k)
        for r in range(k):
            rows.append({"portfolio": "P%02d" % (i + 1), "record": "P%02d.%d" % (i + 1, r + 1),
                         **{c: cols[c][r] for c in INPUTS + OUTPUTS}})
    records = pd.DataFrame(rows)
    totals = records.groupby("portfolio", as_index=False)[INPUTS + OUTPUTS].sum()
    totals["FUND"] = totals["FUND"].round(3)
    p07 = records[records.portfolio == "P07"]
    totals.loc[totals.portfolio == "P07", "FUND"] = round(p07.FUND.sum() - p07.FUND.max(), 3)
    return totals, records


def main(out=None):
    out = out or os.path.dirname(os.path.abspath(__file__))
    os.makedirs(out, exist_ok=True)
    totals, records = simulate()
    totals.to_csv(os.path.join(out, "portfolios.csv"), index=False)
    records.to_csv(os.path.join(out, "records.csv"), index=False)
    print("wrote %d portfolios and %d records to %s" % (len(totals), len(records), out))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
