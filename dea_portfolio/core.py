"""Data envelopment analysis routines (input orientation).

All models are solved as linear programs with SciPy's HiGHS interface.
  X: (n, m) inputs; Y: (n, s) outputs; units are rows.
  rts: "crs" (Charnes-Cooper-Rhodes), "vrs" (Banker-Charnes-Cooper) or "nirs".
Functions
  farrell(X, Y, rts, X_ref, Y_ref, super_eff)   radial input efficiency (theta) of each unit
  slacks(X, Y, theta, rts)                       phase-II input/output slacks and intensity weights
  multiplier_ar(X, Y, rts, ar_pairs)             multiplier model with ordinal output-weight restrictions
  sw98_bootstrap(X, Y, rts, B, seed)             Simar-Wilson (1998) smoothed bootstrap (reflection method)
  rts_test(X, Y, B, seed)                        Simar-Wilson (2002) bootstrap test of H0: CRS against VRS
"""
import numpy as np
from scipy.optimize import linprog

TOL = 1e-9


def _map(func, args, workers, chunksize):
    """Apply func to each item of args, in worker processes when workers > 1 and the platform can
    fork; otherwise sequentially. Results do not depend on the number of workers."""
    if workers > 1:
        import multiprocessing as mp
        try:
            ctx = mp.get_context("fork")
        except ValueError:                                  # no fork start method (Windows)
            ctx = None
        if ctx is not None:
            with ctx.Pool(workers) as pool:
                return pool.map(func, args, chunksize=chunksize)
    return [func(a) for a in args]


def _env_lp(xo, yo, Xr, Yr, rts):
    """min theta s.t. Xr' lam <= theta xo, Yr' lam >= yo, (rts constraint), lam >= 0."""
    k = Xr.shape[0]
    m, s = Xr.shape[1], Yr.shape[1]
    c = np.zeros(k + 1); c[0] = 1.0
    A_in = np.hstack([-xo.reshape(-1, 1), Xr.T])           # sum lam x - theta xo <= 0
    A_out = np.hstack([np.zeros((s, 1)), -Yr.T])            # -sum lam y <= -yo
    A_ub = np.vstack([A_in, A_out]); b_ub = np.concatenate([np.zeros(m), -yo])
    A_eq = b_eq = None
    if rts == "vrs":
        A_eq = np.hstack([[0.0], np.ones(k)]).reshape(1, -1); b_eq = [1.0]
    elif rts == "nirs":
        A_ub = np.vstack([A_ub, np.hstack([[0.0], np.ones(k)])]); b_ub = np.append(b_ub, 1.0)
    bounds = [(None, None)] + [(0, None)] * k
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if r.status != 0:
        return np.nan, None
    return r.x[0], r.x[1:]


def farrell(X, Y, rts="crs", X_ref=None, Y_ref=None, super_eff=False):
    """Radial input efficiency of each row of (X, Y) against the reference technology (X_ref, Y_ref).
    super_eff=True excludes the evaluated unit from its own reference set (Andersen-Petersen); requires
    the evaluated units to be the reference units. Infeasible programs return NaN."""
    X_ref = X if X_ref is None else X_ref
    Y_ref = Y if Y_ref is None else Y_ref
    n = X.shape[0]
    th = np.full(n, np.nan); lam = np.full((n, X_ref.shape[0]), np.nan)
    for o in range(n):
        if super_eff:
            keep = np.arange(X_ref.shape[0]) != o
            t, l = _env_lp(X[o], Y[o], X_ref[keep], Y_ref[keep], rts)
            if l is not None:
                full = np.zeros(X_ref.shape[0]); full[keep] = l; lam[o] = full
        else:
            t, l = _env_lp(X[o], Y[o], X_ref, Y_ref, rts)
            if l is not None:
                lam[o] = l
        th[o] = t
    return th, lam


def slacks(X, Y, theta, rts="crs"):
    """Phase II: maximize the sum of slacks, each scaled by the sample mean of its variable,
    with theta fixed at its phase-I value. Returns input slacks, output slacks and intensity weights."""
    n, m = X.shape; s = Y.shape[1]
    xs, ys = X.mean(0), Y.mean(0)
    S_in = np.zeros((n, m)); S_out = np.zeros((n, s)); L = np.zeros((n, n))
    for o in range(n):
        # variables: lam (n), s_in (m), s_out (s)
        c = np.concatenate([np.zeros(n), -1.0 / xs, -1.0 / ys])
        A_eq = np.vstack([np.hstack([X.T, np.eye(m), np.zeros((m, s))]),
                          np.hstack([Y.T, np.zeros((s, m)), -np.eye(s)])])
        b_eq = np.concatenate([theta[o] * X[o], Y[o]])
        if rts == "vrs":
            A_eq = np.vstack([A_eq, np.concatenate([np.ones(n), np.zeros(m + s)])]); b_eq = np.append(b_eq, 1.0)
        r = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=[(0, None)] * (n + m + s), method="highs")
        if r.status == 0:
            L[o] = r.x[:n]; S_in[o] = r.x[n:n + m]; S_out[o] = r.x[n + m:]
        else:
            L[o] = np.nan; S_in[o] = np.nan; S_out[o] = np.nan
    return S_in, S_out, L


def multiplier_ar(X, Y, rts="crs", ar_pairs=()):
    """Input-oriented multiplier model. ar_pairs: tuples (a, b) imposing u_a <= u_b on output weights
    (ordinal assurance region). Returns efficiency and the optimal output and input weights."""
    n, m = X.shape; s = Y.shape[1]
    eff = np.full(n, np.nan); U = np.full((n, s), np.nan); V = np.full((n, m), np.nan)
    vrs = rts == "vrs"
    nv = s + m + (1 if vrs else 0)
    for o in range(n):
        c = np.zeros(nv); c[:s] = -Y[o]
        if vrs:
            c[-1] = 1.0                                   # objective u.y_o - u0
        A_eq = np.zeros((1, nv)); A_eq[0, s:s + m] = X[o]
        rows = []
        for j in range(n):
            a = np.zeros(nv); a[:s] = Y[j]; a[s:s + m] = -X[j]
            if vrs:
                a[-1] = -1.0
            rows.append(a)
        for (a_, b_) in ar_pairs:
            a = np.zeros(nv); a[a_] = 1.0; a[b_] = -1.0
            rows.append(a)
        A_ub = np.array(rows); b_ub = np.zeros(A_ub.shape[0])
        bounds = [(0, None)] * (s + m) + ([(None, None)] if vrs else [])
        r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0], bounds=bounds, method="highs")
        if r.status == 0:
            eff[o] = -r.fun; U[o] = r.x[:s]; V[o] = r.x[s:s + m]
    return eff, U, V


def silverman_reflected(theta):
    """Silverman's rule-of-thumb bandwidth computed on the reflected sample {theta, 2 - theta}.
    Kept for reference only: with many estimates equal to one the interquartile range of the
    reflected sample is zero and so is this bandwidth (see adjusted_bandwidth)."""
    w = np.concatenate([theta, 2.0 - theta])
    sd = w.std(ddof=1)
    iqr = np.subtract(*np.percentile(w, [75, 25]))
    return 0.9 * min(sd, iqr / 1.34) * len(w) ** (-0.2), w


def ucv_bandwidth(x):
    """Least-squares (unbiased) cross-validation bandwidth for a Gaussian kernel, with the criterion
    and search interval of R's stats::bw.ucv, computed exactly over all pairs."""
    x = np.asarray(x, float); n = len(x)
    d2 = (x[:, None] - x[None, :]) ** 2
    iu = np.triu_indices(n, 1)
    d2 = d2[iu]

    def crit(h):
        u = d2 / h ** 2
        term = np.exp(-u / 4.0) - np.sqrt(8.0) * np.exp(-u / 2.0)
        return (0.5 + term.sum() / n) / (n * h * np.sqrt(np.pi))

    hmax = 1.144 * x.std(ddof=1) * n ** (-0.2)
    grid = np.geomspace(0.1 * hmax, hmax, 400)
    vals = np.array([crit(h) for h in grid])
    k = int(np.argmin(vals))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    from scipy.optimize import minimize_scalar
    r = minimize_scalar(crit, bounds=(lo, hi), method="bounded", options={"xatol": 1e-8})
    h = r.x if r.fun <= vals[k] else grid[k]
    return h, bool(k == 0 or k == len(grid) - 1)


def adjusted_bandwidth(theta, rule="ucv", tol=1e-6):
    """Bandwidth for the smoothed bootstrap when many estimates equal one (Simar and Wilson, 2008,
    eq. 4.86): computed on the reflected set of the m estimates below one and rescaled to the full
    sample, h = h_2m * 2^(1/5) * (m/n)^(1/5) * sd(theta) / sd(reflected set).
    rule: "ucv" (cross-validation) or "nrr" (robust normal-reference rule, Silverman 1986)."""
    theta = np.asarray(theta, float); n = len(theta)
    tm = theta[theta < 1.0 - tol]; m = len(tm)
    w2m = np.concatenate([tm, 2.0 - tm])
    if rule == "ucv":
        h2m, at_edge = ucv_bandwidth(w2m)
    else:
        iqr = np.subtract(*np.percentile(w2m, [75, 25]))
        h2m, at_edge = 0.9 * min(w2m.std(ddof=1), iqr / 1.34) * len(w2m) ** (-0.2), False
    h = h2m * 2 ** 0.2 * (m / n) ** 0.2 * theta.std(ddof=1) / w2m.std(ddof=1)
    w = np.concatenate([theta, 2.0 - theta])               # full reflected sample used for the draws
    return h, w, {"m": m, "h_2m": h2m, "edge": at_edge}


def _smoothed_draw(theta, h, w, rng):
    """One smoothed-bootstrap draw of Farrell efficiencies (reflection method, Simar-Wilson 1998)."""
    n = len(theta)
    beta = rng.choice(w, size=n, replace=True)
    eps = rng.standard_normal(n)
    sw2 = w.var(ddof=1)
    tstar = beta.mean() + (beta - beta.mean() + h * eps) / np.sqrt(1.0 + h ** 2 / sw2)
    return np.where(tstar > 1.0, 2.0 - tstar, tstar)


def _boot_rep(args):
    X, Y, rts, th, h, w, seed = args
    rng = np.random.default_rng(seed)
    tt = _smoothed_draw(th, h, w, rng)
    Xs = X * (th / tt)[:, None]                            # pseudo-inputs on rays through the data
    out, _ = farrell(X, Y, rts, X_ref=Xs, Y_ref=Y)
    return out


def sw98_bootstrap(X, Y, rts="vrs", B=2000, seed=20261211, alpha=0.05, bw="ucv", workers=1):
    """Simar-Wilson (1998) homogeneous smoothed bootstrap for input-oriented Farrell efficiency, with
    the bandwidth of adjusted_bandwidth. Each replication has its own seed drawn from `seed`, so the
    result does not depend on the number of worker processes. Returns original scores, bias,
    bias-corrected scores, basic-bootstrap confidence bounds, bootstrap standard deviation, bandwidth
    information and the matrix of bootstrap scores."""
    th, _ = farrell(X, Y, rts)
    h, w, info = adjusted_bandwidth(th, rule=bw)
    seeds = np.random.SeedSequence(seed).generate_state(B)
    args = [(X, Y, rts, th, h, w, int(s)) for s in seeds]
    boot = np.array(_map(_boot_rep, args, workers, 25))
    bias = np.nanmean(boot, 0) - th
    d = boot - th                                          # distribution of theta* - theta_hat
    lo = th - np.nanpercentile(d, 100 * (1 - alpha / 2), axis=0)
    hi = th - np.nanpercentile(d, 100 * (alpha / 2), axis=0)
    sd = np.nanstd(boot, 0, ddof=1)
    return {"theta": th, "bias": bias, "theta_bc": th - bias, "lo": lo, "hi": hi, "sd": sd,
            "bias_ratio": np.abs(bias) / sd, "h": h, "bw_info": info, "boot": boot}


def _rts_rep(args):
    X, Y, tc, h, w, seed = args
    rng = np.random.default_rng(seed)
    tt = _smoothed_draw(tc, h, w, rng)
    Xs = X * (tc / tt)[:, None]
    c_b, _ = farrell(Xs, Y, "crs")
    v_b, _ = farrell(Xs, Y, "vrs")
    return c_b.sum() / v_b.sum()


def rts_test(X, Y, B=1000, seed=20261212, bw="ucv", workers=1):
    """Simar-Wilson (2002) test of H0: constant returns to scale against variable returns, with the
    statistic S = sum(theta_crs) / sum(theta_vrs); pseudo-samples are generated under H0 (CRS frontier).
    Returns the observed statistic, the bootstrap p-value, the bootstrap values and the bandwidth."""
    tc, _ = farrell(X, Y, "crs"); tv, _ = farrell(X, Y, "vrs")
    S = tc.sum() / tv.sum()
    h, w, info = adjusted_bandwidth(tc, rule=bw)
    seeds = np.random.SeedSequence(seed).generate_state(B)
    args = [(X, Y, tc, h, w, int(s)) for s in seeds]
    Sb = np.array(_map(_rts_rep, args, workers, 20))
    p = np.mean(Sb <= S)
    return S, p, Sb, h, info
