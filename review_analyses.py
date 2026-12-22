#!/usr/bin/env python3
"""
review_analyses.py - additional analyses requested in peer review (ICAIIT 15(2), paper 92).

Writes to out/:
  autocorrelation.csv     lag-k autocorrelation of the friction profiles (20 m spacing)
  ci_block_bootstrap.csv  95% CI of the site mean P_d: iid vs moving-block bootstrap
  mu_required_sens.csv    required friction for target P_d of 1/5/10 % under alternative
                          reaction-time and friction-error assumptions
  convergence.csv         P_d and its MC standard error vs number of samples N
  mc_error.csv            MC standard error at the profile maximum and at the substandard friction
Uses the same model, inputs and seed as friction_risk.py.
"""
import os
import numpy as np
import pandas as pd
import friction_risk as fr

HERE = os.path.dirname(os.path.abspath(__file__))
N, SEED = 200_000, 2026


def acf(x, k):
    x = np.asarray(x, float) - np.mean(x)
    return float(np.sum(x[:-k] * x[k:]) / np.sum(x * x))


def block_boot(p, L, B, rng):
    n = p.size
    nb = int(np.ceil(n / L))
    starts = np.arange(n - L + 1)
    means = []
    for _ in range(B):
        idx = np.concatenate([np.arange(s, s + L) for s in rng.choice(starts, nb)])[:n]
        means.append(p[idx].mean())
    return np.quantile(means, [0.025, 0.975])


def main(data=os.path.join(HERE, "data"), out=os.path.join(HERE, "out")):
    rng = np.random.default_rng(SEED)
    prof = pd.read_csv(os.path.join(data, "friction_profiles.csv"))
    speeds = pd.read_csv(os.path.join(data, "speed_distributions.csv"))
    sites = pd.read_csv(os.path.join(data, "sites.csv"))
    seg = pd.read_csv(os.path.join(out, "segments.csv"))

    ac_rows, ci_rows, req_rows, conv_rows, err_rows = [], [], [], [], []
    for _, s in sites.iterrows():
        code = s["site"]
        mu = prof[code].to_numpy(float)
        ac_rows.append(dict(site=code, **{f"lag{k}_{20*k}m": round(acf(mu, k), 3) for k in (1, 2, 3, 5)},
                            n=mu.size, n_eff_lag1=round(mu.size * (1 - acf(mu, 1)) / (1 + acf(mu, 1)), 1)))

        p = seg.loc[seg.site == code, "p_deficit"].to_numpy(float)
        iid = np.quantile([rng.choice(p, p.size).mean() for _ in range(2000)], [0.025, 0.975])
        row = dict(site=code, p_mean=round(p.mean() * 100, 3),
                   iid_lo=round(iid[0] * 100, 3), iid_hi=round(iid[1] * 100, 3))
        for L in (5, 10):
            lo, hi = block_boot(p, L, 2000, rng)
            row[f"block{L}_lo"], row[f"block{L}_hi"] = round(lo * 100, 3), round(hi * 100, 3)
        ci_rows.append(row)

        dist = speeds[speeds.site == code]
        _, v85 = fr.speed_stats(dist)
        s_ref = fr.ssd_aashto(v85)
        for med in (0.8, 1.1, 1.5):
            for sd in (0.0, 0.02, 0.04):
                v = fr.sample_speeds(dist, N, rng)
                t = fr.sample_reaction(N, rng, median=med, p95=med * fr.RT_P95 / fr.RT_MEDIAN)
                r = dict(site=code, rt_median=med, mu_sd=sd)
                for tgt in (0.01, 0.05, 0.10):
                    r[f"mu_req_{int(tgt*100)}pct"] = round(fr.mu_required(v, t, s_ref, rng, tgt, sd), 3)
                req_rows.append(r)

        v = fr.sample_speeds(dist, N, rng)
        t = fr.sample_reaction(N, rng)
        mu_min = mu.min()
        for n in (1_000, 10_000, 50_000, 100_000, 200_000, 400_000):
            vv = fr.sample_speeds(dist, n, rng)
            tt = fr.sample_reaction(n, rng)
            pc, _ = fr.p_deficit(mu_min, vv, tt, s_ref, rng)
            conv_rows.append(dict(site=code, mu=mu_min, n=n, p_pct=round(pc * 100, 3),
                                  se_pp=round(np.sqrt(pc * (1 - pc) / n) * 100, 4)))
        pl, _ = fr.p_deficit(s["mu_low_substandard"], v, t, s_ref, rng)
        pm = p.max()
        # share of samples clipped by the lower bound of mu + eps (0.05)
        clip = float(np.mean(s["mu_low_substandard"] + rng.normal(0, 0.04, N) < 0.05))
        err_rows.append(dict(site=code, p_max_pct=round(pm * 100, 2),
                             se_max_pp=round(np.sqrt(pm * (1 - pm) / N) * 100, 3),
                             mu_low=s["mu_low_substandard"], p_low_pct=round(pl * 100, 2),
                             se_low_pp=round(np.sqrt(pl * (1 - pl) / N) * 100, 3),
                             share_clipped_sd004=clip))

    for name, rows in [("autocorrelation", ac_rows), ("ci_block_bootstrap", ci_rows),
                       ("mu_required_sens", req_rows), ("convergence", conv_rows), ("mc_error", err_rows)]:
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(out, f"{name}.csv"), index=False)
        print(f"\n== {name}\n{df.to_string(index=False)}")


if __name__ == "__main__":
    main()
