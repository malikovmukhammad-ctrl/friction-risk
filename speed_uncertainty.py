#!/usr/bin/env python3
"""speed_uncertainty.py - effect of sampling uncertainty of the speed-class shares on the site mean P_d.
The class shares are resampled from a multinomial distribution with a conservative sample size
(default 1,000 vehicles per site, fewer than an 11-hour count at any site), and P_d is recomputed.
Writes out/speed_uncertainty.csv."""
import os, sys
import numpy as np, pandas as pd
import friction_risk as fr
HERE = os.path.dirname(os.path.abspath(__file__))
def main(n_veh=1000, reps=200, n_mc=50_000, seed=2026):
    rng = np.random.default_rng(seed)
    prof = pd.read_csv(os.path.join(HERE, "data", "friction_profiles.csv"))
    speeds = pd.read_csv(os.path.join(HERE, "data", "speed_distributions.csv"))
    sites = pd.read_csv(os.path.join(HERE, "data", "sites.csv"))
    rows = []
    for code in sites.site:
        dist = speeds[speeds.site == code].copy()
        p0 = dist.share_percent.to_numpy(float); p0 /= p0.sum()
        mu = prof[code].to_numpy(float)
        means = []
        for _ in range(reps):
            dist["share_percent"] = rng.multinomial(n_veh, p0) / n_veh * 100
            _, v85 = fr.speed_stats(dist)
            s_ref = fr.ssd_aashto(v85)
            v = fr.sample_speeds(dist, n_mc, rng); t = fr.sample_reaction(n_mc, rng)
            means.append(np.mean([fr.p_deficit(m, v, t, s_ref, rng)[0] for m in mu]))
        lo, hi = np.quantile(means, [0.025, 0.975])
        rows.append(dict(site=code, n_vehicles=n_veh, p_mean_pct=round(np.mean(means)*100, 3),
                         lo_pct=round(lo*100, 3), hi_pct=round(hi*100, 3)))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(HERE, "out", "speed_uncertainty.csv"), index=False)
    print(df.to_string(index=False))
if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
