#!/usr/bin/env python3
"""calibration_bias.py - effect of a systematic calibration bias of the friction tester on the site mean P_d.
All friction values of a site are shifted by delta (-0.02, 0, +0.02) and P_d is recomputed with the
baseline random error (SD 0.02). Writes out/calibration_bias.csv."""
import os
import numpy as np, pandas as pd
import friction_risk as fr
HERE = os.path.dirname(os.path.abspath(__file__))
def main(n=200_000, seed=2026):
    rng = np.random.default_rng(seed)
    prof = pd.read_csv(os.path.join(HERE, "data", "friction_profiles.csv"))
    speeds = pd.read_csv(os.path.join(HERE, "data", "speed_distributions.csv"))
    sites = pd.read_csv(os.path.join(HERE, "data", "sites.csv"))
    rows = []
    for code in sites.site:
        dist = speeds[speeds.site == code]
        _, v85 = fr.speed_stats(dist); s_ref = fr.ssd_aashto(v85)
        v = fr.sample_speeds(dist, n, rng); t = fr.sample_reaction(n, rng)
        mu = prof[code].to_numpy(float)
        r = dict(site=code)
        for delta in (-0.02, 0.0, 0.02):
            r[f"p_mean_pct_bias{delta:+.2f}"] = round(100 * np.mean([fr.p_deficit(m + delta, v, t, s_ref, rng)[0] for m in mu]), 3)
        rows.append(r)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(HERE, "out", "calibration_bias.csv"), index=False)
    print(df.to_string(index=False))
if __name__ == "__main__":
    main()
