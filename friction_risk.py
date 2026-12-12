#!/usr/bin/env python3
"""
friction_risk.py - probabilistic stopping-distance assessment of road segments
from measured pavement friction profiles and spot-speed distributions.

Inputs (CSV, folder data/):
  friction_profiles.csv   chainage_m + one column per site, friction coefficient
                          measured every 20 m (IKSp-2M, wet surface)
  speed_distributions.csv site, speed_bin_kmh (bin centre, 10 km/h bins), share_percent
  sites.csv               site, name, type, aadt_veh_day, mu_low_substandard

Outputs (folder out/): segments.csv, sites_summary.csv, sensitivity.csv,
  verification.csv and 300-dpi figures.

Usage:  python friction_risk.py [--n 200000] [--seed 2026]
"""
import argparse
import os

import numpy as np
import pandas as pd

G = 9.81                 # m/s2
MU_NORM = 0.35           # minimum permissible friction coefficient (QR 06.03-23, Table 27, easy conditions)
T_DESIGN = 2.5           # s, AASHTO design perception-reaction time
A_DESIGN = 3.4           # m/s2, AASHTO design deceleration
RT_MEDIAN = 1.1          # s, median perception-reaction time (lognormal)
RT_P95 = 2.0             # s, 95th percentile perception-reaction time
RT_BOUNDS = (0.5, 3.0)   # s, truncation
MU_SD = 0.02             # measurement uncertainty of the friction tester
BIN_HALF = 5.0           # km/h, half-width of a speed bin
P_TARGET = 0.05          # target probability of a stopping deficit

HERE = os.path.dirname(os.path.abspath(__file__))


def ssd_aashto(v_kmh, t=T_DESIGN, a=A_DESIGN):
    """AASHTO stopping sight distance, m (speed in km/h)."""
    return 0.278 * v_kmh * t + 0.039 * v_kmh ** 2 / a


def stopping_distance(v_ms, t, mu):
    """Kinematic total stopping distance, m: reaction + braking (Eq. 1)."""
    return v_ms * t + v_ms ** 2 / (2.0 * G * mu)


def safe_speed_kmh(mu, s_ref, t):
    """Largest speed (km/h) whose stopping distance with reaction time t fits in s_ref."""
    gm = G * mu
    v = -t * gm + np.sqrt((t * gm) ** 2 + 2.0 * gm * s_ref)
    return 3.6 * v


def sample_speeds(dist, n, rng):
    bins = dist["speed_bin_kmh"].to_numpy(float)
    p = dist["share_percent"].to_numpy(float)
    p = p / p.sum()
    centre = rng.choice(bins, size=n, p=p)
    return centre + rng.uniform(-BIN_HALF, BIN_HALF, size=n)


def sample_reaction(n, rng, median=RT_MEDIAN, p95=RT_P95):
    sigma = np.log(p95 / median) / 1.6449
    t = rng.lognormal(np.log(median), sigma, size=n)
    return np.clip(t, *RT_BOUNDS)


def speed_stats(dist):
    bins = dist["speed_bin_kmh"].to_numpy(float)
    p = dist["share_percent"].to_numpy(float)
    p = p / p.sum()
    mean = float((bins * p).sum())
    # V85 by linear interpolation of the cumulative distribution over bin edges
    edges = np.concatenate([[bins[0] - BIN_HALF], bins + BIN_HALF])
    cdf = np.concatenate([[0.0], np.cumsum(p)])
    v85 = float(np.interp(0.85, cdf, edges))
    return mean, v85


def p_deficit(mu, v_kmh, t, s_ref, rng, mu_sd=MU_SD):
    """Monte Carlo probability that the stopping distance exceeds s_ref."""
    mu_s = np.clip(mu + rng.normal(0.0, mu_sd, size=v_kmh.size), 0.05, None) if mu_sd > 0 else mu
    s = stopping_distance(v_kmh / 3.6, t, mu_s)
    return float(np.mean(s > s_ref)), s


def mu_required(v_kmh, t, s_ref, rng, target=P_TARGET, mu_sd=MU_SD):
    """Smallest friction coefficient with P(deficit) <= target, by bisection."""
    lo, hi = 0.15, 1.20
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        p, _ = p_deficit(mid, v_kmh, t, s_ref, rng, mu_sd)
        if p > target:
            lo = mid
        else:
            hi = mid
    return hi


def run(n=200_000, seed=2026, data=os.path.join(HERE, "data"), out=os.path.join(HERE, "out")):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(seed)
    prof = pd.read_csv(os.path.join(data, "friction_profiles.csv"))
    speeds = pd.read_csv(os.path.join(data, "speed_distributions.csv"))
    sites = pd.read_csv(os.path.join(data, "sites.csv"))

    seg_rows, site_rows = [], []
    for _, s in sites.iterrows():
        code = s["site"]
        dist = speeds[speeds["site"] == code]
        v_mean, v85 = speed_stats(dist)
        s_ref = ssd_aashto(v85)
        v = sample_speeds(dist, n, rng)
        t = sample_reaction(n, rng)
        t95 = float(np.quantile(t, 0.95))
        mu_prof = prof[code].to_numpy(float)
        p_seg = []
        for ch, mu in zip(prof["chainage_m"], mu_prof):
            p, _ = p_deficit(mu, v, t, s_ref, rng)
            vs = safe_speed_kmh(mu, s_ref, t95)
            s_det = stopping_distance(v_mean / 3.6, RT_MEDIAN, mu)
            seg_rows.append(dict(site=code, chainage_m=int(ch), mu=mu,
                                 below_norm=mu < MU_NORM,
                                 s_det_m=round(s_det, 1),
                                 det_deficit=s_det > s_ref,
                                 p_deficit=round(p, 4),
                                 v_safe_kmh=round(vs, 1),
                                 share_over_vsafe=round(float(np.mean(v > vs)), 4)))
            p_seg.append(p)
        p_seg = np.array(p_seg)
        boot = [rng.choice(p_seg, p_seg.size).mean() for _ in range(2000)]
        p_low, _ = p_deficit(s["mu_low_substandard"], v, t, s_ref, rng)
        mu_req = mu_required(v, t, s_ref, rng)
        site_rows.append(dict(
            site=code, aadt=int(s["aadt_veh_day"]), v_mean=round(v_mean, 1), v85=round(v85, 1),
            ssd_ref_m=round(s_ref, 1), mu_mean=round(mu_prof.mean(), 3), mu_min=round(mu_prof.min(), 3),
            n_below_norm=int((mu_prof < MU_NORM).sum()),
            n_det_deficit=int(sum(r["det_deficit"] for r in seg_rows if r["site"] == code)),
            p_mean=round(p_seg.mean(), 4), p_ci_lo=round(np.quantile(boot, 0.025), 4),
            p_ci_hi=round(np.quantile(boot, 0.975), 4), p_max=round(p_seg.max(), 4),
            n_p_over_target=int((p_seg > P_TARGET).sum()),
            mu_required=round(mu_req, 3),
            mu_low=s["mu_low_substandard"], p_low=round(p_low, 4),
            exposure_veh_day=round(s["aadt_veh_day"] * p_seg.mean(), 0),
            v_limit=int(s["posted_limit_kmh"]),
            share_over_limit=round(float(np.mean(v > s["posted_limit_kmh"])), 3),
            ssd_limit_m=round(ssd_aashto(s["posted_limit_kmh"]), 1),
            p_mean_limit_ref=round(float(np.mean([p_deficit(m, v, t, ssd_aashto(s["posted_limit_kmh"]), rng)[0]
                                                  for m in mu_prof])), 4),
            mc_se_max=round(np.sqrt(p_seg.max() * (1 - p_seg.max()) / n), 5)))
    seg = pd.DataFrame(seg_rows)
    summ = pd.DataFrame(site_rows)
    seg.to_csv(os.path.join(out, "segments.csv"), index=False)
    summ.to_csv(os.path.join(out, "sites_summary.csv"), index=False)

    # Sensitivity of the site mean probability to reaction time and friction uncertainty
    sens = []
    for _, s in sites.iterrows():
        code = s["site"]
        dist = speeds[speeds["site"] == code]
        _, v85 = speed_stats(dist)
        s_ref = ssd_aashto(v85)
        mu_prof = prof[code].to_numpy(float)
        for med in (0.8, 1.1, 1.5):
            for sd in (0.0, 0.02, 0.04):
                v = sample_speeds(dist, n // 4, rng)
                t = sample_reaction(n // 4, rng, median=med, p95=med * RT_P95 / RT_MEDIAN)
                p = np.mean([p_deficit(mu, v, t, s_ref, rng, sd)[0] for mu in mu_prof])
                sens.append(dict(site=code, rt_median=med, mu_sd=sd, p_mean=round(float(p), 4)))
    pd.DataFrame(sens).to_csv(os.path.join(out, "sensitivity.csv"), index=False)

    # Verification against the deterministic braking distances of the original analysis
    ver = []
    for code, mu, vk, s_rep in [("M39", 0.26, 67, 68), ("M39", 0.39, 67, 45), ("TKAD", 0.28, 52, 38),
                                ("TKAD", 0.48, 52, 22), ("Sarikul", 0.25, 36, 20), ("Sarikul", 0.51, 36, 10),
                                ("YorqinHayot", 0.26, 47, 33), ("YorqinHayot", 0.43, 47, 20)]:
        sb = (vk / 3.6) ** 2 / (2 * G * mu)
        ver.append(dict(site=code, mu=mu, v_kmh=vk, s_braking_model=round(sb, 1), s_braking_reported=s_rep))
    pd.DataFrame(ver).to_csv(os.path.join(out, "verification.csv"), index=False)
    return seg, summ


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    seg, summ = run(a.n, a.seed)
    pd.set_option("display.width", 200)
    print(summ.to_string(index=False))
