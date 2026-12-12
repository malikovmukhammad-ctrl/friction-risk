#!/usr/bin/env python3
"""Builds the 300-dpi figures of the paper from data/ and out/ (run friction_risk.py first)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import friction_risk as fr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
DATA = os.path.join(HERE, "data")
COL = {"M39": "#1f4e9c", "TKAD": "#d9661f", "Sarikul": "#c99700", "YorqinHayot": "#6b6b6b"}
LAB = {"M39": "M39", "TKAD": "TKAD", "Sarikul": "Sarikul", "YorqinHayot": "Yorqin Hayot"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
                     "font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.0})
W1 = 3.3  # inches, one column


def fig_flow():
    fig, ax = plt.subplots(figsize=(W1, 2.7))
    ax.axis("off")
    boxes = [
        (0.5, 0.93, "Field data: friction profile (IKSp-2M, 20 m step),\nspot-speed distribution, AADT"),
        (0.5, 0.72, "Monte Carlo sampling: speed v, reaction time t,\nfriction μ + measurement error"),
        (0.5, 0.52, "Stopping distance S = vt + v²/(2gμ) for every\nsample and 20 m segment"),
        (0.5, 0.32, "Reference distance: AASHTO SSD at V85\nP(S > SSD), safe speed, required μ"),
        (0.5, 0.09, "Outputs: segment risk ranking, site thresholds,\nexposure index; comparison with fixed-μ rules"),
    ]
    for x, y, t in boxes:
        ax.text(x, y, t, ha="center", va="center", fontsize=7.4,
                bbox=dict(boxstyle="round,pad=0.35", fc="#f2f2f2", ec="black", lw=0.6))
    for (_, y1, _), (_, y2, _) in zip(boxes[:-1], boxes[1:]):
        ax.annotate("", xy=(0.5, y2 + 0.065), xytext=(0.5, y1 - 0.065),
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color="black"))
    fig.savefig(os.path.join(OUT, "fig1_framework.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_profiles():
    prof = pd.read_csv(os.path.join(DATA, "friction_profiles.csv"))
    fig, ax = plt.subplots(figsize=(W1, 1.9))
    for k in COL:
        ax.plot(prof["chainage_m"], prof[k], color=COL[k], label=LAB[k], marker="o", ms=1.6)
    ax.axhline(fr.MU_NORM, color="red", ls="--", lw=0.8)
    ax.text(5, fr.MU_NORM + 0.004, "QR 06.03-23 minimum, 0.35", color="red", fontsize=6.5)
    ax.set_xlabel("Chainage, m")
    ax.set_ylabel("Friction coefficient μ")
    ax.set_ylim(0.3, 0.58)
    ax.set_xlim(0, 980)
    ax.grid(alpha=0.3, lw=0.4)
    ax.legend(ncol=4, fontsize=6.3, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.17))
    fig.savefig(os.path.join(OUT, "fig2_profiles.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_curves(n=100_000, seed=7):
    rng = np.random.default_rng(seed)
    speeds = pd.read_csv(os.path.join(DATA, "speed_distributions.csv"))
    summ = pd.read_csv(os.path.join(OUT, "sites_summary.csv")).set_index("site")
    mus = np.linspace(0.20, 0.60, 41)
    fig, ax = plt.subplots(figsize=(W1, 2.1))
    for k in COL:
        dist = speeds[speeds["site"] == k]
        _, v85 = fr.speed_stats(dist)
        s_ref = fr.ssd_aashto(v85)
        v = fr.sample_speeds(dist, n, rng)
        t = fr.sample_reaction(n, rng)
        p = [fr.p_deficit(m, v, t, s_ref, rng)[0] for m in mus]
        ax.plot(mus, np.array(p) * 100, color=COL[k], label=LAB[k])
        ax.plot(summ.loc[k, "mu_required"], fr.P_TARGET * 100, "o", color=COL[k], ms=3)
    ax.axhline(fr.P_TARGET * 100, color="black", ls=":", lw=0.7)
    ax.axvline(fr.MU_NORM, color="red", ls="--", lw=0.8)
    ax.set_xlabel("Friction coefficient μ")
    ax.set_ylabel("P(S > SSD), %")
    ax.set_ylim(0, 30)
    ax.grid(alpha=0.3, lw=0.4)
    ax.legend(fontsize=6.5, frameon=False)
    fig.savefig(os.path.join(OUT, "fig3_curves.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_segments():
    seg = pd.read_csv(os.path.join(OUT, "segments.csv"))
    fig, ax = plt.subplots(figsize=(W1, 1.9))
    for k in COL:
        d = seg[seg["site"] == k]
        ax.plot(d["chainage_m"], d["p_deficit"] * 100, color=COL[k], label=LAB[k], marker="o", ms=1.6)
    ax.set_xlabel("Chainage, m")
    ax.set_ylabel("P(S > SSD), %")
    ax.set_xlim(0, 980)
    ax.set_ylim(0, 5)
    ax.grid(alpha=0.3, lw=0.4)
    ax.legend(ncol=4, fontsize=6.3, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.17))
    fig.savefig(os.path.join(OUT, "fig4_segments.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_flow()
    fig_profiles()
    fig_curves()
    fig_segments()
    print("figures written to", OUT)
