# friction-risk: probabilistic stopping-distance assessment from pavement friction profiles

Python tool used in the ICAIIT paper "Probabilistic Assessment of Stopping-Distance Deficits from
Measured Pavement Friction Profiles".

    pip install numpy pandas matplotlib
    python friction_risk.py        # writes out/segments.csv, sites_summary.csv, sensitivity.csv, verification.csv
    python make_figures.py         # writes the 300-dpi figures to out/
    python review_analyses.py      # analyses added in revision (run after friction_risk.py)
    python speed_uncertainty.py    # multinomial resampling of the speed-class shares (1,000 vehicles per site)

`review_analyses.py` writes to out/:
- autocorrelation.csv - lag-k autocorrelation of the friction profiles (20 m spacing)
- ci_block_bootstrap.csv - 95% CI of the site mean probability, independent vs moving-block bootstrap (100 m / 200 m blocks)
- mu_required_sens.csv - required friction for target probabilities of 1, 5 and 10% under alternative reaction-time medians (0.8/1.1/1.5 s) and friction errors (0/0.02/0.04)
- convergence.csv - probability and Monte Carlo standard error vs number of samples N
- mc_error.csv - Monte Carlo standard error at the profile maximum and at the substandard friction

All scripts use the fixed seed 2026 and N = 200,000. The deficit probability is the probability that the
kinematic stopping distance exceeds the AASHTO stopping sight distance at V85 (a theoretical reference distance).

Inputs (data/):
- friction_profiles.csv - friction coefficient every 20 m (IKSp-2M), one column per site
- speed_distributions.csv - spot-speed class shares, %, 10 km/h classes
- sites.csv - AADT, OSM road class and posted limit, friction of substandard subsections

OSM attributes were retrieved through the Overpass API on 12 Dec 2026 (data (c) OpenStreetMap contributors, ODbL).
