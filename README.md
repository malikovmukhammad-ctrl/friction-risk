# friction-risk: probabilistic stopping-distance assessment from pavement friction profiles

Python tool used in the ICAIIT paper "Probabilistic Assessment of Stopping-Distance Deficits from
Measured Pavement Friction Profiles".

    pip install numpy pandas matplotlib
    python friction_risk.py        # writes out/segments.csv, sites_summary.csv, sensitivity.csv, verification.csv
    python make_figures.py         # writes the 300-dpi figures to out/

Inputs (data/):
- friction_profiles.csv - friction coefficient every 20 m (IKSp-2M), one column per site
- speed_distributions.csv - spot-speed class shares, %, 10 km/h classes
- sites.csv - AADT, OSM road class and posted limit, friction of substandard subsections

OSM attributes were retrieved through the Overpass API on 12 Dec 2026 (data (c) OpenStreetMap contributors, ODbL).
