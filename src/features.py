"""Feature engineering for Strava runs.

Every feature uses only what a watch records during the run itself, so the
same pipeline can label a new run the moment it is uploaded.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "00_raw_data" / "strava_activities.csv"

# Features fed to the clustering and classification models.
FEATURES = ["log_dist_km", "rel_pace", "rel_effort", "speed_ratio"]

# Human-readable names for the five clusters (assigned after inspecting the
# cluster centers in 10_clustering/clustering.ipynb).
CLUSTER_NAMES = {
    "slow": "Recovery",
    "short": "Short & Sharp",
    "surge": "Surges",
    "hard": "Long & Hard",
    "base": "Easy Aerobic",
}

# Race days from caratliff.github.io/race-calendar (standalone running races, Aug 2021 onward).
RACE_DAYS = [
    "2021-08-14", "2021-09-11", "2021-10-17", "2021-11-07", "2021-11-13",
    "2021-11-28", "2021-12-04", "2022-03-08", "2022-08-06", "2022-11-24",
    "2023-02-04", "2023-03-19", "2023-04-23", "2023-06-03", "2023-07-15",
    "2023-08-05", "2023-08-26", "2023-10-15", "2023-10-29", "2023-11-05",
    "2023-11-11", "2023-12-02", "2023-12-09", "2024-02-24", "2024-10-13",
    "2025-03-16", "2025-05-17", "2025-06-07", "2025-09-21", "2025-11-02",
    "2025-12-06",
]


def load_runs(path=DATA) -> pd.DataFrame:
    """Load the Strava export and return cleaned runs with engineered features."""
    df = pd.read_csv(path, parse_dates=["start"])
    r = df[(df.sport == "Run") & (df.dist >= 1500) & (df.moving >= 300)].copy()

    r["dist_km"] = r.dist / 1000
    r["pace_min_km"] = (r.moving / 60) / r.dist_km
    r["elev_per_km"] = r.elev / r.dist_km
    # Peak 5-second speed vs. average speed: high values mean surges (strides, intervals).
    r["speed_ratio"] = (r.max_speed / r.avg_speed).replace([np.inf], np.nan).clip(1, 4)
    r["effort_per_min"] = r.effort / (r.moving / 60)

    # Drop GPS glitches and mislabeled activities.
    r = r[r.pace_min_km.between(3, 9)].sort_values("start").reset_index(drop=True)

    # Pace relative to the trailing 90-day median, so a 5:00/km run means
    # the same thing whether fitness is high or low.
    rolling = r.set_index("start").pace_min_km.rolling("90D", min_periods=5).median().values
    r["rel_pace"] = (r.pace_min_km / rolling).fillna(1.0)

    # Strava's Relative Effort is heart-rate based and its scale drifts with
    # devices and settings, so compare each run to the trailing 180-day median.
    eff = r.set_index("start").effort_per_min.rolling("180D", min_periods=5).median().values
    r["rel_effort"] = np.log((r.effort_per_min + 0.05) / (eff + 0.05))

    r["log_dist_km"] = np.log(r.dist_km)
    r["log_effort_per_min"] = np.log1p(r.effort_per_min)
    for c in FEATURES:
        r[c] = r[c].fillna(r[c].median())

    r["race"] = label_races(r)
    return r


def label_races(r: pd.DataFrame) -> pd.Series:
    """Mark the main race effort on each race day (not the warm-up or cool-down)."""
    day = r.start.dt.strftime("%Y-%m-%d")
    race = pd.Series(False, index=r.index)
    for d in RACE_DAYS:
        same_day = r[day == d]
        if len(same_day):
            race[same_day.dist_km.idxmax()] = True
    return race
