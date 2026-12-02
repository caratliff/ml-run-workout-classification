# Model-Based Approach to Workout Classification

Strava records how far and how fast every run was, but not what *kind* of run it was. This project does for my running what [ml-genre-assignment](https://github.com/caratliff/ml-genre-assignment) did for Spotify songs: it lets unsupervised learning propose workout types from the data, then trains supervised models to tag new runs and to spot races.

**Live dashboard:** [caratliff.github.io/strava](https://caratliff.github.io/strava/)

![Workout types](40_assets/cluster_radar.png)

## Results at a glance

| | |
|---|---|
| Data | 1,723 Strava activities (June 2021 to July 2026), 736 runs after cleaning |
| Workout types | Five clusters: **Long & Hard**, **Short & Sharp**, **Surges**, **Easy Aerobic**, **Recovery** |
| Workout-type classifier | Logistic regression, 96.6% accuracy and 0.96 macro F1 (5-fold cross-validation) |
| Race detector | Random forest, average precision 0.33 against a 3.8% base rate (about 9x random); 13 of its top 28 scores are real races |

## Approach

1. **Features** (`src/features.py`): every feature compares a run with my own recent normal, so the model works whether fitness is high or low.
   - Distance (log scale)
   - Pace relative to the trailing 90-day median
   - Strava Relative Effort per minute relative to the trailing 180-day median (the raw score drifted as devices changed)
   - Peak-to-average speed ratio, which picks up strides, intervals and surges
2. **Unsupervised** (`10_clustering/`): k-means and Gaussian mixtures for k = 2 to 8, t-SNE for a 2-D view, radar plots of cluster centers. Five clusters were kept for interpretability; silhouette scores around 0.2 show runs form a continuum, so cluster edges are soft.
3. **Supervised** (`20_classification/`):
   - Workout-type classifier trained on the cluster labels, so new runs can be tagged on upload.
   - Race detector trained on real labels from my [race calendar](https://caratliff.github.io/race-calendar/), evaluated with average precision because races are rare.

![Training mix](40_assets/training_mix.png)

## What I learned

- **Races aren't one workout type.** 5Ks land in Short & Sharp, halves in Long & Hard, and most marathons in Surges because aid stations and crowded starts create big speed swings.
- **Pace alone can't find every race.** The detector misses marathons run for fun (Berlin and NYC 2025) and flags long training runs and hard 5K efforts, including a fast 5K in May 2026 that may be a race missing from the calendar.
- **Personal baselines matter more than raw numbers.** Raw pace and Relative Effort shift with fitness and devices; comparing each run with recent normal was what made the clusters meaningful.

![Race detector](40_assets/race_pr_curve.png)

## Limitations

- Uses Strava activity summaries only. Heart-rate and pace streams (second-by-second data) would separate intervals from steady runs much better.
- Race labels mark the longest run on each race day, so a warm-up or extra miles can occasionally be mislabeled.
- The workout-type classifier learns cluster labels built from the same features, so its high accuracy reflects consistency, not ground truth.

## Repository layout

```
00_raw_data/        strava_activities.csv (summary metrics only) and EDA.ipynb
10_clustering/      clustering.ipynb, run_clusters.csv
20_classification/  supervised.ipynb
40_assets/          figures
src/features.py     shared feature engineering
```

## Getting started

```bash
git clone https://github.com/caratliff/ml-run-workout-classification.git
cd ml-run-workout-classification
pip install -r requirements.txt
jupyter lab
```

Run the notebooks in order: `00_raw_data/EDA.ipynb`, `10_clustering/clustering.ipynb`, `20_classification/supervised.ipynb`.

## Data

Pulled from the Strava API (`/athlete/activities`). The published CSV keeps only summary metrics (sport, start time, distance, time, elevation, speed, cadence, Relative Effort, weather); activity names, descriptions, locations and routes are removed.
