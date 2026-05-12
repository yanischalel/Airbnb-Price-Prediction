# Airbnb Price Prediction in Paris

Random Forest pricing model for Paris Airbnb listings, comparing a static baseline against a temporally enriched hybrid pipeline (InsideAirbnb snapshots plus a custom Q4 2025 scrape) to quantify how much seasonal features improve nightly-rate predictions.

## Overview

The Parisian short-term rental market is highly seasonal: prices surge during Fashion Week, summer, and the December holidays, then contract in off-peak periods. Standard open-source datasets aggregate prices into static means and lose this temporal signal. This project rebuilds the dataset from scratch (Kaggle plus InsideAirbnb plus a custom PyAirbnb scrape) and runs the same Random Forest regression under two configurations to isolate the marginal utility of explicit temporal features. The final model explains ~52% of price variance and confirms that seasonal context measurably lifts predictions for premium and winter-holiday listings.

## Dataset

Three complementary sources, all restricted to Paris intra-muros (postal codes 75001 to 75020):

| Source | Role | Temporal coverage |
| --- | --- | --- |
| Kaggle Airbnb Listings & Reviews | Static baseline (no temporal metadata) | Aggregated snapshot |
| InsideAirbnb (Paris) | Spring and summer pricing baseline | March and June 2025 snapshots |
| Custom PyAirbnb scrape | Q4 high-season test set | October, November, December 2025 |

**Final merged dataset:** ~60,000 Paris listings, 91 columns (22 base descriptive variables plus 69 binary amenity indicators). The custom scraper added approximately 280 fresh Q4 listings with up-to-date prices and availability.

**Key features (X):** structural (`accommodates`, `bedrooms`, `bathrooms`, `room_type`, `is_entire_home`), geospatial (`latitude`, `longitude`), reputational (`superhost`, `host_years`, `review_scores_rating`), amenity binaries (69 one-hot columns), and temporal (`month` and `is_Q4`).

**Target (y):** nightly rate in Euros. Prices were normalised from mixed currency strings via regex and validated against the EUR setting on the scraper.

## Approach

**Data engineering.** Regex-based price normalisation (multi-currency strings to floats), boolean standardisation (`t`/`f`/`TRUE` mapped to 0/1), missing-value imputation (0 for review counts and `host_years`; column mean for `review_scores_rating`), and `µ ± 3σ` capping for `price`, `minimum_nights`, and `accommodates`.

**Amenity dimensionality reduction.** Parsed JSON-encoded amenity strings (>700 unique items in the raw vocabulary), filtered to amenities present in at least 1% of listings, then applied scikit-learn's `MultiLabelBinarizer` to produce 69 high-impact binary features (e.g., `has_air_conditioning`, `has_elevator`, `has_workspace`).

**Temporal feature engineering.** Extracted `month` (1 to 12) from the InsideAirbnb `last_scraped` date, added a binary `is_Q4` flag distinguishing the Q4 2025 scraped data from historical Spring/Summer snapshots, and computed `host_years` from `host_since`.

**Model selection.** Compared OLS, Ridge, LASSO, Random Forest, and neural networks. Linear models scored R² ≈ 0.07; Random Forest reached R² ≈ 0.525. The market is strongly non-linear (interaction effects between Superhost status, neighbourhood prestige, and amenities), so the final model is a `RandomForestRegressor` with `n_estimators=200`, `max_depth=20`, `min_samples_split=5`.

**Two pipelines, same model:**

- **Pipeline A (Static Baseline).** Trained on Kaggle data with no temporal features. Target: `log(price)`. Aggressive outlier capping.
- **Pipeline B (Temporal Hybrid).** Trained on InsideAirbnb plus the Q4 scrape with `month` and `is_Q4` enabled. Target: raw price in Euros. Gentle outlier capping (luxury listings retained).

## Results

| Metric | Pipeline A (Static, Kaggle) | Pipeline B (Hybrid, Temporal) |
| --- | --- | --- |
| Dataset | Kaggle, no dates | InsideAirbnb + Q4 scrape |
| Target | log(price) | raw price (EUR) |
| Outlier handling | aggressive | gentle, luxury kept |
| Temporal features | none | month + Q4 flag |
| Training size | ~30k | 109,618 |
| **R²** | 0.524 | **0.525** |
| MAE | **€33.36** | €114.89 |
| RMSE | €56.82 | €413.37 |
| Within ±€100 | 94.15% | 74.6% |
| Within ±€200 | 98.76% | 88.9% |

Pipeline B is the more honest model. It tackles the full real-world distribution including luxury listings (€1,000+ nightly) instead of smoothing them away, yet still matches the static baseline's R². The MAE gap is expected: Pipeline A predicts a curated subset; Pipeline B predicts the entire market. Feature-importance analysis ranked `month` and `quarter_cat` in the top 15 predictors, confirming temporal context contributes meaningfully despite the harder task.

**Headline finding.** Both pipelines plateau near R² ≈ 0.525, suggesting a structural ceiling for tabular Airbnb pricing data: roughly half of nightly price is determined by structural, geospatial, and amenity features; the remainder depends on unobserved factors (photo quality, review text, micro-events) that tabular metadata cannot capture.

## Stack

- Python 3.10+
- `pandas`, `numpy`
- `scikit-learn` (`RandomForestRegressor`, `MultiLabelBinarizer`, `train_test_split`, regression metrics, PCA)
- `matplotlib`, `seaborn` (EDA and feature distributions)
- `pyairbnb` (custom Q4 2025 listings scraper)
- `concurrent.futures` (multi-threaded `get_details()` calls to avoid timeouts at scale)

## What I would improve

1. **Multimodal features.** Roughly 47% of price variance is unexplained by tabular data. Computer vision embeddings of listing photos (modernity, lighting, staging) and NLP-derived sentiment from review text would target the unobserved "luxury factor" and visual-quality premium directly.

2. **Geospatial feature engineering.** Replace raw latitude/longitude with structured location signals: Haversine distance to landmarks (Eiffel Tower, Louvre, Notre-Dame) and transit hubs (Gare du Nord, major metro stations), K-Means micro-neighbourhood clustering, and OpenStreetMap-derived amenity density (restaurants, transit, parks within a walkable radius).

3. **Finer temporal granularity.** The current dataset uses discrete monthly snapshots, which smooth out event-driven surges (Fashion Week, marathon weekends, specific holidays). Weekly or daily scraping cadence would let the model learn micro-seasonality that monthly aggregation hides.

## Files

```
src/
├── Final Report DALAS.pdf       Full 16-page project report (methodology, EDA, results).
└── airbnb/
    ├── EDAkaggle.ipynb          Exploratory analysis on the Kaggle baseline dataset.
    ├── cleaning.ipynb           Initial cleaning and standardisation of raw inputs.
    ├── PYAIRBNBscraper.ipynb    Custom PyAirbnb scraper for Q4 2025 Paris listings.
    ├── DataCleanMerge.ipynb     Schema harmonisation and merge of all three sources.
    ├── training_kaggle.ipynb    Pipeline A: static baseline Random Forest.
    └── training_inside.ipynb    Pipeline B: temporal hybrid Random Forest.
```

## Authors

Two-person team project for an applied data science course:

- Yanis Chalel
- Alan Tambellini
