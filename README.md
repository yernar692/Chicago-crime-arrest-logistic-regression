# Logistic Regression Analysis of Arrest Outcomes in Chicago Crime Data

**Author:** Yernar Tashkenbay (ID: 240183042)
**Course:** SDS 307 – Modern Regression Analysis, Homework 2

This project uses binary logistic regression to predict whether a reported crime in Chicago leads to an arrest. It looks at class imbalance, feature engineering, L2 regularization and the choice of decision threshold.

## Repository contents

| File | Description |
|------|-------------|
| `HW2_Tashkenbay_Yernar.py` | Full analysis: data cleaning, encoding, modeling and evaluation |
| `HW2_Tashkenbay_Yernar.pdf` | Written report with method, results tables and conclusions |
| `README.md` | This file |

## Data

- **Source:** City of Chicago Data Portal, [*Crimes – 2001 to Present*](https://data.cityofchicago.org/Public-Safety/Crimes-2001-to-Present/ijzp-q8t2/about_data) (dataset ID `ijzp-q8t2`)
- **Filter:** incidents from 01.01.2023 to 15.11.2026, downloaded on 21.11.2026 (963,565 records, 22 columns)
- **Sample:** 10,000 randomly selected incidents (`random_state=42`), which leaves 9,921 after cleaning
- **Unit of observation:** one reported crime incident
- **Target:** `Arrest` (1 = arrest made, 0 = no arrest), with about 14.3% positives

The raw CSV is **not included** in this repository because it is too large. To reproduce the results, download it from the portal with the same date filter and save it next to the script as:

```
Crimes_-_2001_to_Present_20261121.csv
```

## How to run

Requires Python 3.9+ with:

```bash
pip install numpy pandas scikit-learn
```

Then:

```bash
python HW2_Tashkenbay_Yernar.py
```

The script prints each step of the analysis (Tasks 1–6) to the console.

## Method

1. **Cleaning:** The script parses `Date` into `hour`, `month` and `dayofweek`, and converts `Domestic` to 0/1. It changes decimal-comma coordinates to floats and labels missing `Location Description` values as `"Other"`. Rows with missing or invalid coordinates are dropped, along with exact duplicates.
2. **Encoding:** In `Primary Type` and `Location Description`, categories with fewer than 50 rows are grouped into `"Other"`. Both columns are then one-hot encoded (`drop_first=True`). The result is **50 predictors**: 8 numeric columns, 16 crime-type dummies and 26 location dummies.
3. **Split and scale:** The data is split 70/30 with stratification (6,944 train / 2,977 test). `StandardScaler` is fit on the training set only.
4. **Simple model:** A logistic regression on the 2 columns most correlated with `Arrest`, which are `NARCOTICS` and `WEAPONS VIOLATION`.
5. **Full model:** An L2-regularized logistic regression on all 50 standardized predictors, evaluated with a confusion matrix, accuracy, precision and recall.
6. **Regularization:** Comparison of C ∈ {0.01, 1, 100}, where C = 1/λ.
7. **Threshold analysis:** Evaluation of the full model at thresholds 0.5, 0.3, 0.2 and 0.1.

## Key results

| Model | Test accuracy |
|-------|---------------|
| Majority-class baseline (always "no arrest") | 85.72% |
| Simple model (2 features) | **88.65%** |
| Full model (50 features, C = 1) | 88.61% |

**Simple model odds ratios.** The comparison group is all other crime types, with a fitted P(arrest) of 11.2%.

| Feature | β | exp(β) | P(arrest) |
|---------|---|--------|-----------|
| Narcotics | +4.840 | 126.46 | 94.1% |
| Weapons violation | +2.613 | 13.64 | 63.2% |

**Full model at threshold 0.5:** precision is 70.87%, recall is 34.35% and specificity is 97.65%.

**Regularization:** Test accuracy hardly changes across C (0.8858 / 0.8861 / 0.8861). C = 1 is chosen because it matches the accuracy of C = 100 with smaller coefficients.

**Threshold:** Lowering the threshold from 0.5 to 0.1 raises recall from 34% to 84%. Precision falls to 28% and accuracy falls to 66.9%.

## Conclusions

- The type of offense is the main factor in whether an arrest is made. Narcotics and weapons violations strongly increase the odds of arrest.
- The two-feature model is as accurate as the 50-feature model. Adding time, location and spatial features does not improve accuracy at the 0.5 threshold.
- Because arrests are rare, the default threshold gives high precision and low recall. The threshold should be chosen based on how costly a missed arrest is compared with a false alarm.

See `HW2_Tashkenbay_Yernar.pdf` for the full report.

## References

1. City of Chicago, *Crimes – 2001 to Present*, Chicago Data Portal.
2. James, Witten, Hastie, Tibshirani & Taylor, *An Introduction to Statistical Learning with Applications in Python*, Springer, 2023.
3. SDS 307 Modern Regression Analysis, lecture slides, Weeks 11–12.
