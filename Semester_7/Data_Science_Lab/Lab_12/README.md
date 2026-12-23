# Lab 12: Hourly bike demand planner

## User and decision
A rental shift manager decides when to arrange extra bicycles. Assumption: 100 bicycles are available per hour, so the positive class is `cnt >= 100`. A missed shortage (lost customers) is assumed to cost more than an unnecessary delivery.

## Data
Fanaee-T, H. (2013). Bike Sharing [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894 (CC BY 4.0).
Copy used: https://github.com/muditp19/UCI_Bike-sharing-dataset. Place `hour.csv` in the project root.
Target unit: rentals (bicycles) per hour. Temperature: °C = temp × 41 (dataset Readme).

## Pandas findings
- 17,379 rows before and after cleaning; 0 missing values; 0 duplicated rows.
- Decision: retain all rows. Equal counts in different hours are valid observations. Hours absent from the file were not filled with zeros because their cause is unknown.
- Training data pattern: mean rentals are about 5 at 04:00, 276 at 08:00 and 352 at 17:00, so hour is one-hot encoded.
- Features: hour, weekday, month, holiday, forecast temperature. Excluded: cnt, busy, casual, registered (they add to cnt), instant, dteday.

## Split (time order, 60/20/20; no random seed needed for the split, model seed 42)
| Part | Rows | Dates | Below 100 | 100+ |
|---|---|---|---|---|
| Train | 10427 | 2011-01-01 to 2012-03-15 | 4884 | 5543 |
| Validation | 3476 | 2012-03-15 to 2012-08-07 | 1015 | 2461 |
| Test | 3476 | 2012-08-07 to 2012-12-31 | 1111 | 2365 |

## Regression (MAE, rentals per hour)
| Model | Validation | Test |
|---|---|---|
| Median baseline | 199.6 | 188.7 |
| Linear Regression | 118.8 | 121.5 |

## Classifiers (validation; primary metric: recall)
| Classifier | Key settings | Recall | Precision | Trade-off |
|---|---|---|---|---|
| Logistic Regression | balanced, max_iter=1000 | 0.893 | 0.964 | Simple, misses the most alerts |
| Decision Tree | depth 10, leaf 10, balanced | 0.909 | 0.954 | Readable rules, most false alerts |
| Random Forest | 200 trees, leaf 5, balanced | 0.920 | 0.972 | Best recall, larger and slower |
| SVM | RBF, C=1, balanced | 0.907 | 0.977 | Best precision, slightly lower recall |

**Choice: Random Forest**, because it has the highest recall and so misses the fewest shortages.

Test: recall 0.891, precision 0.962.

| | Predicted normal | Predicted high |
|---|---|---|
| Actual normal | 1028 | 83 |
| Actual high | 258 | 2107 |

## Run
    python -m pip install -r requirements.txt
    python train_model.py
    python -m streamlit run app.py

## Checks (inputs: hour, weekday, month, holiday, °C)
| Case | Inputs | Expected | Actual | Direct Python |
|---|---|---|---|---|
| Below cutoff | 3, 1, 1, 0, 5 | Normal | 0, Normal | -59.15 (shown as 0), class 0 |
| Above cutoff | 17, 2, 9, 0, 27 | High | 385, High | 384.69, class 1 |
| Invalid | 25, 2, 9, 0, 27 | Hour error, no result | Hour error, no result | not run |

## Limitation
Linear Regression can predict a negative count (first check); the app displays 0. Its error of about 120 rentals is larger than the cutoff, so do not use the estimate alone. Rain, events and ridership growth are not modelled. Check the forecast and current stock before acting.

## Screenshots
Add three: `below.png`, `above.png`, `invalid.png`.
