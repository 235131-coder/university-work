from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import confusion_matrix, mean_absolute_error, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

CUTOFF, SEED = 100, 42
CATEGORY = ["hr", "weekday", "mnth", "holiday"]
NUMBER = ["temp_c"]
FEATURES = CATEGORY + NUMBER

# 1. Inspect and clean
df = pd.read_csv("hour.csv")
df.info()
print("Missing:\n", df.isna().sum())
print("Duplicates:", df.duplicated().sum())
before = len(df)
df = df.drop_duplicates()
print("Rows before/after:", before, len(df))

# 2. Prepare, then split in time order (60/20/20)
df = df.sort_values(["dteday", "hr"]).reset_index(drop=True)
df["temp_c"] = df["temp"] * 41          # Readme: temp was divided by 41
df["busy"] = (df["cnt"] >= CUTOFF).astype(int)
a, b = int(len(df) * 0.6), int(len(df) * 0.8)
train, val, test = df[:a], df[a:b], df[b:]
for name, part in [("train", train), ("validation", val), ("test", test)]:
    print(name, len(part), part.dteday.iloc[0], part.dteday.iloc[-1],
          part.busy.value_counts().to_dict())

# 3. Explore TRAINING rows only
print(train.groupby("hr")[["cnt", "busy"]].mean().round(2))

# 4. Preprocessing lives inside each pipeline, so it is fitted on training rows only
def make(model):
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORY),
        ("num", StandardScaler(), NUMBER)])
    return Pipeline([("prep", prep), ("model", model)])

# 5. Regression against a median baseline
reg = make(LinearRegression()).fit(train[FEATURES], train.cnt)
base = DummyRegressor(strategy="median").fit(train[FEATURES], train.cnt)
for name, m in [("Linear Regression", reg), ("Median baseline", base)]:
    print(name, "validation MAE:", round(mean_absolute_error(val.cnt, m.predict(val[FEATURES])), 1))

# 6. Compare four classifiers on validation rows
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=10,
                                            class_weight="balanced", random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                            class_weight="balanced", random_state=SEED),
    "SVM": SVC(C=1.0, kernel="rbf", class_weight="balanced"),
}
scores, fitted = {}, {}
for name, model in models.items():
    fitted[name] = make(model).fit(train[FEATURES], train.busy)
    pred = fitted[name].predict(val[FEATURES])
    scores[name] = (recall_score(val.busy, pred), precision_score(val.busy, pred))
    print(f"{name}: recall={scores[name][0]:.3f} precision={scores[name][1]:.3f}")

# Primary metric: recall (precision breaks a tie)
best = max(scores, key=scores.get)
clf = fitted[best]
print("Selected:", best)

# 7. Test ONCE
pred = clf.predict(test[FEATURES])
print("Test MAE:", round(mean_absolute_error(test.cnt, reg.predict(test[FEATURES])), 1))
print("Test baseline MAE:", round(mean_absolute_error(test.cnt, base.predict(test[FEATURES])), 1))
print(f"Test recall={recall_score(test.busy, pred):.3f} precision={precision_score(test.busy, pred):.3f}")
print("Confusion matrix [[TN FP][FN TP]]:\n", confusion_matrix(test.busy, pred))

# 8. Save everything the app needs
Path("model").mkdir(exist_ok=True)
joblib.dump({"regressor": reg, "classifier": clf, "classifier_name": best,
             "features": FEATURES, "cutoff": CUTOFF, "units": "bicycles per hour",
             "labels": {0: "Normal demand", 1: "High demand: arrange extra bicycles"}},
            "model/models.joblib")
