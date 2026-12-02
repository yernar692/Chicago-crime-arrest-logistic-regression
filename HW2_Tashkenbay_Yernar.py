"""
Chicago Crime - Logistic Regression Analysis
Target: Arrest (1 = arrest made, 0 = no arrest)

Source   : https://data.cityofchicago.org/Public-Safety/Crimes-2001-to-Present/ijzp-q8t2/about_data
Download : 2026-11-21  (filter on the website: 01.01.2023 - 15.11.2026)
Sample   : 10,000 random incidents (random_state=42)
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score


CSV_PATH = "Crimes_-_2001_to_Present_20261121.csv"
SEED = 42

df = pd.read_csv(CSV_PATH, low_memory=False)
print(f"Raw file shape: {df.shape}")

df = df[df["Arrest"].notna()]
if len(df) > 10000:
    df = df.sample(n=10000, random_state=SEED)
df = df.reset_index(drop=True)
print(f"Working sample: {df.shape}")


# ------------------------------------------------------------------
# Task 1 - Describe the data
# ------------------------------------------------------------------
print("\n=== Task 1: Describe ===")
print("One row = one reported crime incident in Chicago.")
print("Target  = Arrest (1 = an arrest was made, 0 = no arrest).")
print(df["Arrest"].astype(int).value_counts().rename({0: "0 (no arrest)", 1: "1 (arrest)"}))
print(f"Share of arrests: {df['Arrest'].mean():.3f}  -> imbalanced; accuracy alone is misleading")
print(f"Columns available: {list(df.columns)}")


# ------------------------------------------------------------------
# Task 2 - Clean and encode
# ------------------------------------------------------------------
print("\n=== Task 2: Clean ===")
n0 = len(df)

# Dates -> time features (explicit format; unparsable dates become NaT)
df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
df["hour"]      = df["Date"].dt.hour
df["month"]     = df["Date"].dt.month
df["dayofweek"] = df["Date"].dt.dayofweek
df["domestic01"] = df["Domestic"].astype(int)

# Coordinates may use a decimal comma ("41,659") -> convert to float
for c in ["Latitude", "Longitude"]:
    df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ".", regex=False), errors="coerce")
df["District"] = pd.to_numeric(df["District"], errors="coerce")
df["Ward"]     = pd.to_numeric(df["Ward"], errors="coerce")

num_features = ["domestic01", "District", "Ward", "hour", "month", "dayofweek",
                "Latitude", "Longitude"]
cat_features = ["Primary Type", "Location Description"]

print("Missing values per used column (before cleaning):")
print(df[num_features + cat_features].isna().sum()[lambda s: s > 0])

# Missing Location Description is a category of its own -> "Other"
df["Location Description"] = df["Location Description"].fillna("Other")

# Drop rows with missing numeric features (incl. time features) or invalid coordinates
df = df.dropna(subset=num_features)
df = df[(df["Latitude"] > 0) & (df["Longitude"] < 0)]
n1 = len(df)

# Collapse rare categories into "Other" (avoids hundreds of dummy columns)
def collapse(s, min_count=50):
    keep = s.value_counts()[lambda x: x >= min_count].index
    return s.where(s.isin(keep), "Other")

df["Primary Type"]         = collapse(df["Primary Type"])
df["Location Description"] = collapse(df["Location Description"])

df["y"] = df["Arrest"].astype(int)

# Duplicates: rows identical in every feature used (and the target)
df = df[num_features + cat_features + ["y"]]
df = df.drop_duplicates().reset_index(drop=True)
n2 = len(df)
print(f"Rows: start={n0}, after dropping missing/invalid={n1}, after dropping duplicates={n2}")
print(f"Arrest rate after cleaning: {df['y'].mean():.3f}")

# Dummy variables for the categorical columns
df = pd.get_dummies(df, columns=cat_features, drop_first=True).astype(float)
print(f"\nAfter encoding: shape={df.shape}, missing values remaining: {df.isna().sum().sum()}")


# ------------------------------------------------------------------
# Task 3 - Split 70/30 (stratified) and scale (fit on train only)
# ------------------------------------------------------------------
print("\n=== Task 3: Split & scale ===")
X = df.drop(columns="y")
y = df["y"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=SEED)

scaler = StandardScaler().fit(X_train)        
X_train_s = scaler.transform(X_train)
X_test_s  = scaler.transform(X_test)

print(f"Train: {X_train.shape}, positives={int(y_train.sum())}")
print(f"Test : {X_test.shape}, positives={int(y_test.sum())}")
print(f"Majority-class baseline accuracy (always 'no arrest'): {1 - y_test.mean():.4f}")


# ------------------------------------------------------------------
# Task 4 - Simple model with the 2 features most correlated with Arrest
# ------------------------------------------------------------------
print("\n=== Task 4: Simple model ===")
# Correlation of every column with Arrest, on the TRAIN set only
corr = X_train.corrwith(y_train)
top = corr.abs().sort_values(ascending=False)
print("Top 6 columns by |correlation| with Arrest:")
for name in top.index[:6]:
    print(f"  {name:45s} r = {corr[name]:+.4f}")

two = list(top.index[:2])
print(f"\nChosen features: {two}")

# Raw (unscaled) columns, so that exp(beta) is in the original units
lr2 = LogisticRegression(max_iter=5000)
lr2.fit(X_train[two].values, y_train)

print(f"\nIntercept beta_0 = {lr2.intercept_[0]:+.3f}")
# Reference group = all other crime types (both dummies = 0)
p_ref = 1 / (1 + np.exp(-lr2.intercept_[0]))
print(f"Baseline P(arrest) for all other crime types = {p_ref:.3f}")
for name, b in zip(two, lr2.coef_[0]):
    p_f = 1 / (1 + np.exp(-(lr2.intercept_[0] + b)))
    print(f"P(arrest) when {name} = 1 (other dummy = 0): {p_f:.3f}")
print(f"{'Feature':40s} {'beta':>8} {'exp(beta)':>10}")
coef_rows = []
for name, b in zip(two, lr2.coef_[0]):
    print(f"{name:40s} {b:+8.3f} {np.exp(b):>10.3f}")
    coef_rows.append({"feature": name, "beta": b, "odds_ratio": np.exp(b)})
print(f"\nTest accuracy (simple model): {lr2.score(X_test[two].values, y_test):.4f}")


# ------------------------------------------------------------------
# Task 5 - Full model (all features, scaled)
# ------------------------------------------------------------------
print("\n=== Task 5: Full model ===")
lr_full = LogisticRegression(max_iter=5000, random_state=SEED)
lr_full.fit(X_train_s, y_train)

yt = y_test.values
proba = lr_full.predict_proba(X_test_s[:5])[:, 1]
pred = (proba >= 0.5).astype(int)
print("First 5 test rows (threshold 0.5):")
for i in range(5):
    print(f"  row {i}: p(arrest)={proba[i]:.3f} -> predicted={pred[i]}   true={int(yt[i])}")

# Confusion matrix and accuracy, computed by hand from the predictions
y_pred = lr_full.predict(X_test_s)
tp = int(((y_pred == 1) & (yt == 1)).sum())
tn = int(((y_pred == 0) & (yt == 0)).sum())
fp = int(((y_pred == 1) & (yt == 0)).sum())
fn = int(((y_pred == 0) & (yt == 1)).sum())
print("\nConfusion matrix (rows = true, columns = predicted):")
print(f"               pred 0   pred 1")
print(f"  true 0     {tn:7d}  {fp:7d}")
print(f"  true 1     {fn:7d}  {tp:7d}")
print(f"Check with sklearn:\n{confusion_matrix(yt, y_pred)}")

accuracy  = (tp + tn) / (tp + tn + fp + fn)
precision = tp / (tp + fp)
recall    = tp / (tp + fn)
print(f"\nAccuracy  = (TP+TN)/all = ({tp}+{tn})/{len(yt)} = {accuracy:.4f}")
print(f"Baseline accuracy (always 'no arrest') = {1 - yt.mean():.4f}")
print(f"Precision = TP/(TP+FP) = {tp}/{tp+fp} = {precision:.4f}   (of predicted arrests, how many were real)")
print(f"Recall    = TP/(TP+FN) = {tp}/{tp+fn} = {recall:.4f}   (of real arrests, how many were found)")

# ------------------------------------------------------------------
# Extra - effect of the decision threshold on the full model (C = 1)
# ------------------------------------------------------------------
print("\nThreshold comparison (full model, C = 1):")
print(f"{'threshold':>9} {'flagged':>8} {'TP':>5} {'FP':>5} {'FN':>5} {'precision':>10} {'recall':>8} {'accuracy':>9}")
p_test = lr_full.predict_proba(X_test_s)[:, 1]
for thr in [0.5, 0.3, 0.2, 0.1]:
    yp = (p_test >= thr).astype(int)
    tp_ = int(((yp == 1) & (yt == 1)).sum())
    fp_ = int(((yp == 1) & (yt == 0)).sum())
    fn_ = int(((yp == 0) & (yt == 1)).sum())
    prec = tp_ / (tp_ + fp_) if (tp_ + fp_) > 0 else float("nan")
    rec = tp_ / (tp_ + fn_)
    acc = (yp == yt).mean()
    print(f"{thr:>9} {yp.sum():>8} {tp_:>5} {fp_:>5} {fn_:>5} {prec:>10.4f} {rec:>8.4f} {acc:>9.4f}")


# ------------------------------------------------------------------
# Task 6 - Regularization: C = 0.01, 1, 100   (C = 1/lambda)
#   small C = strong penalty (coefficients shrink toward 0)
#   large C = weak penalty
# ------------------------------------------------------------------
print("\n=== Task 6: Regularization (C = 0.01, 1, 100) ===")
results = []
for C in [0.01, 1, 100]:
    m = LogisticRegression(C=C, max_iter=5000, random_state=SEED)
    m.fit(X_train_s, y_train)
    yp = m.predict(X_test_s)
    results.append({
        "C": C,
        "train_acc": m.score(X_train_s, y_train),
        "test_acc": accuracy_score(yt, yp),
        "||coef||": np.linalg.norm(m.coef_),
        "max|coef|": np.abs(m.coef_).max(),
    })

print(f"\n{'C':>6} {'train acc':>10} {'test acc':>9} {'||coef||':>9} {'max|coef|':>10}")
print("-" * 50)
for r in results:
    print(f"{r['C']:>6} {r['train_acc']:>10.4f} {r['test_acc']:>9.4f} {r['||coef||']:>9.4f} {r['max|coef|']:>10.4f}")
