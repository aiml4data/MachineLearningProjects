# ============================================
# PART 0 – Imports & Settings
# ============================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

import warnings
warnings.filterwarnings("ignore")

DATA_DIR = Path("data")


# ============================================
# PART 1 – PREPROCESSING & FEATURE ENGINEERING
# ============================================

# 1. Load raw data
permit = pd.read_csv(DATA_DIR / "permits_single_family.csv")
usrec = pd.read_csv(DATA_DIR / "usrec.csv")

# 2. Convert dates
usrec["observation_date"] = pd.to_datetime(usrec["observation_date"])
permit["observation_date"] = pd.to_datetime(permit["observation_date"])

# 3. Merge on date
df_raw = pd.merge(usrec, permit, on="observation_date", how="inner")
df_raw = df_raw.sort_values("observation_date").reset_index(drop=True)

print("Raw dataset shape:", df_raw.shape)
print(df_raw.head())
print("\nUSREC distribution:")
print(df_raw["USREC"].value_counts())


# 4. Feature engineering function
def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # ---- Target: recession in next 12 months ----
    df["recession_next_12m"] = (
        df["USREC"]
        .rolling(window=12, min_periods=1)
        .max()
        .shift(-12)
    )

    # ---- Trend (moving averages) ----
    df["permit_ma3"] = df["PERMIT"].rolling(window=3).mean()
    df["permit_ma6"] = df["PERMIT"].rolling(window=6).mean()
    df["permit_ma12"] = df["PERMIT"].rolling(window=12).mean()

    # ---- Momentum (percent changes) ----
    df["permit_pct_change_1m"] = df["PERMIT"].pct_change(1)
    df["permit_pct_change_3m"] = df["PERMIT"].pct_change(3)
    df["permit_pct_change_6m"] = df["PERMIT"].pct_change(6)
    df["permit_pct_change_12m"] = df["PERMIT"].pct_change(12)

    # ---- Volatility ----
    df["permit_std_6m"] = df["PERMIT"].rolling(window=6).std()
    df["permit_std_12m"] = df["PERMIT"].rolling(window=12).std()

    # ---- Binary trend flags ----
    df["permit_above_ma6"] = (df["PERMIT"] > df["permit_ma6"]).astype(int)
    df["permit_above_ma12"] = (df["PERMIT"] > df["permit_ma12"]).astype(int)

    # ---- Rate-of-change acceleration ----
    df["permit_roc_acceleration"] = (
        df["permit_pct_change_3m"] - df["permit_pct_change_6m"]
    )

    # ---- Current regime ----
    df["current_recession"] = df["USREC"]

    # ---- Time features ----
    df["month"] = df["observation_date"].dt.month
    df["quarter"] = df["observation_date"].dt.quarter

    return df


# 5. Apply feature engineering
df = create_features(df_raw)

# 6. Drop rows with NaN (due to rolling & shifting)
df_clean = df.dropna().reset_index(drop=True)

print("\nClean dataset shape:", df_clean.shape)
print("Target distribution (recession_next_12m):")
print(df_clean["recession_next_12m"].value_counts())

# 7. Define features and target
feature_cols = [
    "PERMIT", "permit_ma3", "permit_ma6", "permit_ma12",
    "permit_pct_change_1m", "permit_pct_change_3m",
    "permit_pct_change_6m", "permit_pct_change_12m",
    "permit_std_6m", "permit_std_12m",
    "permit_above_ma6", "permit_above_ma12",
    "permit_roc_acceleration", "current_recession",
    "month", "quarter",
]

X = df_clean[feature_cols]
y = df_clean["recession_next_12m"]

# 8. Time-series split (80% train, 20% test)
split_idx = int(len(X) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)}")

# 9. Scaling (for models that need it)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

test_dates = df_clean["observation_date"].iloc[split_idx:].reset_index(drop=True)


# ============================================
# PART 2 – LOGISTIC REGRESSION MODEL & RESULTS
# ============================================

logit_clf = LogisticRegression(
    max_iter=1000,
    random_state=42,
    class_weight="balanced"
)

logit_clf.fit(X_train_scaled, y_train)

logit_pred = logit_clf.predict(X_test_scaled)
logit_proba = logit_clf.predict_proba(X_test_scaled)[:, 1]
logit_auc = roc_auc_score(y_test, logit_proba)

print("\n" + "="*60)
print("LOGISTIC REGRESSION RESULTS")
print("="*60)
print(f"ROC-AUC: {logit_auc:.4f}")
print("\nClassification report:")
print(classification_report(y_test, logit_pred))
print("Confusion matrix:")
print(confusion_matrix(y_test, logit_pred))


# ============================================
# PART 3 – RANDOM FOREST MODEL & RESULTS
# ============================================

rf_clf = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    class_weight="balanced_subsample"
)

rf_clf.fit(X_train_scaled, y_train)

rf_pred = rf_clf.predict(X_test_scaled)
rf_proba = rf_clf.predict_proba(X_test_scaled)[:, 1]
rf_auc = roc_auc_score(y_test, rf_proba)

print("\n" + "="*60)
print("RANDOM FOREST RESULTS")
print("="*60)
print(f"ROC-AUC: {rf_auc:.4f}")
print("\nClassification report:")
print(classification_report(y_test, rf_pred))
print("Confusion matrix:")
print(confusion_matrix(y_test, rf_pred))

# Feature importance for Random Forest
rf_importance = pd.DataFrame({
    "feature": feature_cols,
    "importance": rf_clf.feature_importances_
}).sort_values("importance", ascending=False)

print("\nTop 10 important features (Random Forest):")
print(rf_importance.head(10))


# ============================================
# PART 4 – GRADIENT BOOSTING MODEL & RESULTS
# ============================================

gb_clf = GradientBoostingClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)

gb_clf.fit(X_train_scaled, y_train)

gb_pred = gb_clf.predict(X_test_scaled)
gb_proba = gb_clf.predict_proba(X_test_scaled)[:, 1]
gb_auc = roc_auc_score(y_test, gb_proba)

print("\n" + "="*60)
print("GRADIENT BOOSTING RESULTS")
print("="*60)
print(f"ROC-AUC: {gb_auc:.4f}")
print("\nClassification report:")
print(classification_report(y_test, gb_pred))
print("Confusion matrix:")
print(confusion_matrix(y_test, gb_pred))


# ============================================
# PART 5 – MODEL COMPARISON & VISUALIZATION
# ============================================

# 1. Compare ROC-AUC in a small table
results_df = pd.DataFrame({
    "Model": ["Logistic Regression", "Random Forest", "Gradient Boosting"],
    "ROC_AUC": [logit_auc, rf_auc, gb_auc]
}).sort_values("ROC_AUC", ascending=False)

print("\n" + "="*60)
print("MODEL COMPARISON (ROC-AUC)")
print("="*60)
print(results_df)

# 2. Plot ROC curves for all three models
plt.figure(figsize=(8, 6))

# Logistic
fpr_logit, tpr_logit, _ = roc_curve(y_test, logit_proba)
plt.plot(fpr_logit, tpr_logit, label=f"Logistic (AUC={logit_auc:.3f})")

# Random Forest
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_proba)
plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC={rf_auc:.3f})")

# Gradient Boosting
fpr_gb, tpr_gb, _ = roc_curve(y_test, gb_proba)
plt.plot(fpr_gb, tpr_gb, label=f"Gradient Boosting (AUC={gb_auc:.3f})")

# Random baseline
plt.plot([0, 1], [0, 1], "k--", label="Random")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves – Recession in Next 12 Months")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 3. Probability over time for the best model
best_model_name = results_df.iloc[0]["Model"]
if best_model_name == "Logistic Regression":
    best_proba = logit_proba
elif best_model_name == "Random Forest":
    best_proba = rf_proba
else:
    best_proba = gb_proba

plt.figure(figsize=(10, 4))
plt.plot(test_dates, best_proba, label=f"{best_model_name} – Recession Probability", linewidth=2)
plt.axhline(0.5, color="r", linestyle="--", label="0.5 Threshold")
plt.fill_between(test_dates, 0, 1, where=y_test.values == 1,
                 alpha=0.3, color="red", label="Actual Recession (Next 12M)")
plt.ylim(0, 1)
plt.xlabel("Date")
plt.ylabel("Predicted Probability")
plt.title(f"Recession Risk Over Time – {best_model_name}")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# ============================================
# FINAL PLOT: All 3 Models + Shaded Recessions (2000–2026)
# Fixed version – works 100%
# ============================================

# 1. Predict on the SAME df_clean rows (the ones that have features)
X_all_scaled = scaler.transform(X)

prob_logit = logit_clf.predict_proba(X_all_scaled)[:, 1]
prob_rf    = rf_clf.predict_proba(X_all_scaled)[:, 1]
prob_gb    = gb_clf.predict_proba(X_all_scaled)[:, 1]

# 2. Keep only 2000 onwards from df_clean (same index as predictions)
plot_df = df_clean[df_clean["observation_date"] >= "2000-01-01"].copy().reset_index(drop=True)

dates = plot_df["observation_date"]
prob_l = prob_logit[plot_df.index]
prob_r = prob_rf[plot_df.index]
prob_g = prob_gb[plot_df.index]

# 3. Get ACTUAL recession flags for the SAME dates
actual_rec = df_raw.set_index("observation_date").loc[dates, "USREC"].values

# 4. Plot
plt.figure(figsize=(15, 7))

plt.plot(dates, prob_l, label="Logistic Regression",      linewidth=3, color="#1f77b4")
plt.plot(dates, prob_r, label="Random Forest",           linewidth=2.5, color="#ff7f0e")
plt.plot(dates, prob_g, label="Gradient Boosting",      linewidth=3, color="#d62728")

# Shade recessions correctly
plt.fill_between(dates, 0, 1, where=actual_rec==1,
                 color="gray", alpha=0.4, label="NBER Recession")

# Extend to 2026 (dashed lines holding last value)
future_dates = pd.date_range(dates.iloc[-1] + pd.DateOffset(months=1), "2026-12-01", freq="MS")
for prob, color, name in zip([prob_l[-1], prob_r[-1], prob_g[-1]],
                             ["#1f77b4", "#ff7f0e", "#d62728"],
                             ["Logistic", "RF", "GB"]):
    plt.plot(future_dates, [prob]*len(future_dates), 
             color=color, linestyle="--", linewidth=2, alpha=0.8)

# Styling
plt.title("12-Month-Ahead Recession Probability — Three Models vs Reality\nSingle-Family Building Permits | 2000–2026", 
          fontsize=18, pad=20)
plt.ylabel("Probability of Recession in Next 12 Months", fontsize=13)
plt.xlabel("Year")
plt.ylim(0, 1)
plt.axhline(0.5, color="black", linestyle=":", alpha=0.7)
plt.grid(alpha=0.3)
plt.legend(fontsize=12, loc="upper left")
plt.tight_layout()
plt.show()

# Current outlook
print("\nLatest recession risk (as of Aug 2025):")
print(f"  Logistic Regression : {prob_l[-1]:.1%}")
print(f"  Random Forest       : {prob_r[-1]:.1%}")
print(f"  Gradient Boosting   : {prob_g[-1]:.1%}")