import numpy as np
import pandas as pd


def load_data(folder="data"):
    # Read both files
    a = pd.read_csv(f"{folder}/motor_data11-14lats.csv")
    b = pd.read_csv(f"{folder}/motor_data14-2018.csv")

    # Stack them into one table
    df = pd.concat([a, b], ignore_index=True)

    # Remove exact duplicate rows
    df = df.drop_duplicates()

    # Convert date text to real dates ("08-AUG-13" -> 2013-08-08)
    for col in ["INSR_BEGIN", "INSR_END"]:
        df[col] = pd.to_datetime(df[col], format="%d-%b-%y")

    # Target: 1 if a claim was paid, 0 otherwise
    df["claim"] = (df["CLAIM_PAID"] > 0).astype(int)
    return df


def split_by_time(df):
    # Train: policies that start AND end before July 2014
    train = df[df["INSR_END"] < "2014-07-01"]

    # Test: policies that start after July 2014 and end before 2018
    test = df[(df["INSR_BEGIN"] >= "2014-07-01") &
              (df["INSR_END"] < "2018-01-01")]

    print(f"Train: {len(train):,} rows, claim rate {train['claim'].mean():.1%}")
    print(f"Test : {len(test):,} rows, claim rate {test['claim'].mean():.1%}")
    return train, test


# Columns used by the model
NUMERIC = ["vehicle_age", "policy_days", "log_insured_value", "liability_only",
           "log_premium", "engine_size", "prev_claim"]
CATEGORICAL = ["SEX", "INSR_TYPE", "TYPE_VEHICLE", "USAGE", "make", "start_month"]

# Reference category for each dummy group (the most common one)
REFERENCE = ["SEX_0", "INSR_TYPE_1202", "TYPE_VEHICLE_Automobile",
             "USAGE_Private", "make_TOYOTA", "start_month_7"]


def make_features(df):
    # a) Drop the few rows with missing values (~200 rows)
    df = df.dropna(subset=["PROD_YEAR", "PREMIUM", "CCM_TON", "MAKE"]).copy()

    # Drop two tiny groups with zero claims in train (they break logistic regression)
    df = df[(df["INSR_TYPE"] != 1204) & (df["TYPE_VEHICLE"] != "Trade plates")]

    # b) Numeric features
    df["vehicle_age"] = (df["INSR_BEGIN"].dt.year - df["PROD_YEAR"]).clip(lower=0)
    df["policy_days"] = (df["INSR_END"] - df["INSR_BEGIN"]).dt.days
    df["log_insured_value"] = np.log1p(df["INSURED_VALUE"])
    df["liability_only"] = (df["INSURED_VALUE"] == 0).astype(int)
    df["log_premium"] = np.log1p(df["PREMIUM"])
    df["engine_size"] = df["CCM_TON"]

    # c) Did the vehicle have a claim last year?
    df = df.sort_values(["OBJECT_ID", "INSR_BEGIN"])
    df["prev_claim"] = df.groupby("OBJECT_ID")["claim"].shift(1).fillna(0)

    # d) Make: keep the 30 most common makes (from train period), rest = OTHER
    top30 = df[df["INSR_BEGIN"] < "2014-07-01"]["MAKE"].value_counts().index[:30]
    df["make"] = df["MAKE"].where(df["MAKE"].isin(top30), "OTHER")

    # e) Month the policy started (season effect)
    df["start_month"] = df["INSR_BEGIN"].dt.month

    # f) Turn categories into dummy variables
    df = pd.get_dummies(df, columns=CATEGORICAL, dtype=int)

    # g) Drop one reference column per category (we compare to these)
    df = df.drop(columns=REFERENCE)
    return df


def get_X_y(df):
    # Split into features (X) and target (y)
    dummy_cols = [c for c in df.columns
                  if c.startswith(tuple(f"{cat}_" for cat in CATEGORICAL))]
    X = df[NUMERIC + dummy_cols]
    y = df["claim"]
    return X, y

# ---------- Shared evaluation (used for both models) ----------
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             RocCurveDisplay, PrecisionRecallDisplay)


def top_capture(y_true, probs, share=0.10):
    # Share of all claims found in the riskiest 10% of policies
    order = np.argsort(-np.asarray(probs))
    k = int(np.ceil(len(order) * share))
    y = np.asarray(y_true)
    return y[order[:k]].sum() / y.sum()


def evaluate(y_true, probs, name):
    scores = {
        "model": name,
        "roc_auc": roc_auc_score(y_true, probs),
        "pr_auc": average_precision_score(y_true, probs),
        "top10_capture": top_capture(y_true, probs),
    }
    print(f"{name}: ROC-AUC {scores['roc_auc']:.3f} | "
          f"PR-AUC {scores['pr_auc']:.3f} | "
          f"Top 10% capture {scores['top10_capture']:.1%}")
    return scores


def plot_curves(y_true, model_probs, prefix="plots/"):
    y = np.asarray(y_true)

    # 1) ROC curve
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, p in model_probs.items():
        RocCurveDisplay.from_predictions(y, p, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Random")
    ax.set_title("ROC curve (test set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(prefix + "roc_curve.png", dpi=300)

    # 2) Precision-recall curve
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, p in model_probs.items():
        PrecisionRecallDisplay.from_predictions(y, p, name=name, ax=ax)
    ax.axhline(y.mean(), linestyle="--", color="gray", label="Random")
    ax.set_title("Precision-recall curve (test set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(prefix + "pr_curve.png", dpi=300)

    # 3) Cumulative gain chart
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, p in model_probs.items():
        order = np.argsort(-np.asarray(p))
        gained = np.cumsum(y[order]) / y.sum()
        policies = np.arange(1, len(y) + 1) / len(y)
        ax.plot(policies * 100, gained * 100, label=name)
    ax.plot([0, 100], [0, 100], "--", color="gray", label="Random")
    ax.axvline(10, color="red", linewidth=0.8)
    ax.set_xlabel("% of policies (riskiest first)")
    ax.set_ylabel("% of claims captured")
    ax.set_title("Cumulative gain chart (test set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(prefix + "gain_chart.png", dpi=300)
    print("Saved roc_curve.png, pr_curve.png, gain_chart.png in", prefix)