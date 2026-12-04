import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
from utils import load_data, make_features, split_by_time, get_X_y

df = make_features(load_data())
train, test = split_by_time(df)
X_train, y_train = get_X_y(train)

# Scale only the continuous column, keep 0/1 columns
CONTINUOUS = ["vehicle_age", "policy_days", "log_insured_value",
              "log_premium", "engine_size"]
X_train = X_train.copy()
X_train[CONTINUOUS] = StandardScaler().fit_transform(X_train[CONTINUOUS])
X_train = sm.add_constant(X_train).rename(columns={"const": "intercept"})

# Fit the same logistic regression
results = sm.GLM(y_train, X_train, family=sm.families.Binomial()).fit()

# Odds ratio = exp(coefficient)
table = pd.DataFrame({
    "coef": results.params,
    "odds_ratio": np.exp(results.params),
    "p_value": results.pvalues,
}).drop("intercept")

# Keep only significant features (p < 0.05) and sort
sig = table[table["p_value"] < 0.05].sort_values("odds_ratio")
print(sig.round(3).to_string())

# Plot the 10 lowest and 10 highest odds ratios
show = pd.concat([sig.head(10), sig.tail(10)])
plt.figure(figsize=(8, 7))
plt.barh(show.index, show["odds_ratio"])
plt.axvline(1, color="black", linewidth=0.8)
plt.xscale("log")
plt.xlabel("Odds ratio (log scale)")
plt.title("Logistic regression: odds ratios (p < 0.05)")
plt.tight_layout()
plt.savefig("plots/logit_odds_ratios.png", dpi=300)
print("Saved plots/logit_odds_ratios.png")