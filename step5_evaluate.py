import pandas as pd
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
from utils import (load_data, make_features, split_by_time, get_X_y,
                   evaluate, plot_curves)

df = make_features(load_data())
train, test = split_by_time(df)
X_train, y_train = get_X_y(train)
X_test, y_test = get_X_y(test)

CONTINUOUS = ["vehicle_age", "policy_days", "log_insured_value",
              "log_premium", "engine_size"]
scaler = StandardScaler()
X_train = X_train.copy()
X_test = X_test.copy()
X_train[CONTINUOUS] = scaler.fit_transform(X_train[CONTINUOUS])
X_test[CONTINUOUS] = scaler.transform(X_test[CONTINUOUS])
X_train = sm.add_constant(X_train).rename(columns={"const": "intercept"})
X_test = sm.add_constant(X_test).rename(columns={"const": "intercept"})

# Fit logistic regression
results = sm.GLM(y_train, X_train, family=sm.families.Binomial()).fit()
logit_probs = results.predict(X_test)

evaluate(y_test, logit_probs, "Logistic regression")
plot_curves(y_test, {"Logistic regression": logit_probs})

pd.DataFrame({"claim": y_test, "logit_prob": logit_probs}).to_csv(
    "data/logit_test_predictions.csv")
print("Saved data/logit_test_predictions.csv")