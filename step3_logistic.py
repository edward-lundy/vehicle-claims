import pandas as pd
import statsmodels.api as sm
from ISLP.models import summarize
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from utils import load_data, make_features, split_by_time, get_X_y, NUMERIC

# Load data, build features, split by time
df = make_features(load_data())
train, test = split_by_time(df)
X_train, y_train = get_X_y(train)
X_test, y_test = get_X_y(test)

# Scale numeric columns (fit on train only)
scaler = StandardScaler()
X_train = X_train.copy()
X_test = X_test.copy()
X_train[NUMERIC] = scaler.fit_transform(X_train[NUMERIC])
X_test[NUMERIC] = scaler.transform(X_test[NUMERIC])

# Add the intercept column (like in the Mod06 lab)
X_train = sm.add_constant(X_train).rename(columns={"const": "intercept"})
X_test = sm.add_constant(X_test).rename(columns={"const": "intercept"})

# Build and fit the logistic regression model (same as Mod06)
glm = sm.GLM(y_train, X_train, family=sm.families.Binomial())
results = glm.fit()

# Show coefficients, standard errors and p-values
pd.set_option("display.max_rows", 100)
print(summarize(results))

# Predict claim probabilities on test and compute AUC
probs_test = results.predict(X_test)
print("Test AUC:", round(roc_auc_score(y_test, probs_test), 3))