from utils import load_data, make_features, split_by_time, get_X_y

df = load_data()
df = make_features(df)
train, test = split_by_time(df)

X_train, y_train = get_X_y(train)
X_test, y_test = get_X_y(test)
print(X_train.shape, X_test.shape)

print(train.groupby("prev_claim")["claim"].mean())
print(train.groupby("liability_only")["claim"].mean())