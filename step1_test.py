from utils import load_data, split_by_time

df = load_data()
print(df.shape)
train, test = split_by_time(df)