import pandas as pd

df = pd.read_csv("data/raw/BenignTraffic1.pcap.csv")

print(df.shape)
print(df.dtypes.to_string())
print("\nMissing values:", df.isna().sum().sum())
print("\nFirst row:")
print(df.iloc[0].to_string())