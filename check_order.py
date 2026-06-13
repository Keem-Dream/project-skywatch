import pandas as pd
df = pd.read_csv("data/training_multiclass.csv")
df["t"] = pd.to_datetime(df["timestamp"])

print("=== is timestamp monotonic (sorted)? ===")
print("monotonic increasing:", df["t"].is_monotonic_increasing)

print("\n=== gaps between consecutive rows (seconds) ===")
dt = df["t"].diff().dt.total_seconds()
print(dt.describe())
print("\nbig jumps (>10s) — likely flight boundaries:", (dt > 10).sum())
print("backwards jumps (<0) — interleaved/shuffled:", (dt < 0).sum())

print("\n=== label runs: do same-label rows cluster, or alternate every row? ===")
runs = (df["label"] != df["label"].shift()).cumsum()
print("number of contiguous label-runs:", runs.nunique())
print("avg rows per run:", round(len(df)/runs.nunique(), 1))
