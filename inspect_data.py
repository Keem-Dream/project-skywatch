import pandas as pd
df = pd.read_csv("data/training_multiclass.csv")

print("=== severity x label (the real per-class spread) ===")
print(pd.crosstab(df["label"], df["severity"]))

print("\n=== any 'normal' rows with nonzero severity? (label leakage check) ===")
print("normal rows w/ severity>0:", (df[df.label=="normal"]["severity"] > 0).sum())

print("\n=== any column that might hold fault subtype? ===")
print([c for c in df.columns if df[df.label=="fault"][c].nunique() <= 6 and c not in ("label",)])
