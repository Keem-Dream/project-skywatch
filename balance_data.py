"""Downsample the overflowing 'normal' class so all 4 classes are comparable."""
import pandas as pd

SRC = 'data/training_multiclass.csv'
OUT = 'data/training_balanced.csv'
NORMAL_CAP = 10000   # keep at most this many normal rows

df = pd.read_csv(SRC)
print("BEFORE:")
print(df['label'].value_counts(), "\n")

parts = []
for label, grp in df.groupby('label'):
    if label == 'normal' and len(grp) > NORMAL_CAP:
        grp = grp.sample(n=NORMAL_CAP, random_state=42)
        print(f"  normal downsampled to {NORMAL_CAP}")
    parts.append(grp)

bal = pd.concat(parts)
# keep chronological order within the file (don't shuffle — windows need time order)
bal = bal.sort_index()
bal.to_csv(OUT, index=False)

print("\nAFTER:")
print(bal['label'].value_counts())
print(f"\nSaved -> {OUT}  ({len(bal):,} rows)")
