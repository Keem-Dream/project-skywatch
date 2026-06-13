import pandas as pd, numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit

df = pd.read_csv("data/training_multiclass.csv")
df = df[~((df.label=="normal") & (df.severity>0))].copy()
df["t"] = pd.to_datetime(df["timestamp"])
df["segment"] = (df["t"].diff().dt.total_seconds() > 10).cumsum()

base = ["lat","lon","alt","relative_alt","vx","vy","vz","roll","pitch","yaw",
        "rollspeed","pitchspeed","yawspeed","xacc","yacc","zacc","xgyro","ygyro",
        "zgyro","press_abs","temperature","fix_type","satellites_visible"]
W = 20
feat = df[base].copy()
g = df.groupby("segment")
for c in base:
    feat[f"{c}_rstd"]   = g[c].transform(lambda s: s.rolling(W, min_periods=3).std())
    feat[f"{c}_rrange"] = g[c].transform(lambda s: s.rolling(W, min_periods=3).max()
                                                   - s.rolling(W, min_periods=3).min())
feat = feat.fillna(0)
y = df["label"]; groups = df["segment"]

# split by whole flight segment — test flights never seen in training
gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
tr, te = next(gss.split(feat, y, groups))
print(f"train segments: {df.iloc[tr].segment.nunique()}  test segments: {df.iloc[te].segment.nunique()}")
print(f"test label mix:\n{y.iloc[te].value_counts()}\n")

clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
clf.fit(feat.iloc[tr], y.iloc[tr]); pred = clf.predict(feat.iloc[te])

print(classification_report(y.iloc[te], pred))
print("confusion (rows=true):")
print(pd.DataFrame(confusion_matrix(y.iloc[te], pred), index=clf.classes_, columns=clf.classes_))
