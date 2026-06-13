import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

df = pd.read_csv("data/training_multiclass.csv")
df = df[~((df.label=="normal") & (df.severity>0))].copy()
df["t"] = pd.to_datetime(df["timestamp"])

# segment at flight boundaries (>10s gap) so windows never cross flights
gap = df["t"].diff().dt.total_seconds()
df["segment"] = (gap > 10).cumsum()

base = ["lat","lon","alt","relative_alt","vx","vy","vz","roll","pitch","yaw",
        "rollspeed","pitchspeed","yawspeed","xacc","yacc","zacc","xgyro","ygyro",
        "zgyro","press_abs","temperature","fix_type","satellites_visible"]

W = 20  # ~4-5s at 4-5Hz
feat = df[base].copy()
g = df.groupby("segment")
for c in base:
    feat[f"{c}_rstd"]   = g[c].transform(lambda s: s.rolling(W, min_periods=3).std())
    feat[f"{c}_rrange"] = g[c].transform(lambda s: s.rolling(W, min_periods=3).max()
                                                   - s.rolling(W, min_periods=3).min())
feat = feat.fillna(0)
y = df["label"]

Xtr,Xte,ytr,yte = train_test_split(feat, y, test_size=0.2, stratify=y, random_state=42)
clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
clf.fit(Xtr,ytr); pred = clf.predict(Xte)

print(classification_report(yte,pred))
print("confusion (rows=true):")
print(pd.DataFrame(confusion_matrix(yte,pred), index=clf.classes_, columns=clf.classes_))
print("\ntop 12 features:")
print(pd.Series(clf.feature_importances_, index=feat.columns).sort_values(ascending=False).head(12))
