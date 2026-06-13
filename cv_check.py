import pandas as pd, numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import recall_score

df = pd.read_csv("data/training_multiclass.csv")
df = df[~((df.label=="normal") & (df.severity>0))].copy()
df["t"] = pd.to_datetime(df["timestamp"])
df["segment"] = (df["t"].diff().dt.total_seconds() > 10).cumsum()

base = ["lat","lon","alt","relative_alt","vx","vy","vz","roll","pitch","yaw",
        "rollspeed","pitchspeed","yawspeed","xacc","yacc","zacc","xgyro","ygyro",
        "zgyro","press_abs","temperature","fix_type","satellites_visible"]
W=20; feat=df[base].copy(); g=df.groupby("segment")
for c in base:
    feat[f"{c}_rstd"]=g[c].transform(lambda s:s.rolling(W,min_periods=3).std())
    feat[f"{c}_rrange"]=g[c].transform(lambda s:s.rolling(W,min_periods=3).max()-s.rolling(W,min_periods=3).min())
feat=feat.fillna(0); y=df["label"]; groups=df["segment"]

gkf=GroupKFold(n_splits=5); rec={c:[] for c in y.unique()}
for tr,te in gkf.split(feat,y,groups):
    clf=RandomForestClassifier(n_estimators=200,class_weight="balanced",random_state=42,n_jobs=-1)
    clf.fit(feat.iloc[tr],y.iloc[tr]); p=clf.predict(feat.iloc[te])
    for c in rec: rec[c].append(recall_score(y.iloc[te],p,labels=[c],average=None)[0])
print("per-class recall across 5 flight-grouped folds (mean ± std):")
for c in sorted(rec): print(f"  {c:7s} {np.mean(rec[c]):.2f} ± {np.std(rec[c]):.2f}")
