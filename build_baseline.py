import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

df = pd.read_csv("data/training_multiclass.csv")
df = df[~((df.label == "normal") & (df.severity > 0))]

X = df.drop(columns=[c for c in ["label","severity","timestamp"] if c in df.columns])
y = df["label"]

na = X.isna().sum()
print("NaN per feature (nonzero only):")
print(na[na > 0] if (na > 0).any() else "  none")
X = X.fillna(X.median(numeric_only=True))   # impute so RF can fit

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
clf.fit(X_tr, y_tr)
pred = clf.predict(X_te)

print("\n" + classification_report(y_te, pred))
print("confusion matrix (rows=true):")
print(pd.DataFrame(confusion_matrix(y_te, pred), index=clf.classes_, columns=clf.classes_))
print("\ntop features:")
print(pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False).head(10))
