"""Quick dataset status — run anytime to track progress toward 40k balanced rows."""
import pandas as pd, os

F='data/training_multiclass.csv'
if not os.path.exists(F):
    print("No data yet — run the collector first."); raise SystemExit

df=pd.read_csv(F)
total=len(df)
print(f"\n{'='*46}")
print(f"  SKYWATCH DATASET STATUS")
print(f"{'='*46}")
print(f"  Total rows: {total:,}  /  40,000  ({100*total/40000:.0f}%)\n")

counts=df['label'].value_counts()
target_each={'normal':12000,'spoof':10000,'jam':9000,'fault':9000}
for label in ['normal','spoof','jam','fault']:
    c=counts.get(label,0); tgt=target_each[label]
    bar='#'*int(30*min(c/tgt,1.0))
    print(f"  {label:<8} {c:>7,} / {tgt:>6,}  [{bar:<30}] {100*c/tgt:>3.0f}%")

print(f"\n  Severity / variety spread:")
for label in ['spoof','jam']:
    sub=df[df['label']==label]
    if len(sub):
        sev=sorted(sub['severity'].dropna().unique())
        print(f"    {label}: severities = {sev}")
if 'fault' in counts:
    print(f"    fault: confirm gps/baro/imu/mixed all collected")

if total>5000:
    mx,mn=counts.max(),counts.min()
    if mx>3*mn:
        print(f"\n  IMBALANCE: largest class is {mx/mn:.1f}x smallest — collect thin classes.")
    else:
        print(f"\n  Classes reasonably balanced.")
print(f"{'='*46}\n")
