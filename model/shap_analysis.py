"""
SKYWATCH - SHAP explainability for the 4-class CNN-LSTM
Answers: which SENSORS drive each classification (normal/spoof/jam/fault)?
Uses GradientExplainer over time-windows, aggregates across timesteps.
Outputs a per-class sensor-importance ranking + a saved plot.
"""
import torch, torch.nn as nn, numpy as np, pandas as pd
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

WINDOW=30
DEVICE='cpu'   # SHAP gradient explainer is more stable on CPU here
FEATURES=['alt','relative_alt','vx','vy','vz','roll','pitch','yaw',
 'rollspeed','pitchspeed','yawspeed','xacc','yacc','zacc','xgyro','ygyro',
 'zgyro','press_abs','temperature','fix_type','satellites_visible']
CLASSES=['normal','spoof','jam','fault']
CLS2IDX={c:i for i,c in enumerate(CLASSES)}

class CNNLSTM(nn.Module):
    def __init__(s,n,c=4):
        super().__init__()
        s.conv1=nn.Conv1d(n,64,3,padding=1); s.conv2=nn.Conv1d(64,128,3,padding=1)
        s.relu=nn.ReLU(); s.pool=nn.MaxPool1d(2); s.drop1=nn.Dropout(0.3)
        s.lstm1=nn.LSTM(128,128,batch_first=True,dropout=0.3)
        s.lstm2=nn.LSTM(128,64,batch_first=True); s.drop2=nn.Dropout(0.3)
        s.fc1=nn.Linear(64,32); s.fc2=nn.Linear(32,c)
    def forward(s,x):
        x=x.permute(0,2,1); x=s.relu(s.conv1(x)); x=s.relu(s.conv2(x))
        x=s.pool(x); x=s.drop1(x); x=x.permute(0,2,1)
        x,_=s.lstm1(x); x,_=s.lstm2(x); x=x[:,-1,:]
        x=s.drop2(x); x=s.relu(s.fc1(x)); return s.fc2(x)

# ---- load model + scaler ----
mean=np.load('model/scaler_mean_4c.npy'); scale=np.load('model/scaler_scale_4c.npy')
model=CNNLSTM(len(FEATURES)).to(DEVICE)
model.load_state_dict(torch.load('model/skywatch_4class.pt',map_location=DEVICE))
model.eval()

# ---- rebuild windows per class (same logic as training) ----
df=pd.read_csv('data/training_balanced.csv')
df[FEATURES]=df[FEATURES].ffill().fillna(0)
df[FEATURES]=(df[FEATURES]-mean)/scale
df['grp']=(df['label']!=df['label'].shift()).cumsum()

by_class={c:[] for c in CLASSES}
for _,seg in df.groupby('grp'):
    if len(seg)<WINDOW: continue
    vals=seg[FEATURES].values; lab=seg['label'].iloc[0]
    for i in range(0,len(vals)-WINDOW,5):   # stride 5 to keep it manageable
        by_class[lab].append(vals[i:i+WINDOW])
for c in CLASSES:
    by_class[c]=np.array(by_class[c],dtype=np.float32)
    print(f"{c}: {len(by_class[c])} windows")

# ---- background = small mix of all classes ----
bg=np.concatenate([by_class[c][:40] for c in CLASSES])
bg_t=torch.tensor(bg,dtype=torch.float32)
print(f"\nbackground: {bg.shape}  — building GradientExplainer (takes a minute)...")
explainer=shap.GradientExplainer(model, bg_t)

# ---- explain a sample of each class, aggregate |SHAP| across timesteps ----
print("computing SHAP per class...\n")
results={}
for c in CLASSES:
    sample=by_class[c][:60]
    st=torch.tensor(sample,dtype=torch.float32)
    sv=explainer.shap_values(st)
    arr = sv[CLS2IDX[c]] if isinstance(sv,list) else sv
    arr = np.asarray(arr)
    print(f"  [{c}] raw SHAP shape: {arr.shape}")
    # Expected dims: (n_windows, WINDOW, n_features) possibly + trailing class axis
    # Reduce everything down to one value per feature.
    # Find the axis whose length == len(FEATURES) and average over all others.
    feat_axis = None
    for ax,sz in enumerate(arr.shape):
        if sz == len(FEATURES):
            feat_axis = ax; break
    if feat_axis is None:
        print(f"  [{c}] WARNING: no axis matches {len(FEATURES)} features; shape={arr.shape}")
        imp = np.abs(arr).reshape(-1)[:len(FEATURES)]
    else:
        other = tuple(a for a in range(arr.ndim) if a != feat_axis)
        imp = np.abs(arr).mean(axis=other)
    imp = np.asarray(imp).ravel()
    results[c]=imp
    print(f"  [{c}] importance vector length: {len(imp)}")

# ---- print rankings ----
print("="*60)
print("  SENSOR IMPORTANCE BY CLASS (higher = more influential)")
print("="*60)
for c in CLASSES:
    imp = results[c]
    n = min(len(imp), len(FEATURES))
    order=np.argsort(imp[:n])[::-1][:6]
    print(f"\n  {c.upper()} — top sensors driving this classification:")
    for r in order:
        print(f"    {FEATURES[int(r)]:<20} {imp[int(r)]:.4f}")

# ---- plot: grouped bar of top features per class ----
fig,axes=plt.subplots(2,2,figsize=(14,9))
for ax,c in zip(axes.flat,CLASSES):
    order=np.argsort(results[c])[::-1][:8]
    ax.barh([FEATURES[i] for i in order][::-1],
            [results[c][i] for i in order][::-1])
    ax.set_title(f"{c} — top sensor drivers")
    ax.set_xlabel("mean |SHAP|")
plt.tight_layout()
plt.savefig('model/shap_by_class.png',dpi=130)
print("\nsaved plot -> model/shap_by_class.png")
