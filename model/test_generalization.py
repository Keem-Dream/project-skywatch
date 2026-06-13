"""
SKYWATCH - Generalization Test
Loads the FROZEN 4-class model (trained ONLY on the rectangle) and tests it
on data/test_newroute.csv (figure-8 — a path it NEVER saw).
Answers: did it learn threat signatures, or memorize the rectangle?
"""
import torch, torch.nn as nn, numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix, classification_report

WINDOW=30
DEVICE='mps' if torch.backends.mps.is_available() else 'cpu'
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

# ---- load frozen model + the SAME scaler used in training ----
mean=np.load('model/scaler_mean_4c.npy'); scale=np.load('model/scaler_scale_4c.npy')
model=CNNLSTM(len(FEATURES)).to(DEVICE)
model.load_state_dict(torch.load('model/skywatch_4class.pt',map_location=DEVICE))
model.eval()
print("loaded frozen model (trained on rectangle only)\n")

# ---- load the UNSEEN figure-8 data ----
df=pd.read_csv('data/test_newroute.csv')
df[FEATURES]=df[FEATURES].ffill().fillna(0)
df[FEATURES]=(df[FEATURES]-mean)/scale   # scale with TRAINING stats, not new ones

# ---- build windows per label segment (never cross class boundaries) ----
df['grp']=(df['label']!=df['label'].shift()).cumsum()
X,y=[],[]
for _,seg in df.groupby('grp'):
    if len(seg)<WINDOW: continue
    vals=seg[FEATURES].values; lab=CLS2IDX[seg['label'].iloc[0]]
    for i in range(len(vals)-WINDOW):
        X.append(vals[i:i+WINDOW]); y.append(lab)
X=np.array(X,dtype=np.float32); y=np.array(y)
print(f"test windows (figure-8): {len(X)}")
for c in CLASSES:
    print(f"  {c}: {(y==CLS2IDX[c]).sum()}")

# ---- run the frozen model ----
preds=[]
with torch.no_grad():
    for i in range(0,len(X),256):
        xb=torch.tensor(X[i:i+256],dtype=torch.float32).to(DEVICE)
        p=model(xb).argmax(1).cpu().numpy()
        preds.extend(p)
preds=np.array(preds)

acc=(preds==y).mean()
print(f"\n{'='*55}")
print(f"  GENERALIZATION RESULT (figure-8, never trained on)")
print(f"{'='*55}")
print(f"  Accuracy on UNSEEN route: {acc:.1%}")
print(f"  (Training route accuracy was ~98%)")
print(f"{'='*55}")

cm=confusion_matrix(y,preds)
print("\nCONFUSION MATRIX (rows=true, cols=pred)")
print("            "+"  ".join(f"{c:>7}" for c in CLASSES))
for i,c in enumerate(CLASSES):
    print(f"  {c:>7}  "+"  ".join(f"{cm[i][j]:>7}" for j in range(4)))
print("\n"+classification_report(y,preds,target_names=CLASSES,digits=3,zero_division=0))
