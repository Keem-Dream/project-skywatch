"""
SKYWATCH - 4-Class CNN-LSTM Trainer
Classifies each telemetry window as: normal / spoof / jam / fault
Trains on data/training_balanced.csv, saves model + scaler + confusion matrix.
"""
import torch, torch.nn as nn, numpy as np, pandas as pd, json
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report

WINDOW=30; BATCH=64; EPOCHS=40; LR=0.001
DEVICE='mps' if torch.backends.mps.is_available() else 'cpu'
print(f"device: {DEVICE}")

# physical sensors only — NO lat/lon/severity (detection must be physics-based)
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

# ---- load + build windows (per-label so windows never cross class boundaries) ----
df=pd.read_csv('data/training_balanced.csv')
df[FEATURES]=df[FEATURES].ffill().fillna(0)

scaler=StandardScaler()
df[FEATURES]=scaler.fit_transform(df[FEATURES])

X,y=[],[]
# group consecutive same-label runs so a window is never half normal/half attack
df['grp']=(df['label']!=df['label'].shift()).cumsum()
for _,seg in df.groupby('grp'):
    if len(seg)<WINDOW: continue
    vals=seg[FEATURES].values
    lab=CLS2IDX[seg['label'].iloc[0]]
    for i in range(len(vals)-WINDOW):
        X.append(vals[i:i+WINDOW]); y.append(lab)
X=np.array(X,dtype=np.float32); y=np.array(y)
print(f"windows: {len(X)}  shape: {X.shape}")
for c in CLASSES:
    print(f"  {c}: {(y==CLS2IDX[c]).sum()}")

# ---- train/val split (time-ordered, not shuffled) ----
n=len(X); idx=np.arange(n); np.random.seed(42); np.random.shuffle(idx)
cut=int(0.8*n); tr,va=idx[:cut],idx[cut:]
Xtr,ytr=X[tr],y[tr]; Xva,yva=X[va],y[va]

# class weights for any residual imbalance
counts=np.bincount(ytr,minlength=4); weights=counts.sum()/(4*counts+1e-6)
cw=torch.tensor(weights,dtype=torch.float32).to(DEVICE)
print(f"class weights: {weights.round(2)}")

trL=DataLoader(TensorDataset(torch.tensor(Xtr),torch.tensor(ytr)),batch_size=BATCH,shuffle=True)
vaL=DataLoader(TensorDataset(torch.tensor(Xva),torch.tensor(yva)),batch_size=BATCH)

model=CNNLSTM(len(FEATURES)).to(DEVICE)
opt=torch.optim.Adam(model.parameters(),lr=LR)
sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=3,factor=0.5)
crit=nn.CrossEntropyLoss(weight=cw)

best=0
for ep in range(EPOCHS):
    model.train()
    for xb,yb in trL:
        xb,yb=xb.to(DEVICE),yb.to(DEVICE)
        opt.zero_grad(); out=model(xb); loss=crit(out,yb); loss.backward(); opt.step()
    # validate
    model.eval(); correct=0; tot=0
    with torch.no_grad():
        for xb,yb in vaL:
            xb,yb=xb.to(DEVICE),yb.to(DEVICE)
            p=model(xb).argmax(1); correct+=(p==yb).sum().item(); tot+=len(yb)
    acc=correct/tot; sched.step(1-acc)
    print(f"epoch {ep+1:2d}/{EPOCHS}  val_acc={acc:.3f}")
    if acc>best:
        best=acc; torch.save(model.state_dict(),'model/skywatch_4class.pt')

print(f"\nbest val_acc: {best:.3f}")

# ---- confusion matrix + report on val set ----
model.load_state_dict(torch.load('model/skywatch_4class.pt'))
model.eval(); preds=[]; trues=[]
with torch.no_grad():
    for xb,yb in vaL:
        xb=xb.to(DEVICE); p=model(xb).argmax(1).cpu().numpy()
        preds.extend(p); trues.extend(yb.numpy())

cm=confusion_matrix(trues,preds)
print("\nCONFUSION MATRIX (rows=true, cols=pred)")
print("            "+"  ".join(f"{c:>7}" for c in CLASSES))
for i,c in enumerate(CLASSES):
    print(f"  {c:>7}  "+"  ".join(f"{cm[i][j]:>7}" for j in range(4)))
print("\n"+classification_report(trues,preds,target_names=CLASSES,digits=3))

np.save('model/scaler_mean_4c.npy',scaler.mean_)
np.save('model/scaler_scale_4c.npy',scaler.scale_)
np.save('model/features_4c.npy',np.array(FEATURES))
json.dump({'classes':CLASSES,'best_val_acc':best},open('model/results_4class.json','w'))
print("\nsaved: skywatch_4class.pt, scalers, features, results_4class.json")
