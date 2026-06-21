"""
SKYWATCH - Multi-Route 4-Class Trainer (8 routes, 51 altitudes, randomized)
Trains on data/training_all_balanced.csv. Goal: a model that generalizes
across flight patterns AND altitudes.
"""
import torch, torch.nn as nn, numpy as np, pandas as pd, json
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report

WINDOW=30; BATCH=64; EPOCHS=40; LR=0.001
DEVICE='mps' if torch.backends.mps.is_available() else 'cpu'
print(f"device: {DEVICE}")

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
        s.lstm1=nn.LSTM(128,128,batch_first=True)
        s.lstm2=nn.LSTM(128,64,batch_first=True); s.drop2=nn.Dropout(0.3)
        s.fc1=nn.Linear(64,32); s.fc2=nn.Linear(32,c)
    def forward(s,x):
        x=x.permute(0,2,1); x=s.relu(s.conv1(x)); x=s.relu(s.conv2(x))
        x=s.pool(x); x=s.drop1(x); x=x.permute(0,2,1)
        x,_=s.lstm1(x); x,_=s.lstm2(x); x=x[:,-1,:]
        x=s.drop2(x); x=s.relu(s.fc1(x)); return s.fc2(x)

df=pd.read_csv('data/training_all_balanced.csv', low_memory=False)
for col in FEATURES: df[col]=pd.to_numeric(df[col], errors='coerce')
df[FEATURES]=df[FEATURES].ffill().fillna(0)

scaler=StandardScaler()
df[FEATURES]=scaler.fit_transform(df[FEATURES])

# windows within (route,label) segments so they never cross boundaries
X,y=[],[]
df['grp']=((df['label']!=df['label'].shift())|(df['route']!=df['route'].shift())).cumsum()
for _,seg in df.groupby('grp'):
    if len(seg)<WINDOW: continue
    vals=seg[FEATURES].values; lab=CLS2IDX[seg['label'].iloc[0]]
    for i in range(len(vals)-WINDOW):
        X.append(vals[i:i+WINDOW]); y.append(lab)
X=np.array(X,dtype=np.float32); y=np.array(y)
print(f"windows: {len(X)}")
for c in CLASSES: print(f"  {c}: {(y==CLS2IDX[c]).sum()}")

n=len(X); idx=np.arange(n); np.random.seed(42); np.random.shuffle(idx)
cut=int(0.8*n); tr,va=idx[:cut],idx[cut:]
Xtr,ytr=X[tr],y[tr]; Xva,yva=X[va],y[va]

counts=np.bincount(ytr,minlength=4); weights=counts.sum()/(4*counts+1e-6)
cw=torch.tensor(weights,dtype=torch.float32).to(DEVICE)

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
        opt.zero_grad(); loss=crit(model(xb),yb); loss.backward(); opt.step()
    model.eval(); correct=0; tot=0
    with torch.no_grad():
        for xb,yb in vaL:
            xb,yb=xb.to(DEVICE),yb.to(DEVICE)
            p=model(xb).argmax(1); correct+=(p==yb).sum().item(); tot+=len(yb)
    acc=correct/tot; sched.step(1-acc)
    print(f"epoch {ep+1:2d}/{EPOCHS}  val_acc={acc:.3f}")
    if acc>best:
        best=acc; torch.save(model.state_dict(),'model/skywatch_multiroute.pt')

print(f"\nbest val_acc: {best:.3f}")
model.load_state_dict(torch.load('model/skywatch_multiroute.pt'))
model.eval(); preds=[]; trues=[]
with torch.no_grad():
    for xb,yb in vaL:
        xb=xb.to(DEVICE); preds.extend(model(xb).argmax(1).cpu().numpy()); trues.extend(yb.numpy())
cm=confusion_matrix(trues,preds)
print("\nCONFUSION MATRIX (rows=true, cols=pred)")
print("            "+"  ".join(f"{c:>7}" for c in CLASSES))
for i,c in enumerate(CLASSES):
    print(f"  {c:>7}  "+"  ".join(f"{cm[i][j]:>7}" for j in range(4)))
print("\n"+classification_report(trues,preds,target_names=CLASSES,digits=3))

np.save('model/scaler_mean_mr.npy',scaler.mean_)
np.save('model/scaler_scale_mr.npy',scaler.scale_)
json.dump({'classes':CLASSES,'best_val_acc':best},open('model/results_multiroute.json','w'))
print("saved: skywatch_multiroute.pt + scalers")
