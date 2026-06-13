"""
SKYWATCH — Robustness stress test
Perturbs EXISTING logged data to probe model weaknesses.
No new attack/spoofing code — operates on saved CSVs only.
"""
import torch, torch.nn as nn, numpy as np, pandas as pd, json

WINDOW=30; DEVICE='mps' if torch.backends.mps.is_available() else 'cpu'
FEATURES=['alt','relative_alt','vx','vy','vz','roll','pitch','yaw',
 'rollspeed','pitchspeed','yawspeed','xacc','yacc','zacc','xgyro','ygyro',
 'zgyro','press_abs','temperature','fix_type','satellites_visible']

class CNNLSTM(nn.Module):
    def __init__(s,n,c=2):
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

mean=np.load('model/scaler_mean.npy'); scale=np.load('model/scaler_scale.npy')
m=CNNLSTM(len(FEATURES)).to(DEVICE)
m.load_state_dict(torch.load('model/skywatch_best.pt',map_location=DEVICE)); m.eval()

def seqs(df,label_filter=None):
    df=df.copy(); df[FEATURES]=df[FEATURES].ffill().fillna(0)
    d=((df[FEATURES].values-mean)/scale)
    X=[d[i:i+WINDOW] for i in range(len(d)-WINDOW)]
    return np.array(X,dtype=np.float32)

def attack_recall(X):
    if len(X)==0: return 0.0
    t=torch.tensor(X,dtype=torch.float32).to(DEVICE)
    with torch.no_grad(): p=torch.softmax(m(t),1)[:,1].cpu().numpy()
    return float((p>0.5).mean())

atk=pd.read_csv('data/attack_flight.csv'); atk=atk[atk['label']=='gps_spoof']
base=seqs(atk)
print(f"Baseline attack recall: {attack_recall(base):.1%}\n")

# Robustness probes — does detection survive realistic sensor noise/dropout?
print("ROBUSTNESS PROBES (recall should stay high):")
for name,fn in [
  ("Gaussian sensor noise sigma=0.5", lambda X: X+np.random.normal(0,0.5,X.shape).astype(np.float32)),
  ("Gaussian sensor noise sigma=1.0", lambda X: X+np.random.normal(0,1.0,X.shape).astype(np.float32)),
  ("10% random feature dropout",      lambda X: X*(np.random.rand(*X.shape)>0.1)),
  ("Timestep jitter (shuffle 3)",     lambda X: X),  # placeholder
]:
    Xp=fn(base.copy()); r=attack_recall(Xp)
    print(f"  {name:<34} recall: {r:.1%}")

print("\nIf recall collapses under mild noise, the model is brittle and")
print("needs more diverse training data + augmentation. If it holds, it's robust.")
