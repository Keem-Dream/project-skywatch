"""
SKYWATCH — Phase 4: CNN-LSTM Training
Hybrid 1D CNN-LSTM model to detect GPS spoofing attacks
Trains on PyTorch MPS (M1 GPU)
"""
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import os, json
from datetime import datetime

# ─── CONFIG ───────────────────────────────────────────────────────────────────
WINDOW_SIZE  = 30       # 30 timesteps per sequence
BATCH_SIZE   = 64
EPOCHS       = 50
LR           = 0.001
DEVICE       = 'mps' if torch.backends.mps.is_available() else 'cpu'

FEATURES = ['alt','relative_alt','vx','vy','vz',
            'roll','pitch','yaw','rollspeed','pitchspeed','yawspeed',
            'xacc','yacc','zacc','xgyro','ygyro','zgyro',
            'press_abs','temperature','fix_type','satellites_visible']

print(f"""
╔══════════════════════════════════════════════╗
║   SKYWATCH — CNN-LSTM TRAINING               ║
║   Device: {DEVICE:<34}║
║   Window: {WINDOW_SIZE} timesteps                         ║
╚══════════════════════════════════════════════╝
""")

# ─── LOAD DATA ────────────────────────────────────────────────────────────────
print("[1/6] Loading data...")

normal = pd.read_csv('data/normal_flight.csv')
normal['label'] = 'normal'

attack = pd.read_csv('data/attack_flight.csv')
attack = attack[attack['label'] != 'label']  # remove header row if duplicated

df = pd.concat([normal, attack], ignore_index=True)
print(f"      Total rows: {len(df)}")
print(f"      Labels: {df['label'].value_counts().to_dict()}")

# ─── PREPROCESS ───────────────────────────────────────────────────────────────
print("[2/6] Preprocessing...")

# Keep only available features
available = [f for f in FEATURES if f in df.columns]
print(f"      Using {len(available)} features")

# Fill missing values
df[available] = df[available].fillna(method='ffill').fillna(0)

# Encode labels
le = LabelEncoder()
# Map to binary — normal vs attack
df['label_binary'] = df['label'].apply(
    lambda x: 0 if x == 'normal' else 1)

print(f"      Normal: {(df['label_binary']==0).sum()} | Attack: {(df['label_binary']==1).sum()}")

# Normalize features
scaler = StandardScaler()
df[available] = scaler.fit_transform(df[available])

# Save scaler for inference
os.makedirs('model', exist_ok=True)
np.save('model/scaler_mean.npy', scaler.mean_)
np.save('model/scaler_scale.npy', scaler.scale_)
np.save('model/features.npy', np.array(available))
print("      Scaler saved")

# ─── CREATE SEQUENCES ─────────────────────────────────────────────────────────
print("[3/6] Creating sequences...")

X, y = [], []
data = df[available].values
labels = df['label_binary'].values

for i in range(len(data) - WINDOW_SIZE):
    X.append(data[i:i+WINDOW_SIZE])
    y.append(labels[i+WINDOW_SIZE])

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int64)

print(f"      Sequences: {len(X)} | Shape: {X.shape}")
print(f"      Normal: {(y==0).sum()} | Attack: {(y==1).sum()}")

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"      Train: {len(X_train)} | Test: {len(X_test)}")

# ─── MODEL ────────────────────────────────────────────────────────────────────
print("[4/6] Building CNN-LSTM model...")

class CNNLSTM(nn.Module):
    def __init__(self, n_features, n_classes=2):
        super().__init__()
        # 1D CNN layers — extract local patterns
        self.conv1 = nn.Conv1d(n_features, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.relu  = nn.ReLU()
        self.pool  = nn.MaxPool1d(2)
        self.drop1 = nn.Dropout(0.3)

        # LSTM layers — extract temporal patterns
        self.lstm1 = nn.LSTM(128, 128, batch_first=True, dropout=0.3)
        self.lstm2 = nn.LSTM(128, 64,  batch_first=True)
        self.drop2 = nn.Dropout(0.3)

        # Classifier
        self.fc1 = nn.Linear(64, 32)
        self.fc2 = nn.Linear(32, n_classes)

    def forward(self, x):
        # x shape: (batch, seq, features)
        x = x.permute(0, 2, 1)           # → (batch, features, seq)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = self.drop1(x)
        x = x.permute(0, 2, 1)           # → (batch, seq, features)
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        x = x[:, -1, :]                  # last timestep
        x = self.drop2(x)
        x = self.relu(self.fc1(x))
        return self.fc2(x)

n_features = X.shape[2]
model = CNNLSTM(n_features).to(DEVICE)
print(f"      Parameters: {sum(p.numel() for p in model.parameters()):,}")

# ─── TRAIN ────────────────────────────────────────────────────────────────────
print("[5/6] Training...")

# Class weights for imbalanced data
n_normal = (y_train==0).sum()
n_attack = (y_train==1).sum()
weights = torch.tensor([1.0, n_normal/n_attack], dtype=torch.float32).to(DEVICE)

criterion = nn.CrossEntropyLoss(weight=weights)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5)

# DataLoaders
X_tr = torch.tensor(X_train).to(DEVICE)
y_tr = torch.tensor(y_train).to(DEVICE)
X_te = torch.tensor(X_test).to(DEVICE)
y_te = torch.tensor(y_test).to(DEVICE)

train_ds = torch.utils.data.TensorDataset(X_tr, y_tr)
train_dl = torch.utils.data.DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

best_acc = 0
history  = []

for epoch in range(EPOCHS):
    # Train
    model.train()
    train_loss, correct, total = 0, 0, 0
    for xb, yb in train_dl:
        optimizer.zero_grad()
        out  = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        correct    += (out.argmax(1) == yb).sum().item()
        total      += len(yb)

    train_acc = correct / total

    # Validate
    model.eval()
    with torch.no_grad():
        val_out  = model(X_te)
        val_loss = criterion(val_out, y_te).item()
        val_acc  = (val_out.argmax(1) == y_te).float().mean().item()

    scheduler.step(val_loss)
    history.append({'epoch':epoch+1,'train_loss':train_loss/len(train_dl),
                   'train_acc':train_acc,'val_loss':val_loss,'val_acc':val_acc})

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), 'model/skywatch_best.pt')

    if (epoch+1) % 5 == 0:
        print(f"      Epoch {epoch+1:3d}/{EPOCHS} | "
              f"Loss: {train_loss/len(train_dl):.4f} | "
              f"Train: {train_acc:.3f} | "
              f"Val: {val_acc:.3f} | "
              f"Best: {best_acc:.3f}")

# ─── EVALUATE ─────────────────────────────────────────────────────────────────
print("\n[6/6] Evaluating best model...")

model.load_state_dict(torch.load('model/skywatch_best.pt'))
model.eval()
with torch.no_grad():
    preds = model(X_te).argmax(1).cpu().numpy()
    truth = y_te.cpu().numpy()

print("\n" + "="*50)
print("CLASSIFICATION REPORT:")
print(classification_report(truth, preds,
      target_names=['normal', 'gps_spoof']))

print("CONFUSION MATRIX:")
cm = confusion_matrix(truth, preds)
print(f"  True Normal  correctly detected: {cm[0][0]}")
print(f"  Normal  misclassified as attack: {cm[0][1]}")
print(f"  Attack  misclassified as normal: {cm[1][0]}")
print(f"  True Attack  correctly detected: {cm[1][1]}")

# Save results
results = {
    'best_val_acc': best_acc,
    'n_features': n_features,
    'window_size': WINDOW_SIZE,
    'device': DEVICE,
    'trained_at': datetime.utcnow().isoformat(),
    'confusion_matrix': cm.tolist()
}
with open('model/results.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"""
╔══════════════════════════════════════════════╗
║  SKYWATCH — TRAINING COMPLETE                ║
║  Best accuracy : {best_acc:.1%}                      
║  Model saved   : model/skywatch_best.pt      ║
║  Results saved : model/results.json          ║
╚══════════════════════════════════════════════╝
""")
