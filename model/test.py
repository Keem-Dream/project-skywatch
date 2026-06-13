"""
SKYWATCH — Model Testing & Stress Evaluation
Tests the trained CNN-LSTM on existing data
No new data collection needed
"""
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix, 
                             roc_auc_score, roc_curve)
import matplotlib.pyplot as plt
import json, os

# ─── CONFIG ───────────────────────────────────────────────────────────────────
WINDOW_SIZE = 30
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'

FEATURES = [
    'alt','relative_alt','vx','vy','vz',
    'roll','pitch','yaw','rollspeed','pitchspeed','yawspeed',
    'xacc','yacc','zacc','xgyro','ygyro','zgyro',
    'press_abs','temperature','fix_type','satellites_visible'
]

print(f"""
╔══════════════════════════════════════════════╗
║   SKYWATCH — MODEL STRESS TEST               ║
║   Testing on existing data                   ║
╚══════════════════════════════════════════════╝
""")

# ─── MODEL ────────────────────────────────────────────────────────────────────
class CNNLSTM(nn.Module):
    def __init__(self, n_features, n_classes=2):
        super().__init__()
        self.conv1 = nn.Conv1d(n_features, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.relu  = nn.ReLU()
        self.pool  = nn.MaxPool1d(2)
        self.drop1 = nn.Dropout(0.3)
        self.lstm1 = nn.LSTM(128, 128, batch_first=True, dropout=0.3)
        self.lstm2 = nn.LSTM(128, 64,  batch_first=True)
        self.drop2 = nn.Dropout(0.3)
        self.fc1   = nn.Linear(64, 32)
        self.fc2   = nn.Linear(32, n_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = self.drop1(x)
        x = x.permute(0, 2, 1)
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        x = x[:, -1, :]
        x = self.drop2(x)
        x = self.relu(self.fc1(x))
        return self.fc2(x)

# ─── LOAD MODEL ───────────────────────────────────────────────────────────────
print("[1/5] Loading model...")
scaler_mean  = np.load('model/scaler_mean.npy')
scaler_scale = np.load('model/scaler_scale.npy')

n_features = len(FEATURES)
model = CNNLSTM(n_features).to(DEVICE)
model.load_state_dict(torch.load('model/skywatch_best.pt', map_location=DEVICE))
model.eval()
print(f"      Model loaded — {n_features} features on {DEVICE}")

# ─── LOAD DATA ────────────────────────────────────────────────────────────────
print("[2/5] Loading data...")
normal = pd.read_csv('data/normal_flight.csv')
normal['label'] = 'normal'
attack = pd.read_csv('data/attack_flight.csv')
attack = attack[attack['label'] != 'label']

print(f"      Normal rows : {len(normal)}")
print(f"      Attack rows : {len(attack)}")
print(f"      Attack labels: {attack['label'].value_counts().to_dict()}")

# ─── PREPROCESS ───────────────────────────────────────────────────────────────
print("[3/5] Preprocessing...")
df = pd.concat([normal, attack], ignore_index=True)
available = [f for f in FEATURES if f in df.columns]
df[available] = df[available].fillna(method='ffill').fillna(0)
df['label_binary'] = df['label'].apply(lambda x: 0 if x == 'normal' else 1)
df[available] = (df[available].values - scaler_mean) / scaler_scale

# Build sequences
X, y = [], []
data   = df[available].values
labels = df['label_binary'].values
for i in range(len(data) - WINDOW_SIZE):
    X.append(data[i:i+WINDOW_SIZE])
    y.append(labels[i+WINDOW_SIZE])

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int64)
print(f"      Sequences: {len(X)} | Normal: {(y==0).sum()} | Attack: {(y==1).sum()}")

# ─── TEST 1: OVERALL PERFORMANCE ──────────────────────────────────────────────
print("\n[4/5] Running tests...\n")

X_tensor = torch.tensor(X, dtype=torch.float32).to(DEVICE)
y_tensor  = torch.tensor(y).to(DEVICE)

with torch.no_grad():
    outputs = model(X_tensor)
    probs   = torch.softmax(outputs, dim=1)
    preds   = outputs.argmax(1).cpu().numpy()
    scores  = probs[:,1].cpu().numpy()

truth = y

print("="*55)
print("TEST 1 — OVERALL PERFORMANCE")
print("="*55)
print(classification_report(truth, preds,
      target_names=['normal','gps_spoof']))

cm = confusion_matrix(truth, preds)
print(f"Confusion Matrix:")
print(f"  True Normal  correctly detected : {cm[0][0]}")
print(f"  Normal  misclassified as attack : {cm[0][1]}")
print(f"  Attack  misclassified as normal : {cm[1][0]}")
print(f"  True Attack  correctly detected : {cm[1][1]}")

# ─── TEST 2: ATTACK ONLY PERFORMANCE ──────────────────────────────────────────
print("\n" + "="*55)
print("TEST 2 — ATTACK-ONLY PERFORMANCE")
print("="*55)
attack_mask = y == 1
attack_preds = preds[attack_mask]
attack_truth = y[attack_mask]
attack_scores = scores[attack_mask]

detected = (attack_preds == 1).sum()
missed   = (attack_preds == 0).sum()
total    = len(attack_preds)

print(f"Total attack sequences : {total}")
print(f"Detected               : {detected} ({detected/total:.1%})")
print(f"Missed                 : {missed}   ({missed/total:.1%})")
print(f"Avg detection confidence: {attack_scores[attack_preds==1].mean():.1%}" 
      if detected > 0 else "N/A")

# ─── TEST 3: PHASE BY PHASE ───────────────────────────────────────────────────
print("\n" + "="*55)
print("TEST 3 — PHASE BY PHASE BREAKDOWN")
print("="*55)

attack_df = pd.read_csv('data/attack_flight.csv')
attack_df = attack_df[attack_df['label'] != 'label']
available2 = [f for f in FEATURES if f in attack_df.columns]
attack_df[available2] = attack_df[available2].fillna(method='ffill').fillna(0)
attack_df[available2] = (attack_df[available2].values - scaler_mean) / scaler_scale

for phase in ['normal', 'normal_pre_attack', 'gps_spoof', 'post_attack']:
    phase_df = attack_df[attack_df['label'] == phase]
    if len(phase_df) < WINDOW_SIZE:
        print(f"  {phase:<20} : not enough data")
        continue

    phase_data = phase_df[available2].values
    seqs = []
    for i in range(len(phase_data) - WINDOW_SIZE):
        seqs.append(phase_data[i:i+WINDOW_SIZE])

    if not seqs:
        continue

    x_phase = torch.tensor(np.array(seqs, dtype=np.float32)).to(DEVICE)
    with torch.no_grad():
        out = model(x_phase)
        p   = torch.softmax(out, dim=1)
        attack_prob = p[:,1].cpu().numpy()

    expected = 'ATTACK' if phase == 'gps_spoof' else 'NORMAL'
    predicted = 'ATTACK' if attack_prob.mean() > 0.5 else 'NORMAL'
    correct = '✅' if expected == predicted else '❌'

    print(f"  {phase:<22} | Avg attack prob: {attack_prob.mean():.1%} "
          f"| Expected: {expected} | Got: {predicted} {correct}")

# ─── TEST 4: CONFIDENCE DISTRIBUTION ─────────────────────────────────────────
print("\n" + "="*55)
print("TEST 4 — CONFIDENCE DISTRIBUTION")
print("="*55)

normal_scores  = scores[y==0]
attack_scores2 = scores[y==1]

print(f"Normal flight confidence stats:")
print(f"  Mean attack prob : {normal_scores.mean():.1%}")
print(f"  Max attack prob  : {normal_scores.max():.1%}")
print(f"  >50% (false alarm): {(normal_scores>0.5).sum()} sequences")

print(f"\nAttack flight confidence stats:")
print(f"  Mean attack prob : {attack_scores2.mean():.1%}")
print(f"  Min attack prob  : {attack_scores2.min():.1%}")
print(f"  <50% (missed)    : {(attack_scores2<0.5).sum()} sequences")

# ─── TEST 5: DETECTION LATENCY ────────────────────────────────────────────────
print("\n" + "="*55)
print("TEST 5 — DETECTION LATENCY")
print("How many sequences into the attack before detection?")
print("="*55)

spoof_df = attack_df[attack_df['label'] == 'gps_spoof']
if len(spoof_df) >= WINDOW_SIZE:
    spoof_data = spoof_df[available2].values
    first_detection = None
    for i in range(len(spoof_data) - WINDOW_SIZE):
        seq = spoof_data[i:i+WINDOW_SIZE]
        x_seq = torch.tensor(
            np.array([seq], dtype=np.float32)).to(DEVICE)
        with torch.no_grad():
            out = model(x_seq)
            p = torch.softmax(out, dim=1)[0][1].item()
        if p > 0.7 and first_detection is None:
            first_detection = i
            print(f"  First detection at sequence {i} "
                  f"({i*0.5:.1f} seconds into attack)")
            print(f"  Confidence: {p:.1%}")
            break

    if first_detection is None:
        print("  ❌ Attack not detected in spoof phase")
else:
    print("  Not enough spoof data for latency test")

# ─── SAVE RESULTS ─────────────────────────────────────────────────────────────
print("\n[5/5] Saving results...")
results = {
    'overall_accuracy': float((preds==truth).mean()),
    'attack_recall': float(detected/total) if total > 0 else 0,
    'false_alarm_rate': float(cm[0][1]/cm[0].sum()),
    'detection_latency_seq': first_detection if first_detection else -1,
    'detection_latency_sec': first_detection*0.5 if first_detection else -1
}
with open('model/test_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"""
╔══════════════════════════════════════════════╗
║  SKYWATCH — TEST COMPLETE                    ║
║  Overall accuracy : {results['overall_accuracy']:.1%}
║  Attack recall    : {results['attack_recall']:.1%}
║  False alarm rate : {results['false_alarm_rate']:.1%}
║  Detection latency: {results['detection_latency_sec']:.1f}s
╚══════════════════════════════════════════════╝
""")
