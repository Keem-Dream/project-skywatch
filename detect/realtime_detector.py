"""
SKYWATCH — Real Time Detector (CSV Watcher)
No MAVLink connection — no port conflicts
Watches live_telemetry.csv as it gets written
"""
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import time, collections, os
from datetime import datetime

WATCH_FILE      = 'data/live_telemetry.csv'
WINDOW_SIZE     = 30
ALERT_THRESHOLD = 0.7
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'

FEATURES = [
    'alt','relative_alt','vx','vy','vz',
    'roll','pitch','yaw','rollspeed','pitchspeed','yawspeed',
    'xacc','yacc','zacc','xgyro','ygyro','zgyro',
    'press_abs','temperature','fix_type','satellites_visible'
]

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

print(f"""
╔══════════════════════════════════════════════╗
║   SKYWATCH — REAL TIME DETECTOR              ║
║   CSV Watcher — No port needed               ║
║   Watching: live_telemetry.csv               ║
╚══════════════════════════════════════════════╝
""")

print("[DETECTOR] Loading model...")
scaler_mean  = np.load('model/scaler_mean.npy')
scaler_scale = np.load('model/scaler_scale.npy')
n_features   = len(FEATURES)
model = CNNLSTM(n_features).to(DEVICE)
model.load_state_dict(torch.load('model/skywatch_best.pt', map_location=DEVICE))
model.eval()
print(f"[DETECTOR] Model loaded — {n_features} features on {DEVICE}")
print(f"[DETECTOR] Waiting for {WATCH_FILE}...\n")

def predict(window):
    x = np.array(window, dtype=np.float32)
    x = (x - scaler_mean) / scaler_scale
    x = torch.tensor(x, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out   = model(x)
        probs = torch.softmax(out, dim=1)[0]
        return probs[1].item(), probs[0].item()

buffer         = collections.deque(maxlen=WINDOW_SIZE)
last_row_count = 0
alert_active   = False
attack_count   = 0
normal_count   = 0
detection_log  = []

try:
    while True:
        if not os.path.exists(WATCH_FILE):
            print(f"[DETECTOR] Waiting for telemetry file...", end='\r')
            time.sleep(0.5)
            continue

        df = pd.read_csv(WATCH_FILE)
        available = [f for f in FEATURES if f in df.columns]
        df[available] = df[available].ffill().fillna(0)

        if len(df) <= last_row_count:
            time.sleep(0.3)
            continue

        new_rows = df.iloc[last_row_count:]
        last_row_count = len(df)

        for _, row in new_rows.iterrows():
            rel_alt = float(row.get("relative_alt", 0) or 0)
            if rel_alt < 5.0:
                continue
            features = [float(row.get(f, 0) or 0) for f in available]
            buffer.append(features)

            if len(buffer) < WINDOW_SIZE:
                print(f"[DETECTOR] Buffering {len(buffer)}/{WINDOW_SIZE}...", end='\r')
                continue

            attack_prob, normal_prob = predict(list(buffer))
            timestamp = datetime.utcnow().strftime('%H:%M:%S')

            if attack_prob >= ALERT_THRESHOLD:
                attack_count += 1
                normal_count  = 0
                if not alert_active:
                    alert_active = True
                    print(f"\n{'='*50}")
                    print(f"⚠  SKYWATCH ALERT — GPS SPOOF DETECTED!")
                    print(f"⚠  Time      : {timestamp}")
                    print(f"⚠  Confidence: {attack_prob:.1%}")
                    print(f"{'='*50}\n")
                    detection_log.append({'time': timestamp, 'confidence': attack_prob})
                else:
                    print(f"[DETECTOR] ⚠ ATTACK ONGOING | "
                          f"Confidence: {attack_prob:.1%} | "
                          f"Consecutive: {attack_count}", end='\r')
            else:
                normal_count += 1
                attack_count  = 0
                if alert_active and normal_count >= 5:
                    alert_active = False
                    print(f"\n[DETECTOR] ✅ ATTACK CLEARED — Normal flight resumed\n")
                elif not alert_active:
                    print(f"[DETECTOR] ✅ Normal | "
                          f"Attack: {attack_prob:.1%} | "
                          f"Normal: {normal_prob:.1%}", end='\r')

        time.sleep(0.3)

except KeyboardInterrupt:
    print(f"\n\n[DETECTOR] Shutting down...")
    print(f"""
╔══════════════════════════════════════════════╗
║  SKYWATCH DETECTOR — SESSION SUMMARY         ║
║  Alerts fired: {len(detection_log)}
╚══════════════════════════════════════════════╝
    """)
    for entry in detection_log:
        print(f"  ⚠ {entry['time']} — {entry['confidence']:.1%} confidence")
# Already handled above
