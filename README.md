# SkyWatch — Drone GPS Attack Detection via Deep Learning

A defensive cybersecurity + deep learning project that simulates a drone,
subjects it to GPS-based attacks and sensor faults in a flight simulator, and
trains a neural network to detect and classify those threats from telemetry.

## What it does

Flies a simulated drone (ArduPilot SITL), injects threats in real time, logs
telemetry, and trains a 1D-CNN + LSTM to classify each moment as:
normal, spoof (false GPS), jam (GPS dropped), or fault (sensor garbage).

The model never sees lat/lon — detection comes from physical sensors only.

## Tech stack

- ArduPilot SITL (ArduCopter 4.4.4) in Docker
- pymavlink / MAVLink
- QGroundControl
- PyTorch (Apple MPS / M1)
- SHAP, pandas, scikit-learn, matplotlib

## Results

Trained route (rectangle): 98.0% accuracy across 4 classes.
The only confusion is spoof vs jam (both GPS attacks, similar signature).

SHAP showed fault keys on GPS-quality features; spoof and jam share sensors
(explaining their confusion); attacks lean on attitude-rate sensors.

Generalization test (figure-8, never trained on):
- Rectangle (trained): 98.0%
- Figure-8 (unseen):    36.5%

Finding: the model did NOT generalize to a new path. Fault held at 100%
(GPS-quality features are path-independent), but spoof and jam collapsed —
the model entangled them with the training route's motion. Being fixed with
multi-route training.

## Progress

- [x] Environment (SITL, MAVLink, PyTorch)
- [x] Hardened multi-class data collector
- [x] ~33k balanced rows, 4 classes
- [x] 4-class CNN-LSTM (98% on training route)
- [x] SHAP explainability
- [x] Generalization test (found route-overfitting)
- [ ] Multi-route training (in progress)
- [ ] Automated defensive response
- [ ] Robustness evaluation

## Real-world relevance

GPS spoofing and jamming are active threats in modern drone warfare (RQ-170
2011; ongoing use in Ukraine). SkyWatch detects attacks from sensor anomalies
rather than trusting GPS — the multi-sensor direction of real counter-UAS work.

## Scope

Defensive only — detection, classification, and response. Does not build
attack or evasion tooling.

## Status

Active / in progress.

## Results

Trained route (rectangle): 98.0% accuracy across 4 classes.
The only confusion is spoof vs jam (both GPS attacks, similar signature).

SHAP showed fault keys on GPS-quality features; spoof and jam share sensors
(explaining their confusion); attacks lean on attitude-rate sensors.

Generalization test (figure-8, never trained on):
- Rectangle (trained): 98.0%
- Figure-8 (unseen):    36.5%

Finding: the model did NOT generalize to a new path. Fault held at 100%
(GPS-quality features are path-independent), but spoof and jam collapsed —
the model entangled them with the training route's motion. Being fixed with
multi-route training.

## Progress

- [x] Environment (SITL, MAVLink, PyTorch)
- [x] Hardened multi-class data collector
- [x] ~33k balanced rows, 4 classes
- [x] 4-class CNN-LSTM (98% on training route)
- [x] SHAP explainability
- [x] Generalization test (found route-overfitting)
- [ ] Multi-route training (in progress)
- [ ] Automated defensive response
- [ ] Robustness evaluation

## Real-world relevance

GPS spoofing and jamming are active threats in modern drone warfare (RQ-170
2011; ongoing use in Ukraine). SkyWatch detects attacks from sensor anomalies
rather than trusting GPS — the multi-sensor direction of real counter-UAS work.

## Scope

Defensive only — detection, classification, and response. Does not build
attack or evasion tooling.

## Status

Active / in progress.
