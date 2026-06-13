#!/bin/bash
echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║          SKYWATCH — CYBER DEFENSE SYSTEM                 ║"
echo "║          Initializing Mission Control...                  ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

# Step 1 - Kill everything clean
echo "[SKYWATCH] Terminating existing processes..."
pkill -9 -f gps_spoof 2>/dev/null
pkill -9 -f collect_data 2>/dev/null
pkill -9 -f spawn_mission 2>/dev/null
pkill -9 -f mavproxy 2>/dev/null
docker rm -f sitl 2>/dev/null
sleep 2

# Step 2 - Clear ports
echo "[SKYWATCH] Clearing communication channels..."
sudo lsof -ti udp:14550 | xargs kill -9 2>/dev/null
sudo lsof -ti udp:14555 | xargs kill -9 2>/dev/null
sleep 3

# Step 3 - Open QGC first so it grabs 14550
echo "[SKYWATCH] Launching Ground Control Station..."
open -a QGroundControl
sleep 8

# Step 4 - Launch SITL
echo "[SKYWATCH] Launching ArduPilot SITL — Andrews AFB..."
docker run -d --rm \
  -p 14550:14550/udp \
  --name sitl \
  orthuk/ardupilot-sitl \
  ./Tools/autotest/sim_vehicle.py \
    -v ArduCopter --frame quad \
    --out udp:host.docker.internal:14550 \
    --out udp:host.docker.internal:14555 \
    --custom-location=38.8117,-76.8644,15,0 --speedup 1

echo "[SKYWATCH] Waiting for ArduPilot to initialize..."
sleep 20

# Step 5 - Set unlimited battery via MAVProxy
echo "[SKYWATCH] Configuring UAV parameters..."
docker exec sitl bash -c "
mavproxy.py --master=udp:127.0.0.1:14550 --cmd='
param set BATT_CAPACITY 100000;
param set BATT_LOW_VOLT 0;
param set BATT_CRT_VOLT 0;
param set BATT_FS_LOW_ACT 0;
param set BATT_FS_CRT_ACT 0;
param set SIM_BATT_VOLTAGE 12.6;
exit' 2>/dev/null" &
sleep 5

echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║  SKYWATCH — ALL SYSTEMS OPERATIONAL                      ║"
echo "║                                                           ║"
echo "║  QGC          → port 14550 (satellite map)               ║"
echo "║  Python        → port 14555 (MAVLink control)            ║"
echo "║  Andrews AFB  → 38.8117°N 76.8644°W                     ║"
echo "║                                                           ║"
echo "║  COMMANDS:                                                ║"
echo "║  Collect data → python3 sim/collect_data.py              ║"
echo "║  GPS Attack   → python3 attacks/gps_spoof.py             ║"
echo "║  HUD          → python3 dashboard/hud.py                 ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""
echo "[SKYWATCH] Ready for mission. Awaiting operator commands..."
