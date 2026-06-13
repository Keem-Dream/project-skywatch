#!/bin/bash
# SKYWATCH — Full startup script
# Usage: bash sim/skywatch_start.sh

echo "╔══════════════════════════════════════════════╗"
echo "║        SKYWATCH — SYSTEM STARTUP             ║"
echo "╚══════════════════════════════════════════════╝"

# Step 1 — Start OrbStack
echo "[1/4] Starting OrbStack..."
open -a OrbStack
sleep 15

# Step 2 — Kill any stuck ports and containers
echo "[2/4] Clearing ports and containers..."
docker rm -f sitl 2>/dev/null
sudo lsof -i udp:14550 -t 2>/dev/null | xargs kill -9 2>/dev/null
sudo lsof -i udp:14555 -t 2>/dev/null | xargs kill -9 2>/dev/null
sleep 3

# Step 3 — Launch SITL
echo "[3/4] Launching ArduPilot SITL..."
docker run -d \
  -p 14550:14550/udp \
  -p 14555:14555/udp \
  --name sitl \
  orthuk/ardupilot-sitl \
  ./Tools/autotest/sim_vehicle.py \
    -v ArduCopter \
    --frame quad \
    --out udp:host.docker.internal:14550 \
    --out udp:host.docker.internal:14555 \
    --custom-location=38.8117,-76.8644,15,0 \
    --speedup 1

# Step 4 — Wait for ArduPilot to be ready
echo "[4/4] Waiting for ArduPilot to initialize..."
sleep 20

# Set battery params
echo "[SKYWATCH] Setting unlimited battery..."
docker exec sitl bash -c "
mavproxy.py --master udp:127.0.0.1:14550 --cmd='param set BATT_CAPACITY 100000; param set BATT_LOW_VOLT 0; param set BATT_CRT_VOLT 0; param set BATT_FS_LOW_ACT 0; param set BATT_FS_CRT_ACT 0; param set SIM_BATT_VOLTAGE 12.6; exit'
" 2>/dev/null

echo ""
echo "╔══════════════════════════════════════════════╗"
echo "║  SKYWATCH — SITL READY                       ║"
echo "║  QGC  → port 14550                           ║"
echo "║  Python → port 14555                         ║"
echo "╚══════════════════════════════════════════════╝"
echo ""
echo "Now run: python3 sim/spawn_mission.py"
