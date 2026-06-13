"""
SKYWATCH — spawn_mission.py
===========================
Phase 2: Autonomous patrol mission over Andrews AFB
- Arms the drone
- Takes off to 50m
- Flies a 4-waypoint patrol route
- Logs all telemetry to data/normal_flight.csv
- Watch it move live in QGroundControl

Usage:
    cd ~/CIA/project_SkyWatch
    source venv/bin/activate
    python3 sim/spawn_mission.py
"""

import subprocess, socket
from pymavlink import mavutil
import time
import csv
import os
import math
from datetime import datetime

# ─── CONFIG ───────────────────────────────────────────────────────────────────

CONNECTION  = 'udp:127.0.0.1:14551'
ALTITUDE    = 50
SPEED       = 10
LOG_FILE    = 'data/normal_flight.csv'
LOG_LABEL   = 'normal'

WAYPOINTS = [
    (38.8200, -76.8700),
    (38.8200, -76.8500),
    (38.8050, -76.8500),
    (38.8050, -76.8700),
]

# ─── HELPERS ──────────────────────────────────────────────────────────────────

def connect(connection_string):
    print(f"\n[SKYWATCH] Connecting to {connection_string}...")
    drone = mavutil.mavlink_connection(connection_string)
    drone.wait_heartbeat()
    print(f"[SKYWATCH] Heartbeat — System {drone.target_system}")
    return drone

def set_mode(drone, mode_name):
    mode_id = drone.mode_mapping()[mode_name]
    drone.mav.set_mode_send(
        drone.target_system,
        mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
        mode_id)
    print(f"[SKYWATCH] Mode -> {mode_name}")
    time.sleep(1)

def arm(drone):
    print("[SKYWATCH] Arming motors...")
    drone.mav.command_long_send(
        drone.target_system, drone.target_component,
        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
        0, 1, 0, 0, 0, 0, 0, 0)
    for _ in range(30):
        msg = drone.recv_match(type='HEARTBEAT', blocking=True, timeout=1)
        if msg and msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED:
            print("[SKYWATCH] Armed")
            return True
        time.sleep(0.5)
    print("[SKYWATCH] Arm failed")
    return False

def takeoff(drone, altitude):
    print(f"[SKYWATCH] Taking off to {altitude}m...")
    drone.mav.command_long_send(
        drone.target_system, drone.target_component,
        mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
        0, 0, 0, 0, 0, 0, 0, altitude)
    while True:
        msg = drone.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=2)
        if msg:
            current_alt = msg.relative_alt / 1000.0
            print(f"[SKYWATCH] Altitude: {current_alt:.1f}m", end='\r')
            if current_alt >= altitude * 0.90:
                print(f"\n[SKYWATCH] Reached {current_alt:.1f}m")
                break
        time.sleep(0.5)

def fly_to(drone, lat, lon, alt):
    drone.mav.send(mavutil.mavlink.MAVLink_set_position_target_global_int_message(
        0,
        drone.target_system, drone.target_component,
        mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
        0b0000111111111000,
        int(lat * 1e7), int(lon * 1e7), alt,
        0, 0, 0,
        0, 0, 0,
        0, 0))

def distance_to(drone, target_lat, target_lon):
    msg = drone.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=2)
    if not msg:
        return 999
    curr_lat = msg.lat / 1e7
    curr_lon = msg.lon / 1e7
    R = 6371000
    phi1, phi2 = math.radians(curr_lat), math.radians(target_lat)
    dphi = math.radians(target_lat - curr_lat)
    dlam = math.radians(target_lon - curr_lon)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlam/2)**2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

def get_telemetry(drone):
    data = {
        'timestamp': datetime.utcnow().isoformat(),
        'label': LOG_LABEL,
        'lat': None, 'lon': None, 'alt': None, 'relative_alt': None,
        'vx': None, 'vy': None, 'vz': None,
        'roll': None, 'pitch': None, 'yaw': None,
        'rollspeed': None, 'pitchspeed': None, 'yawspeed': None,
        'xacc': None, 'yacc': None, 'zacc': None,
        'xgyro': None, 'ygyro': None, 'zgyro': None,
        'press_abs': None, 'press_diff': None, 'temperature': None,
        'fix_type': None, 'satellites_visible': None,
        'eph': None, 'epv': None,
        'battery_voltage': None, 'flight_mode': None,
    }
    for msg_type in ['GLOBAL_POSITION_INT','ATTITUDE','RAW_IMU',
                     'SCALED_PRESSURE','GPS_RAW_INT','SYS_STATUS','HEARTBEAT']:
        msg = drone.recv_match(type=msg_type, blocking=True, timeout=0.3)
        if not msg:
            continue
        if msg_type == 'GLOBAL_POSITION_INT':
            data['lat']          = msg.lat / 1e7
            data['lon']          = msg.lon / 1e7
            data['alt']          = msg.alt / 1000.0
            data['relative_alt'] = msg.relative_alt / 1000.0
            data['vx']           = msg.vx / 100.0
            data['vy']           = msg.vy / 100.0
            data['vz']           = msg.vz / 100.0
        elif msg_type == 'ATTITUDE':
            data['roll']       = round(math.degrees(msg.roll), 3)
            data['pitch']      = round(math.degrees(msg.pitch), 3)
            data['yaw']        = round(math.degrees(msg.yaw), 3)
            data['rollspeed']  = round(msg.rollspeed, 4)
            data['pitchspeed'] = round(msg.pitchspeed, 4)
            data['yawspeed']   = round(msg.yawspeed, 4)
        elif msg_type == 'RAW_IMU':
            data['xacc']  = msg.xacc
            data['yacc']  = msg.yacc
            data['zacc']  = msg.zacc
            data['xgyro'] = msg.xgyro
            data['ygyro'] = msg.ygyro
            data['zgyro'] = msg.zgyro
        elif msg_type == 'SCALED_PRESSURE':
            data['press_abs']   = msg.press_abs
            data['press_diff']  = msg.press_diff
            data['temperature'] = msg.temperature / 100.0
        elif msg_type == 'GPS_RAW_INT':
            data['fix_type']           = msg.fix_type
            data['satellites_visible'] = msg.satellites_visible
            data['eph']                = msg.eph
            data['epv']                = msg.epv
        elif msg_type == 'SYS_STATUS':
            data['battery_voltage'] = msg.voltage_battery / 1000.0
        elif msg_type == 'HEARTBEAT':
            data['flight_mode'] = msg.custom_mode
    return data

def setup_csv(filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    headers = [
        'timestamp','label',
        'lat','lon','alt','relative_alt',
        'vx','vy','vz',
        'roll','pitch','yaw',
        'rollspeed','pitchspeed','yawspeed',
        'xacc','yacc','zacc',
        'xgyro','ygyro','zgyro',
        'press_abs','press_diff','temperature',
        'fix_type','satellites_visible','eph','epv',
        'battery_voltage','flight_mode',
    ]
    f = open(filepath, 'a', newline='')
    writer = csv.DictWriter(f, fieldnames=headers)
    if os.path.getsize(filepath) == 0: writer.writeheader()
    return f, writer, headers

# ─── MAIN MISSION ─────────────────────────────────────────────────────────────

def run_mission():
    print("""
╔══════════════════════════════════════════════╗
║        SKYWATCH — PATROL MISSION             ║
║        Andrews AFB · Phase 2                 ║
╚══════════════════════════════════════════════╝
    """)
    drone = connect(CONNECTION)
    f, writer, headers = setup_csv(LOG_FILE)
    row_count = 0
    print(f"[SKYWATCH] Logging telemetry -> {LOG_FILE}")
    try:
        set_mode(drone, 'GUIDED')
        time.sleep(1)
        if not arm(drone):
            return
        time.sleep(2)
        takeoff(drone, ALTITUDE)
        time.sleep(3)
        for i, (wp_lat, wp_lon) in enumerate(WAYPOINTS):
            print(f"\n[SKYWATCH] -- Waypoint {i+1}/{len(WAYPOINTS)} --")
            print(f"[SKYWATCH] Flying to ({wp_lat}, {wp_lon})")
            fly_to(drone, wp_lat, wp_lon, ALTITUDE)
            while True:
                dist = distance_to(drone, wp_lat, wp_lon)
                print(f"[SKYWATCH] WP{i+1} Distance: {dist:.0f}m | Rows: {row_count}", end='\r')
                row = get_telemetry(drone)
                writer.writerow(row)
                f.flush()
                row_count += 1
                if dist < 5:
                    print(f"\n[SKYWATCH] Waypoint {i+1} reached")
                    time.sleep(2)
                    break
                time.sleep(0.5)
        print(f"\n[SKYWATCH] Mission complete — Returning to launch")
        set_mode(drone, 'RTL')
        for _ in range(60):
            row = get_telemetry(drone)
            writer.writerow(row)
            f.flush()
            row_count += 1
            alt_msg = drone.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=1)
            if alt_msg:
                alt = alt_msg.relative_alt / 1000.0
                print(f"[SKYWATCH] Returning — Alt: {alt:.1f}m | Rows: {row_count}", end='\r')
                if alt < 1.0:
                    break
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n\n[SKYWATCH] Interrupted — RTL")
        set_mode(drone, 'RTL')
    finally:
        f.close()
        print(f"""
╔══════════════════════════════════════════════╗
║  SKYWATCH — MISSION COMPLETE                 ║
║  Rows logged : {row_count}
║  Saved to    : {LOG_FILE}
╚══════════════════════════════════════════════╝
        """)

if __name__ == '__main__':
    run_mission()

# Port cleanup utility
import socket
def free_port(port):
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(('', port))
        s.close()
    except:
        pass
