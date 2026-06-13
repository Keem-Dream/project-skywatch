from pymavlink import mavutil
import time, math, csv, os
from datetime import datetime
import random

CONNECTION = 'udpin:0.0.0.0:14555'
ALTITUDE = 50
LOG_FILE = 'data/mixed_telemetry.csv'

WAYPOINTS = [
    (38.8200, -76.8700),
    (38.8200, -76.8500),
    (38.8050, -76.8500),
    (38.8050, -76.8700),
]

HEADERS = ['timestamp','label','lat','lon','alt','relative_alt',
           'vx','vy','vz','roll','pitch','yaw','rollspeed','pitchspeed','yawspeed',
           'xacc','yacc','zacc','xgyro','ygyro','zgyro',
           'press_abs','temperature','fix_type','satellites_visible']

def fly_to(d, lat, lon, alt):
    d.mav.send(mavutil.mavlink.MAVLink_set_position_target_global_int_message(
        0, d.target_system, d.target_component,
        mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
        0b0000111111111000,
        int(lat*1e7), int(lon*1e7), alt,
        0,0,0, 0,0,0, 0,0))

def get_dist(d, tlat, tlon):
    m = d.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=2)
    if not m: return 999
    R=6371000
    p1 = math.radians(m.lat/1e7)
    p2 = math.radians(tlat)
    dp = math.radians(tlat - m.lat/1e7)
    dl = math.radians(tlon - m.lon/1e7)
    a = math.sin(dp/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return R*2*math.atan2(math.sqrt(a), math.sqrt(1-a))

def inject_spoofed_gps(d, lat_deg, lon_deg, alt_m=50.0, vel_ms=8.0, fix_type=3, sats=14):
    """Trick the autopilot with fake GPS"""
    time_usec = int(time.time() * 1e6)
    d.mav.gps_input_send(
        time_usec, 0, 0, 0, 0, fix_type,
        int(lat_deg * 1e7), int(lon_deg * 1e7),
        int(alt_m * 1000),
        65535, 65535,
        int(vel_ms * 100), 0, 0,
        0, 0, 0, sats
    )

def get_tel(d, label):
    row = {h: None for h in HEADERS}
    row['timestamp'] = datetime.utcnow().isoformat()
    row['label'] = label
    for mt in ['GLOBAL_POSITION_INT','ATTITUDE','RAW_IMU','SCALED_PRESSURE','GPS_RAW_INT']:
        m = d.recv_match(type=mt, blocking=True, timeout=0.2)
        if not m: continue
        if mt == 'GLOBAL_POSITION_INT':
            row.update(lat=m.lat/1e7, lon=m.lon/1e7,
                       alt=m.alt/1000, relative_alt=m.relative_alt/1000,
                       vx=m.vx/100, vy=m.vy/100, vz=m.vz/100)
        elif mt == 'ATTITUDE':
            import math as mth
            row.update(roll=round(mth.degrees(m.roll),3),
                       pitch=round(mth.degrees(m.pitch),3),
                       yaw=round(mth.degrees(m.yaw),3),
                       rollspeed=round(m.rollspeed,4),
                       pitchspeed=round(m.pitchspeed,4),
                       yawspeed=round(m.yawspeed,4))
        elif mt == 'RAW_IMU':
            row.update(xacc=m.xacc, yacc=m.yacc, zacc=m.zacc,
                       xgyro=m.xgyro, ygyro=m.ygyro, zgyro=m.zgyro)
        elif mt == 'SCALED_PRESSURE':
            row.update(press_abs=m.press_abs, temperature=m.temperature/100)
        elif mt == 'GPS_RAW_INT':
            row.update(fix_type=m.fix_type, satellites_visible=m.satellites_visible)
    return row

def run():
    print("""
╔══════════════════════════════════════════════╗
║   SKYWATCH — MIXED HARD ATTACK TEST          ║
║   Normal + Gradual + Abrupt Spoofing         ║
║   Very tricky for CNN-LSTM model             ║
╚══════════════════════════════════════════════╝
    """)

    if os.path.exists(LOG_FILE):
        os.remove(LOG_FILE)

    print("[MIXED] Connecting...")
    d = mavutil.mavlink_connection(CONNECTION)
    d.wait_heartbeat()
    print(f"[MIXED] Connected — System {d.target_system}")

    os.makedirs('data', exist_ok=True)
    f = open(LOG_FILE, 'w', newline='')
    w = csv.DictWriter(f, fieldnames=HEADERS)
    w.writeheader()

    rows = 0
    try:
        d.set_mode('GUIDED')
        time.sleep(1)
        d.mav.command_long_send(d.target_system, d.target_component,
            mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 1, 0, 0, 0, 0, 0, 0)
        print("[MIXED] Arming...")
        time.sleep(3)
        d.mav.command_long_send(d.target_system, d.target_component,
            mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, ALTITUDE)
        print("[MIXED] Airborne — mixed test starting...")
        time.sleep(8)

        lap = 0
        while lap < 6:   # Multiple laps with varying difficulty
            lap += 1
            print(f"\n[MIXED] === LAP {lap} — Mixed Normal/Spoof ===")
            
            for i, (wlat, wlon) in enumerate(WAYPOINTS):
                fly_to(d, wlat, wlon, ALTITUDE)
                spoof_phase = random.random() < 0.6   # 60% chance of spoof on this leg
                
                start_time = time.time()
                while True:
                    dist = get_dist(d, wlat, wlon)
                    label = 'normal'
                    
                    # === SPOOF PHASE (tricky variations) ===
                    if spoof_phase and (time.time() - start_time) > 8:   # start after some normal flight
                        label = 'spoof'
                        
                        # Get current position
                        m = d.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=0.5)
                        if m:
                            curr_lat = m.lat / 1e7
                            curr_lon = m.lon / 1e7
                            
                            # Gradual spoof (stealthy - hardest for model)
                            offset = 0.003 * (time.time() - start_time - 8)   # slowly drift
                            spoof_lat = curr_lat + offset * 0.7
                            spoof_lon = curr_lon + offset * 0.3
                            
                            # Occasionally add abrupt jump
                            if random.random() < 0.08:
                                spoof_lat += random.uniform(0.005, 0.012)
                                spoof_lon += random.uniform(0.005, 0.012)
                                print(" [ABRUPT SPOOF JUMP!]")
                            
                            inject_spoofed_gps(d, spoof_lat, spoof_lon, vel_ms=7 + random.random()*4)
                    
                    row = get_tel(d, label)
                    w.writerow(row)
                    f.flush()
                    rows += 1
                    
                    print(f"[MIXED] WP{i+1} dist:{dist:.0f}m label:{label} rows:{rows}", end='\r')
                    
                    if dist < 10:
                        print(f"\n[MIXED] WP{i+1} reached")
                        break
                    time.sleep(0.35)

    except KeyboardInterrupt:
        print(f"\n[MIXED] Flight ended — {rows} rows logged")
    finally:
        f.close()

if __name__ == '__main__':
    run()