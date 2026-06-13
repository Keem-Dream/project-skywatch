"""
SKYWATCH — fly_mission.py
Just flies the drone on patrol - no data collection
Used to test the GPS spoofing attack visually
"""
from pymavlink import mavutil
import time, math

CONNECTION = 'udp:127.0.0.1:14555'

WAYPOINTS = [
    (38.8200, -76.8700),
    (38.8200, -76.8500),
    (38.8050, -76.8500),
    (38.8050, -76.8700),
]

def fly(d, lat, lon, alt):
    d.mav.send(mavutil.mavlink.MAVLink_set_position_target_global_int_message(
        0, d.target_system, d.target_component,
        mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
        0b0000111111111000,
        int(lat*1e7), int(lon*1e7), alt,
        0,0,0, 0,0,0, 0,0))

def dist(d, tlat, tlon):
    m = d.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=2)
    if not m: return 999
    R=6371000
    p1,p2 = math.radians(m.lat/1e7), math.radians(tlat)
    dp = math.radians(tlat - m.lat/1e7)
    dl = math.radians(tlon - m.lon/1e7)
    a = math.sin(dp/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return R*2*math.atan2(math.sqrt(a), math.sqrt(1-a))

print("[SKYWATCH] Connecting...")
d = mavutil.mavlink_connection(CONNECTION)
d.wait_heartbeat()
print(f"[SKYWATCH] Connected — System {d.target_system}")

d.set_mode('GUIDED')
time.sleep(1)

# Arm
d.mav.command_long_send(d.target_system, d.target_component,
    mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 1,0,0,0,0,0,0)
print("[SKYWATCH] Arming...")
time.sleep(3)

# Takeoff
d.mav.command_long_send(d.target_system, d.target_component,
    mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0,0,0,0,0,0, 50)
print("[SKYWATCH] Taking off to 50m...")
time.sleep(10)

print("[SKYWATCH] Flying patrol — watch QGC!")
lap = 0
while True:
    lap += 1
    print(f"\n[SKYWATCH] === LAP {lap} ===")
    for i, (wlat, wlon) in enumerate(WAYPOINTS):
        fly(d, wlat, wlon, 50)
        while True:
            d = dist(d, wlat, wlon) if False else d
            m = d.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=2)
            if m:
                R=6371000
                p1,p2=math.radians(m.lat/1e7),math.radians(wlat)
                dp=math.radians(wlat-m.lat/1e7)
                dl=math.radians(wlon-m.lon/1e7)
                a=math.sin(dp/2)**2+math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
                d_val=R*2*math.atan2(math.sqrt(a),math.sqrt(1-a))
                print(f"[SKYWATCH] WP{i+1} dist: {d_val:.0f}m", end='\r')
                if d_val < 8:
                    print(f"\n[SKYWATCH] WP{i+1} reached")
                    break
            time.sleep(0.5)
