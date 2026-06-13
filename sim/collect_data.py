"""
SKYWATCH — collect_data.py
Flies continuous laps and logs telemetry. No restarts, no pkill.
Just run once and let it fly until you have enough rows.
"""
from pymavlink import mavutil
import time, csv, os, math
from datetime import datetime

CONNECTION = 'udp:127.0.0.1:14555'
ALTITUDE   = 50
LOG_FILE   = 'data/normal_flight.csv'
LAPS       = 15   # how many times to circle the patrol

WAYPOINTS = [
    (38.8200, -76.8700),
    (38.8200, -76.8500),
    (38.8050, -76.8500),
    (38.8050, -76.8700),
]

HEADERS = ['timestamp','label','lat','lon','alt','relative_alt','vx','vy','vz',
    'roll','pitch','yaw','rollspeed','pitchspeed','yawspeed',
    'xacc','yacc','zacc','xgyro','ygyro','zgyro',
    'press_abs','press_diff','temperature','fix_type','satellites_visible',
    'eph','epv','battery_voltage','flight_mode']

def get_tel(d):
    row = {h: None for h in HEADERS}
    row['timestamp'] = datetime.utcnow().isoformat()
    row['label'] = 'normal'
    for mt in ['GLOBAL_POSITION_INT','ATTITUDE','RAW_IMU','SCALED_PRESSURE','GPS_RAW_INT','SYS_STATUS','HEARTBEAT']:
        m = d.recv_match(type=mt, blocking=True, timeout=0.3)
        if not m: continue
        if mt=='GLOBAL_POSITION_INT':
            row.update(lat=m.lat/1e7,lon=m.lon/1e7,alt=m.alt/1000,relative_alt=m.relative_alt/1000,vx=m.vx/100,vy=m.vy/100,vz=m.vz/100)
        elif mt=='ATTITUDE':
            row.update(roll=round(math.degrees(m.roll),3),pitch=round(math.degrees(m.pitch),3),yaw=round(math.degrees(m.yaw),3),rollspeed=round(m.rollspeed,4),pitchspeed=round(m.pitchspeed,4),yawspeed=round(m.yawspeed,4))
        elif mt=='RAW_IMU':
            row.update(xacc=m.xacc,yacc=m.yacc,zacc=m.zacc,xgyro=m.xgyro,ygyro=m.ygyro,zgyro=m.zgyro)
        elif mt=='SCALED_PRESSURE':
            row.update(press_abs=m.press_abs,press_diff=m.press_diff,temperature=m.temperature/100)
        elif mt=='GPS_RAW_INT':
            row.update(fix_type=m.fix_type,satellites_visible=m.satellites_visible,eph=m.eph,epv=m.epv)
        elif mt=='SYS_STATUS':
            row['battery_voltage']=m.voltage_battery/1000
        elif mt=='HEARTBEAT':
            row['flight_mode']=m.custom_mode
    return row

def dist(d,tlat,tlon):
    m=d.recv_match(type='GLOBAL_POSITION_INT',blocking=True,timeout=2)
    if not m: return 999
    R=6371000;p1=math.radians(m.lat/1e7);p2=math.radians(tlat)
    dp=math.radians(tlat-m.lat/1e7);dl=math.radians(tlon-m.lon/1e7)
    a=math.sin(dp/2)**2+math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return R*2*math.atan2(math.sqrt(a),math.sqrt(1-a))

def fly(d,lat,lon,alt):
    d.mav.send(mavutil.mavlink.MAVLink_set_position_target_global_int_message(
        0,d.target_system,d.target_component,
        mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
        0b0000111111111000,int(lat*1e7),int(lon*1e7),alt,0,0,0,0,0,0,0,0))

print("[SKYWATCH] Connecting...")
d = mavutil.mavlink_connection(CONNECTION)
d.wait_heartbeat()
print(f"[SKYWATCH] Heartbeat — System {d.target_system}")

os.makedirs('data', exist_ok=True)
new_file = not os.path.exists(LOG_FILE) or os.path.getsize(LOG_FILE)==0
f = open(LOG_FILE,'a',newline='')
w = csv.DictWriter(f,fieldnames=HEADERS)
if new_file: w.writeheader()

# Arm + takeoff
d.set_mode('GUIDED')
time.sleep(1)
d.mav.command_long_send(d.target_system,d.target_component,mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,0,1,0,0,0,0,0,0)
time.sleep(3)
d.mav.command_long_send(d.target_system,d.target_component,mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,0,0,0,0,0,0,0,ALTITUDE)
print("[SKYWATCH] Taking off..."); time.sleep(10)

rows=0
try:
    for lap in range(LAPS):
        print(f"\n[SKYWATCH] === LAP {lap+1}/{LAPS} ===")
        for i,(wlat,wlon) in enumerate(WAYPOINTS):
            fly(d,wlat,wlon,ALTITUDE)
            while True:
                dd=dist(d,wlat,wlon)
                w.writerow(get_tel(d)); f.flush(); rows+=1
                print(f"[SKYWATCH] Lap{lap+1} WP{i+1} dist:{dd:.0f}m rows:{rows}",end='\r')
                if dd<8: break
                time.sleep(0.4)
finally:
    f.close()
    print(f"\n[SKYWATCH] DONE — {rows} rows this session")
