"""
SKYWATCH - Batch Collector
Runs MULTIPLE collection flights back-to-back automatically.
Auto-lands and disarms between runs so flights chain hands-free.

USAGE:
  python3 attacks/batch_collect.py --mode normal --runs 4
  python3 attacks/batch_collect.py --mode spoof --severity 0.002 --runs 3
  python3 attacks/batch_collect.py --mode jam --severity 1.0 --runs 4
  python3 attacks/batch_collect.py --mode fault --fault baro --runs 3
"""
import argparse, time, math, threading, csv, os, random
from datetime import datetime
from pymavlink import mavutil

CONNECTION = 'udpin:0.0.0.0:14555'
LOG_FILE   = 'data/training_multiclass.csv'
ALTITUDE   = 50
HOME       = (38.8117, -76.8644)
WAYPOINTS  = [(38.8200,-76.8700),(38.8200,-76.8500),
              (38.8050,-76.8500),(38.8050,-76.8700)]
FLOOD_HZ   = 0.02
SAMPLE_SLEEP = 0.2
WP_TIMEOUT   = 90
TAKEOFF_TIMEOUT = 60
STUCK_LIMIT = 150

HEADERS = ['timestamp','label','severity','lat','lon','alt','relative_alt',
           'vx','vy','vz','roll','pitch','yaw','rollspeed','pitchspeed','yawspeed',
           'xacc','yacc','zacc','xgyro','ygyro','zgyro',
           'press_abs','temperature','fix_type','satellites_visible']

active=False; mode='normal'; severity=0.0; fault_kind=None; keep_going=True
cur_lat, cur_lon = HOME

def threat_thread(d):
    global active, keep_going, cur_lat, cur_lon
    while keep_going:
        if active:
            try:
                if mode == 'spoof':
                    fake_lat = cur_lat + severity
                    fake_lon = cur_lon + severity * 1.5
                    d.mav.gps_input_send(
                        int(time.time()*1e6), 0,
                        (mavutil.mavlink.GPS_INPUT_IGNORE_FLAG_VEL_HORIZ |
                         mavutil.mavlink.GPS_INPUT_IGNORE_FLAG_VEL_VERT |
                         mavutil.mavlink.GPS_INPUT_IGNORE_FLAG_SPEED_ACCURACY),
                        0,0,0, int(fake_lat*1e7), int(fake_lon*1e7),
                        float(ALTITUDE), 1.0, 1.0, 0,0,0,0, 10, 0)
                elif mode == 'jam':
                    sats = max(0, int(11 * (1.0 - severity)))
                    fix  = 3 if severity < 0.3 else (1 if severity < 0.8 else 0)
                    d.mav.gps_input_send(
                        int(time.time()*1e6), 0, 0, 0,0,0,
                        int(cur_lat*1e7), int(cur_lon*1e7),
                        float(ALTITUDE), 5.0, 5.0, 0,0,0,0, sats, fix)
            except: pass
        time.sleep(FLOOD_HZ)

def fly_to(d, lat, lon, alt):
    d.mav.send(mavutil.mavlink.MAVLink_set_position_target_global_int_message(
        0, d.target_system, d.target_component,
        mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
        0b0000111111111000, int(lat*1e7), int(lon*1e7), alt,
        0,0,0,0,0,0,0,0))

def get_alt(d):
    # drain to the freshest position message, not a stale buffered one
    latest = None
    for _ in range(20):
        m = d.recv_match(type='GLOBAL_POSITION_INT', blocking=False)
        if m is None:
            break
        latest = m
    if latest is None:
        latest = d.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=2)
    if not latest: return None
    return latest.relative_alt/1000.0

def dist_to(d, tlat, tlon):
    m = d.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=2)
    if not m: return 999
    R=6371000
    p1,p2=math.radians(m.lat/1e7),math.radians(tlat)
    dp=math.radians(tlat-m.lat/1e7); dl=math.radians(tlon-m.lon/1e7)
    a=math.sin(dp/2)**2+math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return R*2*math.atan2(math.sqrt(a),math.sqrt(1-a))

def telemetry(d, label):
    global cur_lat, cur_lon
    row = {h: None for h in HEADERS}
    row['timestamp']=datetime.utcnow().isoformat()
    row['label']=label; row['severity']=severity
    for mt in ['GLOBAL_POSITION_INT','ATTITUDE','RAW_IMU','SCALED_PRESSURE','GPS_RAW_INT']:
        m=d.recv_match(type=mt, blocking=True, timeout=0.2)
        if not m: continue
        if mt=='GLOBAL_POSITION_INT':
            cur_lat, cur_lon = m.lat/1e7, m.lon/1e7
            row.update(lat=cur_lat, lon=cur_lon, alt=m.alt/1000,
                       relative_alt=m.relative_alt/1000,
                       vx=m.vx/100, vy=m.vy/100, vz=m.vz/100)
        elif mt=='ATTITUDE':
            row.update(roll=round(math.degrees(m.roll),3),
                       pitch=round(math.degrees(m.pitch),3),
                       yaw=round(math.degrees(m.yaw),3),
                       rollspeed=round(m.rollspeed,4),
                       pitchspeed=round(m.pitchspeed,4),
                       yawspeed=round(m.yawspeed,4))
        elif mt=='RAW_IMU':
            row.update(xacc=m.xacc, yacc=m.yacc, zacc=m.zacc,
                       xgyro=m.xgyro, ygyro=m.ygyro, zgyro=m.zgyro)
        elif mt=='SCALED_PRESSURE':
            row.update(press_abs=m.press_abs, temperature=m.temperature/100)
        elif mt=='GPS_RAW_INT':
            row.update(fix_type=m.fix_type, satellites_visible=m.satellites_visible)

    if active and mode=='fault':
        if fault_kind=='gps':
            row['satellites_visible']=random.choice([0,0,1,2,0,3])
            row['fix_type']=random.choice([0,0,1,0,2])
            if row.get('lat') is not None:
                row['lat']+=random.uniform(-0.0008,0.0008)
                row['lon']+=random.uniform(-0.0008,0.0008)
        elif fault_kind=='baro':
            if row.get('press_abs') is not None:
                row['press_abs']+=random.uniform(-40,40)
            if row.get('relative_alt') is not None:
                row['relative_alt']+=random.uniform(-15,15)
            row['temperature']=random.uniform(-10,60)
        elif fault_kind=='imu':
            if row.get('zacc') is not None:
                row['zacc']+=random.randint(-400,400)
            if row.get('zgyro') is not None:
                row['zgyro']+=random.randint(-300,300)
        elif fault_kind=='mixed':
            for feat, lo, hi in [('xacc',-300,300),('yacc',-300,300),
                                 ('press_abs',-30,30),('satellites_visible',-4,0)]:
                if random.random()<0.4 and row.get(feat) is not None:
                    row[feat]+=random.randint(lo,hi)
    return row

def fly_leg(d, w, f, wlat, wlon, label, lapname, i):
    fly_to(d, wlat, wlon, ALTITUDE)
    rows=0; t_start=time.time(); last_dist=None; stuck_count=0; resend=0
    while True:
        resend+=1
        if resend % 5 == 0:
            fly_to(d, wlat, wlon, ALTITUDE)
        dd=dist_to(d, wlat, wlon)
        w.writerow(telemetry(d, label)); f.flush(); rows+=1
        print(f"  {lapname} [{label}] WP{i+1} {dd:.0f}m rows:{rows}", end='\r')
        if dd<8:
            print(f"\n  WP{i+1} reached ({rows} rows)")
            return rows
        if time.time()-t_start > WP_TIMEOUT:
            print(f"\n  [!] WP{i+1} TIMEOUT. Aborting this run."); return -1
        if last_dist is not None and abs(last_dist-dd)<0.3:
            stuck_count+=1
        else:
            stuck_count=0
        last_dist=dd
        if stuck_count>STUCK_LIMIT:
            print(f"\n  [!] WP{i+1} STUCK at {dd:.0f}m. Aborting this run."); return -1
        time.sleep(SAMPLE_SLEEP)

def land_and_disarm(d):
    print("  [land] returning to launch...")
    d.set_mode('RTL')
    t0=time.time()
    while time.time()-t0 < 90:
        m=d.recv_match(type='HEARTBEAT', blocking=True, timeout=2)
        if m:
            armed = m.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
            alt=get_alt(d)
            if alt is not None:
                print(f"  [land] alt={alt:.1f}m", end='\r')
            if not armed:
                print(f"\n  [land] disarmed — settling"); time.sleep(5)
                return True
        time.sleep(0.5)
    print(f"\n  [land] forcing disarm")
    d.mav.command_long_send(d.target_system,d.target_component,
        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,0,0,21196,0,0,0,0,0)
    time.sleep(3)
    return True

def one_flight(d, w, f, label):
    global active
    d.set_mode('GUIDED'); time.sleep(1)
    d.mav.command_long_send(d.target_system,d.target_component,
        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,0,1,0,0,0,0,0,0)
    print("  [arm] arming..."); time.sleep(1)
    d.mav.command_long_send(d.target_system,d.target_component,
        mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,0,0,0,0,0,0,0,ALTITUDE)
    print("  [takeoff] climbing...")
    t0=time.time(); reached=False
    while time.time()-t0 < TAKEOFF_TIMEOUT:
        alt=get_alt(d)
        if alt is not None:
            print(f"    alt={alt:.1f}m / {ALTITUDE}m", end='\r')
            if alt > ALTITUDE*0.8:
                reached=True; print(f"\n  [takeoff] reached {alt:.1f}m"); break
        time.sleep(0.5)
    if not reached:
        print(f"\n  [!] takeoff failed this run — skipping"); return -1
    time.sleep(2)

    total=0
    for i,(wlat,wlon) in enumerate(WAYPOINTS):
        r=fly_leg(d,w,f,wlat,wlon,'normal','LAP1',i)
        if r<0: return -1
        total+=r
    if mode!='normal':
        active=True
    for i,(wlat,wlon) in enumerate(WAYPOINTS):
        r=fly_leg(d,w,f,wlat,wlon,label,'LAP2',i)
        if r<0: active=False; return total
        total+=r
    active=False
    return total

def main():
    global keep_going
    runs = ARGS.runs
    print(f"\n{'='*50}")
    print(f"  BATCH | mode={mode} sev={severity} fault={fault_kind} | {runs} runs")
    print(f"{'='*50}\n")
    os.makedirs('data', exist_ok=True)
    new_file = not os.path.exists(LOG_FILE)
    d=mavutil.mavlink_connection(CONNECTION)
    print("[+] waiting for heartbeat...")
    d.wait_heartbeat()
    print(f"[+] connected - system {d.target_system}\n")
    threading.Thread(target=threat_thread, args=(d,), daemon=True).start()
    label='normal' if mode=='normal' else ('fault' if mode=='fault' else mode)
    f=open(LOG_FILE,'a',newline='')
    w=csv.DictWriter(f, fieldnames=HEADERS)
    if new_file:
        w.writeheader(); f.flush()
    grand_total=0
    try:
        for run_i in range(1, runs+1):
            print(f"\n----- RUN {run_i}/{runs} -----")
            r = one_flight(d, w, f, label)
            if r and r>0:
                grand_total += r
                print(f"  [run {run_i} done] {r} rows  (batch total: {grand_total})")
            else:
                print(f"  [run {run_i} failed] no rows kept")
            land_and_disarm(d)
            time.sleep(2)
        print(f"\n{'='*50}")
        print(f"  BATCH COMPLETE — {grand_total} rows across {runs} runs")
        print(f"{'='*50}\n")
    except KeyboardInterrupt:
        print(f"\n[stopped] batch interrupted — {grand_total} rows kept")
    finally:
        keep_going=False
        f.close()

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['normal','spoof','jam','fault'], default='normal')
    ap.add_argument('--severity', type=float, default=0.0)
    ap.add_argument('--fault', choices=['gps','baro','imu','mixed'], default=None)
    ap.add_argument('--runs', type=int, default=3)
    ARGS=ap.parse_args()
    mode=ARGS.mode; severity=ARGS.severity; fault_kind=ARGS.fault
    main()
