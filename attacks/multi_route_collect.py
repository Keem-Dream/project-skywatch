"""
SKYWATCH - Randomized Multi-Route Collector
--randomize makes every flight UNIQUE: varied route dimensions, random
altitude in range, random attack timing, jittered attack params.
8 base routes + realistic mission types. --output controls the file.
"""
import argparse, time, math, threading, csv, os, random
from datetime import datetime
from pymavlink import mavutil

CONNECTION='udpin:0.0.0.0:14555'
LOG_FILE='data/test_newroute.csv'
ALTITUDE=50
HOME=(38.8117,-76.8644)
FLOOD_HZ=0.02
SAMPLE_SLEEP=0.2
WP_TIMEOUT=120
TAKEOFF_TIMEOUT=70
STUCK_LIMIT=150
STUCK_EPS=0.3

# per-flight randomized state (set in main if --randomize)
RNG=random.Random()

def make_figure8(scale=1.0,cx=38.8125,cy=38.8125):
    pts=[]; cx,cy=38.8125,-76.8620
    for t in range(0,361,30):
        a=math.radians(t)
        pts.append((round(cx+0.006*scale*math.sin(a),5),
                    round(cy+0.008*scale*math.sin(a)*math.cos(a),5)))
    return pts

def make_circle(scale=1.0):
    cx,cy=38.8125,-76.8620; R=0.007*scale; pts=[]
    for deg in range(0,360,30):
        a=math.radians(deg)
        pts.append((round(cx+R*math.cos(a),5),round(cy+R*math.sin(a)*1.3,5)))
    return pts

def make_survey():
    pts=[]; lat0,lon0=38.8060,-76.8720; rows=5; width=0.020
    for r in range(rows):
        lat=lat0+r*0.0035
        if r%2==0: pts+=[(round(lat,5),round(lon0,5)),(round(lat,5),round(lon0+width,5))]
        else:      pts+=[(round(lat,5),round(lon0+width,5)),(round(lat,5),round(lon0,5))]
    return pts

def make_random_wp(rng):
    return [(round(38.805+rng.uniform(0,0.018),5),
             round(-76.875+rng.uniform(0,0.027),5)) for _ in range(rng.randint(5,7))]

def make_spiral():
    cx,cy=38.8125,-76.8620; pts=[]; turns=2.5
    for i in range(13):
        frac=i/12; angle=turns*2*math.pi*frac; r=0.002+0.006*frac
        pts.append((round(cx+r*math.cos(angle),5),round(cy+r*math.sin(angle)*1.3,5)))
    return pts

def base_routes(rng=None, scale=1.0):
    return {
        'rectangle':[(38.8200,-76.8700),(38.8200,-76.8500),
                     (38.8050,-76.8500),(38.8050,-76.8700)],
        'figure8':  make_figure8(scale),
        'transit':  [(38.8050,-76.8700),(38.8200,-76.8500),
                     (38.8050,-76.8700),(38.8200,-76.8500)],
        'zigzag':   [(38.8200,-76.8700),(38.8080,-76.8650),
                     (38.8200,-76.8600),(38.8080,-76.8550),
                     (38.8200,-76.8500)],
        'circle':   make_circle(scale),
        'survey':   make_survey(),
        'perimeter':[(38.8050,-76.8750),(38.8050,-76.8480),
                     (38.8230,-76.8480),(38.8230,-76.8750)],
        'random':   make_random_wp(rng) if rng else make_random_wp(random.Random(7)),
        'spiral':   make_spiral(),
    }

def rand_rectangle(rng):
    clat=38.8125+rng.uniform(-0.004,0.004); clon=-76.8620+rng.uniform(-0.004,0.004)
    h=rng.uniform(0.010,0.018); w=rng.uniform(0.010,0.022)
    return [(round(clat+h/2,5),round(clon-w/2,5)),(round(clat+h/2,5),round(clon+w/2,5)),
            (round(clat-h/2,5),round(clon+w/2,5)),(round(clat-h/2,5),round(clon-w/2,5))]

ROUTES=base_routes()

HEADERS=['timestamp','label','severity','route','altitude','lat','lon','alt','relative_alt',
         'vx','vy','vz','roll','pitch','yaw','rollspeed','pitchspeed','yawspeed',
         'xacc','yacc','zacc','xgyro','ygyro','zgyro',
         'press_abs','temperature','fix_type','satellites_visible','gps_raw_lat','gps_raw_lon']

active=False; mode='normal'; severity=0.0; fault_kind=None
spoof_drift=0.0
route_name='figure8'; keep_going=True
cur_lat,cur_lon=HOME

def threat_thread(d):
    global active,keep_going,cur_lat,cur_lon
    while keep_going:
        if active:
            try:
                if mode=='spoof':
                    # GRADUAL WALK-OFF: accumulate slow drift the EKF accepts,
                    # so the drone is actually pulled off course over time.
                    global spoof_drift
                    spoof_drift += severity      # severity = drift rate per tick
                    fake_lat=cur_lat+spoof_drift
                    fake_lon=cur_lon+spoof_drift*1.5
                    d.mav.gps_input_send(int(time.time()*1e6),0,
                        (mavutil.mavlink.GPS_INPUT_IGNORE_FLAG_VEL_HORIZ|
                         mavutil.mavlink.GPS_INPUT_IGNORE_FLAG_VEL_VERT|
                         mavutil.mavlink.GPS_INPUT_IGNORE_FLAG_SPEED_ACCURACY),
                        0,0,0,int(fake_lat*1e7),int(fake_lon*1e7),
                        float(ALTITUDE),0.5,0.5,0,0,0,0,10,3)
                elif mode=='jam':
                    sats=max(0,int(11*(1.0-severity)))
                    fix=3 if severity<0.3 else (1 if severity<0.8 else 0)
                    d.mav.gps_input_send(int(time.time()*1e6),0,0,0,0,0,
                        int(cur_lat*1e7),int(cur_lon*1e7),
                        float(ALTITUDE),5.0,5.0,0,0,0,0,sats,fix)
            except: pass
        time.sleep(FLOOD_HZ)

def fly_to(d,lat,lon,alt):
    d.mav.send(mavutil.mavlink.MAVLink_set_position_target_global_int_message(
        0,d.target_system,d.target_component,
        mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
        0b0000111111111000,int(lat*1e7),int(lon*1e7),alt,0,0,0,0,0,0,0,0))

def get_alt(d):
    latest=None
    for _ in range(20):
        m=d.recv_match(type='GLOBAL_POSITION_INT',blocking=False)
        if m is None: break
        latest=m
    if latest is None:
        latest=d.recv_match(type='GLOBAL_POSITION_INT',blocking=True,timeout=2)
    if not latest: return None
    return latest.relative_alt/1000.0

def dist_to(d,tlat,tlon):
    m=d.recv_match(type='GLOBAL_POSITION_INT',blocking=True,timeout=2)
    if not m: return 999
    R=6371000
    p1,p2=math.radians(m.lat/1e7),math.radians(tlat)
    dp=math.radians(tlat-m.lat/1e7); dl=math.radians(tlon-m.lon/1e7)
    a=math.sin(dp/2)**2+math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return R*2*math.atan2(math.sqrt(a),math.sqrt(1-a))

def telemetry(d,label):
    global cur_lat,cur_lon
    row={h:None for h in HEADERS}
    row['timestamp']=datetime.utcnow().isoformat()
    row['label']=label; row['severity']=severity
    row['route']=route_name; row['altitude']=ALTITUDE
    for mt in ['GLOBAL_POSITION_INT','ATTITUDE','RAW_IMU','SCALED_PRESSURE','GPS_RAW_INT']:
        m=d.recv_match(type=mt,blocking=True,timeout=0.2)
        if not m: continue
        if mt=='GLOBAL_POSITION_INT':
            cur_lat,cur_lon=m.lat/1e7,m.lon/1e7
            row.update(lat=cur_lat,lon=cur_lon,alt=m.alt/1000,
                       relative_alt=m.relative_alt/1000,
                       vx=m.vx/100,vy=m.vy/100,vz=m.vz/100)
        elif mt=='ATTITUDE':
            row.update(roll=round(math.degrees(m.roll),3),
                       pitch=round(math.degrees(m.pitch),3),
                       yaw=round(math.degrees(m.yaw),3),
                       rollspeed=round(m.rollspeed,4),
                       pitchspeed=round(m.pitchspeed,4),
                       yawspeed=round(m.yawspeed,4))
        elif mt=='RAW_IMU':
            row.update(xacc=m.xacc,yacc=m.yacc,zacc=m.zacc,
                       xgyro=m.xgyro,ygyro=m.ygyro,zgyro=m.zgyro)
        elif mt=='SCALED_PRESSURE':
            row.update(press_abs=m.press_abs,temperature=m.temperature/100)
        elif mt=='GPS_RAW_INT':
            row.update(fix_type=m.fix_type,satellites_visible=m.satellites_visible,
                       gps_raw_lat=m.lat/1e7,gps_raw_lon=m.lon/1e7)

    if active and mode=='fault':
        if fault_kind=='gps':
            row['satellites_visible']=RNG.choice([0,0,1,2,0,3])
            row['fix_type']=RNG.choice([0,0,1,0,2])
            if row.get('lat') is not None:
                row['lat']+=RNG.uniform(-0.0008,0.0008)
                row['lon']+=RNG.uniform(-0.0008,0.0008)
        elif fault_kind=='baro':
            if row.get('press_abs') is not None:
                row['press_abs']+=RNG.uniform(-40,40)
            if row.get('relative_alt') is not None:
                row['relative_alt']+=RNG.uniform(-15,15)
            row['temperature']=RNG.uniform(-10,60)
        elif fault_kind=='imu':
            if row.get('zacc') is not None:
                row['zacc']+=RNG.randint(-400,400)
            if row.get('zgyro') is not None:
                row['zgyro']+=RNG.randint(-300,300)
        elif fault_kind=='mixed':
            for feat,lo,hi in [('xacc',-300,300),('yacc',-300,300),
                               ('press_abs',-30,30),('satellites_visible',-4,0)]:
                if RNG.random()<0.4 and row.get(feat) is not None:
                    row[feat]+=RNG.randint(lo,hi)
    return row

def fly_leg(d,w,f,wlat,wlon,label,lapname,i):
    fly_to(d,wlat,wlon,ALTITUDE)
    rows=0; t_start=time.time(); last_dist=None; stuck_count=0; resend=0
    while True:
        resend+=1
        if resend%5==0: fly_to(d,wlat,wlon,ALTITUDE)
        dd=dist_to(d,wlat,wlon)
        w.writerow(telemetry(d,label)); f.flush(); rows+=1
        print(f"  {lapname} [{label}] WP{i+1} {dd:.0f}m rows:{rows}",end='\r')
        if dd<8:
            print(f"\n  WP{i+1} reached ({rows} rows)"); return rows
        if time.time()-t_start>WP_TIMEOUT:
            print(f"\n  [!] WP{i+1} TIMEOUT. Aborting."); return -1
        if last_dist is not None and abs(last_dist-dd)<STUCK_EPS: stuck_count+=1
        else: stuck_count=0
        last_dist=dd
        if stuck_count>STUCK_LIMIT:
            print(f"\n  [!] WP{i+1} STUCK at {dd:.0f}m. Aborting."); return -1
        time.sleep(SAMPLE_SLEEP)

def land_and_disarm(d):
    print("  [land] RTL...")
    d.set_mode('RTL')
    t0=time.time()
    while time.time()-t0<90:
        m=d.recv_match(type='HEARTBEAT',blocking=True,timeout=2)
        if m:
            armed=m.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
            alt=get_alt(d)
            if alt is not None: print(f"  [land] alt={alt:.1f}m",end='\r')
            if not armed:
                print(f"\n  [land] disarmed — settling"); time.sleep(5); return True
        time.sleep(0.5)
    print(f"\n  [land] forcing disarm")
    d.mav.command_long_send(d.target_system,d.target_component,
        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,0,0,21196,0,0,0,0,0)
    time.sleep(5); return True

def one_flight(d,w,f,label,waypoints,attack_start_lap):
    global active
    reached=False
    for attempt in range(2):
        d.set_mode('GUIDED'); time.sleep(2)
        d.mav.command_long_send(d.target_system,d.target_component,
            mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,0,1,0,0,0,0,0,0)
        print(f"  [arm] attempt {attempt+1}..."); time.sleep(2)
        d.mav.command_long_send(d.target_system,d.target_component,
            mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,0,0,0,0,0,0,0,ALTITUDE)
        print(f"  [takeoff] climbing to {ALTITUDE}m...")
        t0=time.time()
        while time.time()-t0<TAKEOFF_TIMEOUT:
            alt=get_alt(d)
            if alt is not None:
                print(f"    alt={alt:.1f}m / {ALTITUDE}m",end='\r')
                if alt>ALTITUDE*0.8:
                    reached=True; print(f"\n  [takeoff] reached {alt:.1f}m"); break
            time.sleep(0.5)
        if reached: break
        print(f"\n  [!] takeoff attempt {attempt+1} failed, retrying..."); time.sleep(3)
    if not reached:
        print(f"  [!] takeoff failed — skipping run"); return -1
    time.sleep(2)
    total=0
    # LAP 1 (attack may start here if randomized timing chose lap 1)
    if mode!='normal' and attack_start_lap==1: active=True
    lap1_label = label if (mode!='normal' and attack_start_lap==1) else 'normal'
    for i,(wlat,wlon) in enumerate(waypoints):
        r=fly_leg(d,w,f,wlat,wlon,lap1_label,'LAP1',i)
        if r<0: active=False; return -1
        total+=r
    # LAP 2 (attack starts here by default)
    if mode!='normal':
        global spoof_drift; spoof_drift=0.0; active=True
    for i,(wlat,wlon) in enumerate(waypoints):
        r=fly_leg(d,w,f,wlat,wlon,label,'LAP2',i)
        if r<0: active=False; return total
        total+=r
    active=False
    return total

def main():
    global keep_going,LOG_FILE,ALTITUDE,severity,route_name,RNG,ROUTES
    # --- RANDOMIZE per flight if requested ---
    if ARGS.randomize:
        RNG=random.Random()  # truly random each launch
        ALTITUDE=round(RNG.uniform(20,100))           # random altitude 20-100m
        scale=RNG.uniform(0.7,1.3)                      # vary route size
        ROUTES=base_routes(RNG, scale)
        if route_name=='rectangle':
            ROUTES['rectangle']=rand_rectangle(RNG)    # unique rectangle
        # jitter attack severity within sensible band
        if mode=='spoof':
            severity=round(RNG.uniform(0.0005,0.02),5)
        elif mode=='jam':
            severity=round(RNG.uniform(0.3,1.0),3)
        attack_start_lap=RNG.choice([1,2,2])           # sometimes attack from lap 1
    else:
        ALTITUDE=ARGS.altitude; attack_start_lap=2

    runs=ARGS.runs; waypoints=ROUTES[route_name]
    print(f"\n{'='*55}")
    print(f"  route={route_name} alt={ALTITUDE}m mode={mode} sev={severity} | {runs} runs")
    print(f"  randomize={ARGS.randomize} -> {LOG_FILE}")
    print(f"{'='*55}\n")
    os.makedirs('data',exist_ok=True)
    new_file=not os.path.exists(LOG_FILE)
    d=mavutil.mavlink_connection(CONNECTION)
    print("[+] waiting for heartbeat...")
    d.wait_heartbeat()
    print(f"[+] connected - system {d.target_system}\n")
    threading.Thread(target=threat_thread,args=(d,),daemon=True).start()
    label='normal' if mode=='normal' else ('fault' if mode=='fault' else mode)
    f=open(LOG_FILE,'a',newline='')
    w=csv.DictWriter(f,fieldnames=HEADERS)
    if new_file: w.writeheader(); f.flush()
    grand=0
    try:
        for run_i in range(1,runs+1):
            print(f"\n----- RUN {run_i}/{runs} ({route_name} @ {ALTITUDE}m) -----")
            r=one_flight(d,w,f,label,waypoints,attack_start_lap)
            if r and r>0:
                grand+=r; print(f"  [run {run_i} done] {r} rows (total: {grand})")
            else:
                print(f"  [run {run_i} failed] no rows kept")
            land_and_disarm(d); time.sleep(2)
        print(f"\n{'='*55}")
        print(f"  DONE — {grand} rows '{route_name}' @ {ALTITUDE}m -> {LOG_FILE}")
        print(f"{'='*55}\n")
    except KeyboardInterrupt:
        print(f"\n[stopped] {grand} rows kept")
    finally:
        keep_going=False; f.close()

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--route',choices=list(base_routes().keys()),default='figure8')
    ap.add_argument('--mode',choices=['normal','spoof','jam','fault'],default='normal')
    ap.add_argument('--severity',type=float,default=0.0)
    ap.add_argument('--fault',choices=['gps','baro','imu','mixed'],default=None)
    ap.add_argument('--runs',type=int,default=2)
    ap.add_argument('--altitude',type=float,default=50)
    ap.add_argument('--randomize',action='store_true',help='make every flight unique')
    ap.add_argument('--output',default=None)
    ARGS=ap.parse_args()
    route_name=ARGS.route; mode=ARGS.mode; severity=ARGS.severity; fault_kind=ARGS.fault
    if ARGS.output: LOG_FILE=ARGS.output
    main()
