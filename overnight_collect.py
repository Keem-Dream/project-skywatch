"""
SKYWATCH - 10-Hour MAXIMIZED + RANDOMIZED Collection
Every flight is UNIQUE (--randomize): varied routes, random altitude,
random attack timing + params. Shuffled order. Resilient, time-bounded.
Run: python3 overnight_collect.py --hours 10
"""
import subprocess, time, argparse, itertools, random
from datetime import datetime, timedelta

COLLECTOR="attacks/multi_route_collect.py"
OUT="data/training_all.csv"
LOG="data/overnight_log.txt"

ROUTES=["rectangle","figure8","transit","zigzag","circle","survey","perimeter","random"]
# attack TYPE only — severity/altitude/timing are randomized inside the collector
ATTACKS=[("spoof",None),("jam",None),
         ("fault","gps"),("fault","baro"),("fault","imu"),("fault","mixed")]

def log(m):
    line=f"[{datetime.now().strftime('%H:%M:%S')}] {m}"
    print(line,flush=True); open(LOG,"a").write(line+"\n")

def rowcount():
    try:
        with open(OUT) as f: return sum(1 for _ in f)-1
    except: return 0

def run_one(route,mode,fault):
    cmd=["python3",COLLECTOR,"--route",route,"--mode",mode,
         "--randomize","--runs","1","--output",OUT]
    if fault: cmd+=["--fault",fault]
    label=f"{route}/{mode}{'/'+fault if fault else ''}"
    log(f"START {label}")
    try:
        r=subprocess.run(cmd,timeout=900)
        log(f"{'OK   ' if r.returncode==0 else 'WARN '} {label}")
    except subprocess.TimeoutExpired: log(f"TIMEOUT {label}")
    except Exception as e: log(f"ERROR {label}: {e}")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--hours",type=float,default=10.0)
    a=ap.parse_args()
    deadline=datetime.now()+timedelta(hours=a.hours)
    log("="*60)
    log(f"10-HOUR RANDOMIZED COLLECTION — {a.hours}h, stops ~{deadline.strftime('%H:%M')}")
    log(f"every flight UNIQUE: random route size, altitude, attack timing+params")
    log("="*60)
    matrix=list(itertools.product(ROUTES,ATTACKS))
    random.seed(42)
    done=0
    while datetime.now()<deadline:
        random.shuffle(matrix)
        for route,(mode,fault) in matrix:
            if datetime.now()>=deadline:
                log("time budget reached"); break
            run_one(route,mode,fault); done+=1
            if done%10==0:
                log(f"   >>> {done} flights | {rowcount():,} rows")
            time.sleep(6)
    log("="*60)
    log(f"COMPLETE — {done} flights, {rowcount():,} rows")
    log("="*60)

if __name__=="__main__": main()
