import socket
import subprocess
import sys
import os

def free_port(port):
    """Force release a UDP port before binding"""
    try:
        # Find and kill anything holding the port
        result = subprocess.run(
            ['lsof', '-i', f'udp:{port}', '-t'],
            capture_output=True, text=True)
        pids = result.stdout.strip().split('\n')
        for pid in pids:
            if pid and pid != str(os.getpid()):
                try:
                    subprocess.run(['kill', '-9', pid])
                    print(f"[SKYWATCH] Released port {port} (PID {pid})")
                except:
                    pass
    except:
        pass

if __name__ == '__main__':
    free_port(14555)
    print("[SKYWATCH] Port 14555 cleared")
