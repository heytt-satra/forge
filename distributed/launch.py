"""Fault-contained data-parallel launcher. One host, one or more CUDA devices."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess as sp
import tempfile
import time


def supervise(args):
    config = (args.run/'config').read_text().split()
    d,h,g,m,l,v,_,steps,acc = map(int,config[:9])
    if not 2 <= args.world <= min(8,acc) or not 0 < args.interval <= steps:
        raise ValueError('choose 2..8 workers, at most the configured accumulation count')
    count=2*d*v+l*(2*d+2*d*d+2*d*(d//h)*g+3*d*m)+d
    devices=args.devices.split(',')
    if len(devices) not in (1,args.world) or not all(x.isdigit() for x in devices):
        raise ValueError('pass one shared GPU index or one GPU index per worker')
    killed=False
    with (args.run/'ring.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for attempt in range(3):
            children=[]
            with tempfile.NamedTemporaryFile(dir='/dev/shm',prefix='forge-ring-') as shared:
                os.posix_fallocate(shared.fileno(),0,4096+4*(count+1)*args.world)
                try:
                    for rank in range(args.world):
                        env=dict(os.environ,FORGE_RANK=str(rank),FORGE_WORLD=str(args.world),
                                 FORGE_RING=shared.name,CUDA_VISIBLE_DEVICES=devices[rank%len(devices)])
                        children.append(sp.Popen(['build/forge','train',args.run,str(steps),
                                                  str(args.interval)],env=env))
                    while None in [p.poll() for p in children]:
                        if any(p.returncode not in (0,None) for p in children):
                            break
                        if args.kill_once and not killed and (args.run/'state.bin').exists():
                            children[-1].kill()
                            killed=True
                        time.sleep(.015)
                    if all(p.poll()==0 for p in children):
                        return
                finally:
                    for p in children:
                        if p.poll() is None:
                            p.kill()
                        p.wait()
            print(f'collective aborted on attempt {attempt+1}, restarting from last checkpoint',file=__import__('sys').stderr)
        raise RuntimeError('rank group failed three attempts')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('--world',type=int,default=2)
    p.add_argument('--devices',default='0')
    p.add_argument('--interval',type=int,default=10)
    p.add_argument('--kill-once',action='store_true')
    supervise(p.parse_args())
