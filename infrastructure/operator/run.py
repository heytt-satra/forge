"""Launch one supported FP32 training job from a mounted, immutable source."""
import argparse, hashlib, os, pathlib, subprocess, sys

p = argparse.ArgumentParser()
p.add_argument('--source', type=pathlib.Path, required=True)
p.add_argument('--digest', required=True)
p.add_argument('--output', type=pathlib.Path, required=True)
p.add_argument('--model', choices=['tiny','small','large'],required=True)
for key in ('steps','batch','interval'):
    p.add_argument('--'+key, type=int,required=True)
p.add_argument('--rate',type=float,required=True)

def run(a):
    raw = a.source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != a.digest:
        raise ValueError("dataset digest mismatch")
    a.output.mkdir(exist_ok=True,parents=True)
    source = a.output/'input.txt'
    source.write_bytes(raw)
    config = pathlib.Path('models/'+a.model+'.config').read_text().split()
    config[7:10] = map(str,(a.steps,a.batch,a.rate))
    subprocess.run([sys.executable,'training/prepare.py',source,a.output,config[6],config[5]],check=True)
    (a.output/'config').write_text(' '.join(config)+'\n')
    os.execv('build/forge',['build/forge','train',str(a.output),str(a.steps),str(a.interval)])

if __name__=='__main__':
    run(p.parse_args())
