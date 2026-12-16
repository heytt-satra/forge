"""Cross-check the paged protocol against isolated autoregressive generation."""
import os, random, subprocess as sp, sys
from pathlib import Path
model = Path(sys.argv[1] if len(sys.argv)>1 else 'runs/tiny')
rng=random.Random(127)
base=list(range(8))
for bits in [32,8,4]:
    def launch(op):
        binary=['build/forge',op,str(model)]
        if op=='paged' and os.environ.get('MEMCHECK'):
            binary=['compute-sanitizer','--log-file',f'build/mem-paged-{bits}.txt','--error-exitcode','9',*binary]
        p=sp.Popen(binary,stdin=sp.PIPE,stdout=sp.PIPE,text=True,
                   env=dict(os.environ,FORGE_BITS=str(bits),FORGE_MB='512'))
        assert p.stdout.readline().strip()=='ready'
        return p
    ref=launch('serve')
    worker=launch('paged')
    active={}
    def tell(p,s):
        print(s,file=p.stdin,flush=True)
    for tick in range(70):
        chunks=[]
        for slot in range(8):
            if slot in active and rng.random()<.11:
                del active[slot]  # Cancellation before the next decode tick.
            if slot in active:
                chunks.append(f'{slot} 0')
            elif rng.random()<.7:
                prompt=(base if tick<20 else [rng.randrange(256) for _ in base])
                prompt=prompt+[rng.randrange(256) for _ in range(rng.randrange(1,17))]
                n=rng.randrange(1,9)
                rest=' '.join(map(str,[1 if slot%2 else 3,tick*8+slot,320,*prompt]))
                tell(ref,f'{n} {rest}')
                active[slot]=[int(ref.stdout.readline()) for _ in range(n)]
                chunks.append(f'{slot} {len(prompt)} {rest}')
        tell(worker,' '.join([str(len(chunks)),*chunks]))
        hits,live,cap,*tokens=map(int,worker.stdout.readline().split())
        assert 0<=live<=cap and len(tokens)==len(active)
        for slot,token in zip(sorted(active),tokens):
            assert token==active[slot].pop(0),(tick,slot,token,bits)
            if not active[slot]:
                del active[slot]
    assert hits>0
    for p in [worker,ref]:
        p.stdin.close()
        assert p.wait(timeout=30)==0
    print(f'{bits} bit, 70 ragged batches, {hits} prefix pages reused')
