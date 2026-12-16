"""Prepare a new local adaptation or distillation run. Reuse the source BPE."""
import argparse, json, subprocess, hashlib, struct, os
from pathlib import Path
from prepare import merge

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def main(args):
    manifest=json.loads((args.base/'manifest.json').read_text())
    config=(args.base/'config').read_text().split()
    if args.mode=='distill':
        config=Path('models/tiny.config').read_text().split()
    if int(config[5])!=manifest['vocab']:
        raise ValueError("vocabulary mismatch")
    raw=args.data.read_bytes()
    if not 512<=len(raw)<=4*1024*1024 or b'\0' in raw:
        raise ValueError("invalid UTF-8 dataset size or NUL")
    raw.decode('utf8')
    if not 1<=args.steps<=100000 or not 0<args.lr<=.1:
        raise ValueError("training bounds")
    split=int(len(raw)*.9)
    manifest.update(sha256=hashlib.sha256(raw).hexdigest(),split=split)
    config[7:10]=[str(args.steps),'1',str(args.lr)]
    args.output.mkdir(parents=True,exist_ok=False)
    for name,x in [('train',raw[:split]),('valid',raw[split:])]:
        tokens=list(x)
        for i,(a,b) in enumerate(manifest['merges']):
            tokens=merge(tokens,a,b,i+256)
        if len(tokens)<=int(config[6]):
            raise ValueError('not enough tokens for context')
        path=args.output/(name+'.bin')
        path.write_bytes(struct.pack(f'<{len(tokens)}i',*tokens))
        manifest[name+'_sha256']=sha(path)
        manifest[name]=len(tokens)
    (args.output/'manifest.json').write_text(json.dumps(manifest,sort_keys=True))
    (args.output/'source').write_bytes(raw)
    (args.output/'config').write_text(' '.join(config)+'\n')
    recipe=dict(mode=args.mode,base_sha256=sha(args.base/'state.bin'),
                data_sha256=manifest['sha256'],rank=args.rank if args.mode=='adapt' else None,
                teacher_fraction=.5 if args.mode=='distill' else None)
    with (args.output/'history.jsonl').open('w') as history:
        subprocess.run(['build/forge',args.mode,args.output,args.base,str(args.rank)],
                       check=True,stdout=history)
    if args.mode=='adapt':
        recipe.update(adapter_sha256=sha(args.output/'adapter.bin'))
    recipe.update(checkpoint_sha256=sha(args.output/'state.bin'))
    (args.output/'recipe.json').write_text(json.dumps(recipe,indent=2))
    print((args.output/'history.jsonl').read_text().splitlines()[-1])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['adapt','distill'])
    for name in ['base','data','output']:
        p.add_argument(name,type=Path)
    p.add_argument('--rank',type=int,default=4)
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--lr',type=float,default=.002)
    main(p.parse_args())
