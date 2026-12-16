"""Import an owned, completed CLI run into an offline local registry."""
import argparse, datetime, fcntl, hashlib, json, math, os, pathlib, secrets
import shutil, subprocess, tempfile

def sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def register(run,registry,preset):
    config = (run/'config').read_text().split()
    if config != pathlib.Path('models/'+preset+'.config').read_text().split():
        raise ValueError('config differs from preset')
    manifest = json.loads((run/'manifest.json').read_text())
    if sha(run/'source') != manifest['sha256']:
        raise ValueError('source digest mismatch')
    for split in ('train','valid'):
        if sha(run/(split+'.bin')) != manifest[split+'_sha256']:
            raise ValueError('token digest mismatch')
    history = [json.loads(x) for x in (run/'history.jsonl').read_text().splitlines()]
    if not history or history[-1]['step'] != int(config[7]) or not all(
        math.isfinite(value) for event in history for value in event.values()):
        raise ValueError('incomplete run')
    if any(a['step']>=b['step'] for a,b in zip(history,history[1:])):
        raise ValueError('history steps out of order')
    env = dict(os.environ,FORGE_BITS='32',FORGE_MB='512')
    loss = float(subprocess.check_output(['build/forge','eval',run],env=env).split()[0])
    if not math.isclose(loss, history[-1]['validation'],abs_tol=1e-4):
        raise ValueError('checkpoint does not match final validation')
    rid = secrets.token_hex(8)
    created=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%f000Z')
    meta=dict(ID=rid,Status='ready',Digest=manifest['sha256'],Preset=preset,
              Created=created,History=history,Attempts=1,Priority=0)
    registry.mkdir(parents=True,exist_ok=True)
    with open(registry/'lock','a') as f:
        fcntl.flock(f,fcntl.LOCK_EX | fcntl.LOCK_NB)
        with tempfile.TemporaryDirectory(dir=registry.parent) as tmp:
            path=pathlib.Path(tmp)/rid
            path.mkdir()
            for name in ['manifest.json','state.bin','config','train.bin','valid.bin','source']:
                shutil.copyfile(run/name,path/name)
            (path/'job.json').write_text(json.dumps(meta,allow_nan=False))
            os.rename(path,registry/rid)
    print(rid)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=pathlib.Path)
    parser.add_argument('--preset',choices=['tiny','code'],default='code')
    args=parser.parse_args()
    register(args.run,pathlib.Path('runs/registry'),args.preset)
