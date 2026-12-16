"""Package only the exact first-party code experiment and built application."""
from pathlib import Path
import io, hashlib, json, os, stat, sys, tarfile, subprocess

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

root=Path('runs/registry')
given=json.loads((root/'release.json').read_text())
job=root/given['ID']
expected=json.loads(Path('benchmarks/code-manifest.json').read_text())
if given['Preset']!='code' or given['Bits']!=8:
    raise SystemExit('expected the INT8 code release')
if json.loads((job/'manifest.json').read_text()) != expected:
    raise SystemExit('only the bundled experiment may be packaged')
for key,file in [('sha256','source'),('train_sha256','train.bin'),('valid_sha256','valid.bin')]:
    if sha(job/file)!=expected[key]:
        raise SystemExit('unexpected dataset bytes')
if (job/'config').read_bytes()!=Path('models/code.config').read_bytes():
    raise SystemExit('model config changed')
history=[json.loads(row) for row in Path('benchmarks/4050-code-512.jsonl').read_text().splitlines()]
meta=json.loads((job/'job.json').read_text())
if meta['History']!=history or meta['Digest']!=expected['sha256'] or meta['Status']!='ready':
    raise SystemExit('experiment does not match the published trace')
if not (Path('dashboard/dist/index.html').is_file() and Path('build/forge').is_file()):
    raise SystemExit('build the application first')
out=Path(sys.argv[1])
out.mkdir(parents=True,exist_ok=True)
archive=out/'forge-linux-x86_64-sm89.tar.gz'
revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
with tarfile.open(archive,'w:gz',compresslevel=3) as tar:
    def add(path,content,mode=0o644):
        info=tarfile.TarInfo('forge/'+str(path))
        info.mode=mode
        info.size=len(content)
        tar.addfile(info,io.BytesIO(content))
    for name in ['build/gateway','build/forge']:
        add(name,Path(name).read_bytes(),0o755)
    for pattern in ['Start-Forge.ps1','README.md','docs/*.md','docs/dashboard.png','benchmarks/*.csv','benchmarks/*.json*','benchmarks/*.sh','benchmarks/*.py','training/prepare.py','training/tune.py','distributed/launch.py',
                    'training/corpus.txt','models/*.config','dashboard/dist/index.html',
                    'dashboard/dist/mark.svg','dashboard/dist/assets/*.js','dashboard/dist/assets/*.css']:
        for file in sorted(Path('.').glob(pattern)):
            if file.is_file() and not file.is_symlink():
                add(file,file.read_bytes())
    for name in ['train.bin','valid.bin','manifest.json','state.bin','source','config']:
        add(job/name,(job/name).read_bytes(),0o600)
    add(job/'job.json',json.dumps({k:meta[k] for k in ['ID','Digest','Preset','History','Created','Status','Attempts','Priority']}).encode(),0o600)
    given['Previous']=None
    add(root/'release.json',json.dumps(given).encode(),0o600)
    add('REVISION',(revision+'\n').encode())
    add('start.sh',b'#!/bin/sh\nset -eu\ncd "$(dirname "$0")"\nexec ./build/gateway\n',0o755)
checksum=sha(archive)
(out/'SHA256SUMS').write_text(checksum+'  '+archive.name+'\n')
print(revision,archive,archive.stat().st_size,checksum)
