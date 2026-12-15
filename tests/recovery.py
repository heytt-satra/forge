"""Kill a real trainer, resume with intact moments and reject corrupt artifacts."""
import json, os, shutil, subprocess as sp, tempfile
from pathlib import Path
import numpy as np

with tempfile.TemporaryDirectory() as d:
    a,b = (Path(d)/s for s in ('clean','killed'))
    sp.run(['python3','training/prepare.py','training/corpus.txt',a],check=True)
    (a/'config').write_text('32 2 1 80 1 320 32 30 2 0.003 42\n')
    shutil.copytree(a,b)
    cmd = ['build/forge','train']
    sp.run(cmd+[a,'30','5'],check=True,stdout=sp.DEVNULL)
    child = sp.Popen(cmd+[b,'30','5'], stdout=sp.PIPE)
    while True:
        event = json.loads(child.stdout.readline())
        if event['step'] >= 10:
            child.kill()
            child.wait()
            break
    resumed = sp.check_output(cmd+[b,'30','5']).splitlines()
    assert 10 < json.loads(resumed[0])['step'] <= 20
    def weights(root):
        return np.fromfile(root/'state.bin',dtype='<f4',offset=64)[:-2]
    x,y = weights(a),weights(b)
    np.testing.assert_allclose(x,y,rtol=2e-4,atol=1e-5)
    print('resume max_abs',abs(x-y).max())
    with open(b/'state.bin','r+b') as f:
        f.seek(256)
        byte = f.read(1)
        f.seek(256)
        f.write(bytes([byte[0]^1]))
    bad = sp.run(cmd+[b],capture_output=True)
    assert bad.returncode and b'checksum' in bad.stderr
    low = sp.run(['build/forge','dump',a],env=dict(os.environ,FORGE_MB='1'),capture_output=True)
    assert low.returncode and b'OOM' in low.stderr
    sp.run(['build/forge','dump',a],env=dict(os.environ,FORGE_MB='1',FORGE_SPILL='1'),check=True)
    sp.run(['build/forge','check-cache',a],check=True)
    print('corruption rejected, pool exhaustion and managed overflow tested')
