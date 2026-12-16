"""Exercise all projection directions, recomputation and resumable loss scaling."""
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
from tempfile import TemporaryDirectory
import numpy as np

def run(root, op, *args, **env):
    output = sp.check_output(['build/forge', op, root, *map(str, args)],
                             env={**os.environ, **env}, text=True)
    if op == 'dump':
        return float(output), np.split(np.fromfile(root/'probe.bin', offset=64,
                                                    dtype='<f4')[:-2], 2)[1]
    return [json.loads(s) for s in output.splitlines()]

with TemporaryDirectory() as work:
    root = Path(work)
    sp.run(['python3', 'training/prepare.py', 'training/corpus.txt', root], check=True)
    config = root/'config'
    config.write_text('32 2 1 80 4 320 32 80 2 0.003 42\n')
    reference, grads = run(root,'dump',FORGE_PRECISION='fp32')
    for mode,tol in [('fp32',1e-5), ('fp16',.005), ('bf16',.04)]:
        loss, actual = run(root,'dump',FORGE_PRECISION=mode,FORGE_RECOMPUTE='1')
        error = np.linalg.norm(actual-grads)/np.linalg.norm(grads)
        assert abs(loss-reference)<tol and error<tol, (loss, error)
        print(mode,'loss',loss,'relative gradient L2 error',error)
    direct = run(root,'train',1)[0]
    (root/'state.bin').unlink()
    first = run(root,'train',1,FORGE_RECOMPUTE='1',FORGE_PRECISION='fp16',
                FORGE_INITIAL_SCALE='16777216')[0]
    print('overflow retries',first['overflow_retries'],'arena peak',direct['peak_bytes'],first['peak_bytes'])
    assert first['overflow_retries']>0 and first['peak_bytes']<direct['peak_bytes']
    resumed = run(root,'train',2,FORGE_RECOMPUTE='1')[-1]
    assert resumed['step']==2 and resumed['loss_scale']<=first['loss_scale']
    bad = sp.run(['build/forge','train',root,'3'],capture_output=True,
                 env={**os.environ,'FORGE_PRECISION':'bf16'})
    assert bad.returncode and b'precision mismatch' in bad.stderr
