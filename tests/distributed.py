import json
from pathlib import Path
import shutil, subprocess as sp, tempfile, sys
import numpy as np

with tempfile.TemporaryDirectory() as tmp:
    ref=Path(tmp)/'ref'
    sp.run([sys.executable,'training/prepare.py','training/corpus.txt',ref],check=True)
    (ref/'config').write_text('32 2 1 80 1 320 32 30 3 0.003 42\n')
    def checkpoint(root):
        return np.fromfile(root/'state.bin',dtype='<f4',offset=64)[:-2]
    for size in [2,3]:
        target=Path(tmp)/str(size)
        shutil.copytree(ref,target)
        result=sp.run([sys.executable,'distributed/launch.py',target,'--world',str(size),
                       '--interval','5','--kill-once'],check=True,capture_output=True,text=True,timeout=120)
        assert 'restarting' in result.stderr
        assert json.loads(result.stdout.splitlines()[-1])['step']==30
    sp.run(['build/forge','train',ref,'30','5'],check=True,stdout=sp.DEVNULL)
    for size in [2,3]:
        a,b=checkpoint(ref),checkpoint(Path(tmp)/str(size))
        print('workers',size,'max difference',abs(a-b).max())
        np.testing.assert_allclose(a,b,atol=2e-5,rtol=1e-4)
