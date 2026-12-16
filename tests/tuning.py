"""Verify factors and exported checkpoints independently of the CUDA merge."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

base = Path(sys.argv[1])
original = (base / 'state.bin').read_bytes()
digest = hashlib.sha256(original).hexdigest()
with tempfile.TemporaryDirectory(dir='runs') as tmp:
    for mode in ['adapt', 'distill']:
        out = Path(tmp) / mode
        subprocess.run([sys.executable, 'training/tune.py', mode, base,
                        'training/corpus.txt', out, '--steps', '60'], check=True)
        assert original == (base / 'state.bin').read_bytes()
        recipe = json.loads((out / 'recipe.json').read_text())
        assert recipe['base_sha256'] == digest
        rows = list(map(json.loads, (out / 'history.jsonl').read_text().splitlines()))
        assert rows[-1]['step'] == 60 and all(math.isfinite(r['loss']) for r in rows)
        loss = float(subprocess.check_output(['build/forge', 'eval', out]).split()[0])
        assert abs(rows[-1]['validation'] - loss) < 1e-5
        assert subprocess.run(['build/forge', 'train', out], capture_output=True).returncode != 0
        if mode == 'distill':
            assert rows[-1]['validation'] < rows[0]['validation']
            continue
        assert rows[-1]['trainable'] == 448
        weights = np.frombuffer(original, '<f4', count=31328, offset=64).copy()
        factors = np.fromfile(out / 'adapter.bin', '<f4')
        assert factors.size == 448
        cursor = 0
        for offset, n in [(320*32 + 32, 32), (320*32 + 32 + 32*48, 16)]:
            a = factors[cursor:cursor+128].reshape(32, 4)
            cursor += 128
            b = factors[cursor:cursor+4*n].reshape(4, n)
            cursor += 4*n
            delta = a @ b
            assert np.linalg.norm(delta) > 0
            weights[offset:offset+32*n] += delta.ravel()
        exported = np.fromfile(out / 'state.bin', '<f4', count=31328, offset=64)
        np.testing.assert_allclose(exported, weights, atol=2e-7, rtol=1e-6)
print('frozen base, Q/V merge, export parity and distillation passed')
