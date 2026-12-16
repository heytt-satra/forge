"""Deterministic byte BPE fitted only on the chronological training prefix."""
from collections import Counter
import hashlib, json, pathlib, struct, sys


def merge(xs, a, b, token):
    out = []
    i = 0
    while i < len(xs):
        if i+1 < len(xs) and xs[i] == a and xs[i+1] == b:
            out.append(token)
            i += 2
        else:
            out.append(xs[i])
            i += 1
    return out


def prepare(raw, out, context=32, limit=320):
    if not 512 <= len(raw) <= 4*1024*1024 or b'\0' in raw:
        raise ValueError("expected 512 B to 4 MiB of UTF-8 text without NUL")
    raw.decode("utf-8")
    split = int(.9 * len(raw))
    train, valid = list(raw[:split]), list(raw[split:])
    merges = []
    for token in range(256, limit):
        pairs = Counter(zip(train, train[1:]))
        if not pairs:
            break
        (a, b), count = pairs.most_common(1)[0]
        if count < 2:
            break
        merges.append([a, b])
        train, valid = (merge(x, a, b, token) for x in (train, valid))
    if min(len(train), len(valid)) <= context:
        raise ValueError("need more tokens in both splits for this context")
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(sha256=hashlib.sha256(raw).hexdigest(), split=split,
                    train=len(train), valid=len(valid), merges=merges, vocab=limit)
    for name, data in [('train', train), ('valid', valid)]:
        buf = struct.pack('<%di' % len(data), *data)
        (out / (name+'.bin')).write_bytes(buf)
        manifest[name+'_sha256'] = hashlib.sha256(buf).hexdigest()
    (out/'manifest.tmp').write_text(json.dumps(manifest, sort_keys=True))
    (out/'manifest.tmp').replace(out/'manifest.json')
    return manifest


if __name__ == '__main__':
    prepare(pathlib.Path(sys.argv[1]).read_bytes(), pathlib.Path(sys.argv[2]),
            *map(int, sys.argv[3:]))
