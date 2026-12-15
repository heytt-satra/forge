"""Median per batch, paired ratio to vendor baseline, and optional 5% gate."""
import csv, sys, statistics as s, collections, math

def read(path):
    rows = collections.defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            pair = float(row['forge_ms']),float(row['cublas_ms'])
            if not all(math.isfinite(x) and x>0 for x in pair):
                raise ValueError('invalid timing')
            rows[int(row['n'])].append(pair)
    if not rows or min(map(len,rows.values()))<9:
        raise ValueError('insufficient replicates')
    return rows

current = read(sys.argv[1])
previous = read(sys.argv[2]) if len(sys.argv)>2 else None
if previous and previous.keys()!=current.keys():
    raise ValueError('shape mismatch')
failed = False
for n, samples in current.items():
    median = s.median(x for x,_ in samples)
    mad = s.median(abs(x-median) for x,_ in samples)
    ratio = s.median(y/x for x,y in samples)
    print(f'{n}: {median:.5f} ms MAD {mad:.5f}, {ratio:.1%} of cuBLAS throughput')
    if previous and median > 1.05*s.median(x for x,_ in previous[n]):
        failed = True
        print(f'{n}: regression > 5%')
sys.exit(int(failed))
