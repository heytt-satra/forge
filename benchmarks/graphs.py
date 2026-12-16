"""Paired wall-clock timings. Include transfers, sampling and local pipe I/O."""
from contextlib import ExitStack
import argparse
import json
import os
import random
import statistics
import subprocess
import time
from pathlib import Path


def run(worker):
    start = time.perf_counter_ns()
    lines = []
    for step in range(16):
        rows = [f"{s} 1 1 42 320 {105+s}" if step == 0 else f"{s} 0" for s in range(4)]
        print("4", *rows, file=worker.stdin, flush=True)
        response = list(map(int, worker.stdout.readline().split()))
        assert len(response) == 7
        lines.append(response[3:])
    return (time.perf_counter_ns() - start) / 1e6, lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    if os.getenv("FORGE_SPILL"):
        raise SystemExit("Graph replay requires the fixed arena")
    samples = []
    with ExitStack() as stack:
        workers = []
        for flag in ("0", "1"):
            p = stack.enter_context(subprocess.Popen(
                ["build/forge", "paged", args.model], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, text=True,
                env=dict(os.environ, FORGE_BITS="8", FORGE_MB="256", FORGE_GRAPHS=flag)))
            assert p.stdout.readline().strip() == "ready"
            workers.append(p)
        for i in range(36):
            pair = [None, None]
            for mode in (i % 2, 1 - i % 2):
                pair[mode] = run(workers[mode])
            assert pair[0][1] == pair[1][1]
            if i >= 6:
                samples.append([round(t, 4) for t, _ in pair])
        for p in workers:
            p.stdin.close()
            assert p.wait(timeout=15) == 0
    change = [100*(b/a-1) for a, b in samples]
    rng = random.Random(42)
    med = statistics.median
    boot = sorted(med(rng.choices(change, k=len(change))) for _ in range(5000))
    print(json.dumps(dict(batch=4, steps=16, bits=8, warmup_pairs=6,
        config=(args.model/"config").read_text().strip(),
        eager_ms=med([a for a, _ in samples]), graph_ms=med([b for _, b in samples]),
        paired_median_change_pct=round(med(change), 3),
        bootstrap_95_pct=[round(boot[i], 3) for i in (125, 4874)],
        eager_graph_ms=samples), indent=2))


if __name__ == "__main__":
    main()
