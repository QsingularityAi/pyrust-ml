"""Compare Node Auto GaussianNB with another built PyRust ML checkout."""
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

import numpy as np


def predict(root, batch, options):
    runner = root / 'ml' / 'native_runner.mjs'
    raw = subprocess.check_output(['node', str(runner), json.dumps(options)], input=batch)
    _, elapsed, labels, route = json.loads(raw)
    if route != ['native', 'native']:
        raise RuntimeError(f'Build the ARM64 addon in {root} before comparing')
    return elapsed, labels


def compare(previous):
    current = Path(__file__).resolve().parents[1]
    for n, m, d in [(1024, 512, 8), (65536, 16384, 16)]:
        x = np.random.default_rng(301).standard_normal((n+m, d), dtype=np.float32)
        x[:, 4] *= 3
        x[:, 5] *= 2
        y = (2*x[:, 0]-x[:, 1]+0.5*x[:, 2]+0.1*x[:, 3] > 0).astype(np.float32)
        batch = x.tobytes() + y[:n].tobytes()
        options = dict(name='GaussianNB', n=n, m=m, d=d, opts={}, backend='auto')
        timings = [[], []]
        expected = None
        for trial in range(7):
            # Alternate launch order to reduce startup order effects.
            for index in (trial % 2, 1 - trial % 2):
                elapsed, labels = predict((previous, current)[index], batch, options)
                if expected is None:
                    expected = labels
                if len(labels) != m or labels != expected:
                    raise AssertionError(f'GaussianNB label mismatch at {m} queries')
                timings[index].append(elapsed)
        print(f'{m} identical labels, median prediction ms across seven Node processes '
              f'previous {median(timings[0]):.6f}, current {median(timings[1]):.6f}')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python benchmarks/gaussian_parity.py PREVIOUS_CHECKOUT')
    compare(Path(sys.argv[1]).resolve())
