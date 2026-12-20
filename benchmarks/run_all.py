"""Run the ten reference comparisons and rebuild the Markdown report."""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
commands = [
    'large_bench.py --small --native', 'large_bench.py --native',
    'centroid_bench.py', 'booster_bench.py --small --native',
    'booster_bench.py --native', 'suite_bench.py', 'kmeans_bench.py --native',
    'bench.py --native', 'transform_bench.py', 'native_bench.py',
]
runs = [command.split() for command in commands]
if len(sys.argv) == 2:
    runs.append(['browser_parity.py', str(Path(sys.argv[1]).resolve())])
elif len(sys.argv) > 2:
    raise SystemExit('Usage: python benchmarks/run_all.py [previous-benchmarks-directory]')
log = []
for script, *flags in runs:
    path = 'benchmarks/' + script
    shown = ['PREVIOUS'] if script == 'browser_parity.py' else flags
    title = ' '.join(['$ python', path, *shown])
    print(title, flush=True)
    output = subprocess.check_output([sys.executable, path, *flags], cwd=root, text=True)
    log.extend([title, output])
(root / 'ml/results.txt').write_text('\n'.join(log), encoding='utf-8')
subprocess.run(['node', 'ml/report.mjs'], cwd=root, check=True)
