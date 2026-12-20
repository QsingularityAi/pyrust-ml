# Reproducing the measurements

Run commands from the repository root. The Python drivers supply the
reference models, deterministic fixtures and a local Chromium harness.
They are optional and are not imported by the runtime.

Use Python 3.13 with OpenMP, Node 24 and a WebGPU-capable Chromium.
The full comparison requires ARM64 macOS for the native addon.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r benchmarks/requirements.txt
python -m playwright install chromium
python benchmarks/transform_bench.py
```

The repeated-call driver fits each model once. It records default return
time, eager return time, and the cost of reading every element. It checks
all values against the flat representation and the reference estimator.

For the complete comparison, first run `npm run build:native`. Start
`npm start` in a second terminal. Install Playwright for Node as described
in CONTRIBUTING.md. Then run the following.

```sh
npm run test:browser
node ml/throughput.mjs
python benchmarks/run_all.py
```

The runner overwrites benchmark JSON files, the log and report under ml/.
Use a clean branch. To also compare the previous version's predictions,
pass the path to its benchmarks directory as the only argument to run_all.py.
The original recorded commands use the earlier ml/ directory layout.
See [the report](../ml/BENCHMARKS.md) for timings and methodology.

## GaussianNB release comparison

On ARM64 macOS, build the native addon in both the current checkout and
a separate checkout of v0.1.0. Then run the following from this checkout.

```sh
python benchmarks/gaussian_parity.py /path/to/v0.1.0
```

This compares every binary prediction for both fixture sizes and reports
the median of seven fresh Node processes per build. These additional
timings are independent of the main 68 comparisons.
