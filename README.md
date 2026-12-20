# PyRust ML

Train models and make predictions locally in a browser or Node.js. PyRust ML
provides an asynchronous, scikit-learn-style API for tabular data. It ships
with WebAssembly SIMD kernels and supports WebGPU. On Apple Silicon, Node
can also use an optional native addon.

[API guide](ml/README.md) · [Benchmark results](ml/BENCHMARKS.md) · [Contributing](CONTRIBUTING.md) · [MIT license](LICENSE)

## Run the playground

Use Node.js 22.3 or newer. The checked-in browser build runs without Python,
a package install, or a build step.

```sh
git clone https://github.com/QsingularityAi/pyrust-ml.git
cd pyrust-ml
npm start
```

Open [the local playground](http://127.0.0.1:8082/). The server sets
the isolation headers required for parallel Wasm workers. For local Node
usage, run `npm run example` in a second terminal.

For Apple Silicon, the [macOS ARM64 release archive](https://github.com/QsingularityAi/pyrust-ml/releases/tag/v0.1.1)
includes the native addon. Run `npm run test:native` after extraction.
The portable archive runs on Wasm until you build the optional addon.

## Fit a classifier

Run this in the playground's browser console. From a Node file in the
repository root, change the import to `./ml/index.mjs`.

```js
const {StandardScaler, NearestCentroid} = await import('./index.mjs')
const train = [[0, 0], [1, 1], [8, 9], [9, 8]]
const labels = ['small', 'small', 'large', 'large']
const scaler = await new StandardScaler().fit(train)
const model = await new NearestCentroid({backend: 'auto'}).fit(
  await scaler.transform(train), labels
)
const query = await scaler.transform([[1, 2], [9, 9]])
console.log(await model.predict(query)) // ['small', 'large']
console.log(model.fitBackend_, model.predictBackend_)
```

For large inputs, supply a row-major Float32Array and set `nFeatures`
when constructing the estimator. Inputs must be rectangular and finite.

## Repeated transforms

Fit a StandardScaler or PCA once and call `await model.transform(batch)`
for each batch. Every result has its own writable storage. All numbers are
computed before the promise resolves. The default returns an array of
Float32Array rows.

| Access pattern | Call |
|---|---|
| Read selected rows | `await model.transform(batch)` |
| Iterate over every row or send to a worker | `await model.transform(batch, {output: 'eager'})` |
| Use a flat buffer | `await model.transformFlat(batch)` |
| Reuse a fixed-size destination | `await model.transformInto(batch, destination)` |

At 4,096 rows or more, the default array is a Proxy that creates each
typed view on first access. Use eager output for structuredClone and
postMessage. The [benchmark report](ml/BENCHMARKS.md) separates return
time from the cost of reading every value. Results depend on browser,
device, data and estimator settings. Model accuracy can differ from
scikit-learn.

## Models

| Task | Implementations |
|---|---|
| Classification | LogisticRegression, LinearSVC, GaussianNB, NearestCentroid, KNeighborsClassifier |
| Regression | LinearRegression, KNeighborsRegressor |
| Classification and regression | Decision trees, random forests, gradient boosting |
| Clustering | KMeans, DBSCAN, single-linkage AgglomerativeClustering |
| Preprocessing | StandardScaler, PCA, Pipeline |
| Import for inference | Numeric XGBoost, LightGBM and symmetric CatBoost models |

The upstream booster engines train their own export formats. See
[model limitations and import examples](ml/README.md). Auto selects a
backend separately for fit and prediction. Explicit CPU, GPU and native
options are available for controlled comparisons.

## Development

```sh
npm test
npm run example
```

To rebuild Wasm, install Zig 0.17.1 and run `npm run build`. To build the
optional native addon on ARM64 macOS, install the Apple command line tools
and Node headers, then run `npm run build:native` and `npm run test:native`.

- [ml/](ml/) contains the runtime, kernels, playground and browser test modules.
- [examples/](examples/) contains a runnable classification and PCA example.
- [tests/](tests/) contains the portable Node test entry point.
- [benchmarks/](benchmarks/) contains optional Python reference drivers.
- [Architecture](docs/architecture.md) explains where changes belong.
- [Contribution guide](CONTRIBUTING.md) covers testing and pull requests.
