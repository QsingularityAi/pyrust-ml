# PyRust ML

Browser classification, regression, clustering and preprocessing. Run from the project root with
`node ml/serve.mjs` and visit
[the playground](http://127.0.0.1:8082/). The prebuilt files can also be hosted
on HTTPS. No Python runtime, network inference service or npm dependencies are needed.
For deployment copy the runtime .mjs files and both .wasm files together.
For shared-memory CPU acceleration
serve the page with these response headers, as ml/serve.mjs does.

```http
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

Check that crossOriginIsolated is true in your browser. Without isolation the
CPU backend uses one Wasm instance. Allow same-origin module workers in your
site's content security policy.

```js
import {NearestCentroid, KMeans} from './index.mjs'

const X = [[0,0], [1,1], [8,9], [9,8]]
const model = new NearestCentroid({backend:'auto'})
await model.fit(X, ['small','small','large','large'])
console.log(await model.predict([[1,2], [9,9]])) // ['small','large']
console.log(model.backend_) // actual prediction backend

const km = new KMeans({nClusters:2, maxIter:100, backend:'cpu'})
console.log(await km.fitPredict(X)) // Uint32Array [0,0,1,1]
console.log(km.centers_, km.n_iter_)
```

Pass rectangular finite rows or a flat row-major Float32Array with constructor
option nFeatures for training. Prediction uses the fitted width. Scale large
features to avoid overflow. Treat fitted arrays as read-only. NearestCentroid
uses Euclidean distance, uniform priors and sorted numeric or string labels.
KMeans starts at the first row, adds farthest points, retains empty centers
and stops at stable assignments or maxIter. Its initialization differs from
scikit-learn defaults. centers_ stores contiguous rows in both models.

## Automatic backend selection

The default backend is now `auto`. It chooses again for every fit and
query, so one model can use different backends for training and inference.
Passing `backend: 'cpu'`, `'gpu'` or `'native'` pins the implementation.
Inspect the fitted estimator after awaiting the operation.

```js
import {PCA, LogisticRegression} from './ml/index.mjs'

const model = new LogisticRegression({backend: 'auto'})
await model.fit(training, labels)
const predictions = await model.predict(queries)
console.log(model.fitBackend_, model.predictBackend_)

const pca = await new PCA({nComponents: 2}).fit(training)
const scores = await pca.transform(queries, {output: 'matrix'})
console.log(scores.shape, pca.backend_)
```

On automatic models, backend is the requested policy. backend_ is the
last completed implementation. fitBackend_ and predictBackend_ record
the last successful fit and query, respectively. Transformations count as
queries. A new fit resets predictBackend_. Concurrent operations have
independent backend choices. Read the last-completed fields after awaiting
the relevant operation. KMeans uses the fit choice throughout its Lloyd loop.
Imported boosters route only prediction. Pipelines select per step.

[The routing rules](auto.mjs) use prior timing measurements on Apple Silicon,
the algorithm, row and feature counts, model size and runtime capabilities.
They estimate the fastest path without trial fitting on user data or timing
other backends during a request. The best crossover varies across hardware.
Cold module loading and GPU shader compilation can cost more than warm runs.

* In a browser, small jobs use Wasm SIMD to avoid GPU submission latency.
  Larger binary classifiers, decision-tree grids, classification forest
  traversal and clustering can select WebGPU. KNN and centroid assignment
  also consider worker availability, comparisons and device limits.
* On macOS ARM64, Node 24 loads the local addon when available. Small
  classification forests use CPU for fitting and native prediction.
  Shared input buffers and installations missing the addon use CPU.
  Node reads the local Wasm module directly, without a browser server.
* Auto retries GPU execution failures on CPU. Invalid inputs still fail.
  Pinning a backend disables this retry. Explicit native requires the
  Apple Silicon build. Native code is unavailable in a normal web page.

The default transform returns independently owned typed rows. Request
matrix output explicitly for the low-allocation path. Both measurements
appear separately in the [benchmark report](BENCHMARKS.md).

### Centroid implementations

The CPU backend uses tiles of four rows and 16 centers, and starts up to 12
workers for tiled jobs of at least 4 million operations. Concurrent calls can
fall back to single-thread SIMD while the pool is busy. GPU shaders specialize
common feature widths and reuse one idle set of buffers. All calls read fresh
features and centers. Keep inputs unchanged until each promise resolves.
Both paths recheck close distances in double precision when the runner-up
is within 0.001% of the best squared distance. Ties select the first center.
Frequent near ties can increase prediction time. In the browser Wasm seeds K-means and updates centroids. JavaScript computes NearestCentroid means. Prediction and repeated
K-means assignments run on the selected backend. Large fits can block the UI.
Use a worker for interactive applications.

## ARM64 native backend

On Apple Silicon with Node 24 and the macOS command line developer tools,
build and test from the project root.

```sh
node ml/build.mjs --native
node ml/native_test.mjs
```

The build expects Node headers under the installation's include/node
directory. Set NODE_INCLUDE to the directory containing node_api.h if needed.
Only the macOS ARM64 release archive includes a prebuilt pyrust.node.
The Git checkout and portable packages require a local build for native use. The addon
uses Node-API, Clang, NEON and libdispatch. Python and Zig are unnecessary
for this target. The existing Wasm build still uses Zig.

```js
import {RandomForestClassifier} from './ml/index.mjs'
const model = new RandomForestClassifier({backend:'native', nEstimators:15})
await model.fit([[1,0],[2,0],[8,1],[9,1]], ['a','a','b','b'])
console.log(await model.predict([[1,0],[9,1]]))
```

Pin native on an estimator or pipeline step to force the addon. The
browser continues to use WebAssembly or WebGPU. Native calls run synchronously
inside the asynchronous estimator methods and can block the Node event loop.
A worker thread is useful for long fits. Use ordinary Float32Array storage
or nested numeric rows. The native boundary rejects shared buffers.
Models and final decisions still use JavaScript. The following table lists
what crosses into compiled code. Arithmetic kernels use SIMD where applicable.
Data-dependent traversal, search and branching also use scalar code.

| Estimators | Native operations |
|---|---|
| LinearRegression | Feature means, centered Gram matrix, target cross-products and projection. Cholesky and QR fallback run in JS |
| LogisticRegression and LinearSVC | Binary gradients and updates, multiclass projections and prediction scores |
| Decision trees and random forests | Binning, large binary and regression node split search, packed traversal and votes |
| Gradient boosting | Binning, residuals, large node split search and ensemble traversal |
| Imported XGBoost, LightGBM and CatBoost | Packed tree inference only. Their original engines still train the models |
| KNeighborsClassifier and KNeighborsRegressor | Validated training copy and parallel top-k search |
| GaussianNB | Class moments and Gaussian scores. ARM64 evaluates both classes in parallel for binary models |
| KMeans and NearestCentroid | Centroid reductions, assignments, KMeans seeding and separation checks |
| DBSCAN and AgglomerativeClustering | Radius graph or blocked distances and Prim's single-linkage spanning tree |
| StandardScaler and PCA | Scaling statistics, centered scatter, scaling and projection. Native Jacobi eigendecomposition up to 512 features, JS for larger matrices |

The separate plain C interface in native.h remains a two-transform API.
The full estimator backend is accessed through Node. See the
[optimization details](OPTIMIZATION.md) and [measured results](BENCHMARKS.md).

## Browser estimators

Use [the benchmark report](BENCHMARKS.md) to compare training, prediction
and quality on the same input data. This is an experimental dense numeric
framework. Browser APIs use asynchronous fit, predict, transform and fitPredict
as applicable. Constructors take a single options object. For manual control set the backend on each
pipeline step individually. Explicit GPU requests need WebGPU and fail if
unavailable. The GPU paths are hybrid.

- Linear regression and PCA use GPU cross products with CPU factorization.
  Binary logistic regression and SVM run gradient steps on device.
  Multiclass training offloads projections. StandardScaler and GaussianNB
  offload reductions and prediction or transformation.
- Trees use 128 equal-width bins per feature. GPU training accelerates
  binning. CPU histogram scans choose splits. This changes the candidate
  thresholds relative to exact CART. Prediction traverses flattened trees
  on the selected backend.
- KNN stores rows at fit time. Prediction uses parallel Wasm or GPU search
  with CPU merging and voting. WebGPU supports up to 128 neighbors.
- DBSCAN computes neighborhood bitmaps before CPU cluster expansion.
  Single linkage uses Prim on CPU or parallel Boruvka edge searches on GPU.
- WebGPU input and output buffers must fit device storage limits. Scaling
  features helps avoid precision loss and overflow in float32 kernels.

| Estimator | Algorithm and key options |
|---|---|
| LinearRegression | Centered least squares with Cholesky and QR fallback. Requires full column rank and more rows than features. |
| LogisticRegression | Multiclass softmax, predictProba, maxIter, learningRate, l2 |
| LinearSVC | Linear one-vs-rest hinge-loss SVM, maxIter, learningRate, l2 |
| DecisionTreeClassifier / DecisionTreeRegressor | CART, maxDepth |
| RandomForestClassifier / RandomForestRegressor | Bootstrap aggregation, maxDepth, nEstimators, seed. Classification uses majority vote. |
| GradientBoostingClassifier / GradientBoostingRegressor | Binary logistic or squared-error residual trees, maxDepth, nEstimators, learningRate |
| KNeighborsClassifier / KNeighborsRegressor | Exact Euclidean search, uniform weights, nNeighbors |
| GaussianNB | Per-class Gaussian likelihood with diagonal variance |
| DBSCAN | Euclidean neighborhoods, eps, minSamples, noise label −1 |
| AgglomerativeClustering | Single linkage, nClusters, children_, distances_ |
| PCA | Covariance eigendecomposition, nComponents, components_, explainedVariance_ |
| StandardScaler | Training means and population standard deviations |
| Pipeline | Ordered transformers followed by one predictor |
| BoostedModel | Numeric binary or regression trees from the three native formats below |

### Dense PCA and scaling

Every default transform validates its input and computes every value
before resolving. The result owns a fresh buffer. Calling transform
again never reuses that storage, even for the same input. See
[repeated transform timings](BENCHMARKS.md#repeated-default-transforms-on-one-fitted-model).

For fewer than 4,096 rows the default creates every Float32Array view
immediately. Larger results use an Array Proxy. Reading a row creates and
retains its view. Repeated indexing gives the same writable object.
Large default results cannot be passed directly to structuredClone or
postMessage. For worker transfer or full scans, request eager output.

```js
const rows = await scaler.transform(batch)
console.log(rows[0][0], rows.at(-1)[0])
const eager = await scaler.transform(batch, {output: 'eager'})
worker.postMessage(eager)
```

For repeated fixed-size calls, use an explicit destination. Every successful
write replaces its previous values. The outer array is frozen and the typed
rows are writable. Keep the destination and input unchanged until completion.

```js
const rows = model.createOutput(512) // fitted PCA or StandardScaler
await model.transformInto(firstBatch, rows)
await model.transformInto(nextBatch, rows)
```

Compatible requests like `Promise.all(batches.map(x => model.transform(x)))`
can share a GPU dispatch and readback. Results retain independent storage.
Run `node ml/throughput.mjs` with the same setup as the browser checks to
measure throughput and readback costs. See [optimization notes](OPTIMIZATION.md)
for limits, the Rattle analysis and optional native ARM64 build.

For a contiguous result with shape metadata, pass the matrix option.
Every call allocates its own buffer and computes and validates all values
before resolving. The matrix is accepted by other PyRust estimators, so
a chain of operations can avoid repeatedly splitting and packing rows.

```js
import {StandardScaler, PCA} from './index.mjs'
const training = [[0,0,1], [1,2,3], [2,1,1], [4,3,7]]
const scaler = await new StandardScaler().fit(training)
const scaled = await scaler.transform(training, {output:'matrix'})
const pca = await new PCA({nComponents:2}).fit(scaled)
const projected = await pca.transform(scaled, {output:'matrix'})
console.log(projected.shape, projected.values, projected.row(1))
```

A DenseMatrix owns a writable Float32Array in values. Its shape is a
frozen pair of row and column counts. Calling row(i) constructs a typed
view of the same buffer. Changing that view also changes values.

`transform(X)` returns an array
of row views. `transformFlat(X)` returns all the same computed values in one
contiguous row-major Float32Array. The latter avoids allocating one typed
array object per row. Both read the input on each call, validate values and
return independently owned output. For PCA the width is nComponents.
For StandardScaler it is the original feature count.

```js
import {PCA} from './index.mjs'
const pca = new PCA({nComponents:2, backend:'cpu'})
await pca.fit([[0,0,1], [1,2,3], [2,1,1], [4,3,7]])
const scores = await pca.transformFlat([[1,1,2], [3,1,4]])
console.log(scores.subarray(2,4)) // second projected row
```

On sufficiently large inputs, isolated pages use CPU workers to compute
centered covariance blocks in double precision. Merging includes the correction
for differences between block means. The single-thread path uses the same
Wasm kernels. The GPU path uses float32 tile products with float64 final
reduction. Both use a CPU eigensolver. The two-component CPU projection
shares centering and range checks between both dot products. GPU dispatch and
readback can dominate narrow outputs. KNN stores validated copies of the data
and targets at fit time, even when GPU search is selected.

### From raw rows to predictions

Fit preprocessing on training data only. Use the fitted pipeline for new rows.
Logistic regression and LinearSVC use full-batch updates and benefit from scaling.

```js
import {Pipeline, StandardScaler, PCA, LogisticRegression} from './index.mjs'
const pipe = new Pipeline([
  new StandardScaler(),
  new PCA({nComponents: 2}),
  new LogisticRegression({maxIter: 100})
])
const X = [[-2,0],[-1,0],[1,0],[2,0],[0,5],[0,6]]
await pipe.fit(X, ['a','a','b','b','c','c'])
console.log(await pipe.predict([[-1,0],[2,0],[0,5]]))
```

Use fitPredict(X) on DBSCAN or AgglomerativeClustering to label the supplied
samples. Both require quadratic distance work. Dense DBSCAN neighborhoods
can consume quadratic memory. Start with modest datasets. PCA uses a dense
feature covariance matrix. Keep large CPU fits in a dedicated worker.

### K-means acceleration

Pass init as k rows or a contiguous Float32Array of k × d elements to control
initialization. Otherwise PyRust selects farthest-first centers. Within a fit
the runtime can keep features resident, incrementally revise changed cluster
sums and skip a full search when a candidate is provably within half the
minimum center separation. A prefix search only proposes candidates.
Near ties and unverified candidates still receive a full comparison.

```js
import {KMeans} from './index.mjs'
const km = new KMeans({nClusters:2, backend:'gpu', init:[[0,0],[9,9]]})
await km.fit([[0,0],[1,1],[8,9],[9,8]])
console.log(await km.predict([[2,2],[8,8]]))
const snapshot = km.prepare([[2,2],[8,8]])
console.log(await snapshot.predict())
```

prepare makes a private copy of the queries. Each predict recomputes labels
against the current fitted centers. Subsequent calls can reuse the upload
until another call replaces the scratch buffers. Use ordinary predict for
changing data. Treat fitted arrays as read-only.

### Native XGBoost, LightGBM and CatBoost models

Use numeric, single-output models. A browser can read a native XGBoost
gbtree JSON file, a LightGBM text model or JSON dump, or a symmetric-tree
CatBoost JSON file directly. There is no intermediate Python conversion.
Supply task 'binary' or 'regression' and maintain training feature order.
The tested objectives are binary logistic / squared error, LightGBM binary
with sigmoid 1 / regression, and CatBoost Logloss / RMSE. Use finite numeric
features. Categorical splits, missing values and multiclass exports are
outside the importer. The previous compact BoostedModel format still works.

```js
import {importBooster} from './index.mjs'
const raw = await (await fetch('./model.json')).text()
const ensemble = importBooster('xgboost', raw, {task:'binary', backend:'gpu'})
const prediction = await ensemble.predict([Array(ensemble.nFeatures_).fill(0)])
```

Training an upstream model requires its own engine. PyRust ML does not
reimplement those trainers. For browser-local training use the separate
GradientBoostingClassifier or GradientBoostingRegressor.

### Build and verify without Python

The included Wasm files are ready to run. To rebuild use Node 24 and standalone
Zig 0.17.1 on PATH, or set ZIG to the Zig executable. The Node build recognizes
the limited two-input PyRust syntax used by these ML kernels. The general
PyRust compiler is separate. Zig compiles the generated expressions and C
reductions to Wasm SIMD. The browser loads no npm packages.

```sh
node ml/build.mjs
node ml/serve.mjs
```

For automated CPU/GPU checks, keep the server running and use Node Playwright
in a separate terminal. GPU tests need a WebGPU-capable Chromium installation.

```sh
npm install --no-save playwright@1.66.1
npx playwright install chromium
node ml/check.mjs
```

For a Python-free timing run, execute this in the playground's developer console.
It generates its own fixtures and reports browser timings only.

```js
const {profile} = await import('./profile.mjs')
console.table(await profile({backend:'cpu'}))
console.table(await profile({backend:'gpu'}))
```

### Optional reference benchmarks in the full workspace

The comparison harness uses Python to execute actual scikit-learn and
external booster baselines. Only the full source distribution includes those
scripts. The Python-free ML package contains their measured results. The
following commands assume Python 3.13 with OpenMP available on this Mac.

```sh
python -m pip install -r benchmarks/requirements.txt
python -m playwright install chromium
python benchmarks/transform_bench.py
python benchmarks/large_bench.py
python benchmarks/booster_bench.py
python benchmarks/suite_bench.py
python benchmarks/kmeans_bench.py
python benchmarks/bench.py
```

For the complete ARM64 comparisons, first build the native addon and run
the browser throughput driver as described above. Then use these reference
commands from the project root.

```sh
python benchmarks/large_bench.py --native --small
python benchmarks/large_bench.py --native
python benchmarks/centroid_bench.py
python benchmarks/booster_bench.py --native --small
python benchmarks/booster_bench.py --native
python benchmarks/kmeans_bench.py --native
python benchmarks/bench.py --native
python benchmarks/native_bench.py
```

The raw test logs are saved in results.txt for this release. The summary
generator reads results.txt and the JSON timings. Preserve previous-results.json
as the comparison baseline. To regenerate the summary after capturing fresh
logs and timings, run `node ml/report.mjs`.

### Browser prediction parity

With the full reference harness installed, compare a previous distribution
against this checkout using the same small benchmark fixture in Chromium.

```sh
python benchmarks/browser_parity.py /path/to/previous/benchmarks
```

The previous directory must include its Python benchmark harness. This
checks every held-out prediction for six small workloads and compares
every float32 byte of both large default transform outputs.
It requires exact classifier labels and allows at most 1e-6 absolute
change for regression. Aggregate scores across both dataset sizes are
reported separately in [BENCHMARKS.md](BENCHMARKS.md).
