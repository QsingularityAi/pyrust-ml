# PyRust ML automatic backend benchmarks

## Direct measurements against scikit-learn

| Runtime | Output | Small fit | Small prediction | Large fit | Large prediction | Total faster |
|---|---|---:|---:|---:|---:|---:|
| Chromium | Default rows | 18/18 | 16/16 | 18/18 | 16/16 | 68/68 |
| Chromium | Matrix | 18/18 | 16/16 | 18/18 | 16/16 | 68/68 |
| Node ARM64 | Default rows | 18/18 | 16/16 | 18/18 | 16/16 | 68/68 |
| Node ARM64 | Matrix | 18/18 | 16/16 | 18/18 | 16/16 | 68/68 |

These runs called backend **auto** directly for each fit and prediction.
The selector uses algorithm and workload thresholds from earlier measurements
and the available hardware. It sees no scikit-learn timings or answers.
Routing, input validation, inference, readback and result construction are
inside the timers. The Node runner loads the input before timing. It uses
local WebAssembly and the ARM64 addon. Chromium has WebAssembly and WebGPU.
Model construction and transport to the reference harness are outside the timers.
The 68 comparisons cover two sizes, each with 18 fits and 16 predictions or
transforms. The two clustering methods without prediction contribute only fit.
Matrix mode changes the two transform outputs to contiguous storage. The
other measurements are shared. Each matrix value was checked against its
corresponding default row value. The selector does not change the output format.

### GaussianNB on Node ARM64

Auto used native prediction. The following times include input validation
and label construction. The speedup compares the current Node Auto median
with scikit-learn in the same run. The previous release column is a separate
historical run. Short calls can vary significantly between processes.

| Queries | Features | Previous Node Auto ms | Node Auto ms | sklearn ms | Speedup | Node accuracy | sklearn accuracy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 8 | 0.1093 | 0.0126 | 0.0920 | 7.28× | 0.914063 | 0.914063 |
| 16384 | 16 | 0.7738 | 0.1828 | 0.9440 | 5.16× | 0.933044 | 0.933044 |

### Repeated default transforms on one fitted model

Each time below is the median call time in milliseconds for 16,384 rows
with 16 input features. Each model was fitted once. The test used three
warmup rounds and eleven measured rounds of three calls on the same
batch. Auto ran in Chromium. Both builds create large row views on demand
and compute every number on every call.

| Estimator | Previous auto | Current auto | sklearn | Speedup | Maximum absolute error vs sklearn |
|---|---:|---:|---:|---:|---:|
| PCA | 0.1133 | 0.1117 | 0.1427 | 1.28× | 2.861e-6 |
| StandardScaler | 0.1433 | 0.1450 | 0.1902 | 1.31× | 4.768e-7 |

For batches of at least 4,096 rows, the returned array is a Proxy.
Reading a row creates its writable Float32Array view on demand. The
timer above ends at promise resolution. It includes validation, numerical
computation and the result buffer. It excludes subsequent row access.
No fit-time reservation or cached prediction is used. PCA component
signs are aligned for comparison with scikit-learn.

### Cost of consuming the entire result

These supplementary browser auto measurements compare the default with
the explicit eager option. The read columns include transformation and
a JavaScript loop summing every value. They are separate from the 68
comparisons. Use eager output for a full scan or structured cloning.

| Estimator | Default return | Eager return | Default + read | Eager + read |
|---|---:|---:|---:|---:|
| PCA | 0.1117 | 0.3100 | 0.8650 | 0.5300 |
| StandardScaler | 0.1450 | 0.3883 | 0.9683 | 0.6133 |

### Quality against the prior release

Chromium matched 36/36 aggregate quality metrics exactly against the prior auto run.

Node ARM64 matched 36/36 aggregate quality metrics exactly against the prior auto run.

The following browser models also ran against the prior release on the same held-out queries.

- LinearRegression exact 512 / 512, max absolute change 0.0
- LogisticRegression exact 512 / 512, max absolute change 0
- LinearSVC exact 512 / 512, max absolute change 0
- DecisionTreeRegressor exact 512 / 512, max absolute change 0.0
- GradientBoostingClassifier exact 512 / 512, max absolute change 0
- GaussianNB exact 512 / 512, max absolute change 0
- StandardScaler bitwise identical default values 262144
- PCA bitwise identical default values 32768

Speed wins do not imply parity with scikit-learn accuracy. PyRust uses
different estimators, including binned trees and different classifier solvers.
The quality tables include accuracy, R², clustering agreement and maximum
transform error. Small timing differences can change between runs.

### Small automatic selections

Times in milliseconds are fit / predict. For PCA and StandardScaler
the third time is matrix output. The route columns are fit / predict.

| Estimator | sklearn | Browser route | Browser auto | Node route | Node auto |
|---|---:|---|---:|---|---:|
| LinearRegression | 0.2484 / 0.0369 | cpu / cpu | 0.0400 / 0.0250 | native / native | 0.0510 / 0.0192 |
| LogisticRegression | 0.9153 / 0.0647 | cpu / cpu | 0.3950 / 0.0050 | native / native | 0.3104 / 0.0178 |
| LinearSVC | 0.4621 / 0.0612 | cpu / cpu | 0.1350 / 0.0200 | native / native | 0.2570 / 0.0230 |
| DecisionTreeClassifier | 1.7216 / 0.0517 | cpu / cpu | 0.1900 / 0.0350 | native / native | 0.4197 / 0.0347 |
| DecisionTreeRegressor | 1.9403 / 0.0647 | cpu / cpu | 0.4850 / 0.0300 | native / native | 1.0128 / 0.0344 |
| RandomForestClassifier | 9.4626 / 0.5519 | cpu / cpu | 1.6400 / 0.3900 | cpu / native | 2.6174 / 0.3609 |
| RandomForestRegressor | 19.6747 / 0.7129 | cpu / cpu | 6.4850 / 0.3100 | native / native | 8.1958 / 0.2246 |
| GradientBoostingClassifier | 20.0499 / 0.1937 | cpu / cpu | 1.8750 / 0.1050 | native / native | 2.5359 / 0.1410 |
| GradientBoostingRegressor | 19.6174 / 0.1927 | cpu / cpu | 2.2850 / 0.0900 | native / native | 2.4840 / 0.0955 |
| KNeighborsClassifier | 0.2747 / 1.0107 | cpu / cpu | 0.0150 / 0.3100 | native / native | 0.0405 / 0.3387 |
| KNeighborsRegressor | 0.1859 / 0.7897 | cpu / cpu | 0.0150 / 0.2850 | native / native | 0.0405 / 0.4335 |
| GaussianNB | 0.3718 / 0.0920 | cpu / cpu | 0.0600 / 0.0350 | native / native | 0.0615 / 0.0126 |
| StandardScaler | 0.3530 / 0.0677 | cpu / cpu | 0.0100 / 0.0300 / 0.0050 | native / native | 0.0132 / 0.0293 / 0.0125 |
| PCA | 0.1230 / 0.0412 | cpu / cpu | 0.0250 / 0.0150 / 0.0050 | native / native | 0.0465 / 0.0396 / 0.0100 |
| DBSCAN | 0.6652 / — | cpu / — | 0.6200 / — | native / — | 0.2025 / — |
| AgglomerativeClustering | 0.6712 / — | cpu / — | 0.5750 / — | native / — | 0.5303 / — |
| KMeans | 0.5187 / 0.1165 | cpu / cpu | 0.0750 / 0.0200 | native / native | 0.0548 / 0.0140 |
| NearestCentroid | 0.5095 / 0.4548 | cpu / cpu | 0.1150 / 0.0300 | native / native | 0.1242 / 0.0334 |

### Large automatic selections

Times in milliseconds are fit / predict. For PCA and StandardScaler
the third time is matrix output. The route columns are fit / predict.

| Estimator | sklearn | Browser route | Browser auto | Node route | Node auto |
|---|---:|---|---:|---|---:|
| LinearRegression | 7.9958 / 0.1597 | cpu / cpu | 2.0650 / 0.1150 | native / native | 1.8220 / 0.0653 |
| LogisticRegression | 19.2095 / 0.2089 | gpu / cpu | 7.3450 / 0.1100 | native / native | 15.4350 / 0.0984 |
| LinearSVC | 33.4210 / 0.6173 | gpu / cpu | 5.3650 / 0.1000 | native / native | 15.1052 / 0.2207 |
| DecisionTreeClassifier | 430.4381 / 0.9224 | gpu / cpu | 20.8050 / 0.4200 | native / native | 16.8225 / 0.3342 |
| DecisionTreeRegressor | 396.6197 / 1.0135 | gpu / cpu | 24.6850 / 0.5100 | native / native | 17.0072 / 0.3311 |
| RandomForestClassifier | 1137.8080 / 9.7963 | cpu / gpu | 142.7350 / 1.5800 | native / native | 108.8463 / 1.6227 |
| RandomForestRegressor | 3776.8320 / 13.0550 | cpu / cpu | 358.1000 / 2.2900 | native / native | 245.6114 / 1.1281 |
| GradientBoostingClassifier | 3753.8125 / 3.9498 | cpu / cpu | 199.7800 / 0.9750 | native / native | 144.4386 / 0.6395 |
| GradientBoostingRegressor | 3783.8455 / 3.5861 | cpu / cpu | 199.9750 / 0.9250 | native / native | 141.2284 / 0.5041 |
| KNeighborsClassifier | 0.7872 / 12.9939 | cpu / cpu | 0.2200 / 6.1050 | native / native | 0.1795 / 5.0032 |
| KNeighborsRegressor | 0.2310 / 12.4472 | cpu / cpu | 0.1500 / 6.0150 | native / native | 0.1010 / 4.9375 |
| GaussianNB | 4.4491 / 0.9440 | cpu / cpu | 1.9300 / 0.5200 | native / native | 1.7733 / 0.1828 |
| StandardScaler | 3.7805 / 0.3443 | cpu / cpu | 0.6000 / 0.1500 / 0.1550 | native / native | 0.6205 / 0.1751 / 0.1035 |
| PCA | 0.7690 / 0.2338 | cpu / cpu | 0.5050 / 0.1050 / 0.1100 | native / native | 0.3465 / 0.0882 / 0.0734 |
| DBSCAN | 57.7456 / — | gpu / — | 22.2400 / — | native / — | 15.3708 / — |
| AgglomerativeClustering | 112.4134 / — | gpu / — | 17.9950 / — | native / — | 67.0463 / — |
| KMeans | 6.3943 / 0.5279 | cpu / cpu | 2.1550 / 0.1900 | native / native | 2.6255 / 0.1870 |
| NearestCentroid | 13.1261 / 1.3823 | cpu / cpu | 6.9700 / 0.7300 | native / native | 8.1282 / 0.3665 |

## Fixed backends and retrospective comparison


| Backend | Small fit | Small predict or transform | Large fit | Large predict or transform |
|---|---:|---:|---:|---:|
| Browser CPU | 18/18 | 16/16 | 18/18 | 16/16 |
| Browser GPU | 10/18 | 2/16 | 17/18 | 7/16 |
| Node ARM64 | 18/18 | 16/16 | 18/18 | 16/16 |
| Fastest browser backend per operation | 18/18 | 16/16 | 18/18 | 16/16 |
| Fastest of all three per operation | 18/18 | 16/16 | 18/18 | 16/16 |

A win means a lower median elapsed time, regardless of score. The last two
rows select the fastest measurement retrospectively. They describe no
automatic dispatch policy. DBSCAN and single linkage have no predict API.
PCA and StandardScaler return fresh arrays with typed rows created on access for large batches.

Measured on Apple Silicon, Node 24.18.0, Chromium 161.0.8219.4 with 12
logical processors, Apple Metal 3 and scikit-learn 1.10.0. Times are
milliseconds. Each estimator used one warmup and three timed fits and
predictions on contiguous float32 data. Timings include input checks, device
transfers, computation and creating results. They exclude environment startup,
fixture loading, initial kernel compilation and cross-process serialization.
Small differences can reverse between runs. The native backend uses Node,
compiled C, NEON and libdispatch. WebGPU models also use CPU work. See
[backend details](README.md).

The original 16-model large suite had 32/32 CPU and GPU quality
measurements unchanged from [the prior build](previous-results.json).

The two added centroid tests use separate held-out inputs. Model
implementations differ from scikit-learn, including histogram splits,
forest voting and linear classifier solvers. See the scores below before
choosing a backend.

For reference, retrospectively taking the fastest fixed backend for each operation, default rows won
**68/68**. Opting into contiguous matrices for PCA and
StandardScaler won **68/68**. Both comparisons include
the same 36 training and 32 prediction or transform operations. Neither
counts the separate booster, throughput or direct C measurements.
Across the two sizes and three PyRust backends, 108/108
aggregate quality results matched the prior release exactly.

## Results by output format

| Backend | Default wins out of 68 | Matrix wins out of 68 |
|---|---:|---:|
| Browser CPU | 68 | 68 |
| WebGPU | 36 | 36 |
| Native | 68 | 68 |
| Fastest measured per operation | 68 | 68 |

## Contiguous matrix option

These are fresh results from transform(X, {output: 'matrix'}), with the
same inputs and warmup count as the default comparison. A DenseMatrix
has a complete row-major Float32Array and shape. It skips creation of an
array of typed row objects. Row access via row(i) is outside this timing.
The benchmark checked every value against the default output for each
backend. No destination reuse or previous prediction was used.

| Model | Queries × features | sklearn | CPU | GPU | Node ARM64 |
|---|---:|---:|---:|---:|---:|
| StandardScaler | 512 × 8 | 0.0677 | 0.0050 | 0.3050 | 0.0068 |
| PCA | 512 × 8 | 0.0412 | 0.0050 | 0.2500 | 0.0078 |
| StandardScaler | 16384 × 16 | 0.3443 | 0.1500 | 0.7000 | 0.1296 |
| PCA | 16384 × 16 | 0.2338 | 0.1050 | 0.5800 | 0.1082 |

## Large default transforms across releases

These timings come from the separate repeated-call benchmark, with one
fit followed by multiple rounds of transform calls. They use the original
array of row views. Training and allocating fixtures are excluded.

| Model | Prior CPU | Current CPU | Prior GPU | Current GPU | Browser auto | Current sklearn |
|---|---:|---:|---:|---:|---:|---:|
| PCA | 0.1083 | 0.1083 | 0.5267 | 0.5867 | 0.1117 | 0.1427 |
| StandardScaler | 0.1400 | 0.1400 | 0.6933 | 0.6733 | 0.1450 | 0.1902 |

## Small WebGPU comparison

The two runs used identical fixtures. The before and after timings include
validation and returning the output. Variability is significant at this scale.

| Model | Prior fit | Current fit | Prior predict | Current predict |
|---|---:|---:|---:|---:|
| LinearRegression | 0.7100 | 0.5850 | 0.3150 | 0.2800 |
| LogisticRegression | 2.1850 | 2.1500 | 0.5050 | 0.3000 |
| LinearSVC | 1.9700 | 1.9250 | 0.2750 | 0.3200 |
| DecisionTreeClassifier | 0.9600 | 0.6550 | 0.5400 | 0.3300 |
| DecisionTreeRegressor | 1.0500 | 0.9700 | 0.5400 | 0.5300 |
| RandomForestClassifier | 2.2350 | 2.2450 | 0.8950 | 0.6850 |
| RandomForestRegressor | 7.4400 | 6.9000 | 0.7700 | 0.7650 |
| GradientBoostingClassifier | 2.5100 | 2.3600 | 0.6200 | 0.5800 |
| GradientBoostingRegressor | 2.5400 | 2.5100 | 0.6650 | 0.6250 |
| KNeighborsClassifier | 0.0150 | 0.0150 | 0.6800 | 0.6950 |
| KNeighborsRegressor | 0.0100 | 0.0100 | 0.9600 | 1.0450 |
| GaussianNB | 0.6900 | 0.8400 | 0.2600 | 0.2650 |
| StandardScaler | 0.3450 | 0.3550 | 0.6500 | 0.2600 |
| PCA | 0.3550 | 0.3650 | 0.2700 | 0.2750 |
| DBSCAN | 0.8350 | 0.5600 | — | — |
| AgglomerativeClustering | 5.6800 | 3.9500 | — | — |
| KMeans | 0.5900 | 0.5900 | 0.2950 | 0.3050 |
| NearestCentroid | 0.1050 | 0.1100 | 0.2650 | 0.3950 |

A one-float WebGPU round trip took 0.1890 ms.
Creating 16,384 row views over existing buffers took
0.3467 ms at width two and
0.2550 ms at width 16. These are separate controls
that can overlap during a real call. The following throughput test times
16 concurrent batches of 512 rows each. The cost per batch is the total
time divided by 16. The default benchmark above measures individual calls.

| WebGPU model | Sequential ms | Concurrent ms per batch |
|---|---:|---:|
| PCA | 0.2238 | 0.0222 |
| StandardScaler | 0.2019 | 0.0228 |
| LinearRegression | 0.1972 | 0.0409 |
| LogisticRegression | 0.1722 | 0.0297 |
| LinearSVC | 0.1750 | 0.0291 |
| RandomForestRegressor | 0.2550 | 0.0525 |

## Small timings

Dimensions are training rows / query rows / features. Each timing pair is fit / predict.

| Model | Dimensions | sklearn | CPU | GPU | Node ARM64 |
|---|---:|---:|---:|---:|---:|
| LinearRegression | 1024 / 512 / 8 | 0.2484 / 0.0369 | 0.0700 / 0.0150 | 0.5850 / 0.2800 | 0.0547 / 0.0145 |
| LogisticRegression | 1024 / 512 / 8 | 0.9153 / 0.0647 | 0.3900 / 0.0150 | 2.1500 / 0.3000 | 0.3080 / 0.0210 |
| LinearSVC | 1024 / 512 / 8 | 0.4621 / 0.0612 | 0.1250 / 0.0150 | 1.9250 / 0.3200 | 0.2677 / 0.0242 |
| DecisionTreeClassifier | 1024 / 512 / 8 | 1.7216 / 0.0517 | 0.5050 / 0.0500 | 0.6550 / 0.3300 | 0.4273 / 0.0304 |
| DecisionTreeRegressor | 1024 / 512 / 8 | 1.9403 / 0.0647 | 0.8800 / 0.0300 | 0.9700 / 0.5300 | 1.1253 / 0.0344 |
| RandomForestClassifier | 1024 / 512 / 8 | 9.4626 / 0.5519 | 1.7100 / 0.3750 | 2.2450 / 0.6850 | 3.8423 / 0.3842 |
| RandomForestRegressor | 1024 / 512 / 8 | 19.6747 / 0.7129 | 6.4600 / 0.3100 | 6.9000 / 0.7650 | 8.1364 / 0.2265 |
| GradientBoostingClassifier | 1024 / 512 / 8 | 20.0499 / 0.1937 | 1.9200 / 0.1050 | 2.3600 / 0.5800 | 2.6183 / 0.1045 |
| GradientBoostingRegressor | 1024 / 512 / 8 | 19.6174 / 0.1927 | 2.0200 / 0.0900 | 2.5100 / 0.6250 | 2.4239 / 0.1049 |
| KNeighborsClassifier | 1024 / 512 / 8 | 0.2747 / 1.0107 | 0.0200 / 0.3350 | 0.0150 / 0.6950 | 0.0429 / 0.3291 |
| KNeighborsRegressor | 1024 / 512 / 8 | 0.1859 / 0.7897 | 0.0100 / 0.2800 | 0.0100 / 1.0450 | 0.0306 / 0.3216 |
| GaussianNB | 1024 / 512 / 8 | 0.3718 / 0.0920 | 0.0650 / 0.0300 | 0.8400 / 0.2650 | 0.0720 / 0.0181 |
| StandardScaler | 1024 / 512 / 8 | 0.3530 / 0.0677 | 0.0200 / 0.0250 | 0.3550 / 0.2600 | 0.0109 / 0.0258 |
| PCA | 1024 / 512 / 8 | 0.1230 / 0.0412 | 0.1000 / 0.0150 | 0.3650 / 0.2750 | 0.0236 / 0.0302 |
| DBSCAN | 512 / 0 / 6 | 0.6652 / — | 0.5350 / — | 0.5600 / — | 0.2003 / — |
| AgglomerativeClustering | 512 / 0 / 6 | 0.6712 / — | 0.5700 / — | 3.9500 / — | 0.5103 / — |
| KMeans | 1024 / 512 / 8 | 0.5187 / 0.1165 | 0.1050 / 0.0250 | 0.5900 / 0.3050 | 0.0533 / 0.0091 |
| NearestCentroid | 1024 / 512 / 8 | 0.5095 / 0.4548 | 0.1350 / 0.0250 | 0.1100 / 0.3950 | 0.1245 / 0.0342 |

### Small quality

Classifiers use accuracy, regressors R² and the two transductive clustering
models adjusted Rand agreement with sklearn. KMeans and NearestCentroid
show exact label agreement with sklearn. Transforms show maximum absolute
error, lower is better, with PCA component signs aligned.

| Model | sklearn | CPU | GPU | Node ARM64 | Browser auto | Node auto |
|---|---:|---:|---:|---:|---:|---:|
| LinearRegression | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| LogisticRegression | 0.988281 | 0.980469 | 0.980469 | 0.980469 | 0.980469 | 0.980469 |
| LinearSVC | 0.992188 | 0.968750 | 0.968750 | 0.968750 | 0.968750 | 0.968750 |
| DecisionTreeClassifier | 0.919922 | 0.919922 | 0.919922 | 0.919922 | 0.919922 | 0.919922 |
| DecisionTreeRegressor | 0.937722 | 0.939776 | 0.939776 | 0.939776 | 0.939776 | 0.939776 |
| RandomForestClassifier | 0.939453 | 0.925781 | 0.925781 | 0.925781 | 0.925781 | 0.925781 |
| RandomForestRegressor | 0.975481 | 0.972007 | 0.972007 | 0.972007 | 0.972007 | 0.972007 |
| GradientBoostingClassifier | 0.919922 | 0.892578 | 0.892578 | 0.892578 | 0.892578 | 0.892578 |
| GradientBoostingRegressor | 0.907303 | 0.904153 | 0.904153 | 0.904153 | 0.904153 | 0.904153 |
| KNeighborsClassifier | 0.816406 | 0.816406 | 0.816406 | 0.816406 | 0.816406 | 0.816406 |
| KNeighborsRegressor | 0.748087 | 0.748087 | 0.748087 | 0.748087 | 0.748087 | 0.748087 |
| GaussianNB | 0.914063 | 0.914063 | 0.914063 | 0.914063 | 0.914063 | 0.914063 |
| StandardScaler | 0.000e+0 | 2.384e-7 | 4.768e-7 | 2.384e-7 | 2.384e-7 | 2.384e-7 |
| PCA | 0.000e+0 | 1.431e-6 | 9.537e-7 | 1.431e-6 | 1.431e-6 | 1.431e-6 |
| DBSCAN | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| AgglomerativeClustering | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| KMeans | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| NearestCentroid | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |

## Large timings

Dimensions are training rows / query rows / features. Each timing pair is fit / predict.

| Model | Dimensions | sklearn | CPU | GPU | Node ARM64 |
|---|---:|---:|---:|---:|---:|
| LinearRegression | 65536 / 16384 / 16 | 7.9958 / 0.1597 | 2.1250 / 0.1000 | 2.7050 / 0.7400 | 1.9948 / 0.0591 |
| LogisticRegression | 65536 / 16384 / 16 | 19.2095 / 0.2089 | 16.9000 / 0.0700 | 6.1350 / 0.9350 | 15.0291 / 0.0985 |
| LinearSVC | 65536 / 16384 / 16 | 33.4210 / 0.6173 | 13.5250 / 0.0900 | 5.6900 / 0.6800 | 14.1852 / 0.0996 |
| DecisionTreeClassifier | 65536 / 16384 / 16 | 430.4381 / 0.9224 | 24.5100 / 0.5100 | 20.3200 / 1.1350 | 17.2243 / 0.3092 |
| DecisionTreeRegressor | 65536 / 16384 / 16 | 396.6197 / 1.0135 | 27.1550 / 0.7950 | 26.1100 / 1.3800 | 17.4091 / 0.3542 |
| RandomForestClassifier | 65536 / 16384 / 16 | 1137.8080 / 9.7963 | 145.1250 / 2.2750 | 141.6800 / 1.6050 | 108.1431 / 1.5006 |
| RandomForestRegressor | 65536 / 16384 / 16 | 3776.8320 / 13.0550 | 359.3850 / 2.0650 | 354.6500 / 1.6150 | 249.8537 / 1.1653 |
| GradientBoostingClassifier | 65536 / 16384 / 16 | 3753.8125 / 3.9498 | 199.4950 / 1.0400 | 198.9400 / 1.7000 | 145.6168 / 0.6716 |
| GradientBoostingRegressor | 65536 / 16384 / 16 | 3783.8455 / 3.5861 | 200.5800 / 0.6600 | 192.4800 / 1.4600 | 148.8140 / 0.7464 |
| KNeighborsClassifier | 16384 / 2048 / 16 | 0.7872 / 12.9939 | 0.2150 / 6.0450 | 0.2150 / 7.7200 | 0.1849 / 4.9589 |
| KNeighborsRegressor | 16384 / 2048 / 16 | 0.2310 / 12.4472 | 0.1550 / 5.8150 | 0.1500 / 7.8550 | 0.1046 / 5.0057 |
| GaussianNB | 65536 / 16384 / 16 | 4.4491 / 0.9440 | 1.9300 / 0.5050 | 2.8500 / 1.0200 | 1.9693 / 0.2075 |
| StandardScaler | 65536 / 16384 / 16 | 3.7805 / 0.3443 | 0.5900 / 0.1550 | 2.0400 / 1.0050 | 0.6666 / 0.2030 |
| PCA | 65536 / 16384 / 16 | 0.7690 / 0.2338 | 0.6150 / 0.1050 | 1.5150 / 0.8950 | 0.5085 / 0.0927 |
| DBSCAN | 8192 / 0 / 6 | 57.7456 / — | 35.0150 / — | 24.1250 / — | 15.3830 / — |
| AgglomerativeClustering | 8192 / 0 / 6 | 112.4134 / — | 101.7550 / — | 20.0600 / — | 67.3500 / — |
| KMeans | 65536 / 16384 / 32 | 6.3943 / 0.5279 | 2.1800 / 0.2050 | 4.0700 / 1.2750 | 2.6288 / 0.1823 |
| NearestCentroid | 65536 / 16384 / 32 | 13.1261 / 1.3823 | 6.9300 / 0.4050 | 6.7800 / 1.3550 | 8.3488 / 0.3266 |

### Large quality

Classifiers use accuracy, regressors R² and the two transductive clustering
models adjusted Rand agreement with sklearn. KMeans and NearestCentroid
show exact label agreement with sklearn. Transforms show maximum absolute
error, lower is better, with PCA component signs aligned.

| Model | sklearn | CPU | GPU | Node ARM64 | Browser auto | Node auto |
|---|---:|---:|---:|---:|---:|---:|
| LinearRegression | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| LogisticRegression | 0.998840 | 0.997559 | 0.997559 | 0.997559 | 0.997559 | 0.997559 |
| LinearSVC | 0.998901 | 0.994934 | 0.994934 | 0.994934 | 0.994934 | 0.994934 |
| DecisionTreeClassifier | 0.968872 | 0.971191 | 0.971191 | 0.971191 | 0.971191 | 0.971191 |
| DecisionTreeRegressor | 0.966723 | 0.967347 | 0.967347 | 0.967347 | 0.967347 | 0.967347 |
| RandomForestClassifier | 0.957336 | 0.946472 | 0.946472 | 0.946472 | 0.946472 | 0.946472 |
| RandomForestRegressor | 0.984333 | 0.984542 | 0.984542 | 0.984542 | 0.984542 | 0.984542 |
| GradientBoostingClassifier | 0.931946 | 0.910522 | 0.910522 | 0.910522 | 0.910522 | 0.910522 |
| GradientBoostingRegressor | 0.907396 | 0.907268 | 0.907268 | 0.907268 | 0.907268 | 0.907268 |
| KNeighborsClassifier | 0.843262 | 0.843262 | 0.843262 | 0.843262 | 0.843262 | 0.843262 |
| KNeighborsRegressor | 0.760891 | 0.760891 | 0.760891 | 0.760891 | 0.760891 | 0.760891 |
| GaussianNB | 0.933044 | 0.933044 | 0.933044 | 0.933044 | 0.933044 | 0.933044 |
| StandardScaler | 0.000e+0 | 4.768e-7 | 4.768e-7 | 4.768e-7 | 4.768e-7 | 4.768e-7 |
| PCA | 0.000e+0 | 2.861e-6 | 3.815e-6 | 2.861e-6 | 2.861e-6 | 2.861e-6 |
| DBSCAN | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| AgglomerativeClustering | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| KMeans | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| NearestCentroid | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |

## Separate transform measurements

Steady-state original transform calls use a single fitted model with
three warmup rounds and eleven measured rounds. The separate direct C
test returns contiguous storage and uses a separately timed sklearn
reference. It omits JavaScript result creation. The direct C kernel is
also checked against WebAssembly.

| Model | Rows × columns | sklearn | CPU | GPU | Direct C | Direct C reference |
|---|---:|---:|---:|---:|---:|---:|
| PCA | 512 × 8 | 0.0322 | 0.0137 | 0.2135 | 0.0031 | 0.0462 |
| StandardScaler | 512 × 8 | 0.0358 | 0.0122 | 0.2148 | 0.0028 | 0.0431 |
| PCA | 16384 × 16 | 0.1427 | 0.1083 | 0.5867 | 0.0650 | 0.1424 |
| StandardScaler | 16384 × 16 | 0.1902 | 0.1400 | 0.6733 | 0.0690 | 0.1863 |

## Imported booster predictions

Native engine training and export are separate. PyRust imports the exported
models for inference. The small run uses 512 queries with 8 features. The large run uses 16,384 queries with 16 features. All
predictions are compared to their engine with absolute and relative
tolerance 1e-5.

| Queries | Model | Engine | CPU | GPU | Browser auto | Node ARM64 | Node auto |
|---:|---|---:|---:|---:|---:|---:|---:|
| 512 | xgboost binary | 0.23 | 0.245 | 0.61 | 0.225 | 0.104 | 0.11 |
| 512 | xgboost regression | 0.229 | 0.185 | 0.74 | 0.195 | 0.099 | 0.119 |
| 512 | catboost binary | 0.229 | 0.205 | 0.67 | 0.205 | 0.133 | 0.122 |
| 512 | catboost regression | 0.213 | 0.185 | 0.675 | 0.195 | 0.085 | 0.099 |
| 512 | lightgbm binary | 0.117 | 0.215 | 0.65 | 0.19 | 0.134 | 0.141 |
| 512 | lightgbm regression | 0.112 | 0.18 | 0.705 | 0.18 | 0.088 | 0.093 |
| 16384 | xgboost binary | 0.61 | 1.025 | 1.855 | 0.955 | 0.592 | 0.849 |
| 16384 | xgboost regression | 0.584 | 1.045 | 1.23 | 0.9 | 0.619 | 0.635 |
| 16384 | catboost binary | 2.167 | 0.895 | 1.27 | 0.95 | 0.611 | 0.78 |
| 16384 | catboost regression | 0.7 | 0.935 | 1.23 | 1.05 | 0.636 | 0.687 |
| 16384 | lightgbm binary | 1.06 | 0.95 | 1.225 | 0.88 | 0.61 | 0.854 |
| 16384 | lightgbm regression | 1.281 | 0.88 | 1.185 | 0.915 | 0.617 | 0.63 |

## Additional KMeans tests

These use shared initial centers and predict on the training data.
Each pair reports fit / ordinary prediction in milliseconds.
Prepared prediction reuses a fixed input snapshot.

| Rows × features | Centers | Center scale | sklearn | CPU | GPU | Node ARM64 | Prepared GPU prediction |
|---|---:|---:|---:|---:|---:|---:|---:|
| 65536 × 32 | 16 | 3 | 5.0743 / 0.8104 | 1.9300 / 0.6200 | 3.0800 / 1.4050 | 2.4186 / 0.5354 | 0.4500 |
| 65536 × 64 | 64 | 3 | 8.1034 / 1.7525 | 3.9400 / 1.3450 | 6.9950 / 2.9900 | 4.9218 / 1.1959 | 0.8700 |
| 262144 × 64 | 64 | 3 | 29.3318 / 6.2271 | 15.4000 / 4.9900 | 19.2200 / 10.5200 | 19.0754 / 4.6586 | 1.9300 |
| 65536 × 64 | 128 | 3 | 10.0111 / 2.7253 | 8.9600 / 1.8350 | 7.2200 / 2.4900 | 9.6017 / 1.7312 | 1.0400 |
| 65536 × 64 | 256 | 3 | 15.4155 / 4.9498 | 14.3650 / 3.1700 | 7.5100 / 2.4050 | 14.4788 / 3.1100 | 0.8650 |
| 65536 × 32 | 16 | 0.8 | 8.5638 / 0.8386 | 7.5050 / 0.8900 | 7.6300 / 1.7850 | 13.1218 / 0.8581 | 0.5950 |

## Additional NearestCentroid prediction tests

These use 4 training rows per class. The rows column counts queries.

| Rows × features | Classes | sklearn | CPU | GPU | Node ARM64 |
|---|---:|---:|---:|---:|---:|
| 1024 × 8 | 4 | 0.381 | 0.0180 | 0.2687 | 0.0122 |
| 65536 × 32 | 16 | 3.214 | 1.0100 | 1.7050 | 1.0140 |
| 65536 × 64 | 64 | 6.691 | 2.9950 | 5.0050 | 3.1930 |
| 262144 × 64 | 64 | 26.372 | 11.5800 | 11.4250 | 12.8702 |

## Raw data and reproduction

[Prior small](previous-small-results.json) · [Prior centroids](previous-centroid-results.json)
· [Small](small-results.json) · [Large](large-results.json) · [Centroids](centroid-results.json)
· [Browser transforms](transform-results.json) · [Direct C](native-results.json)
· [Readback and throughput](throughput-results.json) · [Run log](results.txt)

The log includes the additional original small suite, model import tests,
NearestCentroid scaling tests and KMeans checks. See [commands](README.md).
