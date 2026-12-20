# PyRust ML automatic backend benchmarks

## Direct measurements against scikit-learn

| Runtime | Output | Small fit | Small prediction | Large fit | Large prediction | Total faster |
|---|---|---:|---:|---:|---:|---:|
| Chromium | Default rows | 18/18 | 16/16 | 18/18 | 16/16 | 68/68 |
| Chromium | Matrix | 18/18 | 16/16 | 18/18 | 16/16 | 68/68 |
| Node ARM64 | Default rows | 18/18 | 15/16 | 18/18 | 16/16 | 67/68 |
| Node ARM64 | Matrix | 18/18 | 15/16 | 18/18 | 16/16 | 67/68 |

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

### Repeated default transforms on one fitted model

Each time below is the median call time in milliseconds for 16,384 rows
with 16 input features. Each model was fitted once. The test used three
warmup rounds and eleven measured rounds of three calls on the same
batch. Auto ran in Chromium. The previous release created every row
view before returning. Both releases compute every number on every call.

| Estimator | Previous auto | Current auto | sklearn | Speedup | Maximum absolute error vs sklearn |
|---|---:|---:|---:|---:|---:|
| PCA | 0.3817 | 0.1133 | 0.1370 | 1.21× | 2.861e-6 |
| StandardScaler | 0.3883 | 0.1433 | 0.1875 | 1.31× | 4.768e-7 |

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
| PCA | 0.1133 | 0.3150 | 0.9767 | 0.5350 |
| StandardScaler | 0.1433 | 0.3883 | 0.9483 | 0.6117 |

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
| LinearRegression | 0.2535 / 0.0390 | cpu / cpu | 0.0450 / 0.0200 | native / native | 0.0533 / 0.0256 |
| LogisticRegression | 0.9575 / 0.0687 | cpu / cpu | 0.3850 / 0.0150 | native / native | 0.3476 / 0.0218 |
| LinearSVC | 0.4895 / 0.0603 | cpu / cpu | 0.1350 / 0.0200 | native / native | 0.2795 / 0.0215 |
| DecisionTreeClassifier | 1.9776 / 0.0671 | cpu / cpu | 0.2050 / 0.0350 | native / native | 0.4306 / 0.0435 |
| DecisionTreeRegressor | 2.1191 / 0.0615 | cpu / cpu | 0.4800 / 0.0350 | native / native | 1.1130 / 0.0488 |
| RandomForestClassifier | 10.4682 / 0.6558 | cpu / cpu | 1.7950 / 0.4500 | cpu / native | 2.5941 / 0.4135 |
| RandomForestRegressor | 21.1502 / 0.7917 | cpu / cpu | 6.9000 / 0.3300 | native / native | 8.7798 / 0.2567 |
| GradientBoostingClassifier | 21.5229 / 0.1961 | cpu / cpu | 2.0850 / 0.1150 | native / native | 2.6645 / 0.1124 |
| GradientBoostingRegressor | 21.2294 / 0.2219 | cpu / cpu | 2.0850 / 0.0900 | native / native | 2.5528 / 0.0904 |
| KNeighborsClassifier | 0.3074 / 1.2488 | cpu / cpu | 0.0250 / 0.3050 | native / native | 0.0350 / 0.3697 |
| KNeighborsRegressor | 0.2056 / 0.8911 | cpu / cpu | 0.0150 / 0.3550 | native / native | 0.0445 / 0.3275 |
| GaussianNB | 0.3098 / 0.0741 | cpu / cpu | 0.0500 / 0.0250 | native / native | 0.0574 / 0.1093 |
| StandardScaler | 0.2077 / 0.0606 | cpu / cpu | 0.0100 / 0.0200 / 0.0100 | native / native | 0.0120 / 0.0309 / 0.0100 |
| PCA | 0.1295 / 0.0437 | cpu / cpu | 0.0200 / 0.0150 / 0.0050 | native / native | 0.0333 / 0.0364 / 0.0145 |
| DBSCAN | 0.8261 / — | cpu / — | 0.5300 / — | native / — | 0.2358 / — |
| AgglomerativeClustering | 0.7486 / — | cpu / — | 0.5450 / — | native / — | 0.5581 / — |
| KMeans | 0.5552 / 0.1429 | cpu / cpu | 0.0700 / 0.0200 | native / native | 0.0550 / 0.0112 |
| NearestCentroid | 0.6108 / 0.4919 | cpu / cpu | 0.1150 / 0.0250 | native / native | 0.1220 / 0.0309 |

### Large automatic selections

Times in milliseconds are fit / predict. For PCA and StandardScaler
the third time is matrix output. The route columns are fit / predict.

| Estimator | sklearn | Browser route | Browser auto | Node route | Node auto |
|---|---:|---|---:|---|---:|
| LinearRegression | 7.9380 / 0.1819 | cpu / cpu | 2.0900 / 0.1100 | native / native | 1.9751 / 0.0525 |
| LogisticRegression | 19.0684 / 0.2178 | gpu / cpu | 8.0850 / 0.0950 | native / native | 14.2205 / 0.1005 |
| LinearSVC | 30.7878 / 0.5020 | gpu / cpu | 8.1800 / 0.0950 | native / native | 13.1325 / 0.1013 |
| DecisionTreeClassifier | 446.1790 / 0.9507 | gpu / cpu | 21.9150 / 0.4450 | native / native | 16.8923 / 0.3317 |
| DecisionTreeRegressor | 411.7684 / 1.0490 | gpu / cpu | 25.0800 / 0.4400 | native / native | 17.4117 / 0.2568 |
| RandomForestClassifier | 1161.2907 / 10.3161 | cpu / gpu | 147.4600 / 1.3950 | native / native | 114.1584 / 1.4783 |
| RandomForestRegressor | 3883.5161 / 13.4095 | cpu / cpu | 365.0150 / 2.0850 | native / native | 260.9780 / 1.4150 |
| GradientBoostingClassifier | 3842.2497 / 4.1300 | cpu / cpu | 195.1100 / 1.1050 | native / native | 148.3736 / 0.5591 |
| GradientBoostingRegressor | 3850.9770 / 3.8073 | cpu / cpu | 209.6700 / 0.9900 | native / native | 153.9381 / 0.6105 |
| KNeighborsClassifier | 0.6497 / 11.7635 | cpu / cpu | 0.1850 / 6.0850 | native / native | 0.1985 / 5.6542 |
| KNeighborsRegressor | 0.2153 / 11.6795 | cpu / cpu | 0.1500 / 6.2950 | native / native | 0.1125 / 5.0503 |
| GaussianNB | 4.3386 / 0.9518 | cpu / cpu | 1.9750 / 0.5250 | native / native | 1.8203 / 0.7738 |
| StandardScaler | 3.6030 / 0.2647 | cpu / cpu | 0.6300 / 0.1600 / 0.1800 | native / native | 0.6201 / 0.2173 / 0.1333 |
| PCA | 0.7193 / 0.1945 | cpu / cpu | 0.4750 / 0.1100 / 0.1050 | native / native | 0.3719 / 0.1101 / 0.0832 |
| DBSCAN | 57.5599 / — | gpu / — | 23.1550 / — | native / — | 15.5135 / — |
| AgglomerativeClustering | 114.5591 / — | gpu / — | 17.8350 / — | native / — | 67.3524 / — |
| KMeans | 5.1625 / 0.5040 | cpu / cpu | 2.0100 / 0.1850 | native / native | 2.5438 / 0.1734 |
| NearestCentroid | 12.4724 / 1.2935 | cpu / cpu | 6.9850 / 0.8100 | native / native | 7.9823 / 0.3864 |

## Fixed backends and retrospective comparison


| Backend | Small fit | Small predict or transform | Large fit | Large predict or transform |
|---|---:|---:|---:|---:|
| Browser CPU | 18/18 | 16/16 | 18/18 | 16/16 |
| Browser GPU | 9/18 | 3/16 | 17/18 | 7/16 |
| Node ARM64 | 18/18 | 15/16 | 18/18 | 16/16 |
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
| Native | 67 | 68 |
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
| StandardScaler | 512 × 8 | 0.0606 | 0.0100 | 0.2600 | 0.0081 |
| PCA | 512 × 8 | 0.0437 | 0.0050 | 0.4150 | 0.0068 |
| StandardScaler | 16384 × 16 | 0.2647 | 0.1500 | 0.7800 | 0.1365 |
| PCA | 16384 × 16 | 0.1945 | 0.1100 | 0.5950 | 0.0727 |

## Large default transforms across releases

These timings come from the separate repeated-call benchmark, with one
fit followed by multiple rounds of transform calls. They use the original
array of row views. Training and allocating fixtures are excluded.

| Model | Prior CPU | Current CPU | Prior GPU | Current GPU | Browser auto | Current sklearn |
|---|---:|---:|---:|---:|---:|---:|
| PCA | 0.3983 | 0.1083 | 0.7617 | 0.5267 | 0.1133 | 0.1370 |
| StandardScaler | 0.4017 | 0.1400 | 0.7083 | 0.6933 | 0.1433 | 0.1875 |

## Small WebGPU comparison

The two runs used identical fixtures. The before and after timings include
validation and returning the output. Variability is significant at this scale.

| Model | Prior fit | Current fit | Prior predict | Current predict |
|---|---:|---:|---:|---:|
| LinearRegression | 0.5250 | 0.7100 | 0.2650 | 0.3150 |
| LogisticRegression | 1.9900 | 2.1850 | 0.2750 | 0.5050 |
| LinearSVC | 1.9050 | 1.9700 | 0.2600 | 0.2750 |
| DecisionTreeClassifier | 0.6850 | 0.9600 | 0.2850 | 0.5400 |
| DecisionTreeRegressor | 1.0800 | 1.0500 | 0.2850 | 0.5400 |
| RandomForestClassifier | 2.2350 | 2.2350 | 0.7850 | 0.8950 |
| RandomForestRegressor | 7.1300 | 7.4400 | 0.8300 | 0.7700 |
| GradientBoostingClassifier | 2.4200 | 2.5100 | 0.6300 | 0.6200 |
| GradientBoostingRegressor | 2.3900 | 2.5400 | 0.6400 | 0.6650 |
| KNeighborsClassifier | 0.0150 | 0.0150 | 1.0750 | 0.6800 |
| KNeighborsRegressor | 0.0100 | 0.0100 | 1.2250 | 0.9600 |
| GaussianNB | 1.1400 | 0.6900 | 0.5400 | 0.2600 |
| StandardScaler | 0.3300 | 0.3450 | 0.2600 | 0.6500 |
| PCA | 0.4750 | 0.3550 | 0.4950 | 0.2700 |
| DBSCAN | 1.2150 | 0.8350 | — | — |
| AgglomerativeClustering | 4.9900 | 5.6800 | — | — |
| KMeans | 0.7400 | 0.5900 | 0.3050 | 0.2950 |
| NearestCentroid | 0.1100 | 0.1050 | 0.5050 | 0.2650 |

A one-float WebGPU round trip took 0.2020 ms.
Creating 16,384 row views over existing buffers took
0.3467 ms at width two and
0.2783 ms at width 16. These are separate controls
that can overlap during a real call. The following throughput test times
16 concurrent batches of 512 rows each. The cost per batch is the total
time divided by 16. The default benchmark above measures individual calls.

| WebGPU model | Sequential ms | Concurrent ms per batch |
|---|---:|---:|
| PCA | 0.2122 | 0.0222 |
| StandardScaler | 0.2188 | 0.0203 |
| LinearRegression | 0.2122 | 0.0338 |
| LogisticRegression | 0.1856 | 0.0303 |
| LinearSVC | 0.1831 | 0.0353 |
| RandomForestRegressor | 0.2831 | 0.0522 |

## Small timings

Dimensions are training rows / query rows / features. Each timing pair is fit / predict.

| Model | Dimensions | sklearn | CPU | GPU | Node ARM64 |
|---|---:|---:|---:|---:|---:|
| LinearRegression | 1024 / 512 / 8 | 0.2535 / 0.0390 | 0.0650 / 0.0200 | 0.7100 / 0.3150 | 0.0577 / 0.0171 |
| LogisticRegression | 1024 / 512 / 8 | 0.9575 / 0.0687 | 0.4100 / 0.0150 | 2.1850 / 0.5050 | 0.3435 / 0.0379 |
| LinearSVC | 1024 / 512 / 8 | 0.4895 / 0.0603 | 0.1250 / 0.0150 | 1.9700 / 0.2750 | 0.2644 / 0.0247 |
| DecisionTreeClassifier | 1024 / 512 / 8 | 1.9776 / 0.0671 | 0.7400 / 0.0450 | 0.9600 / 0.5400 | 0.4948 / 0.0419 |
| DecisionTreeRegressor | 1024 / 512 / 8 | 2.1191 / 0.0615 | 0.9650 / 0.0300 | 1.0500 / 0.5400 | 1.4783 / 0.0344 |
| RandomForestClassifier | 1024 / 512 / 8 | 10.4682 / 0.6558 | 1.8400 / 0.4600 | 2.2350 / 0.8950 | 3.5370 / 0.3820 |
| RandomForestRegressor | 1024 / 512 / 8 | 21.1502 / 0.7917 | 6.7950 / 0.3250 | 7.4400 / 0.7700 | 9.1442 / 0.2457 |
| GradientBoostingClassifier | 1024 / 512 / 8 | 21.5229 / 0.1961 | 2.0550 / 0.1050 | 2.5100 / 0.6200 | 3.0510 / 0.0992 |
| GradientBoostingRegressor | 1024 / 512 / 8 | 21.2294 / 0.2219 | 2.1050 / 0.1000 | 2.5400 / 0.6650 | 2.6459 / 0.0851 |
| KNeighborsClassifier | 1024 / 512 / 8 | 0.3074 / 1.2488 | 0.0200 / 0.3650 | 0.0150 / 0.6800 | 0.0361 / 0.3848 |
| KNeighborsRegressor | 1024 / 512 / 8 | 0.2056 / 0.8911 | 0.0100 / 0.2850 | 0.0100 / 0.9600 | 0.0328 / 0.3896 |
| GaussianNB | 1024 / 512 / 8 | 0.3098 / 0.0741 | 0.0550 / 0.0250 | 0.6900 / 0.2600 | 0.0490 / 0.0320 |
| StandardScaler | 1024 / 512 / 8 | 0.2077 / 0.0606 | 0.0100 / 0.0300 | 0.3450 / 0.6500 | 0.0154 / 0.0609 |
| PCA | 1024 / 512 / 8 | 0.1295 / 0.0437 | 0.1050 / 0.0150 | 0.3550 / 0.2700 | 0.0369 / 0.0324 |
| DBSCAN | 512 / 0 / 6 | 0.8261 / — | 0.5800 / — | 0.8350 / — | 0.2832 / — |
| AgglomerativeClustering | 512 / 0 / 6 | 0.7486 / — | 0.5500 / — | 5.6800 / — | 0.5545 / — |
| KMeans | 1024 / 512 / 8 | 0.5552 / 0.1429 | 0.1050 / 0.0250 | 0.5900 / 0.2950 | 0.0469 / 0.0084 |
| NearestCentroid | 1024 / 512 / 8 | 0.6108 / 0.4919 | 0.1300 / 0.0200 | 0.1050 / 0.2650 | 0.1274 / 0.0363 |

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
| LinearRegression | 65536 / 16384 / 16 | 7.9380 / 0.1819 | 2.3000 / 0.0900 | 2.4350 / 0.8950 | 1.8956 / 0.0530 |
| LogisticRegression | 65536 / 16384 / 16 | 19.0684 / 0.2178 | 16.4150 / 0.0750 | 5.5600 / 1.0550 | 13.6033 / 0.1033 |
| LinearSVC | 65536 / 16384 / 16 | 30.7878 / 0.5020 | 13.5000 / 0.0900 | 6.5300 / 0.6350 | 14.3437 / 0.0874 |
| DecisionTreeClassifier | 65536 / 16384 / 16 | 446.1790 / 0.9507 | 25.3900 / 0.6100 | 21.3900 / 1.0750 | 16.5754 / 0.3398 |
| DecisionTreeRegressor | 65536 / 16384 / 16 | 411.7684 / 1.0490 | 27.8500 / 0.3850 | 24.6250 / 1.2450 | 17.5085 / 0.2653 |
| RandomForestClassifier | 65536 / 16384 / 16 | 1161.2907 / 10.3161 | 150.0900 / 2.1450 | 147.2200 / 1.5850 | 114.7647 / 1.3960 |
| RandomForestRegressor | 65536 / 16384 / 16 | 3883.5161 / 13.4095 | 361.3350 / 2.2800 | 362.6050 / 1.7800 | 253.6605 / 0.9850 |
| GradientBoostingClassifier | 65536 / 16384 / 16 | 3842.2497 / 4.1300 | 197.6150 / 1.3500 | 198.8650 / 1.5550 | 149.6163 / 0.5383 |
| GradientBoostingRegressor | 65536 / 16384 / 16 | 3850.9770 / 3.8073 | 201.1700 / 0.9200 | 206.1250 / 1.4750 | 143.5440 / 0.5036 |
| KNeighborsClassifier | 16384 / 2048 / 16 | 0.6497 / 11.7635 | 0.2000 / 6.2150 | 0.2000 / 10.2550 | 0.1850 / 5.1623 |
| KNeighborsRegressor | 16384 / 2048 / 16 | 0.2153 / 11.6795 | 0.1450 / 6.1650 | 0.1450 / 8.4100 | 0.1373 / 5.5359 |
| GaussianNB | 65536 / 16384 / 16 | 4.3386 / 0.9518 | 2.0350 / 0.5350 | 3.3150 / 0.9250 | 1.8673 / 0.7913 |
| StandardScaler | 65536 / 16384 / 16 | 3.6030 / 0.2647 | 0.6300 / 0.1450 | 2.0500 / 0.9550 | 0.6428 / 0.1863 |
| PCA | 65536 / 16384 / 16 | 0.7193 / 0.1945 | 0.5700 / 0.1100 | 1.3300 / 0.9100 | 0.4543 / 0.1208 |
| DBSCAN | 8192 / 0 / 6 | 57.5599 / — | 35.5250 / — | 23.5650 / — | 15.3498 / — |
| AgglomerativeClustering | 8192 / 0 / 6 | 114.5591 / — | 102.2900 / — | 19.9900 / — | 69.3245 / — |
| KMeans | 65536 / 16384 / 32 | 5.1625 / 0.5040 | 2.2700 / 0.1950 | 3.8550 / 1.2600 | 2.6013 / 0.1708 |
| NearestCentroid | 65536 / 16384 / 32 | 12.4724 / 1.2935 | 6.9250 / 0.3500 | 6.4750 / 1.3750 | 7.9790 / 0.3888 |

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
| PCA | 512 × 8 | 0.0326 | 0.0122 | 0.2112 | 0.0035 | 0.0507 |
| StandardScaler | 512 × 8 | 0.0363 | 0.0120 | 0.2137 | 0.0027 | 0.0404 |
| PCA | 16384 × 16 | 0.1370 | 0.1083 | 0.5267 | 0.0650 | 0.1356 |
| StandardScaler | 16384 × 16 | 0.1875 | 0.1400 | 0.6933 | 0.0708 | 0.1900 |

## Imported booster predictions

Native engine training and export are separate. PyRust imports the exported
models for inference. The small run uses 512 queries with 8 features. The large run uses 16,384 queries with 16 features. All
predictions are compared to their engine with absolute and relative
tolerance 1e-5.

| Queries | Model | Engine | CPU | GPU | Browser auto | Node ARM64 | Node auto |
|---:|---|---:|---:|---:|---:|---:|---:|
| 512 | xgboost binary | 0.214 | 0.255 | 0.71 | 0.22 | 0.097 | 0.108 |
| 512 | xgboost regression | 0.256 | 0.185 | 0.48 | 0.185 | 0.086 | 0.103 |
| 512 | catboost binary | 0.387 | 0.21 | 0.655 | 0.185 | 0.119 | 0.13 |
| 512 | catboost regression | 0.197 | 0.185 | 0.67 | 0.19 | 0.138 | 0.158 |
| 512 | lightgbm binary | 0.101 | 0.225 | 0.67 | 0.185 | 0.134 | 0.092 |
| 512 | lightgbm regression | 0.111 | 0.19 | 0.69 | 0.185 | 0.13 | 0.133 |
| 16384 | xgboost binary | 0.655 | 0.995 | 2.175 | 0.985 | 0.625 | 0.748 |
| 16384 | xgboost regression | 0.526 | 0.965 | 1.26 | 0.91 | 0.615 | 0.678 |
| 16384 | catboost binary | 2.179 | 0.875 | 1.23 | 0.87 | 0.621 | 0.764 |
| 16384 | catboost regression | 0.712 | 0.935 | 1.25 | 0.98 | 0.62 | 0.634 |
| 16384 | lightgbm binary | 1.07 | 0.885 | 1.28 | 0.875 | 0.602 | 0.757 |
| 16384 | lightgbm regression | 1.094 | 0.9 | 1.205 | 0.905 | 0.609 | 0.625 |

## Additional KMeans tests

These use shared initial centers and predict on the training data.
Each pair reports fit / ordinary prediction in milliseconds.
Prepared prediction reuses a fixed input snapshot.

| Rows × features | Centers | Center scale | sklearn | CPU | GPU | Node ARM64 | Prepared GPU prediction |
|---|---:|---:|---:|---:|---:|---:|---:|
| 65536 × 32 | 16 | 3 | 5.0571 / 0.8478 | 1.9550 / 0.6200 | 3.2500 / 1.4950 | 2.4124 / 0.5417 | 0.5150 |
| 65536 × 64 | 64 | 3 | 8.3044 / 1.8807 | 4.0450 / 1.3300 | 8.3800 / 3.4750 | 5.0104 / 1.2468 | 0.9650 |
| 262144 × 64 | 64 | 3 | 29.1466 / 6.0930 | 14.9700 / 4.8450 | 18.9100 / 9.4550 | 19.2477 / 4.7518 | 1.7000 |
| 65536 × 64 | 128 | 3 | 10.5367 / 2.6685 | 8.7350 / 1.8050 | 10.6800 / 3.6750 | 9.5401 / 1.7580 | 1.5400 |
| 65536 × 64 | 256 | 3 | 18.0720 / 5.3563 | 14.1650 / 3.1950 | 8.1050 / 2.6850 | 13.9042 / 2.8261 | 0.8650 |
| 65536 × 32 | 16 | 0.8 | 8.8094 / 0.8692 | 7.2800 / 0.8800 | 7.3300 / 1.5550 | 13.0205 / 0.8390 | 0.5000 |

## Additional NearestCentroid prediction tests

These use 4 training rows per class. The rows column counts queries.

| Rows × features | Classes | sklearn | CPU | GPU | Node ARM64 |
|---|---:|---:|---:|---:|---:|
| 1024 × 8 | 4 | 0.359 | 0.0175 | 0.2632 | 0.0125 |
| 65536 × 32 | 16 | 3.025 | 0.9400 | 1.6400 | 1.0266 |
| 65536 × 64 | 64 | 6.751 | 2.9050 | 5.0950 | 3.2459 |
| 262144 × 64 | 64 | 26.704 | 11.6050 | 10.0850 | 12.6674 |

## Raw data and reproduction

[Prior small](previous-small-results.json) · [Prior centroids](previous-centroid-results.json)
· [Small](small-results.json) · [Large](large-results.json) · [Centroids](centroid-results.json)
· [Browser transforms](transform-results.json) · [Direct C](native-results.json)
· [Readback and throughput](throughput-results.json) · [Run log](results.txt)

The log includes the additional original small suite, model import tests,
NearestCentroid scaling tests and KMeans checks. See [commands](README.md).
