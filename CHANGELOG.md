# Changelog

## v0.1.1

- GaussianNB prepares its scoring parameters during fitting and replaces them on refit.
- Node ARM64 validates each prediction input once and uses NEON for binary class scores.
- Added label parity checks against an earlier checkout and tests for tied scores, partial SIMD blocks and refitting.
- Updated the small and large comparison results. See [the benchmark report](ml/BENCHMARKS.md).

## v0.1.0

- First public PyRust ML release with 18 trainable estimators, pipelines and numeric booster imports.
- Automatic CPU, WebGPU and optional native ARM64 backend selection.
- PCA and StandardScaler compute fresh values on every transform. Large results build typed row views on demand. Use the eager option for structured cloning.
- Includes portable tests, a browser playground, build sources, reference drivers and measured results.
