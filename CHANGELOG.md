# Changelog

## v0.1.0

- First public PyRust ML release with 18 trainable estimators, pipelines and numeric booster imports.
- Automatic CPU, WebGPU and optional native ARM64 backend selection.
- PCA and StandardScaler compute fresh values on every transform. Large results build typed row views on demand. Use the eager option for structured cloning.
- Includes portable tests, a browser playground, build sources, reference drivers and measured results.
