# How a request runs

1. [index.mjs](../ml/index.mjs) exports the estimators. [data.mjs](../ml/data.mjs)
   converts rectangular rows or flat float32 input and checks dimensions.
2. [auto.mjs](../ml/auto.mjs) chooses a backend per operation. Each invocation
   keeps its backend while awaiting work, including concurrent calls.
3. Estimator logic lives in [linear.mjs](../ml/linear.mjs),
   [trees.mjs](../ml/trees.mjs), [neighbors.mjs](../ml/neighbors.mjs),
   [pipeline.mjs](../ml/pipeline.mjs) and the centroid classes in index.mjs.
4. [cpu.mjs](../ml/cpu.mjs) manages Wasm memory and shared workers.
   [gpu.mjs](../ml/gpu.mjs) and [backend.mjs](../ml/backend.mjs) contain the
   WebGPU shaders and device transfers. [addon.c](../ml/addon.c) provides
   the optional Node-API bridge on Apple Silicon.
5. [rows.mjs](../ml/rows.mjs) wraps completed numeric output in typed rows.
   Test first access, mutation, concurrent calls and retained earlier outputs.

The standalone [builder](../ml/build.mjs) compiles the limited two-input
PyRust kernels and C reductions to Wasm or native code. The general PyRust
language compiler is separate. See [optimization notes](../ml/OPTIMIZATION.md)
for numerical precision and worker scheduling.
