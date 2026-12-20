# What transfers from Rattle to PyRust ML

[Rattle](https://github.com/anthropics/rattle) is a research language and
proof assistant. Its [compiler](https://github.com/anthropics/rattle/blob/main/rattle/README.md)
targets x86-64 Linux. Its compilation speed goals describe developer feedback
time. They give no prediction for browser inference.

The [zlib experiments](https://github.com/anthropics/rattle/blob/main/rattle/examples/zlib/README.md)
change how data is packed and process multiple literals together. The
[ray tracer](https://github.com/anthropics/rattle/blob/main/rattle/examples/ray_tracer/README.md)
combines spatial indexing with parallelism and SIMD. These examples show
why a particular implementation can be fast. They do not establish a
general speedup over other languages. Rattle can also use proofs about
indices to avoid repeated bounds checks.

## Applied here

* Specialize common shapes. CPU transforms dispatch once on feature count.
  Fixed widths expose loop bounds to the compiler. The WebGPU scaler uses
  four lanes for widths divisible by four and a scalar kernel otherwise.
  The Wasm scaler uses double-precision reciprocals for 16 columns. No fast math is enabled.
* Share fixed costs. Compatible same-turn GPU calls can share an upload,
  dispatch and mapped staging buffer. The queue accepts up to 64 calls,
  each with at most 1 MiB of input plus output and 4 MiB combined. A job
  with a different shader or different parameter bits starts another batch.
  Small parameter snapshots stay with their leased GPU buffers.
  Each valid job copies its own range before unmapping. Invalid inputs
  reject independently. Sequential callers still pay one round trip.
* Control output ownership. Every result owns its numeric buffer. A caller with a fixed batch size can opt
  into reusing a destination. Shape, capacity, overlap and concurrent use
  are checked before writing. The checks and numerical tests here are
  runtime safeguards. PyRust has no Rattle formal verification guarantee.

## ARM64 estimator kernels

The [Node backend](README.md#arm64-native-backend) compiles the same
PyRust element operations as the browser. The adapter in neon.h maps
128-bit operations to NEON. It keeps float64 accumulation and disables
floating-point contraction. Data-dependent branches still run scalar code.
Large operations use libdispatch with separate row ranges and private
scratch buffers. Node checks typed array sizes and tree offsets before
calling compiled kernels. Benchmark comparisons exercise the public
estimator methods, including JS postprocessing.

## Optional standalone C transforms

On Apple Silicon, compile the shared SIMD transform kernels from the project root.

```sh
cc -std=c11 -O3 -ffp-contract=off -fno-fast-math -fvisibility=hidden -dynamiclib ml/native.c -o libpyrtransform.dylib
```

The C interface in [native.h](native.h) accepts fitted parameters and
contiguous float32 input and output matrices. The caller owns the buffers.
Use a float64 mean, then either float64 scales with k equal to zero or
row-major float32 PCA components with k equal to the number of components.
Return value 1 indicates success. Discard the output on failure. The caller
must supply real, aligned allocations of the declared lengths.
This is a native transform library for two estimators. The direct C benchmark takes fitted
parameters from the browser CPU implementation. Both targets compile [the same loops](transforms.h)
with different SIMD intrinsics.

The full distribution has an optional reference harness. Run
`python benchmarks/native_bench.py` on Apple Silicon with the same test environment
as the browser benchmarks. The harness compiles a temporary library, obtains
fitted PyRust CPU parameters, and checks all output values against WebAssembly
and scikit-learn. Runtime use of the C library requires no Python.

## Large transform and small WebGPU paths

Large native transforms split complete rows across eight libdispatch
tasks and combine validation results. The eager browser CPU row path
can use four workers from an existing shared pool while the caller
builds its row objects. Busy pools use the local SIMD kernel. Dense
matrix mode bypasses the row loop and keeps the shape with the values.

Small binary logistic and hinge training uses a single WebGPU workgroup
when there are at most 2,048 samples, 30 features and 256 iterations.
It retains 16-row partials and the original binary reduction order, with
workgroup barriers between reduction levels and optimizer steps.
Larger jobs retain the multi-dispatch solver. Small linear and tree score
calls can share a dispatch when kernel and parameter bits match. Each
request gets its own results. Small KNN searches with up to eight
neighbors use constant indices for stable insertion.

Decision trees and random forests compile the packed traversal table at
the end of fit. Refitting replaces that table. This charges preprocessing to
training and lets the first prediction use the same layout as later ones.
Native traversal validates the input once in its compiled kernel.

## Automatic routing and native training

The [selector](auto.mjs) runs before each operation using shape and
model metadata. An automatic fit commits the locally computed state
only after success. A failed GPU attempt can retry on CPU. Concurrent
queries do not modify one another's backend while awaiting a result.

Native DBSCAN traverses neighborhood bits directly with a bounded stack.
Native PCA uses a double precision Jacobi eigensolver for at most 512
features. Native logistic regression processes four independent logits
and two sigmoid probabilities at a time at feature widths 8 and 16. The
gradient accumulation keeps the original sample order. Other widths
retain the generic loop.

## Browser batch sizes

Small CPU fits stay inside one Wasm instance. Linear regression uses
double-precision centered products and the existing Cholesky pivot test.
Poor pivots still trigger Householder QR. For binary classification the
local solver runs every requested iteration inside Wasm. When there are
eight features and a multiple of four samples, it packs blocks of four
rows once per fit and reuses them across epochs. The logistic kernel
evaluates the sigmoid polynomial in pairs of doubles. The dot products
and partial gradients use float32, so coefficients can differ slightly
from the previous scalar JS solver. Other shapes use the general Wasm
gradient. The browser numerical tests compare both paths to the JS solver.

For compact WebGPU fits, the reduction starts at the smallest power of
two covering all 16-row partials. Shader generation fixes the stride at
each level and removes levels that would only add zeros. GaussianNB can
share a GPU dispatch with simultaneous predictions using identical
parameters. Its CPU kernel accumulates the class scores in double precision.

Gradient boosting now compiles its traversal table during fit. The CPU
traversal uses a local Wasm instance for up to 8,000 rows and 48,000
row-tree pairs. Beyond either threshold it tries the shared worker pool.
Both paths validate the copied features before walking the trees.

## Default transform rows

The two transformers compute a fresh contiguous float32 buffer, validate
all input values, and finish GPU readback before returning. At 4,096 rows
or more, [the view layer](rows.mjs) wraps a real array in a Proxy. Each
index starts as a private sentinel. Reading that index creates a typed
view into the completed buffer and retains it. Deletion, replacement,
enumeration and freezing work with normal array properties. Structured
cloning requires an eager result. A scan of every row can take longer
than eager construction because each indexed access goes through the Proxy.

No input, prediction or row layout is cached between calls. Both fitting
and the single-model benchmark are independent of previous batch sizes.
The Wasm scaler computes one double-precision reciprocal per feature for
16-column input. It multiplies centered doubles before float32 conversion.
This can round differently from division for values near a float32 midpoint.
The parity test compares every output byte for the release fixture.

## GaussianNB prediction on ARM64

Fit packs the class log constants, means and half inverse variances once.
A refit creates a new parameter buffer. The input is validated by the
native SIMD pass before scoring. Each NEON lane holds one class score
for binary models, and the loop handles four independent query rows at
a time. The scoring kernel keeps the existing float32 parameters and
accumulates each score in double precision in feature order. Equal scores
choose the first class. Multiclass predictions and leftover rows use
the scalar loop. No predicted labels are cached.
