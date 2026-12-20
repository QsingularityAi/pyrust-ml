# Contributing to PyRust ML

Fork the repository, create a branch from main and make one focused change.
For bugs, include a minimal input, expected output, actual output, runtime
version and backend. Please use synthetic data in examples and tests.

## Before opening a pull request

1. Run `npm test` and `npm run example` with Node 22.3 or newer.
2. If you change a kernel or header, rebuild with Zig 0.17.1 using
   `npm run build`. Include the updated Wasm files with their source.
3. For GPU work, run `npm start` and in another terminal run the following.

```sh
npm install --no-save --package-lock=false playwright@1.66.1
npx playwright install chromium
npm run test:browser
```

4. For native changes, use Apple Silicon macOS and run
   `npm run build:native` followed by `npm run test:native`. Keep the
   machine-specific addon out of Git.
5. Add regression tests and update the API guide for observable changes.
   Describe which checks ran and which hardware was unavailable.

## Performance changes

Follow the [benchmark guide](benchmarks/README.md). Compare identical inputs,
settings, output formats and warmup counts. Include validation, data movement
and result creation in call timings. Report any work deferred until row
access. Record quality alongside latency and explain any changed tolerances.
Do not replace recorded benchmarks with estimates.

Pull requests should describe the change, test coverage and compatibility
impact. Contributions are distributed under the project's MIT license.
