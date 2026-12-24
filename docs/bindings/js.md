# JavaScript / WebAssembly binding

The package [`@nirs4all/methods`](https://github.com/GBeurier/nirs4all-methods/tree/main/bindings/js)
uses the ABI-2 `libn4m` engine compiled to WebAssembly for browsers and Node.js.

```bash
npm install @nirs4all/methods
```

```js
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
console.log(n4m.abiVersion());

const X = { data: new Float64Array([1, 0, 2, 1, 3, 0, 4, -1]), rows: 4, cols: 2 };
const Y = { data: new Float64Array([2, 3, 6, 9]), rows: 4, cols: 1 };
const model = n4m.fitPls(X, Y, 2);
const test = { data: new Float64Array([5, 1]), rows: 1, cols: 2 };
const prediction = n4m.predictPls(model, test);
console.log(prediction.data);
```

The public TypeScript barrel exports `Context`, `Config`, `MethodResult`,
matrix helpers, PLS/model functions, AOM/POP helpers, splitter functions, and
preprocessing operator lifecycle functions. For methods without a dedicated
high-level helper, `MethodResult.run` invokes the current catalogued C-ABI
method-result producer; see the
[binding README](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/README.md)
for its required context, configuration, and matrix-view setup.

A generic procedure's `run()` returns its outputs by name, with integer
vectors as JS numbers. `runTyped()` returns the same outputs in native order
with their native kind: double matrices with their native shape, scalars as
numbers, int32 vectors as `Int32Array` and int64 vectors as exact
`BigInt64Array`. `version()`, `abiVersion()` and `gitRevision()` identify the
loaded WASM module.

```js
const typed = new n4m.FiniteColumnQuantiles({ probabilities: [0.5] }).runTyped(X);
typed.map((entry) => entry.kind);  // ["int64_vector", "double_matrix"]
typed[0].value;                    // BigInt64Array, one count per column
```

Build and run the checked binding locally with `npm run build`, then stage the
WASM artifact and run `npm test` from `bindings/js`.
