// Replay the same held-out matrices through the staged npm binding.
import { readFileSync } from "node:fs";
import { performance } from "node:perf_hooks";
import * as n4m from "../../../bindings/js/dist/index.js";

const request = JSON.parse(readFileSync(process.argv[2], "utf8"));
await n4m.loadModule();

const matrix = (values) => ({ ...values, data: Float64Array.from(values.data) });
const train = matrix(request.x_train);
const target = matrix(request.y_train);
const evaluate = matrix(request.x_eval);
const Estimator = request.method === "pls" ? n4m.PLSRegression : n4m.PCR;
const params = { n_components: request.components, center_x: true, center_y: true,
    scale_x: false, scale_y: false };
if (request.method === "pls") params.solver = "simpls";

const samples_ms = [];
let prediction;
for (let run = 0; run <= request.repeats; run++) {
    const started = performance.now();
    const model = new Estimator(params);
    try {
        model.fit(train, target);
        prediction = model.predict(evaluate);
        samples_ms.push(performance.now() - started);
    } finally {
        model.dispose();
    }
}
const { version } = JSON.parse(readFileSync(
    new URL("../../../bindings/js/package.json", import.meta.url), "utf8"));
console.log(JSON.stringify({ output: Array.from(prediction.data), rows: prediction.rows,
    cols: prediction.cols, samples_ms, native_version: n4m.version(), library_version: version,
    language_version: process.versions.node }));
