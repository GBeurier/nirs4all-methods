import assert from "node:assert/strict";
import { NativeEstimator, PLSCanonical, PLSSVD } from "../dist/index.js";

export function checkTwoBlockPLS() {
    const X = { rows: 6, cols: 3, data: Float64Array.of(3,0,0, -3,0,0, 0,2,0, 0,-2,0, 0,0,1, 0,0,-1) };
    const Y = { rows: 6, cols: 2, data: Float64Array.of(3,0, -3,0, 0,2, 0,-2, 0,0, 0,0) };
    const query = { rows: 1, cols: 3, data: Float64Array.of(1, -2, 4) };
    for (const Role of [PLSCanonical, PLSSVD]) {
        const model = new Role({ scale_x: false, scale_y: false }).fit(X, Y);
        const replay = NativeEstimator.fromN4me(model.toN4me());
        const scores = model.transform(query);
        assert.equal(scores.cols, 2);
        assert.ok(Math.abs(scores.data[0] - 1) < 1e-12 && Math.abs(scores.data[1] + 2) < 1e-12);
        assert.deepEqual(replay.transform(query).data, scores.data);
        if (Role === PLSCanonical) {
            assert.deepEqual(replay.predict(query).data, model.predict(query).data);
        } else {
            assert.equal(typeof replay.predict, "undefined");
        }
        replay.dispose();
        model.dispose();
    }
}
