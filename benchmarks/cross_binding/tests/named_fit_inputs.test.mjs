/** Refusals of the named-fit-input materialization (no WASM; run with `node --test`). */
import assert from "node:assert/strict";
import test from "node:test";
import { checkManifest, hashBinary64, materialize, NAMED_FIT_INPUT_PROFILE } from "../named_fit_inputs.mjs";

const recipe = (fitInputs = {}, extra = {}) => ({
  language: "JavaScript", inputProfile: NAMED_FIT_INPUT_PROFILE,
  pipeline: [{ class: "n4m:models.multiblock.mb_pls", params: { n_components: 1 } }], fit_inputs: fitInputs, ...extra,
});
const dataset = (fitX = [[1, 2, 3, 4], [5, 6, 7, 8], [1.5, 2.5, 3.5, 4.5]], extra = {}) => ({
  fit: { x: fitX, x_dtype: "float32", y: [[0.1], [0.2], [0.3]], sample_ids: ["f1", "f2", "f3"] },
  evaluate: { x: [[2, 3, 4, 5]], x_dtype: "float32", y: [[0.4]], sample_ids: ["e1"] },
  ...extra,
});
const entry = (inputs) => ({
  method_id: "m", roles: ["regressor"], capabilities: ["predict"],
  inputs: { y: "required", sample_weight: "none", feature_groups: "none", blocks: "none", target_domain: "none", ...inputs },
});

test("archived block sizes become fitInputs.blocks and are fingerprinted as binary64", () => {
  const planned = materialize(recipe({ blocks: [2, 2] }), dataset(), entry({ blocks: "required" }));
  assert.deepEqual(planned.fit.fitInputs, { blocks: [2, 2] });
  assert.equal(planned.hashes.fitInputs.blocks, hashBinary64([2, 2]));
  assert.deepEqual(Array.from(planned.fit.y.flat()), [0.1, 0.2, 0.3].map(Math.fround));
});

test("block sizes must partition the columns", () => {
  assert.throws(() => materialize(recipe({ blocks: [2, 3] }), dataset()), /do not partition 4 columns/);
});

test("unknown fit inputs and unconsumed or missing manifest inputs are refused", () => {
  assert.throws(() => materialize(recipe({ groups: [0, 0, 1] }), dataset()), /unknown fit inputs/);
  assert.throws(() => checkManifest(entry({ blocks: "none" }), { blocks: [2, 2] }), /does not consume the blocks/);
  assert.throws(() => checkManifest(entry({ blocks: "required" }), {}), /requires the blocks fit input/);
});

test("JSON null is NaN only under na_policy ignore, never zero", () => {
  const holes = [[1, null, 3, 4], [5, 6, 7, 8], [1.5, 2.5, 3.5, 4.5]];
  assert.throws(() => materialize(recipe(), dataset(holes)), /finite binary32 value/);
  const planned = materialize(recipe({}, { na_policy: "ignore" }), dataset(holes));
  assert.ok(Number.isNaN(planned.fit.X[1]));
  assert.deepEqual(planned.missingValues, { fit: 1, evaluate: 0 });
  assert.throws(() => materialize(recipe({}, { na_policy: "ignore" }), dataset()), /without archived missing values/);
  assert.throws(() => materialize(recipe({}, { na_policy: "drop" }), dataset(holes)), /named-fit-input profile/);
});

test("spectra must be archived binary32 values", () => {
  assert.throws(() => materialize(recipe(), dataset([[0.1, 2, 3, 4], [5, 6, 7, 8], [1.5, 2.5, 3.5, 4.5]])),
    /finite binary32 value/);
});

test("the target domain is the archived sidecar with its own identities", () => {
  const domain = { sample_ids: ["t1", "t2"], x: [[1, 1, 1, 1], [2, 2, 2, 2]] };
  const planned = materialize(recipe({ X_target: "target_domain" }), dataset(undefined, { target_domain: domain }));
  assert.equal(planned.fit.fitInputs.XTarget.rows, 2);
  assert.throws(() => materialize(recipe({ X_target: "target_domain" }),
    dataset(undefined, { target_domain: { ...domain, sample_ids: ["t1", "e1"] } })), /overlap the partitions/);
  assert.throws(() => materialize(recipe({ X_target: [[1, 1, 1, 1]] }), dataset(undefined, { target_domain: domain })),
    /calibration sidecar/);
  assert.throws(() => materialize(recipe(), dataset(undefined, { target_domain: domain })), /unused target domain/);
});

test("sample weights are one finite nonnegative weight per fit row", () => {
  assert.throws(() => materialize(recipe({ sample_weight: [1, 1] }), dataset()), /one finite nonnegative weight/);
  assert.throws(() => materialize(recipe({ sample_weight: [1, -1, 1] }), dataset()), /one finite nonnegative weight/);
  const planned = materialize(recipe({ sample_weight: [0.5, 0.5, 1] }), dataset());
  assert.deepEqual(Array.from(planned.fit.fitInputs.sampleWeight), [0.5, 0.5, 1]);
});

test("held-out identities may not overlap the fit rows", () => {
  const data = dataset();
  data.evaluate.sample_ids = ["f1"];
  assert.throws(() => materialize(recipe(), data), /overlap the fit partition/);
});
