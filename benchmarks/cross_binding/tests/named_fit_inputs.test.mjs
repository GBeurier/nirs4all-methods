/** Refusals of the named-fit-input materialization (no WASM; run with `node --test`). */
import assert from "node:assert/strict";
import test from "node:test";
import {
  checkLocalDataset, checkManifest, fingerprint, hashBinary64, materialize, NAMED_FIT_INPUT_PROFILE, sameSealedInputs,
} from "../named_fit_inputs.mjs";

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

test("archived block sizes become fitInputs.blocks and are fingerprinted as binary64", async () => {
  const planned = materialize(recipe({ blocks: [2, 2] }), dataset(), entry({ blocks: "required" }));
  assert.deepEqual(planned.fit.fitInputs, { blocks: [2, 2] });
  const hashes = await fingerprint(planned.operands);
  // SHA-256 of two little-endian binary64 values 2.0 (struct.pack("<2d", 2, 2)).
  assert.equal(hashes.fitInputs.blocks, "f266388db081c55439a481be47a06e8dd6cc35de2b587c43429cfeed43c2770e");
  assert.deepEqual(Object.keys(hashes.effective), ["x_train", "y_train", "x_eval"]);
  assert.deepEqual(Array.from(planned.fit.y.flat()), [0.1, 0.2, 0.3].map(Math.fround));
});

test("a missing value is fingerprinted as the canonical binary64 NaN", async () => {
  // struct.pack("<2d", nan, 1.0) in Python.
  assert.equal(await hashBinary64([Number.NaN, 1]), "8aeecee86b08008eb4bf6ce9761c4823470e3ed785573b3b59dbcdb8bbb158c0");
});

test("a replay is the saved run only when every recorded fingerprint is reproduced", async () => {
  const planned = materialize(recipe({ blocks: [2, 2] }), dataset());
  const hashes = await fingerprint(planned.operands);
  const sealed = { effective_input_raw_f64le_sha256: hashes.effective, fit_input_raw_f64le_sha256: hashes.fitInputs };
  assert.equal(sameSealedInputs(hashes, sealed), true);
  assert.equal(sameSealedInputs(hashes, { ...sealed, fit_input_raw_f64le_sha256: { blocks: "0".repeat(64) } }), false);
  assert.equal(sameSealedInputs(hashes, { effective_input_raw_f64le_sha256: hashes.effective }), false);
  assert.equal(sameSealedInputs(hashes, undefined), false);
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

test("a local dataset must materialize under the recipe with its names and identities", () => {
  const archived = dataset();
  const local = (change = () => {}) => { const data = structuredClone(archived); change(data); return data; };
  const blocks = recipe({ blocks: [2, 2] });
  assert.ok(checkLocalDataset(blocks, archived, local(data => { data.evaluate.x[0][0] = 9; })));
  // Block sizes are bound to the archived columns.
  assert.throws(() => checkLocalDataset(blocks, archived, local(data => {
    data.fit.x = data.fit.x.map(row => row.slice(0, 3)); data.evaluate.x = data.evaluate.x.map(row => row.slice(0, 3));
  })), /do not partition 3 columns/);
  assert.throws(() => checkLocalDataset(blocks, archived, local(data => { data.evaluate.sample_ids = ["f1"]; })),
    /overlap the fit partition/);
  // A target-domain recipe needs its sidecar, and the sidecar needs distinct identities.
  const domain = { sample_ids: ["t1"], x: [[1, 1, 1, 1]] };
  const transfer = recipe({ X_target: "target_domain" });
  const withDomain = dataset(undefined, { target_domain: domain });
  assert.ok(checkLocalDataset(transfer, withDomain, structuredClone(withDomain)));
  assert.throws(() => checkLocalDataset(transfer, withDomain, local()), /calibration sidecar/);
  assert.throws(() => checkLocalDataset(transfer, withDomain, { ...structuredClone(withDomain),
    target_domain: { ...domain, sample_ids: ["f1"] } }), /overlap the partitions/);
});

test("archived sample weights admit only the archived calibration rows in their archived order", () => {
  const archived = dataset();
  const weights = recipe({ sample_weight: [0.5, 0.5, 1] });
  const local = change => { const data = structuredClone(archived); change(data); return data; };
  assert.ok(checkLocalDataset(weights, archived, local(data => { data.fit.y[0][0] = 0.15; })));
  assert.throws(() => checkLocalDataset(weights, archived, local(data => { data.fit.sample_ids = ["f1", "f2", "other"]; })),
    /belong to the archived calibration rows/);
  assert.throws(() => checkLocalDataset(weights, archived, local(data => { data.fit.sample_ids.reverse(); })),
    /belong to the archived calibration rows/);
  assert.throws(() => checkLocalDataset(weights, archived, local(data => {
    data.fit.x.pop(); data.fit.y.pop(); data.fit.sample_ids.pop();
  })), /one finite nonnegative weight/);
});
