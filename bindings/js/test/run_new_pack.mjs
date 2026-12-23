// Smoke for the broad-model-pack additions: ECR, O2PLS (generic fitModel path),
// the AOM-Ridge blender + AOM operator-PLS stack bridges, and the DataTwinning /
// SystematicCircular splitters. Asserts finite, signal-correlated predictions
// and well-formed split masks. Run: node --experimental-vm-modules run_new_pack.mjs
import { fileURLToPath } from 'node:url'
import { dirname, resolve } from 'node:path'

const here = dirname(fileURLToPath(import.meta.url))
const n4m = await import(resolve(here, '..', 'dist', 'index.js'))
await n4m.loadModule()

let failed = 0
const ok = (c, m) => { if (c) console.log('  ✓ ' + m); else { console.error('  ✗ ' + m); failed++ } }

// structured regression: y depends on a few wavelengths
const n = 60, p = 16
let s = 9876 >>> 0
const rng = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296)
const beta = Array.from({ length: p }, (_, j) => (j % 4 === 0 ? 1.3 : j % 5 === 0 ? -0.6 : 0))
const Xd = new Float64Array(n * p)
const Yd = new Float64Array(n)
for (let i = 0; i < n; i++) {
  let yi = 3
  for (let j = 0; j < p; j++) {
    const v = rng() * 2 - 1 + Math.sin((i + j) * 0.05)
    Xd[i * p + j] = v
    yi += v * beta[j]
  }
  Yd[i] = yi + (rng() - 0.5) * 0.05
}
const X = { data: Xd, rows: n, cols: p }
const Y = { data: Yd, rows: n, cols: 1 }

const finite = (a) => a.length > 0 && Array.from(a).every((v) => Number.isFinite(v))
function corr(predData) {
  const a = Array.from(predData), b = Array.from(Yd)
  const ma = a.reduce((x, y) => x + y, 0) / n, mb = b.reduce((x, y) => x + y, 0) / n
  let c = 0, va = 0, vb = 0
  for (let i = 0; i < n; i++) { c += (a[i] - ma) * (b[i] - mb); va += (a[i] - ma) ** 2; vb += (b[i] - mb) ** 2 }
  return va > 0 && vb > 0 ? c / Math.sqrt(va * vb) : 0
}

// ---- ECR + O2PLS via the generic dispatcher ----
const ecr = n4m.fitModel('ECR', X, Y, 6, [0.5])
ok(finite(ecr.coefficients), 'ECR coefficients finite')
const ecrPred = n4m.predictModel(ecr, X)
ok(finite(ecrPred.data) && corr(ecrPred.data) > 0.8, `ECR predictions correlate (r=${corr(ecrPred.data).toFixed(3)})`)

// Two predictive and one Y-orthogonal direction need a target block with
// residual variation after the three-direction bootstrap. Four independent
// targets exercise that path without relying on numerical null directions.
const q = 4
const YmultiData = new Float64Array(n * q)
for (let i = 0; i < n; i++) {
  YmultiData[q * i] = Yd[i]
  YmultiData[q * i + 1] = 0.3 + 0.5 * Xd[i * p + 2] - 0.2 * Xd[i * p + 6]
  YmultiData[q * i + 2] = -0.7 + 0.4 * Xd[i * p + 3] + 0.6 * Xd[i * p + 9]
  YmultiData[q * i + 3] = 0.2 - 0.6 * Xd[i * p + 7] + 0.4 * Xd[i * p + 11]
}
const o2 = n4m.fitModel('O2PLS', X, { data: YmultiData, rows: n, cols: q }, 2, [2, 1, 1])
ok(finite(o2.coefficients), 'O2PLS coefficients finite')
const o2Pred = n4m.predictModel(o2, X)
// The native O2PLS parity test checks its numerical contract directly.
const o2FirstTarget = Array.from({ length: n }, (_, i) => o2Pred.data[q * i])
ok(finite(o2Pred.data) && corr(o2FirstTarget) > 0.1, `O2PLS predictions are nondegenerate (r=${corr(o2FirstTarget).toFixed(3)})`)

// MB-PLS must preserve the declared block partition. The held-out oracle is
// the native C ABI fit with the Methods 1.7.0 Westerhuis block weighting.
const mbN = 21, mbP = 12
const mbXData = new Float64Array(mbN * mbP)
const mbYData = new Float64Array(mbN)
for (let i = 0; i < mbN; i++) {
  for (let j = 0; j < mbP; j++) {
    mbXData[i * mbP + j] = Math.sin((i + 1) * (j + 1) / 9)
      + Math.cos((i + 1) + (j + 1) / 7) + (i + 1) * (j + 1) / 100
  }
  mbYData[i] = 1.3 + 0.7 * mbXData[i * mbP + 1] - 0.4 * mbXData[i * mbP + 5]
}
const mbX = { data: mbXData, rows: mbN, cols: mbP }
const mbY = { data: mbYData, rows: mbN, cols: 1 }
const mbHeldData = new Float64Array(3 * mbP)
for (const [row, source] of [1, 7, 16].entries()) {
  for (let j = 0; j < mbP; j++) mbHeldData[row * mbP + j] = mbXData[source * mbP + j] + 0.031
}
const mb = n4m.fitModel('MBPLS', mbX, mbY, 2, [4, 4, 4])
const mbPred = n4m.predictModel(mb, { data: mbHeldData, rows: 3, cols: mbP }).data
const mbOracle = [1.3180900068662502, 2.032086015882265, 0.7167127107358867]
ok(mb.intercept !== null && mbPred.every((value, i) => Math.abs(value - mbOracle[i]) < 1e-10),
   'MBPLS block-aware held-out predictions match native n4m')
for (const blocks of [[], [12], [4, 4, 5]]) {
  let rejected = false
  try { n4m.fitModel('MBPLS', mbX, mbY, 2, blocks) } catch { rejected = true }
  ok(rejected, `MBPLS rejects invalid block_sizes ${JSON.stringify(blocks)}`)
}

// scale_y of the MB-PLS role gives every response the same weight. First two rows
// of a NumPy calculation: PLS2 on the blocks divided by the root of their width, on
// the centred (and scaled) responses, back in their units.
const syN = 30, syP = 12
const syX = { data: new Float64Array(syN * syP), rows: syN, cols: syP }
const syY = { data: new Float64Array(syN * 2), rows: syN, cols: 2 }
for (let r = 0; r < syN; r++) {
  const i = r + 1
  for (let c = 0; c < syP; c++) {
    const j = c + 1
    syX.data[r * syP + c] = Math.sin(0.7 * i * j) + Math.cos(0.3 * i + j) * j / 4
  }
  syY.data[r * 2] = syX.data[r * syP] + syX.data[r * syP + 6] + 0.1 * Math.sin(i * i)
  syY.data[r * 2 + 1] = 100 * syX.data[r * syP + 1] + Math.cos(5 * i)
}
for (const [params, expected] of [
  [{ n_components: 2 }, [-0.901655360655, 47.759052348898, -0.419791085003, -17.189178048957]],
  [{ n_components: 2, scale_y: true },
    [0.481912299338, -43.159306869847, 0.668663444932, -68.504371549762]],
]) {
  const model = new n4m.MBPLS(params).fit(syX, syY, { blocks: [4, 8] })
  const values = model.predict(syX).data
  ok(expected.every((value, i) => Math.abs(values[i] - value) < 1e-9),
     `MBPLS scale_y=${params.scale_y ?? false} gives the independent predictions`)
  model.dispose()
}

// Group-sparse PLS carries one explicit group id per feature. These frozen
// held-out predictions come from the native gPLS role for two group counts.
const gsN = 21, gsP = 8
const gsXData = new Float64Array(gsN * gsP)
const gsYData = new Float64Array(gsN)
for (let i = 0; i < gsN; i++) {
  for (let j = 0; j < gsP; j++) {
    gsXData[i * gsP + j] = Math.sin((i + 1) * (j + 1) / 9)
      + Math.cos((i + 1) + (j + 1) / 7) + (i + 1) * (j + 1) / 100
  }
  gsYData[i] = 1.3 + 0.7 * gsXData[i * gsP + 1] - 0.4 * gsXData[i * gsP + 5]
}
const gsX = { data: gsXData, rows: gsN, cols: gsP }
const gsY = { data: gsYData, rows: gsN, cols: 1 }
const gsHeld = new Float64Array(3 * gsP)
for (const [row, source] of [1, 7, 16].entries()) {
  for (let j = 0; j < gsP; j++) gsHeld[row * gsP + j] = gsXData[source * gsP + j] + 0.031
}
const gsGroups = [0, 0, 1, 1, 2, 2, 3, 3]
for (const [keep, oracle] of [
  [0, [1.2143693341803283, 2.3734280542545574, 0.5487353765491902]],
  [2, [1.047669784392077, 2.354796506579913, 0.6084972788600338]],
]) {
  const model = n4m.fitModel('GroupSparsePLS', gsX, gsY, 2, [keep, ...gsGroups])
  const pred = n4m.predictModel(model, { data: gsHeld, rows: 3, cols: gsP }).data
  ok(pred.every((value, i) => Math.abs(value - oracle[i]) < 1e-10),
    `GroupSparsePLS keep_groups=${keep} held-out predictions match Python n4m`)
}
for (const params of [[], [0.1], [2, 0, 0, 1, 1, 2, 2, 3, -1],
  [2, 0, 0, 1, 1, 2, 2, 3, 0.5], [0.1, ...gsGroups]]) {
  let rejected = false
  try { n4m.fitModel('GroupSparsePLS', gsX, gsY, 2, params) } catch { rejected = true }
  ok(rejected, `GroupSparsePLS rejects invalid groups ${JSON.stringify(params)}`)
}

// ---- AOM-Ridge blender + AOM operator-PLS stack ----
const ridge = n4m.fitAomRidge(X, Y, { cv: 4 })
ok(finite(ridge.coefficients) && finite(ridge.intercept), 'AOM-Ridge coeffs + intercept finite')
const ridgePred = n4m.predictModel(ridge, X)
ok(finite(ridgePred.data) && corr(ridgePred.data) > 0.7, `AOM-Ridge predictions correlate (r=${corr(ridgePred.data).toFixed(3)})`)

const stack = n4m.fitAomStack(X, Y, { cv: 4, maxComponents: 8 })
ok(finite(stack.coefficients) && finite(stack.intercept), 'AOM-Stack coeffs + intercept finite')
const stackPred = n4m.predictModel(stack, X)
ok(finite(stackPred.data) && corr(stackPred.data) > 0.7, `AOM-Stack predictions correlate (r=${corr(stackPred.data).toFixed(3)})`)

// ---- new splitters ----
const dt = n4m.computeSplit('DataTwinning', X, null, { testSize: 0.25 })
const nDt = Array.from(dt).filter((v) => v === 1).length
ok(dt.length === n && nDt > 0 && nDt < n, `DataTwinning mask has ${nDt}/${n} test rows`)

const sc = n4m.computeSplit('SystematicCircular', X, Y, { testSize: 0.25 })
const nSc = Array.from(sc).filter((v) => v === 1).length
ok(sc.length === n && nSc > 0 && nSc < n, `SystematicCircular mask has ${nSc}/${n} test rows`)

if (failed) { console.error(`NEW PACK SMOKE FAILED (${failed})`); process.exit(1) }
console.log('NEW PACK SMOKE PASSED')
