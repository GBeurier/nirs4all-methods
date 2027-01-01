import fs from 'node:fs';
import {compare} from '../javascript/stock.mjs';

const [n, p, limit] = process.argv.slice(3).map(Number);
function matrix(file, width) {
  const bytes = fs.readFileSync(file);
  const a = new Float64Array(bytes.buffer, bytes.byteOffset, n * width);
  return Array.from({length: n}, (_, i) => Array.from(a.subarray(i * width, (i + 1) * width)));
}

const input = {method: 'kopls', x: matrix('x', p), y: matrix('y', 1), params: {gamma: 1 / p}};
const manifest = new URL('../javascript/node_modules/ml-pls/package.json', import.meta.url);
fs.writeFileSync('ready', JSON.parse(fs.readFileSync(manifest)).version);
let best = Infinity;
let used = 0;
for (let i = 0; i < 5; i++) {
  const start = process.cpuUsage();
  const output = compare(input);
  const delta = process.cpuUsage(start);
  const elapsed = (delta.user + delta.system) / 1e6;
  if (!Number.isFinite(output[0][0])) throw new Error('Invalid K-OPLS prediction');
  used += elapsed;
  if (used > limit) {
    fs.writeFileSync('expired', '');
    break;
  }
  best = Math.min(best, elapsed);
  fs.writeFileSync('cpu', String(best));
  if (used + 1.5 * elapsed > limit) break;
}
