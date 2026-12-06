// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Seal the validated DAG records from a non-WASM host with the Core SDK.
import { readFile, writeFile } from 'node:fs/promises';
import { pathToFileURL } from 'node:url';

const [sdk, requests] = process.argv.slice(2);
const core = await import(pathToFileURL(sdk));
for (const { path, run, inputs } of JSON.parse(await readFile(requests, 'utf8'))) {
  const { archiveBytes } = await core.sealProcedureChartResults(run, { inputs });
  await writeFile(path, archiveBytes);
}
