/** Store exact qualification members through the owner SDK and read them back. */
import assert from "node:assert/strict";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { pathToFileURL } from "node:url";

const [modulePath, jobPath] = process.argv.slice(2);
const { openN4aContainer, writeN4aContainer } = await import(pathToFileURL(modulePath));
if (typeof openN4aContainer !== "function" || typeof writeN4aContainer !== "function") {
  throw new Error("The nirs4all SDK must expose the V1 container writer and reader.");
}

const jobs = JSON.parse(await readFile(jobPath, "utf8"));
for (const job of jobs) {
  const members = await Promise.all(job.members.map(async ({ path, file }) => ({
    path, bytes: await readFile(file),
  })));
  const { archiveBytes, receipt } = await writeN4aContainer(
    await readFile(job.manifest, "utf8"), members,
  );
  const opened = await openN4aContainer(archiveBytes);
  try {
    for (const { path, bytes } of members) {
      assert.deepEqual(Buffer.from(await opened.readMember(path)), bytes);
    }
  } finally {
    opened.close();
  }
  await mkdir(dirname(job.output), { recursive: true });
  await writeFile(job.output, archiveBytes, { flag: "wx" });
  await writeFile(job.receipt, JSON.stringify(receipt, null, 2) + "\n", { flag: "wx" });
}
