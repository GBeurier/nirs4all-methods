/** Store exact qualification members through the owner SDK and read them back. */
import assert from "node:assert/strict";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { pathToFileURL } from "node:url";

const [modulePath, jobPath] = process.argv.slice(2);
const { open_n4a_container, write_n4a_container } = await import(pathToFileURL(modulePath));
if (typeof open_n4a_container !== "function" || typeof write_n4a_container !== "function") {
  throw new Error("The nirs4all SDK must expose the V1 container writer and reader.");
}

const jobs = JSON.parse(await readFile(jobPath, "utf8"));
for (const job of jobs) {
  const members = await Promise.all(job.members.map(async ({ path, file }) => ({
    path, bytes: await readFile(file),
  })));
  const { archive_bytes, receipt } = await write_n4a_container(
    await readFile(job.manifest, "utf8"), members,
  );
  const opened = await open_n4a_container(archive_bytes);
  try {
    for (const { path, bytes } of members) {
      assert.deepEqual(Buffer.from(await opened.read_member(path)), bytes);
    }
  } finally {
    opened.close();
  }
  await mkdir(dirname(job.output), { recursive: true });
  await writeFile(job.output, archive_bytes, { flag: "wx" });
  await writeFile(job.receipt, JSON.stringify(receipt, null, 2) + "\n", { flag: "wx" });
}
