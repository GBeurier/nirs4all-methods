/** Load and identify the installed Node.js qualification runtimes. */
import { createHash } from "node:crypto";
import { readFile, realpath } from "node:fs/promises";
import { dirname, join } from "node:path";
import { pathToFileURL } from "node:url";

export async function nodePipelineSDK(corePath, methodsPath) {
  const methodsEntry = await realpath(methodsPath);
  const hash = async path => createHash("sha256").update(await readFile(path)).digest("hex");
  const [core, methods, coreSdkModuleSha256, methodsModuleSha256, methodsWasmSha256] = await Promise.all([
    import(pathToFileURL(corePath)), import(pathToFileURL(methodsEntry)), hash(corePath),
    hash(methodsEntry), hash(join(dirname(methodsEntry), "n4m.wasm")),
  ]);
  await methods.loadModule();
  return { core, methods, runtime: {
    node: process.version, n4m: methods.version(), coreSdkModuleSha256,
    methodsModuleSha256, methodsWasmSha256,
  } };
}
