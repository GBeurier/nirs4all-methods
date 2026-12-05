/** Load and identify the installed Node.js qualification runtimes. */
import { createHash } from "node:crypto";
import { readFile, realpath } from "node:fs/promises";
import { dirname, join } from "node:path";
import { pathToFileURL } from "node:url";

export async function nodePipelineSDK(corePath, methodsPath) {
  const methodsEntry = await realpath(methodsPath);
  const coreRoot = join(dirname(corePath), "..");
  const hash = async path => createHash("sha256").update(await readFile(path)).digest("hex");
  const [core, methods, coreSdkModuleSha256, coreRoleModuleSha256, coreRoleSpectraModuleSha256, coreWasmModuleSha256,
    coreWasmSha256, methodsModuleSha256, methodsWasmSha256, corePackage] = await Promise.all([
      import(pathToFileURL(corePath)), import(pathToFileURL(methodsEntry)), hash(corePath),
      hash(join(dirname(corePath), "n4m-roles.js")),
      // Typed spectra (fitSpectra/transformSpectra) live in their own Core module when the SDK has them.
      hash(join(dirname(corePath), "n4m-role-spectra.js")).catch(() => undefined),
      hash(join(coreRoot, "native", "nirs4all_core_wasm_native.js")),
      hash(join(coreRoot, "native", "nirs4all_core_wasm_native_bg.wasm")),
      hash(methodsEntry), hash(join(dirname(methodsEntry), "n4m.wasm")),
      readFile(join(coreRoot, "package.json"), "utf8").then(JSON.parse),
    ]);
  await methods.loadModule();
  const wasmModule = methods.getModule();
  const revision = wasmModule.ccall("n4m_get_git_revision", "number", [], []);
  return { core, methods, runtime: {
    node: process.version, n4m: methods.version(), methods_version: methods.version(),
    methods_revision: wasmModule.UTF8ToString(revision), abi_version: methods.abiVersion(),
    sdk_version: corePackage.version, coreSdkModuleSha256, coreRoleModuleSha256,
    ...(coreRoleSpectraModuleSha256 && { coreRoleSpectraModuleSha256 }), coreWasmModuleSha256, coreWasmSha256,
    methodsModuleSha256, methodsWasmSha256,
  } };
}
