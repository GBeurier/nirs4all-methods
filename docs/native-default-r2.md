# R2 native artifact preflight

Use the Methods wire inspectors to check the N4MM payload produced by the
R2 nirs4all native training profile. Consult the release manifest for the
supported runtime versions and artifact digests.

Locate the raw N4MM payload using the archive manifest and extract it
to `extracted-methods-payload` for these examples.

## Python inspection

```python
from pathlib import Path

from pls4all import (
    SERIALIZED_MODEL_CAPABILITY_PIPELINE,
    SERIALIZED_MODEL_CAPABILITY_PREDICT,
    inspect_n4mm,
)

# An arbitrary extraction name is used: N4MM has no canonical extension.
payload = Path("extracted-methods-payload").read_bytes()
info = inspect_n4mm(payload)

if not info.capabilities & SERIALIZED_MODEL_CAPABILITY_PREDICT:
    raise RuntimeError("artifact is not prediction-capable")

if info.format_version == 2 or info.capabilities & SERIALIZED_MODEL_CAPABILITY_PIPELINE:
    if info.pipeline is None:
        raise RuntimeError("missing pipeline descriptor")
    if not info.capabilities & SERIALIZED_MODEL_CAPABILITY_PIPELINE:
        raise RuntimeError("pipeline capability is missing")
    print(info.pipeline.fingerprint)
```

The full Python package exposes the same inspector as
`n4m.lowlevel.migration.inspect_n4mm`. Inspection validates the magic, wire
version, recipe, dimensions, array lengths, checksum, exact end of payload and,
when present in format 2 or 3, the pipeline parameters. It does not fit, predict, or
import model state.

## JavaScript and C inspection

The following Node.js example uses the WebAssembly inspector.

```javascript
import { readFileSync } from "node:fs";
import {
  loadModule,
  inspectN4mm,
  SERIALIZED_MODEL_CAPABILITY_PREDICT,
} from "@nirs4all/methods";

await loadModule();
const payload = new Uint8Array(readFileSync("extracted-methods-payload"));
const info = inspectN4mm(payload);
if ((info.capabilities & SERIALIZED_MODEL_CAPABILITY_PREDICT) === 0n) {
  throw new Error("artifact is not prediction-capable");
}
```

C consumers call `n4m_serialization_inspect_model_v1` and, when plan details
matter, `n4m_serialization_inspect_pipeline_v1`. The latter receives both the
output pointer and its allocation size. See the
[serialization contract](architecture/serialization.md) for the ABI structs,
status codes, zero-on-error rule and fingerprint algorithm.

## Limitations and their preflight

| Public limitation | Preflight | Stable outcome/remediation |
| --- | --- | --- |
| Format 2 and the optional pipeline in format 3 support only row-wise SNV (`ddof=0`) -> Savitzky-Golay interpolation (`derivative=0`, `delta=1`) -> PLS regression. It is not a general pipeline envelope. | For this pipeline require format 2 or 3, the `PIPELINE` capability and a non-null pipeline descriptor; inspect its semantic profile, ordered operators, parameters, widths and fingerprint. | Unsupported fit recipes fail before export; altered recipes return `N4M_ERR_UNSUPPORTED` or `N4M_ERR_CORRUPT_BUFFER`. Use a supported native pipeline or retain the full source contract. |
| Format 1 is valid raw fitted-model state and carries no pipeline. | `format_version == 1` and `pipeline is None`. | Do not infer preprocessing from a filename or sidecar. Supply preprocessing under a separately versioned contract. |
| Imported affine predictors are prediction-only. | Check both `PREDICT` and `AFFINE`; confirm `TRANSFORM` is absent. | Do not call latent transform APIs for that artifact. |
| Future wire versions are not silently accepted. | Run the inspector on all bytes before import. | `N4M_ERR_VERSION_INCOMPATIBLE`; upgrade the reader or use a supported conversion path. |
| Truncated, checksum-invalid or trailing data is rejected. | Run the inspector before allocating downstream model state. | `N4M_ERR_CORRUPT_BUFFER`; reacquire the artifact. |
| N4MM import requires writer ABI 2.32. | Check the major and minor in `writer_abi`. | A mismatch returns `N4M_ERR_VERSION_INCOMPATIBLE`. Fit the model again. |
| N4MM is neither a full Core Archive V2 nor a `.n4a` bundle and has no canonical standalone extension. | Resolve it through the owning archive manifest, then inspect its bytes. | Keep archive metadata, dataset/pipeline contracts and scientific evidence outside N4MM. |
| Python, R (`n4m_model_import()`, `n4m_model_export()`) Rust (`Model::import_n4mm`) and JS (`NativeModel.fromN4mm()`, `toN4mm()`) import and export fitted N4MM state; MATLAB/Octave has no N4MM import/export wrapper. | Check the selected binding's documented surface before artifact transfer. | Do not infer cross-binding artifact support from method-fit parity. Use the import of C, Python, R, Rust or JS. |

## Scientific contract

The pipeline in formats 2 and 3 is intentionally tied to documented scientific
methods. Review the method pages for [SNV](methods/pp_snv.md),
[Savitzky-Golay](methods/pp_savgol.md), and [PLS](methods/pls.md), including
their equations, assumptions, and references.
