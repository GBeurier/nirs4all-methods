export function archiveTransport(root, encoding, receiptEncoding) {
  const packed = encoding === "gzip";

  function resolve(path) {
    const url = new URL(path, root);
    if (!url.href.startsWith(root.href)) throw new Error("Invalid qualification asset path.");
    return url;
  }

  function isPackedReceipt(url) {
    const [directory, ...path] = url.pathname.slice(root.pathname.length).split("/");
    return receiptEncoding === "gzip" && path.length > 0 && !["runtime", "runtimes"].includes(directory)
      && url.pathname.endsWith(".json");
  }

  function archiveHref(path) {
    const url = resolve(path);
    if ((packed && url.pathname.endsWith(".n4a")) || isPackedReceipt(url)) url.pathname += ".gz";
    return url.href;
  }

  async function fetchFile(path) {
    const original = resolve(path);
    const receipt = isPackedReceipt(original);
    const compressed = receipt || (packed && original.pathname.endsWith(".n4a"));
    const response = await fetch(archiveHref(path));
    if (!response.ok) throw new Error(`Qualification asset returned HTTP ${response.status}.`);
    if (!compressed) return response;
    const stream = response.body.pipeThrough(new DecompressionStream("gzip"));
    const type = receipt ? "application/json" : "application/octet-stream";
    return new Response(stream, { headers: { "Content-Type": type } });
  }

  function enableDownloads(container, onError) {
    if (!packed) return;
    container.addEventListener("click", async event => {
      if (event.defaultPrevented || event.button || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      const link = event.target.closest?.("a[href]");
      if (!link || !link.href.startsWith(root.href)) return;
      const url = new URL(link.href);
      if (!url.pathname.endsWith(".n4a.gz")) return;
      event.preventDefault();
      try {
        url.pathname = url.pathname.slice(0, -3);
        const response = await fetchFile(url.href);
        const object = URL.createObjectURL(await response.blob());
        const download = document.createElement("a");
        download.href = object;
        download.download = decodeURIComponent(url.pathname.split("/").at(-1));
        download.click();
        setTimeout(() => URL.revokeObjectURL(object), 1000);
      } catch (error) {
        onError(`Cannot download this n4a archive. ${error.message}`);
      }
    });
  }

  return { archiveHref, fetchFile, enableDownloads };
}
