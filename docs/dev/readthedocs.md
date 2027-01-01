# Documentation hosting

GitHub Pages serves the Methods documentation. Pull requests build the
scientific pages and test the comparison table. The `docs.yml` workflow publishes on manual dispatch from `main`.
It checks either the compressed reference campaign or a reviewed site
archive against the supplied SHA-256 digest.
[Public documentation](https://methods.nirs4all.org/)

Read the Docs uses the same Sphinx source. Its pre-build step stages the
published UI package for the interactive comparison table. See the [release process](release_process.md) for publication options.

For a local comparison build and the standalone HTML export, see the
[comparison contract](../dashboard_contract.md).
