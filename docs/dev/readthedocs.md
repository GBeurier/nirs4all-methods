# Documentation hosting

GitHub Pages serves the Methods documentation. Pull requests build the
scientific pages and test the comparison table. A main or release-candidate
build retrieves the complete evidence artifact from the successful full qualification run
for its own commit. The deploy job targets main.
[Public documentation](https://methods.nirs4all.org/)

Read the Docs uses the same Sphinx source. Its pre-build step stages the
published UI package for the interactive comparison table. Builds without
a prediction artifact expose the dated benchmark archive.

For a local comparison build and the standalone HTML export, see the
[comparison contract](../dashboard_contract.md).
