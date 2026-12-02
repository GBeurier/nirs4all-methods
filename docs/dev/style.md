# Coding conventions

Keep the native implementation in C++17 and expose C-compatible types in
installed headers. Translate exceptions at the public boundary. The owner
implements the numerical operation once; bindings adapt arrays, result
ownership and diagnostics for their host.

Changes to method declarations, defaults, signatures or fitted-state contracts
need the matching fixtures, scientific documentation and compatibility
entry. The root contribution guide provides language-specific formatting and
review guidance. [Contributing](https://github.com/GBeurier/nirs4all-methods/blob/main/CONTRIBUTING.md) ·
[ABI stability policy](../abi/stability_policy.md)
