# AOM routing invariance

Deployable routing must not depend on dataset name, source labels, filename,
path or supplier ID. Changing them must not change the selected route or
predictions. Source-route lookup is forbidden.

Use metadata-invariance tests for all routed selectors. The tests exercise
the same input values after changing identifying metadata. Statistical
features, task targets and declared sample identities retain their normal
scientific meaning.
