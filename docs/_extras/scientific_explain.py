"""Model explanations: Shapley-family, surrogate and perturbation attributions (ABI 2.23)."""

_REPO = "https://github.com/GBeurier/nirs4all-methods/blob/main/"
_HEADER = _REPO + "cpp/include/n4m/explain.h"
_C_API = _REPO + "cpp/src/c_api/c_api_explain.cpp"
_COMMON = _REPO + "cpp/src/core/explain/explain_common.cpp"
_CPP_TEST = _REPO + "cpp/tests/test_explain.cpp"
_PY_TEST = _REPO + "bindings/python/tests/test_explain.py"
_JS_TEST = _REPO + "bindings/js/test/run_explain.mjs"
_DOC = _REPO + "docs/EXPLAIN.md"
_SCHEMA = _REPO + "docs/explain/explanation_v1.schema.json"

SCIENTIFIC_CONTENT: dict[str, dict[str, str]] = {
    "diagnostics_explain_model_agnostic": {
        "title": "Ask/tell group Shapley, LIME and occlusion explanations of any model",
        "paper": (
            "Shapley (1953), A Value for n-Person Games, in Contributions to the Theory of Games II, "
            "Annals of Mathematics Studies 28, 307-317, https://doi.org/10.1515/9781400881970-018. "
            "Permutation sampling: Strumbelj and Kononenko (2014), Explaining prediction models and "
            "individual predictions with feature contributions, Knowledge and Information Systems 41(3), "
            "647-665, https://doi.org/10.1007/s10115-013-0679-x; antithetic (forward/reverse) orders: "
            "Mitchell, Cooper, Frank and Holmes (2022), Sampling Permutations for Shapley Value "
            "Estimation, Journal of Machine Learning Research 23, "
            "https://www.jmlr.org/papers/v23/21-0439.html. Kernel SHAP: Lundberg and Lee (2017), A "
            "Unified Approach to Interpreting Model Predictions, NeurIPS 30, "
            "https://arxiv.org/abs/1705.07874. LIME: Ribeiro, Singh and Guestrin (2016), \"Why Should I "
            "Trust You?\": Explaining the Predictions of Any Classifier, KDD, 1135-1144, "
            "https://doi.org/10.1145/2939672.2939778. Occlusion: Zeiler and Fergus (2014), Visualizing "
            "and Understanding Convolutional Networks, ECCV, LNCS 8689, 818-833, "
            "https://doi.org/10.1007/978-3-319-10590-1_53. Interventional value function: Janzing, "
            "Minorics and Bloebaum (2020), Feature relevance quantification in explainable AI: A causal "
            "problem, AISTATS, PMLR 108, 2907-2916, https://proceedings.mlr.press/v108/janzing20a.html."
        ),
        "principle": (
            "Feature groups partitioning the explained features are the players of a coalition game. The "
            "value v(S) is the host model output when the groups in S keep the explained row's values and"
            " absent groups take baseline values: each background row averaged over the background "
            "(interventional), the background column mean, or a straight-line bridge across each maximal "
            "run of absent contiguous groups. Exact SHAP enumerates all $2^G$ coalitions ($G\\le 16$) with"
            " Shapley weights $|S|!(G-|S|-1)!/G!$. Permutation SHAP draws uniform group orders and "
            "averages the marginal contributions of each forward chain and its antithetic reverse chain; "
            "each chain telescopes from v(empty) to v(full), so the estimate is additive by construction "
            "and its standard error is $\\mathrm{sd}/\\sqrt{P}$ over P draws. Kernel SHAP solves the "
            "Shapley-kernel weighted least squares with the efficiency constraint eliminated exactly; it "
            "enumerates every proper coalition when the budget allows (then equal to exact SHAP) and "
            "otherwise samples coalition sizes proportionally to their kernel mass with complement "
            "pairing. LIME fits a weighted ridge surrogate of v(z) on binary group masks with an "
            "exponential kernel of the cosine distance to the all-present mask. Occlusion reports "
            "$f(x)-v(\\text{all except } g)$."
        ),
        "use_cases": (
            "Explaining any fitted regressor or classifier output (prediction in original units, "
            "one class probability or a decision score) whose predictions the host can compute in "
            "batches with any backend, including Python, WebAssembly, ONNX or asynchronous "
            "workers. For NIR spectra, grouped explanations over contiguous wavelength windows or "
            "chemically informed bands with the interpolation baseline, exact SHAP for a handful "
            "of bands, and permutation SHAP with standard errors for larger group counts."
        ),
        "limitations": (
            "At the default of 10 permutations, intervals of plus or minus 1.96 standard errors covered "
            "the true contribution in 88% of cases in one simulation. Coverage was 83% with 5 "
            "permutations and 94% with 50. Use at least 50 for decisions and check stability. Sampled "
            "Kernel SHAP reports no standard error. In one six-group test the root mean square error fell"
            " from 0.41 with 10 coalitions to 0.04 with 40. LIME and occlusion need not sum to the "
            "prediction. Masking correlated bands can produce unrealistic spectra. The contributions "
            "describe the fitted model and depend on the chosen baseline."
        ),
        "implementation": (
            "Pass a function that predicts finite outputs for batches of perturbed rows. Python `explain`"
            " accepts exact, permutation and Kernel SHAP, LIME and occlusion. Local gradients are "
            "unavailable through this function. Exact SHAP evaluates every coalition for up to 16 groups."
        ),
        "provenance": "; ".join((
            _HEADER,
            _REPO + "cpp/src/core/explain/explain_session.cpp",
            _REPO + "cpp/src/core/explain/grouping.cpp",
            _COMMON, _C_API, _CPP_TEST, _PY_TEST, _JS_TEST, _DOC, _SCHEMA,
        )),
    },
    "diagnostics_explain_linear_shap": {
        "title": "Exact interventional SHAP of affine models",
        "paper": (
            "Lundberg and Lee (2017), A Unified Approach to Interpreting Model Predictions, Advances in "
            "Neural Information Processing Systems 30 (Corollary 1, Linear SHAP under input feature "
            "independence), "
            "https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html"
            " and https://arxiv.org/abs/1705.07874 (the paper has no DOI; title, authors and volume were "
            "checked against the proceedings record and the corollary against the arXiv text). The "
            "interventional value function follows Janzing, Minorics and Bloebaum (2020), Feature "
            "relevance quantification in explainable AI: A causal problem, Proceedings of the Twenty "
            "Third International Conference on Artificial Intelligence and Statistics, PMLR 108, "
            "2907-2916, https://proceedings.mlr.press/v108/janzing20a.html."
        ),
        "principle": (
            r"For an affine model $f(z)=z\cdot B+c$ with coefficients B (features by outputs) "
            "expressed in the explained space and a reference vector r of background column means, "
            r"the attribution of group g to output o is $\sum_{j\in g}B_{jo}(x_j-r_j)$ and the "
            r"expected value is $r\cdot B_{:,o}+c_o$. Because the model is additive, this equals "
            "exact interventional SHAP against the background, and group sums are exact group "
            "Shapley values; attributions plus the expected value reproduce the prediction. "
            "Without a feature-to-group map every feature is its own group; the optional "
            "predictions output is $z\\cdot B+c$ itself."
        ),
        "use_cases": (
            "Exact, evaluation-free explanations of PLS, PCR, Ridge and any linear pipeline whose "
            "coefficients and intercept are expressed in the space being explained, per wavelength "
            "or over spectral groups, and as an oracle for sampled model-agnostic estimators."
        ),
        "limitations": (
            "Use coefficients and background means in the feature space of `X`. A model fitted after "
            "preprocessing attributes contributions to the transformed features. Strongly correlated "
            "wavelengths can receive large contributions of opposite signs. Supply finite inputs."
        ),
        "implementation": (
            "The result contains contributions by row, group and output, the expected value of each "
            "output and the predictions. Adding the contributions to the expected value recovers each "
            "prediction."
        ),
        "provenance": "; ".join((
            _HEADER,
            _REPO + "cpp/src/core/explain/linear_shap.cpp",
            _COMMON, _C_API, _CPP_TEST, _PY_TEST, _DOC,
        )),
    },
    "diagnostics_explain_tree_shap": {
        "title": "Path-dependent TreeSHAP over generic flat tree ensembles",
        "paper": (
            "Lundberg, Erion, Chen, DeGrave, Prutkin, Nair, Katz, Himmelfarb, Bansal and Lee "
            "(2020), From local explanations to global understanding with explainable AI for "
            "trees, Nature Machine Intelligence 2, 56-67, Algorithm 2, "
            "https://doi.org/10.1038/s42256-019-0138-9."
        ),
        "principle": (
            "Path-dependent TreeSHAP computes exact Shapley values of the conditional expectation "
            "estimated by each tree, where an absent feature follows both children weighted by "
            "their training covers. Algorithm 2 tracks, along each root-to-leaf path, the "
            "proportion of coalitions of each size that reach the node (extend and unwind of the "
            "unique-feature path), giving polynomial cost in depth instead of exponential cost in "
            "features. Zero fractions are cover[child]/(cover[left]+cover[right]) and the expected "
            "value is the same recursive cover-weighted mean, so additivity is exact for every "
            "tree. The ensemble output is base_offset plus tree_scale times the sum of leaf values; "
            "grouped values are sums of per-feature values."
        ),
        "use_cases": (
            "Exact explanations of exported decision trees, random forests (tree_scale 1/n_trees) "
            "and gradient-boosted ensembles (learning rate and base offset), with multi-output "
            "leaves, scikit-learn/LightGBM or XGBoost split conventions and default-left handling "
            "of missing values."
        ),
        "limitations": (
            "Branch covers estimate path probabilities from the training samples. Even for independent "
            "features these estimates can give different contributions from interventional SHAP. Groups "
            "sum individual contributions. Supply positive, finite covers, finite thresholds and finite "
            "leaf values. Missing values require `default_left`."
        ),
        "implementation": (
            "A C++17 kernel behind n4m_explain_tree_path_dependent_v1, written after the reference "
            "shap tree_shap.h with an explicit stack so deep trees cannot exhaust small WebAssembly "
            "stacks, consumes a flat ensemble of concatenated nodes with per-tree offsets and local "
            "child indices. Python n4m.explain.tree_shap and JavaScript treeShap marshal the ABI. "
            "Tests compare a brute-force conditional-expectation oracle and pin parity with shap "
            "0.51 TreeExplainer (tree_path_dependent) for scikit-learn trees, forests and gradient "
            "boosting."
        ),
        "provenance": "; ".join((
            _HEADER,
            _REPO + "cpp/src/core/explain/tree_shap.cpp",
            _COMMON, _C_API, _CPP_TEST, _PY_TEST, _DOC,
        )),
    },
}
