// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Public TypeScript API for the @nirs4all/methods binding — a
// non-idiomatic function library over libn4m (raw typed arrays in/out). See
// INPUT_CONTRACT.md and examples/consume.mjs.
//
// Example:
//   import * as n4m from "@nirs4all/methods";
//   await n4m.loadModule();
//   const model = n4m.fitPls({ data: X, rows, cols }, { data: y, rows, cols: 1 }, 3);
//   const preds = n4m.predictPls(model, { data: X, rows, cols });

import { getModule } from "./ffi.js";
export { SpectralEncoder, type SpectralEncodingOptions } from "./spectralEncoding.js";
export { Optimizer, type OptimizerOptions, type OptimizerTrial, type BatchResult,
         type OptimizerTrialRecord, type SearchAxis, type SearchConstraint,
         type TrialValue } from "./optimization.js";

export { loadModule, getModule, makeMatrixView, readArrayView } from "./ffi.js";
export { Context } from "./context.js";
export { preflightPca, preflightRepeatability, preflightSummary,
         preflightNearestNeighbors, preflightLocalContrast, preflightNoiseProxy, preflightSnv,
         preflightPairsWithinTolerance, preflightFactorAssociation, preflightHolmAdjust,
         preflightAdjustedRandIndex,
         statsCorrelationTest, statsBhAdjust, statsFactorAssociationExact, statsCorrelationExact,
         statsPermanova, statsPermdisp, statsPermanovaFreedmanLane,
         statsEnergyDistance, statsPcaMonitor,
         statsVarianceComponentsReml, statsVarianceComponentsIntervals,
         statsGroupMeans, statsRegressionScores,
         clusterHdbscan, clusterJaccardMatrix, linearSumAssignment,
         randomPermutations, randomMultivariateNormal,
         type PreflightPcaResult, type PreflightRepeatabilityResult, type PreflightNeighborResult,
         type PreflightLocalContrastResult, type PreflightNoiseProxyResult, type PreflightSnvResult,
         type PreflightPairsResult, type PreflightFactorAssociationResult,
         type StatsCorrelationTestResult, type StatsExactPermutationResult,
         type PermanovaResult, type PermdispResult, type FreedmanLaneResult,
         type StatsEnergyDistanceResult, type StatsPcaMonitorResult,
         type VarianceComponentsRemlResult, type VarianceComponentsIntervalsResult,
         type GroupMeansResult, type RegressionScoresResult,
         type HdbscanOptions, type HdbscanTreeNode, type HdbscanResult,
         type ClusterJaccardResult, type LinearSumAssignmentResult
       } from "./preflightDiagnostics.js";
export { Config } from "./config.js";
export { Model, fitPls, predictPls, fitModel, predictModel, fitAom, fitAomChain, fitPop, fitAomRidge, fitAomStack, computeSplit, computeSplitIndices, type PlsModel, type FittedModel, type AomModel, type AomChainDescriptor, type AomChainModel, type PopModel, type AomRidgeOptions, type AomStackOptions, type SplitKind, type SplitOptions, type SplitIndices } from "./model.js";
export {
    ppCreate,
    ppFit,
    ppTransform,
    ppGetState,
    ppSetState,
    ppDestroy,
    type PpOperator,
} from "./preprocessing.js";
export { MethodResult, type MethodResultKind, type TypedResultEntry } from "./methodResult.js";
export { NativeModel, type ComponentResolution } from "./nativeModel.js";
export { NativeEstimator, NativeMethod, NativeProcedure, manifest, methodClass, type AffineCoefficients,
         type LatentStructure, type ModelImportanceKind, type ModelImportanceOptions, type OutputColumns, type Augmenter, type Classifier, type FitInputs, type Fold, type InvertibleTransformer, type ParamType, type ParamValue, type ProbabilisticClassifier, type Procedure, type ProcedureOutput, type ProcedureResult, type Regressor, type SampleFilter, type Selector, type Splitter, type TargetMixingAugmenter, type TargetMixingResult, type Transformer } from "./estimatorRoles.js";
export * from "./estimatorRolesGenerated.js";
export { RolePipeline, type ClassLabel, type PipelineRole, type RolePipelineState, type RolePipelineStepInfo, type RoleStep, type TransformInputs } from "./rolePipeline.js";
export { MultimodalPipeline, MultimodalClassifierPipeline, type MultimodalClassLabel, type MultimodalRecipe, type MultimodalSourceSchema, type MultimodalSourceSchemas, type MultimodalBlocks, type RawTensor } from "./multimodalPipeline.js";
export { splitNative, type NativeSplitterKind,
         type NativeSplitterOptions, type NativeSplitIndices } from "./nativeSplitter.js";
export { augmentNative, type NativeAugmentationKind } from "./nativeAugmentation.js";
export {
    NativePreprocessingPipeline,
    PipelineOperatorKind,
    type PipelineStep,
} from "./nativePreprocessingPipeline.js";
export { selectSpa, selectVariables, selectorMethods } from "./selection.js";
export {
    inspectN4mm,
    SERIALIZED_MODEL_INFO_SCHEMA_V1,
    SERIALIZED_MODEL_CAPABILITY_PREDICT,
    SERIALIZED_MODEL_CAPABILITY_TRANSFORM,
    SERIALIZED_MODEL_CAPABILITY_AFFINE,
    SERIALIZED_MODEL_CAPABILITY_PIPELINE,
    PipelineFingerprintAlgorithm,
    PipelineSemanticProfile,
    SerializedSavitzkyGolayMode,
    SerializedPipelineOperatorKind,
    type SerializedModelInfo,
    type SerializedPipelineInfo,
} from "./serialization.js";
export {
    Status,
    Dtype,
    Algorithm,
    Solver,
    Deflation,
    ModelArray,
    N4mError,
    type Matrix,
} from "./types.js";

/** ABI / project version reported by the loaded WASM module. */
export function version(): string {
    const m = getModule();
    const ptr = m.ccall("n4m_get_version_string", "number",
                         [], []) as number;
    return ptr === 0 ? "" : m.UTF8ToString(ptr);
}

/** Git revision the loaded WASM module was built from, or "" when none was recorded. */
export function gitRevision(): string {
    const m = getModule();
    const ptr = m.ccall("n4m_get_git_revision", "number", [], []) as number;
    return ptr === 0 ? "" : m.UTF8ToString(ptr);
}

/** ABI MAJOR.MINOR.PATCH triple. */
export function abiVersion(): readonly [number, number, number] {
    const m = getModule();
    return [
        m.ccall("n4m_get_abi_version_major", "number", [], []) as number,
        m.ccall("n4m_get_abi_version_minor", "number", [], []) as number,
        m.ccall("n4m_get_abi_version_patch", "number", [], []) as number,
    ];
}

export { rank, type RankingMethod, type RankingOptions, type RankingCandidate,
         type RankingResult, pairedRelativeGain, type RelativeGainResult } from "./ranking.js";
export { mixedEffects, fanova, normalizeLoss, type MixedEffectsOptions, type MixedEffectsResult,
         type FanovaOptions, type FanovaResult, type IntegerOption } from "./componentAnalysis.js";
export { explainModel, explainModelSync, linearShap, explainLinearEstimator, explainLinearPipeline, treeShap, groupsFixedWidth, groupsFromRanges,
         defaultGroupWidth, groupsBySource, backgroundRows, affineForm, affineFormSync,
         type AffineForm, type AffineFormInput, type AffineFormSyncInput,
         summarizeAttributions, perturbRows, modelImportance, aggregateProfile, compareProfiles,
         type ProfileAggregation, type ExplainMethod, type ExplainBaseline, type AttributionKind,
         type ExplainOptions, type PredictBatch, type FeatureGrouping, type ExplainModelInput,
         type ExplainModelSyncInput, type AttributionResult, type FlatTreeEnsemble } from "./explain.js";

export { TransferChoiceSession, transferChoice, transferChoiceDefaultCandidates, type TransferChoiceOptions,
         type TransferCandidate, type RankedChain, type TransferRanking } from "./transferChoice.js";

export { CompositeFilter, type CompositeFilterSpec, type CompositeFilterResult } from "./compositeFilter.js";
