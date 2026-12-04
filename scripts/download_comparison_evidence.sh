#!/usr/bin/env bash
# Read exact-revision CI evidence for preview builds.
set -euo pipefail
sha=${1:?expected source SHA}
destination=${2:?qualification output directory}
: "${GITHUB_REPOSITORY:?expected GitHub repository}"
if [[ ! $sha =~ ^[[:xdigit:]]{40}$ ]]; then
  echo "Expected a full Git commit SHA" >&2
  exit 2
fi
event=push
workflow=nightly-parity.yml
artifact=methods-qualification-evidence
producer=full-registry-sweep
query_sha=$sha
selector=' .workflow_runs
  | map(select(.head_branch == "main" or (.head_branch | startswith("rc/"))))
  | sort_by(.id) | reverse
  | if .[0].head_branch == "main" and .[0].status != "completed"
      and ((.[1].head_branch // "") | startswith("rc/")) and .[1].status == "completed"
    then .[1] else .[0] end
  | .id // empty'
receipts=(predict-evidence-v1.json family-evidence-v1.json registry-evidence-v1.json compute-variants-evidence-v1.json synthetic-registry-evidence-v1.json catalog-execution-v1.json)
if [[ -n ${PR_HEAD:-} ]]; then
  [[ $PR_HEAD =~ ^[[:xdigit:]]{40}$ && $PR_NUMBER =~ ^[0-9]+$ ]] || exit 2
  event=pull_request
  workflow=cross-binding-parity.yml
  artifact=predict-qualification
  producer=harness-and-python-smoke
  query_sha=$PR_HEAD
  receipts=(predict-evidence-v1.json)
  # Fork PR workflow runs can have an empty pull_requests array. The receipt
  # must additionally identify the exact tested merge SHA in Sphinx.
  selector=".workflow_runs | map(select((.pull_requests | length) == 0 or any(.pull_requests[]; .number == $PR_NUMBER))) | first | .id // empty"
fi
endpoint="repos/$GITHUB_REPOSITORY/actions/workflows/$workflow/runs?event=$event&head_sha=$query_sha&per_page=30"
run=""
for attempt in {1..30}; do
  run=$(gh api "$endpoint" --jq "$selector")
  [[ -n $run ]] && break
  sleep 10
done
if [[ -z $run ]]; then
  echo "No $workflow $event run for $query_sha" >&2
  exit 1
fi
# Preview builds can inspect a sweep that the scientific release gate refused.
while true; do
  state=$(gh api "repos/$GITHUB_REPOSITORY/actions/runs/$run/jobs?filter=latest&per_page=100" \
    --jq ".jobs | map(select(.name == \"$producer\")) | first | .conclusion // .status // empty")
  case "$state" in
    success) break ;;
    requested|pending|queued|in_progress|waiting) sleep 20 ;;
    "") # The run may have been created before its jobs were scheduled.
        phase=$(gh api "repos/$GITHUB_REPOSITORY/actions/runs/$run" --jq .status)
        [[ $phase != completed ]] || { echo "Missing producer $producer in run $run" >&2; exit 1; }
        sleep 10 ;;
    *) echo "$producer in run $run ended with $state" >&2; exit 1 ;;
  esac
done
gh run download "$run" --repo "$GITHUB_REPOSITORY" --name "$artifact" --dir "$destination"

for receipt in "${receipts[@]}"; do
  if [[ ! -s "$destination/$receipt" ]]; then
    echo "Missing required qualification receipt: $receipt" >&2
    exit 1
  fi
done
