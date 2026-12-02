#!/usr/bin/env bash
# Read the qualification artifact from the full qualification push run for these bytes.
set -euo pipefail
sha=${1:?expected source SHA}
destination=${2:?qualification output directory}
: "${GITHUB_REPOSITORY:?expected GitHub repository}"
if [[ ! $sha =~ ^[[:xdigit:]]{40}$ ]]; then
  echo "Expected a full Git commit SHA" >&2
  exit 2
fi
endpoint="repos/$GITHUB_REPOSITORY/actions/workflows/nightly-parity.yml/runs?event=push&head_sha=$sha&per_page=30"
run=""
for attempt in {1..30}; do
  run=$(gh api "$endpoint" --jq '.workflow_runs | map(select(.head_branch == "main" or (.head_branch | startswith("rc/")))) | first | .id // empty')
  [[ -n $run ]] && break
  sleep 10
done
if [[ -z $run ]]; then
  echo "No full qualification push run for $sha" >&2
  exit 1
fi
gh run watch "$run" --repo "$GITHUB_REPOSITORY" --exit-status --interval 20
gh run download "$run" --repo "$GITHUB_REPOSITORY" --name methods-qualification-evidence --dir "$destination"

for receipt in predict-evidence-v1.json family-evidence-v1.json registry-evidence-v1.json; do
  if [[ ! -s "$destination/$receipt" ]]; then
    echo "Missing required qualification receipt: $receipt" >&2
    exit 1
  fi
done
