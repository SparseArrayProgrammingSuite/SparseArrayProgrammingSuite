#!/usr/bin/env bash
#SBATCH --job-name=zenodo-upload
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=upload-zenodo-%j.log

# Runs the freshness tests, then bin/upload_zenodo.py, passing it this script's
# arguments. Without --publish it only prints the plan. Submit from the
# repository:
#
#   sbatch -A gts-wahrens6-pose scripts/upload-zenodo.slurm
#   sbatch -A gts-wahrens6-pose scripts/upload-zenodo.slurm --publish
#
# The token is read from ZENODO_TOKEN_FILE (default ~/.zenodo-token) so that it
# stays out of the job's command line and log. For the sandbox:
#
#   ZENODO_TOKEN_FILE=~/.zenodo-sandbox-token sbatch -A gts-wahrens6-pose \
#     scripts/upload-zenodo.slurm --publish \
#     --server https://sandbox.zenodo.org --community <your sandbox community>
#
# A batch job outlives a login session: an upload interrupted while publishing
# a new record leaves a draft that must be deleted on Zenodo by hand.

set -euo pipefail

repo_directory="${SAPS_REPO_DIRECTORY:-${SLURM_SUBMIT_DIR:-}}"
if [[ -z "$repo_directory" ]]; then
  script_directory=$(cd -- "$(dirname -- "$0")" && pwd)
  repo_directory=$(cd -- "$script_directory/.." && pwd)
fi
repo_directory=$(git -C "$repo_directory" rev-parse --show-toplevel)

token_file="${ZENODO_TOKEN_FILE:-$HOME/.zenodo-token}"
if [[ -r "$token_file" ]]; then
  ZENODO_TOKEN=$(<"$token_file")
  export ZENODO_TOKEN
elif [[ " $* " == *" --publish "* ]]; then
  echo "--publish needs a Zenodo token in $token_file (or set ZENODO_TOKEN_FILE)" >&2
  exit 1
fi

export PATH="$HOME/.pixi/bin:$PATH"
# Datasets missing from the cache are downloaded from the public bucket.
export REMOTE_STORAGE_BACKEND=s3
export REMOTE_STORAGE_BUCKET=sparse-array-programming-suite

cd "$repo_directory"
echo "upload_zenodo at $(git rev-parse --short HEAD), arguments: $*"

# Publish only artifacts that pass the publish workflow's freshness tests,
# except the Zenodo ones, which pass only once this job has published.
pixi run pytest -o addopts= -m freshness -k "not zenodo" tests/test_freshness.py

pixi run ./bin/upload_zenodo.py "$@"
