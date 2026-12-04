#!/usr/bin/env bash
# Run the offline CPU baseline from any working directory.
set -euo pipefail

qgan_repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
qgan_test_tmp="$(mktemp -d "${TMPDIR:-/tmp}/qgan-tests.XXXXXX")"
trap 'rm -rf -- "$qgan_test_tmp"' EXIT

cd -- "$qgan_repo_root"
export MPLBACKEND=Agg
export MPLCONFIGDIR="$qgan_test_tmp/matplotlib"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONDONTWRITEBYTECODE=1

"${QGAN_PYTHON:-python}" -m pytest \
    -c qgan/pyproject.toml qgan/tests -q -p no:cacheprovider "$@"
