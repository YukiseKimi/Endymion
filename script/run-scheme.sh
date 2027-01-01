#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <scheme> [args...]" >&2
  exit 2
fi

SCHEME="$1"
shift

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DERIVED_DATA="${ROOT_DIR}/.xcodebuild"
CONFIGURATION="${ENDYMION_BUILD_CONFIG:-Debug}"

mkdir -p "${DERIVED_DATA}"

echo "[endymion] Building ${SCHEME} (${CONFIGURATION}) with Metal shaders via xcodebuild..." >&2
(
  cd "${ROOT_DIR}"
  xcodebuild build \
    -scheme "${SCHEME}" \
    -destination 'platform=macOS,arch=arm64' \
    -configuration "${CONFIGURATION}" \
    -derivedDataPath "${DERIVED_DATA}" \
    -skipMacroValidation \
    -quiet
)

BIN_PATH="${DERIVED_DATA}/Build/Products/${CONFIGURATION}/${SCHEME}"
if [[ ! -x "${BIN_PATH}" ]]; then
  echo "[endymion] Error: built binary not found at ${BIN_PATH}" >&2
  exit 1
fi

exec "${BIN_PATH}" "$@"
