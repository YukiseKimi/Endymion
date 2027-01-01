#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

trap 'rm -f "${REPO_ROOT}/default.profraw"' EXIT

echo "=== Endymion Open-Source Release Verification ==="
echo "Repository: ${REPO_ROOT}"
echo ""

# ---------------------------------------------------------------------------
# 1. License & attribution files
# ---------------------------------------------------------------------------
echo "[1/5] Checking LICENSE (Apache 2.0) and NOTICE..."

if [[ ! -s "${REPO_ROOT}/LICENSE" ]]; then
    echo "FAIL: Missing or empty LICENSE file." >&2
    exit 1
fi
if ! grep -q "Apache License" "${REPO_ROOT}/LICENSE" || ! grep -q "Version 2.0" "${REPO_ROOT}/LICENSE"; then
    echo "FAIL: LICENSE does not appear to be Apache License Version 2.0." >&2
    exit 1
fi
if [[ ! -s "${REPO_ROOT}/NOTICE" ]]; then
    echo "FAIL: Missing or empty NOTICE file." >&2
    exit 1
fi
echo "OK: Apache 2.0 LICENSE and NOTICE verified."
echo ""

# ---------------------------------------------------------------------------
# 2. Zero git-tracked forbidden files
# ---------------------------------------------------------------------------
echo "[2/5] Checking for forbidden git-tracked files..."

FORBIDDEN_MATCHES=()
while IFS= read -r -d '' tracked_file; do
    lower_file="$(printf '%s' "${tracked_file}" | tr '[:upper:]' '[:lower:]')"
    case "${lower_file}" in
        *.pdf|*.sqlite|*.sqlite-*|*.sqlite3|*.db|*.db-*|\
        *.safetensors|*.gguf|*.npz|*.pt|*.pth|*.metallib|*.profraw|\
        training/data/*|training/runs/*|training/output/*|\
        models/*|adapters/*|checkpoints/*|\
        user-library/*|data/private/*|sessions/*|\
        claude.local.md|.claude/settings.local.json)
            FORBIDDEN_MATCHES+=("${tracked_file}")
            ;;
    esac
done < <(git ls-files -z)

if (( ${#FORBIDDEN_MATCHES[@]} > 0 )); then
    echo "FAIL: Found forbidden git-tracked files:" >&2
    for match in "${FORBIDDEN_MATCHES[@]}"; do
        echo "  - ${match}" >&2
    done
    exit 1
fi
echo "OK: Zero forbidden files tracked in git."
echo ""

# ---------------------------------------------------------------------------
# 3. Clean headless Swift build & unit test suite
# ---------------------------------------------------------------------------
echo "[3/5] Running swift build --build-system native & swift test --build-system native..."
swift build --build-system native
swift test --build-system native
rm -f "${REPO_ROOT}/default.profraw"
echo "OK: Headless Swift build and unit tests passed."
echo ""

# ---------------------------------------------------------------------------
# 4. Python offline training pipeline tests
# ---------------------------------------------------------------------------
echo "[4/5] Running /usr/bin/python3 -m unittest discover -s training/tests -v..."
/usr/bin/python3 -m unittest discover -s training/tests -v
echo "OK: Python training toolkit tests passed."
echo ""

# ---------------------------------------------------------------------------
# 5. Deterministic endymion-eval mock smoke check
# ---------------------------------------------------------------------------
echo "[5/5] Running swift run --build-system native endymion-eval --mode mock --limit 1..."
swift run --build-system native endymion-eval --mode mock --limit 1
rm -f "${REPO_ROOT}/default.profraw"
echo ""

echo "=== PASS: All 5 Endymion open-source release verification checks succeeded ==="
