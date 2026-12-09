#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PR_PATCH_URL="${QWEN4EXP_PATCH_URL:-https://github.com/ggml-org/llama.cpp/pull/27742.patch}"
BRINGUP_PATCH_URL="${QWEN4EXP_BRINGUP_PATCH_URL:-https://github.com/alainnothere/llama.cpp/commit/7f2ccc0694d90492e96bf5b3e19ed6ebdc5f3269.patch}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
BACKUP="${QWEN4EXP_BACKUP_DIR:-$ROOT/.qwen4exp-backup-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$BACKUP"

command -v curl  >/dev/null || { echo "curl is required" >&2; exit 2; }
command -v patch >/dev/null || { echo "patch is required" >&2; exit 2; }

backup_patch_targets() {
    local p="$1"
    grep '^+++ b/' "$p" | sed 's#^+++ b/##' | sort -u | while read -r f; do
        [ -n "$f" ] || continue
        [ "$f" = /dev/null ] && continue
        if [ -e "$f" ] && [ ! -e "$BACKUP/$f" ]; then
            mkdir -p "$BACKUP/$(dirname "$f")"
            cp -a "$f" "$BACKUP/$f"
        fi
    done
}

apply_patch_file() {
    local p="$1" label="$2"
    backup_patch_targets "$p"
    echo "Applying $label (backup: $BACKUP)"
    # --merge retains local custom-fork changes when the overlap is additive.
    # Any real conflict leaves *.rej and fails closed below.
    patch -p1 --forward --merge < "$p" || true
    if find . -name '*.rej' -print -quit | grep -q .; then
        echo "$label left rejects. Originals are in $BACKUP" >&2
        find . -name '*.rej' -print >&2
        exit 3
    fi
}

if ! grep -Rq 'LLM_ARCH_QWEN4EXP' src conversion gguf-py 2>/dev/null; then
    curl -fL --retry 5 --retry-all-errors "$PR_PATCH_URL" -o "$TMP/qwen4exp-pr27742.patch"
    apply_patch_file "$TMP/qwen4exp-pr27742.patch" "llama.cpp PR #27742 (Qwen3.8-Flash-Next/qwen4exp)"
else
    echo "qwen4exp architecture support already present; skipping base PR patch"
fi

# The release-day Vulkan/QSA bring-up patch is currently separate from PR #27742.
# Apply it whenever its observable markers are absent.  This fixes:
#   * graph_max_nodes / --fit for qwen4exp
#   * QSA top-k on Vulkan (2051 > Vulkan ggml_top_k cap 1023)
#   * serialization of the QSA indexer cache for prompt-cache restore
need_bringup=0
if ! grep -q 'model.arch == LLM_ARCH_QWEN4EXP' src/llama-context.cpp 2>/dev/null; then need_bringup=1; fi
if [ -f src/models/qwen4exp.cpp ] && ! grep -q 'ggml_argsort_top_k(ctx0, expanded, width)' src/models/qwen4exp.cpp; then need_bringup=1; fi
if [ -f src/llama-memory-hybrid-idx.cpp ] && ! grep -q 'llama_memory_hybrid_idx::state_write' src/llama-memory-hybrid-idx.cpp; then need_bringup=1; fi

if [ "$need_bringup" = 1 ]; then
    curl -fL --retry 5 --retry-all-errors "$BRINGUP_PATCH_URL" -o "$TMP/qwen4exp-bringup.patch"
    apply_patch_file "$TMP/qwen4exp-bringup.patch" "qwen4exp Vulkan/QSA bring-up 7f2ccc0"
else
    echo "qwen4exp Vulkan/QSA bring-up markers already present; skipping follow-up patch"
fi

# Fail closed on partial architecture installation.
grep -Rq 'LLM_ARCH_QWEN4EXP' src conversion gguf-py 2>/dev/null || {
    echo "qwen4exp architecture marker is absent after patching" >&2; exit 4;
}
grep -q 'model.arch == LLM_ARCH_QWEN4EXP' src/llama-context.cpp || {
    echo "qwen4exp graph sizing fix is absent" >&2; exit 5;
}
grep -q 'ggml_argsort_top_k(ctx0, expanded, width)' src/models/qwen4exp.cpp || {
    echo "qwen4exp Vulkan QSA argsort_top_k fix is absent" >&2; exit 6;
}
grep -q 'llama_memory_hybrid_idx::state_write' src/llama-memory-hybrid-idx.cpp || {
    echo "qwen4exp indexer-cache serialization fix is absent" >&2; exit 7;
}

cat <<MSG
Qwen3.8-Flash-Next support is present with the release-day Vulkan/QSA bring-up fixes.
Backup of any overwritten local files: $BACKUP
Next: build the mixed desktop binary with ../../scripts/build-desktop-gen1-3080-9070xt.sh
MSG
