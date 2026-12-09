#!/usr/bin/env bash
set -euo pipefail

# Safe, fail-closed Qwen3.8-Flash-Next integration for a non-git custom llama.cpp fork.
# It performs a true three-way merge per changed file using:
#   ours   = the local custom fork
#   base   = the actual merge-base of llama.cpp master and PR #27742
#   theirs = the current PR #27742 head
# The release-day Vulkan/QSA follow-up is merged the same way.
# No local source file is changed unless *all* merges are conflict-free.

ROOT="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
ROOT="$(cd "$ROOT" && pwd)"
PR_REF="${QWEN4EXP_PR_REF:-refs/pull/27742/head}"
UPSTREAM_URL="${QWEN4EXP_UPSTREAM_URL:-https://github.com/ggml-org/llama.cpp.git}"
BRINGUP_URL="${QWEN4EXP_BRINGUP_REPO:-https://github.com/alainnothere/llama.cpp.git}"
BRINGUP_SHA="${QWEN4EXP_BRINGUP_SHA:-7f2ccc0694d90492e96bf5b3e19ed6ebdc5f3269}"
STAMP_FILE="$ROOT/.qwen4exp-threeway-integrated"

need() { command -v "$1" >/dev/null 2>&1 || { echo "ERROR: $1 is required" >&2; exit 2; }; }
need git
need grep
need cp
need find
need mktemp

if [[ ! -d "$ROOT/src" || ! -f "$ROOT/CMakeLists.txt" ]]; then
    echo "ERROR: '$ROOT' does not look like the llama.cpp fork root." >&2
    exit 2
fi

# Never try to heal a tree that already contains merge markers.
if grep -RIlE '^(<<<<<<<|=======|>>>>>>>)' \
        "$ROOT/src" "$ROOT/tests" "$ROOT/conversion" "$ROOT/gguf-py" 2>/dev/null | head -1 | grep -q .; then
    echo "ERROR: this tree already contains merge-conflict markers." >&2
    echo "Restore the clean Gen-1 fork first; do not run this on the damaged tree." >&2
    grep -RIlE '^(<<<<<<<|=======|>>>>>>>)' \
        "$ROOT/src" "$ROOT/tests" "$ROOT/conversion" "$ROOT/gguf-py" 2>/dev/null | head -30 >&2 || true
    exit 10
fi

if [[ -f "$STAMP_FILE" ]]; then
    if grep -Rq 'LLM_ARCH_QWEN4EXP' "$ROOT/src" "$ROOT/conversion" "$ROOT/gguf-py" 2>/dev/null \
       && grep -q 'ggml_argsort_top_k(ctx0, expanded, width)' "$ROOT/src/models/qwen4exp.cpp" 2>/dev/null \
       && grep -q 'llama_memory_hybrid_idx::state_write' "$ROOT/src/llama-memory-hybrid-idx.cpp" 2>/dev/null; then
        echo "Qwen4Exp three-way integration is already installed:"
        cat "$STAMP_FILE"
        exit 0
    fi
    echo "ERROR: integration stamp exists but required code markers are missing." >&2
    exit 11
fi

# A qwen4exp marker without our stamp usually means the old patch installer was
# already run. Refuse rather than merging into an unknown partial state.
if grep -Rq 'LLM_ARCH_QWEN4EXP' "$ROOT/src" "$ROOT/conversion" "$ROOT/gguf-py" 2>/dev/null; then
    echo "ERROR: qwen4exp code is already present but this tree has no safe-integration stamp." >&2
    echo "This is likely the partially merged tree from the old installer." >&2
    echo "Restore the clean Gen-1 fork, then run this script exactly once." >&2
    exit 12
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
UP="$TMP/upstream"
STAGE="$TMP/stage"
CONFLICTS="$TMP/conflicts"
DELETES="$TMP/deletes"
mkdir -p "$UP" "$STAGE" "$CONFLICTS"
: > "$DELETES"

echo "[1/7] Fetching llama.cpp master + PR #27742 metadata..."
git -C "$UP" init -q
git -C "$UP" remote add origin "$UPSTREAM_URL"
# Fetch complete objects once.  Do NOT use --filter=blob:none here: every
# subsequent `git show <commit>:<path>` would trigger a separate lazy blob fetch.
git -C "$UP" fetch --quiet --no-tags origin \
    master "+${PR_REF}:refs/remotes/origin/qwen4exp-pr"
PR_HEAD="$(git -C "$UP" rev-parse refs/remotes/origin/qwen4exp-pr)"
PR_BASE="$(git -C "$UP" merge-base refs/remotes/origin/master refs/remotes/origin/qwen4exp-pr)"
echo "      PR base: $PR_BASE"
echo "      PR head: $PR_HEAD"

# Return the effective local version: staged merge if present, otherwise ROOT.
effective_path() {
    local p="$1"
    if [[ -e "$STAGE/$p" ]]; then printf '%s\n' "$STAGE/$p"; else printf '%s\n' "$ROOT/$p"; fi
}

conflict_count=0
merge_range() {
    local repo="$1" base="$2" head="$3" label="$4"
    echo "[merge] $label"
    while IFS=$'\t' read -r status path extra; do
        [[ -n "$status" && -n "$path" ]] || continue
        # We intentionally fail on renames/copies; neither integration currently needs them.
        case "$status" in
            A)
                mkdir -p "$STAGE/$(dirname "$path")"
                if [[ -e "$(effective_path "$path")" ]]; then
                    git -C "$repo" show "$head:$path" > "$TMP/theirs"
                    if cmp -s "$(effective_path "$path")" "$TMP/theirs"; then
                        cp -a "$(effective_path "$path")" "$STAGE/$path"
                    else
                        echo "  CONFLICT(add/add): $path" >&2
                        cp -a "$(effective_path "$path")" "$CONFLICTS/${path//\//__}.ours" 2>/dev/null || true
                        cp -a "$TMP/theirs" "$CONFLICTS/${path//\//__}.theirs"
                        conflict_count=$((conflict_count + 1))
                    fi
                else
                    git -C "$repo" show "$head:$path" > "$STAGE/$path"
                fi
                ;;
            M)
                local ours
                ours="$(effective_path "$path")"
                if [[ ! -f "$ours" ]]; then
                    echo "  CONFLICT(modify/delete): $path missing locally" >&2
                    conflict_count=$((conflict_count + 1))
                    continue
                fi
                mkdir -p "$STAGE/$(dirname "$path")"
                git -C "$repo" show "$base:$path" > "$TMP/base"
                git -C "$repo" show "$head:$path" > "$TMP/theirs"
                set +e
                git merge-file -p "$ours" "$TMP/base" "$TMP/theirs" > "$TMP/merged"
                rc=$?
                set -e
                if (( rc == 0 )); then
                    cp "$TMP/merged" "$STAGE/$path"
                    chmod --reference="$ours" "$STAGE/$path" 2>/dev/null || true
                elif (( rc > 0 && rc < 128 )); then
                    # git-merge-file returns the NUMBER OF CONFLICTS (capped at 127),
                    # not a generic boolean failure.  rc=2 means two conflict regions.
                    echo "  CONFLICT(3-way,$rc region(s)): $path" >&2
                    cp "$TMP/merged" "$CONFLICTS/${path//\//__}.merged"
                    cp "$ours" "$CONFLICTS/${path//\//__}.ours"
                    cp "$TMP/base" "$CONFLICTS/${path//\//__}.base"
                    cp "$TMP/theirs" "$CONFLICTS/${path//\//__}.theirs"
                    conflict_count=$((conflict_count + 1))
                else
                    echo "  ERROR: git merge-file failed internally for $path (rc=$rc)" >&2
                    exit 20
                fi
                ;;
            D)
                local ours
                ours="$(effective_path "$path")"
                git -C "$repo" show "$base:$path" > "$TMP/base"
                if [[ ! -e "$ours" ]]; then
                    :
                elif cmp -s "$ours" "$TMP/base"; then
                    printf '%s\n' "$path" >> "$DELETES"
                else
                    echo "  CONFLICT(delete/modify): $path" >&2
                    conflict_count=$((conflict_count + 1))
                fi
                ;;
            *)
                echo "  ERROR: unsupported diff status '$status' for '$path'" >&2
                exit 21
                ;;
        esac
    done < <(git -C "$repo" diff --name-status --diff-filter=AMD "$base" "$head")
}

# The local fork receives the PR as a true three-way merge.
echo "[2/7] Three-way merging PR #27742 into the custom fork (staged only)..."
merge_range "$UP" "$PR_BASE" "$PR_HEAD" "PR #27742"

if (( conflict_count > 0 )); then
    echo >&2
    echo "ERROR: $conflict_count semantic conflict(s) remain. Your source tree was NOT modified." >&2
    echo "Conflict material was generated under: $CONFLICTS" >&2
    echo "Do not continue to build." >&2
    # Preserve conflict diagnostics outside TMP for the user.
    OUT="$ROOT/.qwen4exp-threeway-conflicts-$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$OUT"
    cp -a "$CONFLICTS/." "$OUT/"
    echo "Saved diagnostics to: $OUT" >&2
    exit 30
fi

# Helper to query the staged/effective version before it is installed.
effective_grep() {
    local pat="$1" path="$2"
    grep -q "$pat" "$(effective_path "$path")" 2>/dev/null
}

need_bringup=0
if ! effective_grep 'model.arch == LLM_ARCH_QWEN4EXP' src/llama-context.cpp; then need_bringup=1; fi
if ! effective_grep 'ggml_argsort_top_k(ctx0, expanded, width)' src/models/qwen4exp.cpp; then need_bringup=1; fi
if ! effective_grep 'llama_memory_hybrid_idx::state_write' src/llama-memory-hybrid-idx.cpp; then need_bringup=1; fi

if (( need_bringup )); then
    echo "[3/7] Fetching + three-way merging release-day Vulkan/QSA follow-up..."
    git -C "$UP" remote add bringup "$BRINGUP_URL"
    set +e
    git -C "$UP" fetch --quiet --no-tags bringup "$BRINGUP_SHA"
    frc=$?
    set -e
    if (( frc != 0 )); then
        echo "      direct SHA fetch failed; fetching bringup heads..."
        git -C "$UP" fetch --quiet --no-tags bringup \
            '+refs/heads/*:refs/remotes/bringup/*'
    fi
    git -C "$UP" cat-file -e "$BRINGUP_SHA^{commit}" || {
        echo "ERROR: cannot fetch bring-up commit $BRINGUP_SHA" >&2; exit 31;
    }
    FIX_BASE="$(git -C "$UP" rev-parse "$BRINGUP_SHA^")"
    merge_range "$UP" "$FIX_BASE" "$BRINGUP_SHA" "Vulkan/QSA bring-up $BRINGUP_SHA"
    if (( conflict_count > 0 )); then
        OUT="$ROOT/.qwen4exp-threeway-conflicts-$(date +%Y%m%d-%H%M%S)"
        mkdir -p "$OUT"
        cp -a "$CONFLICTS/." "$OUT/"
        echo "ERROR: bring-up merge has $conflict_count conflict(s); source tree was NOT modified." >&2
        echo "Saved diagnostics to: $OUT" >&2
        exit 32
    fi
else
    echo "[3/7] PR head already contains all Vulkan/QSA bring-up markers; no follow-up needed."
fi

# Scan staged output for conflict markers before touching ROOT.
echo "[4/7] Validating staged merge..."
if grep -RIlE '^(<<<<<<<|=======|>>>>>>>)' "$STAGE" 2>/dev/null | head -1 | grep -q .; then
    echo "ERROR: staged output contains conflict markers; refusing installation." >&2
    grep -RIlE '^(<<<<<<<|=======|>>>>>>>)' "$STAGE" >&2 || true
    exit 40
fi

# Validate required code against staged/effective sources.
effective_grep 'LLM_ARCH_QWEN4EXP' src/llama-arch.h || { echo "ERROR: QWEN4EXP arch enum missing" >&2; exit 41; }
effective_grep 'ggml_argsort_top_k(ctx0, expanded, width)' src/models/qwen4exp.cpp || { echo "ERROR: Vulkan-safe QSA top-k missing" >&2; exit 42; }
effective_grep 'llama_memory_hybrid_idx::state_write' src/llama-memory-hybrid-idx.cpp || { echo "ERROR: indexer-cache serialization missing" >&2; exit 43; }
effective_grep 'model.arch == LLM_ARCH_QWEN4EXP' src/llama-context.cpp || { echo "ERROR: qwen4exp graph sizing fix missing" >&2; exit 44; }

# Only now mutate the local tree. Back up every staged/deleted destination first.
echo "[5/7] Backing up local files..."
BACKUP="$ROOT/.qwen4exp-threeway-backup-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$BACKUP"
while IFS= read -r f; do
    rel="${f#$STAGE/}"
    if [[ -e "$ROOT/$rel" ]]; then
        mkdir -p "$BACKUP/$(dirname "$rel")"
        cp -a "$ROOT/$rel" "$BACKUP/$rel"
    fi
done < <(find "$STAGE" -type f | sort)
while IFS= read -r rel; do
    [[ -n "$rel" ]] || continue
    if [[ -e "$ROOT/$rel" && ! -e "$BACKUP/$rel" ]]; then
        mkdir -p "$BACKUP/$(dirname "$rel")"
        cp -a "$ROOT/$rel" "$BACKUP/$rel"
    fi
done < "$DELETES"

# Install staged files.
echo "[6/7] Installing conflict-free merged sources..."
while IFS= read -r f; do
    rel="${f#$STAGE/}"
    mkdir -p "$ROOT/$(dirname "$rel")"
    cp -a "$f" "$ROOT/$rel"
done < <(find "$STAGE" -type f | sort)
while IFS= read -r rel; do
    [[ -n "$rel" ]] || continue
    rm -f "$ROOT/$rel"
done < "$DELETES"

# Final hard fail on any marker in the live tree.
if grep -RIlE '^(<<<<<<<|=======|>>>>>>>)' \
        "$ROOT/src" "$ROOT/tests" "$ROOT/conversion" "$ROOT/gguf-py" 2>/dev/null | head -1 | grep -q .; then
    echo "ERROR: conflict marker appeared after install. Restore from $BACKUP" >&2
    exit 50
fi

grep -Rq 'LLM_ARCH_QWEN4EXP' "$ROOT/src" "$ROOT/conversion" "$ROOT/gguf-py" || exit 51
grep -q 'ggml_argsort_top_k(ctx0, expanded, width)' "$ROOT/src/models/qwen4exp.cpp" || exit 52
grep -q 'llama_memory_hybrid_idx::state_write' "$ROOT/src/llama-memory-hybrid-idx.cpp" || exit 53
grep -q 'model.arch == LLM_ARCH_QWEN4EXP' "$ROOT/src/llama-context.cpp" || exit 54

cat > "$STAMP_FILE" <<STAMP
qwen4exp_integration=threeway
pr_ref=$PR_REF
pr_base=$PR_BASE
pr_head=$PR_HEAD
bringup_sha=$BRINGUP_SHA
backup=$BACKUP
installed_at=$(date -Is)
STAMP

echo "[7/7] SUCCESS"
echo "Qwen3.8-Flash-Next was integrated with a clean three-way merge."
echo "PR head: $PR_HEAD"
echo "Backup:  $BACKUP"
echo
echo "Next commands:"
echo "  cd '$ROOT'"
echo "  grep -RIlE '^(<<<<<<<|=======|>>>>>>>)' src tests conversion gguf-py || true"
echo "  ../../scripts/build-desktop-gen1-3080-9070xt.sh"
