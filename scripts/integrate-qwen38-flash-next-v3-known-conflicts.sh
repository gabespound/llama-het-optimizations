#!/usr/bin/env bash
set -euo pipefail

# Qwen3.8-Flash-Next integration for the wackmall fork.
# v3 is pinned to the exact PR base/head observed on 2026-08-26 and contains
# explicit semantic resolutions for the six conflicts found in this fork.
# It stages everything first and only modifies ROOT after all validations pass.

ROOT="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
ROOT="$(cd "$ROOT" && pwd)"
UPSTREAM_URL="${QWEN4EXP_UPSTREAM_URL:-https://github.com/ggml-org/llama.cpp.git}"
PR_REF="${QWEN4EXP_PR_REF:-refs/pull/27742/head}"
PIN_PR_HEAD="${QWEN4EXP_PR_HEAD:-035e22731a7fd70b9854b3a2d64ec68e9b1a45d3}"
PIN_PR_BASE="${QWEN4EXP_PR_BASE:-4d19b287691e8f47fc303be420f630c40ec45684}"
BRINGUP_URL="${QWEN4EXP_BRINGUP_REPO:-https://github.com/alainnothere/llama.cpp.git}"
BRINGUP_SHA="${QWEN4EXP_BRINGUP_SHA:-7f2ccc0694d90492e96bf5b3e19ed6ebdc5f3269}"
STAMP_FILE="$ROOT/.qwen4exp-v3-integrated"

need() { command -v "$1" >/dev/null 2>&1 || { echo "ERROR: $1 is required" >&2; exit 2; }; }
for c in git grep cp find mktemp python3 cmp; do need "$c"; done

[[ -f "$ROOT/CMakeLists.txt" && -d "$ROOT/src" ]] || { echo "ERROR: not a llama.cpp fork root: $ROOT" >&2; exit 2; }

if grep -RIlE '^(<<<<<<<|=======|>>>>>>>)' "$ROOT/src" "$ROOT/tests" "$ROOT/conversion" "$ROOT/gguf-py" 2>/dev/null | head -1 | grep -q .; then
  echo "ERROR: local tree already has merge markers. Restore the pristine Gen-1 fork first." >&2
  exit 10
fi
if [[ -f "$STAMP_FILE" ]]; then
  echo "Already integrated:"; cat "$STAMP_FILE"; exit 0
fi
if grep -Rq 'LLM_ARCH_QWEN4EXP' "$ROOT/src" "$ROOT/conversion" "$ROOT/gguf-py" 2>/dev/null; then
  echo "ERROR: Qwen4Exp is already present without the v3 stamp. Refusing to merge into an unknown/partial state." >&2
  exit 11
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
UP="$TMP/upstream"
STAGE="$TMP/stage"
CONFLICTS="$TMP/conflicts"
DELETES="$TMP/deletes"
mkdir -p "$UP" "$STAGE" "$CONFLICTS"
: > "$DELETES"

# staged version if one exists, otherwise current local file
effective_path() {
  local p="$1"
  if [[ -e "$STAGE/$p" ]]; then printf '%s\n' "$STAGE/$p"; else printf '%s\n' "$ROOT/$p"; fi
}

is_known_pr_conflict() {
  case "$1" in
    src/llama-arch.cpp|src/llama-hparams.h|src/llama-model-loader.cpp|src/llama-model-saver.cpp|src/llama-model.cpp|tests/test-llama-archs.cpp) return 0 ;;
    *) return 1 ;;
  esac
}

# The local fork predates the bool type_ok loader refactor that the PR assumes.
# A conflict-only "theirs" resolution therefore leaves references to type_ok
# without the declarations/checks. Replace both affected get_arr overloads with
# the PR-head implementations, while retaining every other local loader change.
repair_model_loader() {
  local merged="$1" theirs="$2"
  python3 - "$merged" "$theirs" <<'PY'
from pathlib import Path
import sys
m = Path(sys.argv[1])
t = Path(sys.argv[2])
mt = m.read_text()
tt = t.read_text()

def splice(target, source, start, end):
    a = target.find(start)
    b = target.find(end, a + len(start))
    sa = source.find(start)
    sb = source.find(end, sa + len(start))
    if min(a, b, sa, sb) < 0:
        raise SystemExit(f"loader splice anchor not found: {start!r} -> {end!r}")
    return target[:a] + source[sa:sb] + target[b:]

start1 = "    template<typename T>\n    bool llama_model_loader::get_arr(const std::string & key, std::vector<T> & result, bool required) {"
end1   = "    template<typename T, size_t N_MAX>\n"
mt = splice(mt, tt, start1, end1)
start2 = "    template<typename T, size_t N_MAX>\n    bool llama_model_loader::get_arr(const std::string & key, std::array<T, N_MAX> & result, bool required) {"
end2   = "    template<typename T>\n    bool llama_model_loader::get_arr(enum llm_kv kid, T & result, bool required) {"
mt = splice(mt, tt, start2, end2)
if mt.count("bool type_ok = false;") < 2 or mt.count("if (!type_ok)") < 2:
    raise SystemExit("loader repair validation failed: type_ok guards missing")
if "case GGUF_TYPE_UINT64:" not in mt:
    raise SystemExit("loader repair validation failed: uint64 arrays missing")
m.write_text(mt)
PY
}

conflict_count=0
unexpected_conflicts=0
merge_range() {
  local repo="$1" base="$2" head="$3" phase="$4"
  echo "[merge] $phase"
  while IFS=$'\t' read -r status path extra; do
    [[ -n "${status:-}" && -n "${path:-}" ]] || continue
    case "$status" in
      A)
        mkdir -p "$STAGE/$(dirname "$path")"
        if [[ -e "$(effective_path "$path")" ]]; then
          git -C "$repo" show "$head:$path" > "$TMP/theirs"
          if cmp -s "$(effective_path "$path")" "$TMP/theirs"; then
            cp -a "$(effective_path "$path")" "$STAGE/$path"
          else
            echo "  CONFLICT(add/add): $path" >&2
            unexpected_conflicts=$((unexpected_conflicts + 1))
          fi
        else
          git -C "$repo" show "$head:$path" > "$STAGE/$path"
        fi
        ;;
      M)
        local ours="$(effective_path "$path")"
        [[ -f "$ours" ]] || { echo "  CONFLICT(modify/delete): $path" >&2; unexpected_conflicts=$((unexpected_conflicts+1)); continue; }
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
          if [[ "$phase" == PR* ]] && is_known_pr_conflict "$path"; then
            echo "  AUTO-RESOLVE($rc region(s), PR-head semantics): $path"
            git merge-file --theirs -p "$ours" "$TMP/base" "$TMP/theirs" > "$TMP/resolved"
            if [[ "$path" == "src/llama-model-loader.cpp" ]]; then
              repair_model_loader "$TMP/resolved" "$TMP/theirs"
            fi
            if grep -qE '^(<<<<<<<|=======|>>>>>>>)' "$TMP/resolved"; then
              echo "  ERROR: markers remain after auto-resolution: $path" >&2
              unexpected_conflicts=$((unexpected_conflicts+1))
              cp "$TMP/resolved" "$CONFLICTS/${path//\//__}.resolved"
              continue
            fi
            cp "$TMP/resolved" "$STAGE/$path"
            chmod --reference="$ours" "$STAGE/$path" 2>/dev/null || true
            conflict_count=$((conflict_count + rc))
          elif [[ "$phase" == BRINGUP* && "$path" == "src/llama-context.cpp" ]]; then
            # The release-day follow-up only collides with the architecture list
            # used for graph sizing in this fork. Prefer the follow-up in that
            # conflict region while preserving every non-conflicting local edit.
            echo "  AUTO-RESOLVE($rc region(s), bring-up semantics): $path"
            git merge-file --theirs -p "$ours" "$TMP/base" "$TMP/theirs" > "$TMP/resolved"
            cp "$TMP/resolved" "$STAGE/$path"
            chmod --reference="$ours" "$STAGE/$path" 2>/dev/null || true
            conflict_count=$((conflict_count + rc))
          else
            echo "  UNEXPECTED CONFLICT($rc region(s)): $path" >&2
            cp "$TMP/merged" "$CONFLICTS/${path//\//__}.merged"
            cp "$ours" "$CONFLICTS/${path//\//__}.ours"
            cp "$TMP/base" "$CONFLICTS/${path//\//__}.base"
            cp "$TMP/theirs" "$CONFLICTS/${path//\//__}.theirs"
            unexpected_conflicts=$((unexpected_conflicts+1))
          fi
        else
          echo "  ERROR: git merge-file internal failure for $path rc=$rc" >&2
          exit 20
        fi
        ;;
      D)
        local ours="$(effective_path "$path")"
        git -C "$repo" show "$base:$path" > "$TMP/base"
        if [[ ! -e "$ours" ]]; then :
        elif cmp -s "$ours" "$TMP/base"; then printf '%s\n' "$path" >> "$DELETES"
        else echo "  UNEXPECTED delete/modify conflict: $path" >&2; unexpected_conflicts=$((unexpected_conflicts+1)); fi
        ;;
      *) echo "ERROR: unsupported diff status $status for $path" >&2; exit 21 ;;
    esac
  done < <(git -C "$repo" diff --name-status --diff-filter=AMD "$base" "$head")
}

echo "[1/8] Fetching PR once (no lazy per-file blob fetches)..."
git -C "$UP" init -q
git -C "$UP" remote add origin "$UPSTREAM_URL"
git -C "$UP" fetch --quiet --no-tags origin master "+${PR_REF}:refs/remotes/origin/qwen4exp-pr"
PR_HEAD="$(git -C "$UP" rev-parse refs/remotes/origin/qwen4exp-pr)"
PR_BASE="$(git -C "$UP" merge-base refs/remotes/origin/master refs/remotes/origin/qwen4exp-pr)"
echo "      PR base: $PR_BASE"
echo "      PR head: $PR_HEAD"
if [[ "$PR_HEAD" != "$PIN_PR_HEAD" || "$PR_BASE" != "$PIN_PR_BASE" ]]; then
  echo "ERROR: PR moved since the conflict set was analyzed." >&2
  echo "Expected base/head: $PIN_PR_BASE / $PIN_PR_HEAD" >&2
  echo "Actual   base/head: $PR_BASE / $PR_HEAD" >&2
  echo "Refusing to apply stale conflict resolutions." >&2
  exit 22
fi

echo "[2/8] Merging PR #27742 with six known semantic resolutions..."
merge_range "$UP" "$PR_BASE" "$PR_HEAD" "PR #27742"
if (( unexpected_conflicts > 0 )); then
  OUT="$ROOT/.qwen4exp-v3-unexpected-conflicts-$(date +%Y%m%d-%H%M%S)"
  mkdir -p "$OUT"; cp -a "$CONFLICTS/." "$OUT/" 2>/dev/null || true
  echo "ERROR: $unexpected_conflicts unexpected conflict(s). Local tree was NOT modified." >&2
  echo "Diagnostics: $OUT" >&2
  exit 30
fi

# helper greps staged file if present, local otherwise
effective_grep() { grep -q "$1" "$(effective_path "$2")" 2>/dev/null; }

echo "[3/8] Validating PR-stage invariants before bring-up..."
effective_grep 'LLM_ARCH_QWEN4EXP' src/llama-arch.h || { echo "ERROR: qwen4exp arch enum missing" >&2; exit 31; }
effective_grep 'LLAMA_MAX_PLE_NGRAM' src/llama-hparams.h || { echo "ERROR: PLE hparams missing" >&2; exit 31; }
effective_grep 'case GGUF_TYPE_UINT64:' src/llama-model-loader.cpp || { echo "ERROR: uint64 GGUF array loader missing" >&2; exit 31; }
effective_grep 'bool type_ok = false;' src/llama-model-loader.cpp || { echo "ERROR: repaired loader guard missing" >&2; exit 31; }
effective_grep 'LLM_ARCH_QWEN4EXP' tests/test-llama-archs.cpp || { echo "ERROR: qwen4exp arch self-test fixture missing" >&2; exit 31; }

need_bringup=0
effective_grep 'ggml_argsort_top_k(ctx0, expanded, width)' src/models/qwen4exp.cpp || need_bringup=1
effective_grep 'llama_memory_hybrid_idx::state_write' src/llama-memory-hybrid-idx.cpp || need_bringup=1
# PR head 035e does not yet include both fixes, so normally this is 1.
if (( need_bringup )); then
  echo "[4/8] Fetching + merging release-day Vulkan/QSA follow-up..."
  git -C "$UP" remote add bringup "$BRINGUP_URL"
  set +e
  git -C "$UP" fetch --quiet --no-tags bringup "$BRINGUP_SHA"
  frc=$?
  set -e
  if (( frc != 0 )); then
    git -C "$UP" fetch --quiet --no-tags bringup '+refs/heads/*:refs/remotes/bringup/*'
  fi
  git -C "$UP" cat-file -e "$BRINGUP_SHA^{commit}" || { echo "ERROR: cannot fetch bring-up $BRINGUP_SHA" >&2; exit 32; }
  FIX_BASE="$(git -C "$UP" rev-parse "$BRINGUP_SHA^")"
  merge_range "$UP" "$FIX_BASE" "$BRINGUP_SHA" "BRINGUP $BRINGUP_SHA"
  if (( unexpected_conflicts > 0 )); then
    OUT="$ROOT/.qwen4exp-v3-bringup-conflicts-$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$OUT"; cp -a "$CONFLICTS/." "$OUT/" 2>/dev/null || true
    echo "ERROR: bring-up has unexpected conflicts. Local tree was NOT modified." >&2
    echo "Diagnostics: $OUT" >&2
    exit 33
  fi
else
  echo "[4/8] Bring-up fixes already present in PR stage."
fi

echo "[5/8] Final staged-source validation..."
# No conflict markers in any staged text file.
if grep -RIlE '^(<<<<<<<|=======|>>>>>>>)' "$STAGE" 2>/dev/null | head -1 | grep -q .; then
  echo "ERROR: merge markers remain in staged output. Local tree was NOT modified." >&2
  exit 40
fi
# Critical release-day correctness markers.
effective_grep 'ggml_argsort_top_k(ctx0, expanded, width)' src/models/qwen4exp.cpp || { echo "ERROR: Vulkan-safe QSA argsort_top_k fix missing" >&2; exit 41; }
effective_grep 'llama_memory_hybrid_idx::state_write' src/llama-memory-hybrid-idx.cpp || { echo "ERROR: indexer-cache state serialization missing" >&2; exit 41; }
effective_grep 'model.arch == LLM_ARCH_QWEN4EXP' src/llama-context.cpp || { echo "ERROR: qwen4exp graph-sizing bring-up missing" >&2; exit 41; }
# Loader semantic validation after our special repair.
LOADER="$(effective_path src/llama-model-loader.cpp)"
[[ "$(grep -c 'bool type_ok = false;' "$LOADER")" -ge 2 ]] || { echo "ERROR: loader has insufficient type_ok guards" >&2; exit 42; }
[[ "$(grep -c 'if (!type_ok)' "$LOADER")" -ge 2 ]] || { echo "ERROR: loader has insufficient type checks" >&2; exit 42; }

# List staged paths for audit.
echo "      staged files: $(find "$STAGE" -type f | wc -l)"
echo "      known conflict regions auto-resolved: $conflict_count"

echo "[6/8] Backing up every file that will be overwritten..."
BACKUP="$ROOT/.qwen4exp-v3-backup-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$BACKUP"
while IFS= read -r f; do
  rel="${f#$STAGE/}"
  if [[ -e "$ROOT/$rel" ]]; then mkdir -p "$BACKUP/$(dirname "$rel")"; cp -a "$ROOT/$rel" "$BACKUP/$rel"; fi
done < <(find "$STAGE" -type f)
while IFS= read -r rel; do
  [[ -n "$rel" ]] || continue
  if [[ -e "$ROOT/$rel" ]]; then mkdir -p "$BACKUP/$(dirname "$rel")"; cp -a "$ROOT/$rel" "$BACKUP/$rel"; fi
done < "$DELETES"

echo "[7/8] Installing staged files atomically per file..."
while IFS= read -r f; do
  rel="${f#$STAGE/}"
  mkdir -p "$ROOT/$(dirname "$rel")"
  cp -a "$f" "$ROOT/$rel"
done < <(find "$STAGE" -type f)
while IFS= read -r rel; do [[ -n "$rel" ]] && rm -f "$ROOT/$rel"; done < "$DELETES"

cat > "$STAMP_FILE" <<STAMP
integration=v3-known-conflicts
pr_base=$PR_BASE
pr_head=$PR_HEAD
bringup_sha=$BRINGUP_SHA
backup=$BACKUP
known_conflict_regions_resolved=$conflict_count
STAMP

echo "[8/8] SUCCESS"
echo "Qwen3.8-Flash-Next integration installed."
echo "Backup: $BACKUP"
echo "Stamp:  $STAMP_FILE"
echo "Next: run the verification commands, then build."
