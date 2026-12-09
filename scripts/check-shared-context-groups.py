#!/usr/bin/env python3
"""Fail closed if a future upstream/fork sync drops MIXALL shared-context groups."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
checks = {
    "common/common.h": ["n_ctx_shared", "n_ctx_private"],
    "common/common.cpp": ["n_seq_max", "n_ctx_shared", "n_ctx_private"],
    "common/arg.cpp": ["--ctx-shared", "--ctx-private"],
    "tools/server/server-context.cpp": [
        "struct shared_context_group",
        "shared_ctx_groups",
        "anchor_seq",
        "shared_ctx_get_or_create",
        "shared_ctx_publish_anchor_if_ready",
        "common_context_seq_cp(ctx_tgt, group->anchor_seq, slot.id",
        'data.contains("shared_context")',
        '"mode",             "dynamic_groups"',
    ],
}

errors = []
for rel, needles in checks.items():
    p = ROOT / rel
    if not p.is_file():
        errors.append(f"missing {rel}")
        continue
    text = p.read_text(errors="ignore")
    for needle in needles:
        if needle not in text:
            errors.append(f"{rel}: missing shared-context marker {needle!r}")

if errors:
    print("SHARED CONTEXT GROUP CHECK: FAIL", file=sys.stderr)
    for e in errors:
        print(" -", e, file=sys.stderr)
    raise SystemExit(2)
print("SHARED CONTEXT GROUP CHECK: PASS")
