#!/usr/bin/env python3
"""Generate llama-quantize tensor override files for the 7-GPU cascade.

The generator deliberately encodes immutable per-stage quantization. Expert
hotness/residency is *not* allowed to change a tensor's quant type at runtime.

Stage 0:
  XTX-owned blocks -> Q8_0
  Vega-owned blocks -> Q6_K (Furnace-friendly)
Stage 1:
  all routed expert stacks -> Q6_K
  XTX-owned non-expert block tensors -> Q8_0
  Vega core -> base Q6_K
Stage 2:
  reproduces the memory-feasible full GLM-5.2 Q2_K_XL-style policy; there is
  no fake per-expert high-precision sidecar because this branch does not yet
  implement alternate representations for individual experts inside a 3D
  expert stack.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Iterable


def layer_regex(layers: Iterable[int]) -> str:
    values = "|".join(str(x) for x in layers)
    return rf"^blk\.({values})\."


def layers_from_placement(stage: dict, device_class: str) -> list[int]:
    out: list[int] = []
    for item in stage["placement"]:
        device = str(item["device"])
        if (device.startswith("xtx") and device_class == "xtx") or (
            device.startswith("vega") and device_class == "vega"
        ):
            lo, hi = item["layers"]
            out.extend(range(int(lo), int(hi) + 1))
    return sorted(out)


def stage0(stage: dict) -> tuple[str, str, str, list[str], list[str]]:
    xtx = layers_from_placement(stage, "xtx")
    lines = [f"{layer_regex(xtx)}=q8_0"]
    notes = [
        "Base quant is Q6_K, so all Vega-owned blocks remain Q6_K.",
        "XTX-owned blocks are Q8_0 including their expert stacks.",
        "Embedding/output are supplied through dedicated llama-quantize flags.",
    ]
    return "q6_k", "q8_0", "q8_0", lines, notes


def stage1(stage: dict) -> tuple[str, str, str, list[str], list[str]]:
    xtx = layers_from_placement(stage, "xtx")
    # First match wins in llama_tensor_get_type(). Keep every routed expert
    # stack Q6_K, then promote only XTX non-expert tensors to Q8_0.
    lines = [
        r"ffn_(gate|up|down)_exps=q6_k",
        f"{layer_regex(xtx)}=q8_0",
    ]
    notes = [
        "First-match semantics are intentional: routed expert stacks stay Q6_K even on XTX-owned layers.",
        "The always-active XTX block core is promoted to Q8_0; Vega blocks remain Q6_K for Furnace.",
    ]
    return "q6_k", "q8_0", "q8_0", lines, notes


def stage2(_: dict) -> tuple[str, str, str, list[str], list[str]]:
    # Based on the full-model memory-feasible K-quant recipe. These regexes are
    # broad by design; ALWAYS inspect --dry-run output and tensor names against
    # the exact GLM-5.2 conversion before committing hundreds of GB.
    cold = "3|4|5|6|7|9|10|11|12|13|14|15|16"
    lines = [
        rf"^blk\.({cold})\.ffn_(gate|up|down)_exps=iq2_xxs",
        r"^blk\.78\.ffn_(gate|up|down)_exps=iq2_xxs",
        r"ffn_(gate|up|down)_exps=q2_k",
        r"ffn_(gate|up|down)_shexp=q4_k",
        r"^blk\.(0|1|2)\.ffn_(gate|up|down)=q4_k",
        r"attn_=q4_k",
    ]
    notes = [
        "Base quant Q2_K; 13 imatrix-coldest routed-expert layers and the MTP expert head are IQ2_XXS.",
        "Shared expert and attention/core are Q4_K. Small router/norm tensors should remain unquantized/default where llama.cpp disallows quantization.",
        "Furnace does not document Q2_K three-plane repack; do not claim Furnace-accelerated routed experts for this profile.",
        "Alternate Q4/Q6 hot expert sidecars are a future runtime feature, not encoded here.",
    ]
    return "q2_k", "q4_k", "q4_k", lines, notes


GENERATORS = {"coder": stage0, "qwen35_122a10b": stage1, "glm52": stage2}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", default=str(pathlib.Path(__file__).resolve().parents[1] / "config/cascade-7gpu-profiles.json"))
    ap.add_argument("--stage", required=True, choices=sorted(GENERATORS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--input", default="MODEL-BF16.gguf")
    ap.add_argument("--output", default=None)
    ap.add_argument("--imatrix", default="IMATRIX.gguf")
    args = ap.parse_args()

    profile = json.loads(pathlib.Path(args.profiles).read_text())
    stage = profile["stages"][args.stage]
    base, token_embd, output_type, lines, notes = GENERATORS[args.stage](stage)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")

    output = args.output or f"{args.stage}-{base}-hetero.gguf"
    print(f"wrote {out}")
    for note in notes:
        print(f"NOTE: {note}", file=sys.stderr)
    print("\nSuggested dry-run first:")
    print(
        "./build/bin/llama-quantize --dry-run "
        f"--imatrix {args.imatrix} --tensor-type-file {out} "
        f"--token-embedding-type {token_embd} --output-tensor-type {output_type} "
        f"{args.input} {output} {base}"
    )
    print("\nThen remove --dry-run only after reviewing the tensor override log and predicted size.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
