#!/usr/bin/env python3
"""Generate conservative tensor-type plans for the chosen mixall models.

This is intentionally layer/tensor-bank granular. Current GGUF MoE expert banks
are 3-D tensors, so pretending that a regex plan can give individual experts
independent bit-widths would be false. Optional JLens layer scores can promote
whole routed-expert banks on the most sensitive layers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "config" / "mixall-model-artifacts.json"


def load_scores(path: str | None) -> dict[int, float]:
    if not path:
        return {}
    data = json.loads(Path(path).read_text())
    raw = data.get("layer_scores", data)
    return {int(k): float(v) for k, v in raw.items()}


def top_layers(scores: dict[int, float], fraction: float) -> list[int]:
    if not scores or fraction <= 0:
        return []
    n = max(1, round(len(scores) * fraction))
    return [k for k, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:n]]


def layer_re(layers: list[int], suffix: str) -> str:
    vals = "|".join(str(x) for x in sorted(set(layers)))
    return rf"^blk\.({vals})\.{suffix}" if vals else ""


def desktop_plan(key: str, cfg: dict, scores: dict[int, float]) -> tuple[str, list[str], list[str]]:
    d = cfg["desktop"]
    lines: list[str] = []
    notes: list[str] = []
    base = d["base_ftype"]

    if key == "qwen36_35b_a3b":
        # Q4_K_M overall; spend bits on always-active/non-expert machinery.
        sensitive = top_layers(scores, 0.20)
        lines += [
            r"ffn_gate_inp=q8_0",
            r"attn_(q|k|v|output)=q6_k",
            r"(ssm|deltanet|linear_attn)=q6_k",
            r"ffn_(gate|up|down)_shexp=q6_k",
        ]
        if sensitive:
            lines.append(layer_re(sensitive, r"ffn_(gate|up|down)_exps=q5_k"))
            notes.append(f"JLens: promoted routed-expert banks on {len(sensitive)} most-sensitive layers to Q5_K")
        else:
            notes.append("No JLens layer-score file supplied: routed expert banks remain at base Q4_K_M")
    elif key == "qwen3_coder_next":
        sensitive = top_layers(scores, 0.20)
        lines += [
            r"ffn_gate_inp=q8_0",
            r"attn_(q|k|v|output)=q6_k",
            r"(ssm|deltanet|linear_attn)=q6_k",
            r"ffn_(gate|up|down)_shexp=q6_k",
        ]
        if sensitive:
            lines.append(layer_re(sensitive, r"ffn_(gate|up|down)_exps=q5_k"))
            notes.append(f"JLens: promoted routed-expert banks on {len(sensitive)} most-sensitive layers to Q5_K")
        else:
            notes.append("No JLens layer-score file supplied: IQ4_XS routed expert banks remain at the base recipe")
    elif key == "qwen35_122b_a10b":
        sensitive = top_layers(scores, 0.25)
        lines += [
            r"ffn_gate_inp=q8_0",
            r"attn_(q|k|v|output)=q6_k",
            r"(ssm|deltanet|linear_attn)=q6_k",
            r"ffn_(gate|up|down)_shexp=q6_k",
        ]
        if sensitive:
            lines.append(layer_re(sensitive, r"ffn_(gate|up|down)_exps=q5_k"))
            notes.append(f"JLens: promoted routed-expert banks on {len(sensitive)} most-sensitive layers to Q5_K")
    elif key == "deepseek_v4_flash":
        sensitive = top_layers(scores, 0.20)
        # IQ2_M is the base recipe. Protect routing, shared expert, attention,
        # mHC/residual and compressor/indexer machinery with higher precision.
        lines += [
            r"ffn_gate_inp=q8_0",
            r"ffn_(gate|up|down)_shexp=q4_k",
            r"attn_=q4_k",
            r"(hc|mhc|compress|indexer|router)=q6_k",
        ]
        if sensitive:
            lines.append(layer_re(sensitive, r"ffn_(gate|up|down)_exps=iq3_s"))
            notes.append(f"JLens: promoted {len(sensitive)} sensitive routed-expert banks from IQ2_M-class base to IQ3_S")
        notes.append("Keep the output around the 103-107 GiB target; if dry-run exceeds it, reduce JLens promotion fraction before lowering always-active core precision")
    elif key == "qwen38_27b":
        # Dense Qwen3.8-27B. On RTX/Ada, keep the bandwidth-heavy MLP
        # at the configured base quant while protecting always-active
        # attention/DeltaNet/core tensors at higher precision.
        d = cfg["desktop"]

        base = d.get("base_ftype", "q5_k_m")
        core = d.get("core_type", "q6_k")
        sensitive_type = d.get("sensitive_mlp_type", "q6_k")
        embedding_type = d.get("embedding_type", "q8_0")
        output_type = d.get("output_type", "q8_0")
        attn_type = d.get("attn_type", core)
        deltanet_type = d.get("deltanet_type", core)

        sensitive = top_layers(scores, 0.20)

        lines += [
            rf"token_embd={embedding_type}",
            rf"output={output_type}",
            rf"attn_(q|k|v|output)={attn_type}",
            rf"(ssm|deltanet|linear_attn)={deltanet_type}",
        ]

        if sensitive:
            lines.append(
                layer_re(
                    sensitive,
                    rf"ffn_(gate|up|down)={sensitive_type}"
                )
            )
            notes.append(
                f"JLens: promoted MLP tensors on {len(sensitive)} "
                f"most-sensitive layers to {sensitive_type.upper()}"
            )
        else:
            notes.append(
                f"No JLens score file supplied: MLP tensors remain at "
                f"{base.upper()} base"
            )

        notes.append(
            "RTX/Ada dense policy: keep model weights GPU-resident; "
            "AVX-512 is support/spill only, not the primary dense decode path."
        )
    else:
        raise ValueError(f"no desktop plan for {key}")

    return base, [x for x in lines if x], notes


def cluster_plan(key: str, cfg: dict, scores: dict[int, float]) -> tuple[str, list[str], list[str]]:
    c = cfg["cluster"]
    if key == "glm52":
        return "q2_k", [
            r"ffn_(gate|up|down)_exps=q2_k",
            r"ffn_(gate|up|down)_shexp=q4_k",
            r"attn_=q4_k",
        ], ["Furnace is only claimed for supported Q4/Q5/Q6 2-D/core tensors, not the Q2 routed-expert banks"]
    if key == "deepseek_v4_flash":
        return "iq2_m", [
            r"ffn_gate_inp=q8_0",
            r"ffn_(gate|up|down)_shexp=q4_k", r"attn_=q4_k", r"(hc|mhc|compress|indexer|router)=q6_k",
        ], ["Start with the ~105 GiB class fully resident so the remaining VRAM is available to KV/state; sweep upward only after context headroom is measured"]
    if key in {"qwen36_35b_a3b", "qwen3_coder_next", "qwen35_122b_a10b"}:
        # Server artifact stays Furnace-friendly on routed expert banks. Actual
        # XTX/Vega/NVIDIA block promotion is generated by placement-aware tools.
        return "q6_k", [r"ffn_gate_inp=q8_0"], [
            "Q6_K is the portable cluster base. Apply placement-aware XTX/NVIDIA core promotion only after the physical 8-GPU map is probed.",
            "Do not use quant type as a hot/warm/cold residency signal."
        ]
    if key == "qwen38_27b":
        # Dense 27B on AMD 7-GPU node: Q4_K_M base, Q5_K_M on JLENS-sensitive layers,
        # Q6_K on all non-MLP core tensors (attention, DeltaNet, embeddings, output).
        sensitive = top_layers(scores, 0.20)
        lines = [
            r"token_embd=q6_k",
            r"output=q6_k",
            r"attn_(q|k|v|output)=q6_k",
            r"(ssm|deltanet|linear_attn)=q6_k",
        ]
        notes = [
            "Dense model: no MoE expert banks. JLENS sensitivity applies directly to MLP gate/up/down per layer.",
            "Q4_K_M is base for MLP; Q5_K_M promoted on JLENS top-20% sensitive layers.",
            "All attention, DeltaNet, embedding, and output tensors are Q6_K for quality.",
        ]
        if sensitive:
            lines.append(layer_re(sensitive, r"ffn_(gate|up|down)=q5_k_m"))
            notes.append(f"JLens: promoted MLP tensors on {len(sensitive)} most-sensitive layers to Q5_K_M")
        return "q4_k_m", lines, notes
    raise ValueError(key)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--model", required=True)
    ap.add_argument("--platform", choices=["desktop", "cluster"], required=True)
    ap.add_argument("--jlens-layer-scores", help="JSON object or {'layer_scores': {...}} derived from the exact model JLens")
    ap.add_argument("--input", required=True, help="high-precision GGUF input")
    ap.add_argument("--output", required=True)
    ap.add_argument("--out-plan", required=True)
    ap.add_argument("--imatrix", default=None)
    ap.add_argument("--quantize", default="build-desktop-native/bin/llama-quantize")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    cfg = manifest["models"].get(args.model)
    if not cfg:
        raise SystemExit(f"unknown model {args.model}; choose from {', '.join(manifest['models'])}")
    if cfg.get(args.platform) is None:
        raise SystemExit(f"{args.model} has no {args.platform} profile")

    scores = load_scores(args.jlens_layer_scores)
    if args.platform == "desktop":
        base, lines, notes = desktop_plan(args.model, cfg, scores)
    else:
        base, lines, notes = cluster_plan(args.model, cfg, scores)

    out = Path(args.out_plan)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")

    cmd = [args.quantize, "--dry-run"]
    if args.imatrix:
        cmd += ["--imatrix", args.imatrix]
    # Use dedicated embedding/output flags exactly like the branch's existing
    # cascade generator. Regex overrides are reserved for internal tensor groups.
    emb = (cfg.get(args.platform) or {}).get("embedding_type")
    out_type = (cfg.get(args.platform) or {}).get("output_type")
    if emb:
        cmd += ["--token-embedding-type", emb]
    if out_type:
        cmd += ["--output-tensor-type", out_type]
    cmd += ["--tensor-type-file", str(out), args.input, args.output, base]

    print(f"wrote {out}")
    print(f"base ftype: {base}")
    for note in notes:
        print(f"NOTE: {note}")
    print("NOTE: current GGUF expert-bank tensors are not independently quantized per expert; JLens promotion here is layer/bank granular.")
    print("\nDRY RUN FIRST:\n" + " ".join(cmd))
    print("\nOnly remove --dry-run after the tensor matches and predicted size are inside the target envelope.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
