#!/usr/bin/env python3
"""Build a llama-quantize tensor-type plan for GLM-5.2 routed-down weights.

Accepts several simple JLens score shapes and emits exact tensor regex rules.
The policy is deliberately bank-level because current GGUF expert banks are 3-D
and therefore one quant type is selected per layer/tensor bank, not per expert.
"""
from __future__ import annotations
import argparse, json, math, re, shlex, subprocess
from pathlib import Path

DOWN_RE = re.compile(r"(?:blk\.)?(\d+)\.ffn_down_exps(?:\.weight)?$")


def flatten_scores(obj):
    out = {}
    if isinstance(obj, dict):
        # Common forms: {"blk.8.ffn_down_exps.weight": x},
        # {"8": x}, {"layers": {"8": {"ffn_down_exps": x}}}
        if "layers" in obj and isinstance(obj["layers"], (dict, list)):
            return flatten_scores(obj["layers"])
        for k, v in obj.items():
            if isinstance(v, (int, float)):
                m = DOWN_RE.search(str(k))
                if m:
                    out[int(m.group(1))] = float(v)
                elif str(k).isdigit():
                    out[int(k)] = float(v)
            elif isinstance(v, dict):
                if str(k).isdigit():
                    for kk in ("ffn_down_exps", "down", "routed_down", "score", "sensitivity"):
                        if kk in v and isinstance(v[kk], (int, float)):
                            out[int(k)] = float(v[kk]); break
                out.update(flatten_scores(v))
    elif isinstance(obj, list):
        for row in obj:
            if isinstance(row, dict):
                layer = row.get("layer", row.get("il"))
                score = row.get("score", row.get("sensitivity", row.get("importance")))
                role = str(row.get("role", row.get("tensor", "down"))).lower()
                if layer is not None and isinstance(score, (int, float)) and "down" in role:
                    out[int(layer)] = float(score)
    return out


def percentile(values, q):
    if not values: return 0.0
    a = sorted(values)
    x = (len(a)-1)*q
    lo, hi = int(math.floor(x)), int(math.ceil(x))
    if lo == hi: return a[lo]
    return a[lo]*(hi-x) + a[hi]*(x-lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, help="JLens layer/tensor score JSON")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--summary", type=Path)
    ap.add_argument("--base-low", default="iq2_s")
    ap.add_argument("--mid", default="iq3_s")
    ap.add_argument("--high", default="iq4_xs")
    ap.add_argument("--mid-percentile", type=float, default=0.70)
    ap.add_argument("--high-percentile", type=float, default=0.90)
    ap.add_argument("--keep-layer8", default="q5_k")
    ap.add_argument("--keep-late", default="q6_k")
    ap.add_argument("--first-moe-layer", type=int, default=3)
    ap.add_argument("--last-main-layer", type=int, default=77)
    ap.add_argument("--input", type=Path, help="source/hybrid GGUF to selectively requantize")
    ap.add_argument("--output-model", type=Path, help="destination GGUF")
    ap.add_argument("--quantize-bin", type=Path, default=Path("/opt/llm_serve/llama-wackmall-mixed/build-h200/bin/llama-quantize"))
    ap.add_argument("--imatrix", type=Path, help="optional importance matrix")
    ap.add_argument("--base-type", default="COPY", help="base type; COPY preserves every non-overridden tensor")
    ap.add_argument("--execute", action="store_true", help="run llama-quantize after writing/printing the exact command")
    ap.add_argument("--dry-run", action="store_true", help="ask llama-quantize for predicted size only")
    args = ap.parse_args()

    scores = {}
    if args.scores:
        scores = flatten_scores(json.loads(args.scores.read_text()))
    vals = [v for il,v in scores.items() if args.first_moe_layer <= il <= args.last_main_layer]
    p_mid = percentile(vals, args.mid_percentile)
    p_high = percentile(vals, args.high_percentile)

    plan = {}
    for il in range(args.first_moe_layer, args.last_main_layer + 1):
        if il == 8:
            q = args.keep_layer8
        elif il >= 75:
            q = args.keep_late
        elif il in scores and scores[il] >= p_high and vals:
            q = args.high
        elif il in scores and scores[il] >= p_mid and vals:
            q = args.mid
        else:
            q = args.base_low
        plan[il] = q

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        # llama-quantize tensor-type files are whitespace-tokenized and do not
        # support comments.  Keep metadata in the adjacent JSON summary.
        for il, q in plan.items():
            # quantize parser consumes regex=type
            f.write(rf"^blk\.{il}\.ffn_down_exps\.weight$={q}" + "\n")

    summary = {
        "scores": str(args.scores) if args.scores else None,
        "n_scores": len(scores),
        "threshold_mid": p_mid,
        "threshold_high": p_high,
        "policy": {str(k):v for k,v in plan.items()},
        "hard_preserve": {"8": args.keep_layer8, "75-77": args.keep_late},
        "note": "Run llama-quantize with --allow-requantize --tensor-type-file on the source/hybrid GGUF; this creates a new model artifact and never changes runtime model identity in place.",
    }
    sp = args.summary or args.out.with_suffix(args.out.suffix + ".json")
    sp.write_text(json.dumps(summary, indent=2)+"\n")
    print(args.out)
    print(sp)

    if args.input or args.output_model or args.execute or args.dry_run:
        if not args.input:
            raise SystemExit("--input is required for quantize command generation")
        if not args.output_model and not args.dry_run:
            raise SystemExit("--output-model is required unless --dry-run is used")
        out_model = args.output_model or Path(str(args.input) + ".jlens-preview.gguf")
        cmd = [str(args.quantize_bin), "--allow-requantize"]
        if args.dry_run:
            cmd.append("--dry-run")
        if args.imatrix:
            cmd += ["--imatrix", str(args.imatrix)]
        cmd += ["--tensor-type-file", str(args.out), str(args.input), str(out_model), args.base_type]
        print("QUANTIZE:", " ".join(shlex.quote(x) for x in cmd))
        if args.execute:
            if not args.quantize_bin.exists():
                raise SystemExit(f"quantize binary not found: {args.quantize_bin}")
            subprocess.run(cmd, check=True)

if __name__ == "__main__":
    main()
