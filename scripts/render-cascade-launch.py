#!/usr/bin/env python3
"""Render a fail-explicit llama-server launch for one 7-GPU cascade stage.

Device identifiers are user supplied because mixed HIP/Vulkan enumeration is
machine/driver specific. The stage profile owns context geometry, tensor split,
cache policy, and expert-tier environment variables.
"""
from __future__ import annotations
import argparse, json, pathlib, shlex, sys


def q(v: object) -> str:
    return shlex.quote(str(v))


def main() -> int:
    root = pathlib.Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", default=str(root / "config/cascade-7gpu-profiles.json"))
    ap.add_argument("--devices", required=True, help="JSON mapping xtx0/vega0/... to llama.cpp device names")
    ap.add_argument("--stage", required=True, choices=["coder", "qwen35_122a10b", "glm52"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--binary", default=str(root / "build-7gpu/bin/llama-server"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--alias", default=None)
    args = ap.parse_args()
    profiles = json.loads(pathlib.Path(args.profiles).read_text())
    stage = profiles["stages"][args.stage]
    devices = json.loads(pathlib.Path(args.devices).read_text())
    order = [str(x["device"]) for x in stage["placement"]]
    missing = [x for x in order if not devices.get(x)]
    if missing:
        raise SystemExit("missing device mapping(s): " + ", ".join(missing))
    if any(x.get("furnace") is True for x in stage["placement"]):
        print("# REQUIRE: scripts/check-furnace-gfx906.py must pass before using the Vega Furnace profile.", file=sys.stderr)
    runtime = stage["runtime"]
    base = stage["current_runtime_baseline"]
    pc = runtime.get("prompt_cache", {})
    env = runtime.get("expert_env", {})
    for k, v in env.items():
        print(f"export {k}={q(v)}")
    # Keep the canonical model mmap available for --cpu-moe/hot-tier copies;
    # do not add aggressive page-dropping defaults here.
    alias = args.alias or stage["model_family"]
    cmd = [
        args.binary,
        "--model", args.model,
        "--host", args.host,
        "--port", str(args.port),
        "--alias", alias,
        "--device", ",".join(devices[x] for x in order),
        "--split-mode", runtime.get("split_mode", "layer"),
        "--tensor-split", ",".join(str(x) for x in runtime["tensor_split_units"]),
        "--gpu-layers", "all",
    ]
    if runtime.get("requires_cpu_moe"):
        cmd += ["--cpu-moe"]
    cmd += [
        "--ctx-size", str(base["ctx_size_total"]),
        "--parallel", str(base["parallel"]),
        "--batch-size", "16384",
        "--ubatch-size", "256",
        "--flash-attn", "on",
        "--cache-type-k", base["cache_type_k"],
        "--cache-type-v", base["cache_type_v"],
        "--cont-batching",
        "--jinja",
        "--cache-ram", str(pc.get("cache_ram_mib", base.get("cache_ram_mib", 8192))),
        "--ctx-checkpoints", str(pc.get("ctx_checkpoints", base.get("ctx_checkpoints", 16))),
        "--checkpoint-min-step", str(pc.get("checkpoint_min_step", base.get("checkpoint_min_step", 8192))),
        "--cache-reuse", str(pc.get("cache_reuse_tokens", 256)),
        "--cache-idle-slots",
        "--tokengeneration-no-warmup",
    ]
    # PPBoost is in the uploaded mixall branch. It is deliberately a phase
    # tuning hint, not part of correctness; benchmark-gate the exact value.
    ppboost = {"coder": 2048, "qwen35_122a10b": 1024, "glm52": 512}[args.stage]
    cmd += ["--ppboost-target-ubatch", str(ppboost), "--ppboost-decode-ubatch", "256"]
    print(" ".join(q(x) for x in cmd))
    print(f"# slot geometry: {base['ctx_size_total']} / {base['parallel']} = {base['ctx_per_slot']} tokens/physical lane", file=sys.stderr)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
