#!/usr/bin/env python3
"""Tune dense-model layer ownership on heterogeneous llama.cpp hosts.

This complements expert hot-tiering for dense checkpoints. Dense layers execute
for every token, so the optimization target is measured device affinity and the
cost of cross-device boundaries, not access frequency.

The script:
  * fingerprints CPU + physical GPUs using probe-mixed-host.py;
  * detects whether this host/model signature already has a winning config;
  * generates contiguous/asymmetric layer maps, including CUDA-focused islands;
  * benchmarks each candidate end-to-end (PP + TG) through llama-server;
  * writes a compact reusable performance/config JSON under config/performance/.

It never invents measurements. Unknown hardware signatures are calibrated on
that physical host before a winner is emitted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import socket
import subprocess
import tempfile
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str], *, env: dict[str, str] | None = None, timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=timeout)


def load_json(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def canonical_host(host: dict[str, Any]) -> dict[str, Any]:
    cpu = host.get("cpu", {})
    # probe-mixed-host has evolved; accept both canonical and older layouts.
    devs = host.get("physical_devices") or host.get("devices") or []
    if not devs and isinstance(host.get("gpus"), dict):
        devs = host["gpus"].get("physical_devices", [])
    elif not devs:
        devs = host.get("gpus") or []
    physical = []
    for d in devs:
        physical.append({
            "name": d.get("name") or d.get("description", "unknown"),
            "backend": d.get("backend", "unknown"),
            "arch": d.get("arch") or d.get("arch_guess") or d.get("compute_capability", "unknown"),
            "vram_mib": d.get("vram_mib", 0),
            "pci_bdf": d.get("pci_bdf", ""),
        })
    physical.sort(key=lambda d: (d["pci_bdf"], d["backend"], d["name"]))
    return {
        "cpu": {
            "model": cpu.get("model", "unknown"),
            "physical_cores": cpu.get("physical_cores", 0),
            "logical_threads": cpu.get("logical_threads", 0),
            "avx": cpu.get("avx", {}),
        },
        "devices": physical,
        "memory_gib": (host.get("memory") or {}).get("mem_total_gib", 0),
    }


def host_signature(host: dict[str, Any]) -> str:
    blob = json.dumps(canonical_host(host), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def file_signature(path: Path, edge_bytes: int = 1024 * 1024) -> str:
    st = path.stat()
    h = hashlib.sha256()
    h.update(str(path.resolve()).encode())
    h.update(f"{st.st_size}:{st.st_mtime_ns}".encode())
    with path.open("rb") as f:
        h.update(f.read(edge_bytes))
        if st.st_size > edge_bytes:
            f.seek(max(0, st.st_size - edge_bytes))
            h.update(f.read(edge_bytes))
    return h.hexdigest()[:16]


def model_signature(path: Path) -> str:
    return file_signature(path)


def probe_host(out_path: Path) -> dict[str, Any]:
    p = run([sys.executable, str(ROOT / "scripts/probe-mixed-host.py"), "--output", str(out_path)], timeout=60)
    if p.returncode != 0:
        raise RuntimeError(f"host probe failed:\n{p.stdout}")
    return load_json(out_path)


def backend_devices(host: dict[str, Any], profile: dict[str, Any]) -> list[dict[str, Any]]:
    # Device order MUST match --device / llama backend order. Prefer explicit profile mapping.
    if profile.get("devices"):
        return profile["devices"]
    if (profile.get("hardware") or {}).get("devices"):
        out = []
        for d in profile["hardware"]["devices"]:
            x = dict(d)
            x.setdefault("backend", d.get("preferred_backend") or d.get("backend_required", "unknown"))
            x.setdefault("arch", d.get("class", "unknown"))
            x.setdefault("vram_mib", int(float(d.get("vram_gib", 0)) * 1024))
            out.append(x)
        return out
    devs = canonical_host(host)["devices"]
    if not devs:
        raise RuntimeError("No GPUs found in host profile; provide profile.devices in llama backend order")
    return devs


def _norm_text(s: str) -> str:
    s = re.sub(r"\b(?:gpu|device)?\s*\d+\s*$", "", s.lower()).strip()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def list_llama_devices(llama: str) -> list[dict[str, str]]:
    """Return llama's actual backend device order/names.

    LLAMA_DENSE_LAYER_MAP indices address the post-`--device` device vector, not
    PCI order and not nvidia-smi/Vulkan enumeration independently.  Tuning with a
    guessed order can benchmark an entirely different topology, so resolve it.
    """
    p = run([llama, "--list-devices"], timeout=30)
    if p.returncode != 0:
        raise RuntimeError(f"--list-devices failed:\n{p.stdout[-4000:]}")
    out: list[dict[str, str]] = []
    for line in p.stdout.splitlines():
        m = re.match(r"\s{2}(\S+):\s*(.*?)\s*\(\d+\s+MiB(?:,\s*\d+\s+MiB free)?\)\s*$", line)
        if m:
            out.append({"device": m.group(1), "description": m.group(2)})
    if not out:
        raise RuntimeError(f"could not parse --list-devices output:\n{p.stdout[-4000:]}")
    return out


def resolve_device_order(llama: str, requested: list[dict[str, Any]]) -> list[str]:
    """Resolve profile devices to exact llama backend names, preserving profile order.

    Exact `device` entries win. Otherwise backend + human description are matched,
    consuming duplicate GPUs in llama order. Ambiguity is an error rather than a
    silent misbenchmark.
    """
    available = list_llama_devices(llama)
    by_name = {d["device"]: i for i, d in enumerate(available)}
    used: set[int] = set()
    resolved: list[str] = []
    for req in requested:
        exact = str(req.get("device", "")).strip()
        if exact:
            if exact not in by_name:
                raise RuntimeError(f"profile device {exact!r} not found in --list-devices")
            idx = by_name[exact]
            if idx in used:
                raise RuntimeError(f"profile device {exact!r} is listed more than once")
            used.add(idx); resolved.append(exact); continue

        backend = str(req.get("backend") or req.get("preferred_backend") or "").lower()
        want = _norm_text(str(req.get("name") or req.get("description") or ""))
        candidates: list[int] = []
        for i, d in enumerate(available):
            if i in used:
                continue
            dev_l = d["device"].lower()
            if backend:
                # Treat hip/rocm as aliases; CUDA/Vulkan must match explicitly so a
                # physical NVIDIA GPU exposed by both APIs is never counted twice.
                aliases = ("hip", "rocm") if backend in ("hip", "rocm", "hip_furnace") else (backend,)
                if not any(a in dev_l for a in aliases):
                    continue
            have = _norm_text(d["description"])
            if not want or want in have or have in want:
                candidates.append(i)
        if not candidates:
            detail = ", ".join(f"{d['device']}={d['description']}" for d in available)
            raise RuntimeError(f"cannot resolve profile device {req!r}; available: {detail}")
        idx = candidates[0]
        used.add(idx); resolved.append(available[idx]["device"])
    return resolved


def normalize_weights(weights: list[float], n: int) -> list[float]:
    vals = [max(0.0, float(v)) for v in weights[:n]] + [0.0] * max(0, n - len(weights))
    if sum(vals) <= 0:
        vals = [1.0] * n
    s = sum(vals)
    return [v / s for v in vals]


def contiguous_map(n_layers: int, weights: list[float]) -> list[int]:
    weights = normalize_weights(weights, len(weights))
    raw = [w * n_layers for w in weights]
    counts = [int(x) for x in raw]
    left = n_layers - sum(counts)
    order = sorted(range(len(weights)), key=lambda i: raw[i] - counts[i], reverse=True)
    for i in order[:left]:
        counts[i] += 1
    out: list[int] = []
    for dev, count in enumerate(counts):
        out.extend([dev] * count)
    return out[:n_layers]


def layer_counts(m: list[int], n_dev: int) -> list[int]:
    return [sum(1 for x in m if x == i) for i in range(n_dev)]


def transitions(m: list[int]) -> int:
    return sum(a != b for a, b in zip(m, m[1:]))


def cuda_indices(devices: list[dict[str, Any]]) -> list[int]:
    """Return devices that will actually execute through CUDA.

    Vendor identity is not enough: an NVIDIA card selected as Vulkan must not be
    treated as a CUDA/FlashAttention island. Fall back to vendor naming only when
    the profile did not specify a backend at all.
    """
    out = []
    for i, d in enumerate(devices):
        backend = str(d.get("backend") or d.get("preferred_backend") or "").lower()
        exact = str(d.get("device") or "").lower()
        if "cuda" in backend or exact.startswith("cuda"):
            out.append(i)
            continue
        if not backend and not exact:
            text = " ".join(str(d.get(k, "")) for k in ("name", "arch")).lower()
            if "nvidia" in text or "rtx" in text or "geforce" in text:
                out.append(i)
    return out


def infer_layer_bytes_from_gguf(model: Path, n_layers: int) -> list[int] | None:
    """Estimate serialized weight bytes for each repeating layer from GGUF metadata.

    This is intentionally a relative capacity guard, not a VRAM estimator: runtime
    buffers/KV/non-layer tensors are excluded. It catches the important case where
    moving the same *count* of heterogeneous layers is not memory-preserving.
    """
    sys.path.insert(0, str(ROOT / "gguf-py"))
    try:
        from gguf import GGUFReader  # type: ignore
        r = GGUFReader(str(model), mode="r")
        sizes = [0] * n_layers
        matched = 0
        patterns = (re.compile(r"(?:^|\.)blk\.(\d+)\."), re.compile(r"(?:^|\.)block\.(\d+)\."))
        for t in r.tensors:
            il = None
            for pat in patterns:
                m = pat.search(t.name)
                if m:
                    il = int(m.group(1)); break
            if il is not None and 0 <= il < n_layers:
                sizes[il] += int(t.n_bytes)
                matched += 1
        if matched and all(x > 0 for x in sizes):
            return sizes
    except Exception:
        pass
    return None


def assigned_layer_bytes(layer_map: list[int], layer_bytes: list[int], n_dev: int) -> list[int]:
    totals = [0] * n_dev
    for il, dev in enumerate(layer_map):
        totals[dev] += layer_bytes[il]
    return totals


def apply_layer_memory_guard(candidates: list[dict[str, Any]], layer_bytes: list[int] | None,
                             n_dev: int, profile: dict[str, Any]) -> list[dict[str, Any]]:
    if not candidates or not layer_bytes:
        return candidates
    baseline_bytes = assigned_layer_bytes(candidates[0]["map"], layer_bytes, n_dev)
    growth = max(0.0, float(profile.get("max_layer_bytes_growth_pct", 10.0))) / 100.0
    allow_shift = bool(profile.get("allow_layer_memory_growth", False))
    out = []
    for c in candidates:
        cur = assigned_layer_bytes(c["map"], layer_bytes, n_dev)
        c["layer_bytes"] = cur
        c["layer_bytes_vs_baseline_pct"] = [
            ((cur[i] / baseline_bytes[i] - 1.0) * 100.0) if baseline_bytes[i] else (0.0 if cur[i] == 0 else float("inf"))
            for i in range(n_dev)
        ]
        if allow_shift or all(cur[i] <= baseline_bytes[i] * (1.0 + growth) for i in range(n_dev) if baseline_bytes[i] > 0):
            # A baseline-zero device may only stay zero unless explicit growth is allowed.
            if allow_shift or all(baseline_bytes[i] > 0 or cur[i] == 0 for i in range(n_dev)):
                out.append(c)
    return out or candidates[:1]


def generate_candidates(n_layers: int, devices: list[dict[str, Any]], profile: dict[str, Any]) -> list[dict[str, Any]]:
    n_dev = len(devices)
    base_weights = profile_tensor_split(profile, n_dev)
    base_weights = normalize_weights([float(x) for x in base_weights], n_dev)
    baseline = contiguous_map(n_layers, base_weights)
    candidates: list[dict[str, Any]] = [{"name": "baseline-contiguous", "map": baseline}]

    # Capacity-preserving shifts: move an increasing layer island onto CUDA and
    # compensate by returning the same number of CUDA-owned baseline layers.
    # This explores FlashAttention/CUDA GEMM affinity without assuming a speedup.
    for cidx in cuda_indices(devices):
        for frac in profile.get("cuda_island_fractions", [0.10, 0.20, 0.30, 0.40]):
            span = max(1, round(n_layers * float(frac)))
            # Hybrid dense/recurrent architectures can have materially different
            # block costs by depth. Sample quarter positions as well as edges/center
            # instead of assuming all same-sized islands are equivalent.
            position_fracs = profile.get("cuda_island_positions", [0.0, 0.25, 0.5, 0.75, 1.0])
            for pos_frac in position_fracs:
                pf = min(1.0, max(0.0, float(pos_frac)))
                lo = round((n_layers - span) * pf)
                where = {0.0: "front", 0.25: "q1", 0.5: "middle", 0.75: "q3", 1.0: "back"}.get(pf, f"p{int(pf*100)}")
                hi = min(n_layers, lo + span)
                m = baseline.copy()
                before = layer_counts(m, n_dev)
                for il in range(lo, hi):
                    m[il] = cidx
                # If this increases CUDA layer count beyond baseline, return layers
                # outside the island to the devices that lost the most ownership.
                target = before[cidx]
                excess = layer_counts(m, n_dev)[cidx] - target
                if excess > 0:
                    deficits = [before[i] - layer_counts(m, n_dev)[i] for i in range(n_dev)]
                    donor_order = [i for i in sorted(range(n_dev), key=lambda i: deficits[i], reverse=True) if i != cidx]
                    # Greedily choose the reassignment that adds the fewest
                    # boundaries. Simple left-to-right replacement can fragment an
                    # otherwise contiguous pipeline and add avoidable PCIe crossings.
                    while excess > 0:
                        dst = next((d for d in donor_order if deficits[d] > 0), None)
                        if dst is None:
                            break
                        positions = [i for i, d in enumerate(m) if d == cidx and not (lo <= i < hi)]
                        if not positions:
                            break
                        base_tr = transitions(m)
                        best_pos = None
                        best_key = None
                        for pos in positions:
                            old_dev = m[pos]
                            m[pos] = dst
                            tr = transitions(m)
                            # Prefer fewer transitions; on ties prefer a position
                            # already adjacent to dst, then an outer edge.
                            adjacent = int((pos > 0 and m[pos-1] == dst) or (pos + 1 < n_layers and m[pos+1] == dst))
                            edge_dist = min(pos, n_layers - 1 - pos)
                            key = (tr - base_tr, -adjacent, edge_dist)
                            m[pos] = old_dev
                            if best_key is None or key < best_key:
                                best_key, best_pos = key, pos
                        assert best_pos is not None
                        m[best_pos] = dst
                        deficits[dst] -= 1
                        excess -= 1
                if profile.get("allow_layer_count_shift", False) or layer_counts(m, n_dev) == before:
                    candidates.append({"name": f"cuda{cidx}-{where}-{int(float(frac)*100)}pct", "map": m})

    # Throughput-weight hypotheses supplied by previous microbench/calibration data.
    for name, weights in (profile.get("affinity_weight_hypotheses") or {}).items():
        candidates.append({"name": f"weights-{name}", "map": contiguous_map(n_layers, [float(x) for x in weights])})

    # Deduplicate identical maps and reject pathological boundary-heavy layouts.
    seen: set[tuple[int, ...]] = set()
    out = []
    max_transitions = int(profile.get("max_layer_transitions", max(2, n_dev + 1)))
    for c in candidates:
        key = tuple(c["map"])
        if key in seen or transitions(c["map"]) > max_transitions:
            continue
        seen.add(key)
        c["layer_counts"] = layer_counts(c["map"], n_dev)
        c["transitions"] = transitions(c["map"])
        out.append(c)
    return out


def port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def wait_health(port: int, timeout: float, proc: subprocess.Popen[Any]) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                return proc.poll() is None
        except Exception:
            time.sleep(0.5)
    return False


def completion(port: int, prompt: str, n_predict: int) -> tuple[float, int, float, float]:
    # Native endpoint exposes per-request timings, avoiding warmup/log attribution
    # bugs in server-log parsing.
    payload = json.dumps({"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "stream": False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=payload,
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as r:
        obj = json.loads(r.read())
    elapsed = time.monotonic() - t0
    timings = obj.get("timings") or {}
    ntok = int(timings.get("predicted_n") or (obj.get("usage") or {}).get("completion_tokens") or n_predict)
    pp = float(timings.get("prompt_per_second") or 0.0)
    tg = float(timings.get("predicted_per_second") or 0.0)
    return elapsed, ntok, pp, tg

def parse_perf(log: str) -> tuple[float, float]:
    pp = 0.0
    tg = 0.0
    pats_pp = [r"prompt eval time\s*=.*?\(([\d.]+) tokens/sec\)", r"prompt eval.*?([\d.]+) tokens per second"]
    pats_tg = [r"eval time\s*=.*?\(([\d.]+) tokens/sec\)", r"generation time\s*=.*?\(([\d.]+) tokens/sec\)"]
    for p in pats_pp:
        ms = re.findall(p, log, re.I | re.S)
        if ms:
            pp = float(ms[-1]); break
    for p in pats_tg:
        ms = re.findall(p, log, re.I | re.S)
        if ms:
            tg = float(ms[-1]); break
    return pp, tg


@dataclass
class Result:
    candidate: str
    layer_map: list[int]
    layer_counts: list[int]
    transitions: int
    pp_tok_s: float
    tg_tok_s: float
    request_tok_s: float
    elapsed_s: float
    score: float
    valid: bool
    error: str = ""


def benchmark(args: argparse.Namespace, profile: dict[str, Any], cand: dict[str, Any], prompt: str,
              device_order: list[str]) -> Result:
    env = os.environ.copy()
    env["LLAMA_DENSE_LAYER_MAP"] = ",".join(map(str, cand["map"]))
    cmd = [args.llama, "--model", args.model, "--host", "127.0.0.1", "--port", str(args.port),
           "--split-mode", "layer", "--n-gpu-layers", str(profile.get("n_gpu_layers", "all")),
           "--ctx-size", str(profile.get("ctx_size", 8192)),
           "--ubatch-size", str(profile.get("ubatch_size", profile.get("pp_ubatch", 1024))),
           "--device", ",".join(device_order)]
    ts = profile_tensor_split(profile, len(device_order))
    if ts:
        if len(ts) != len(device_order):
            raise RuntimeError(f"tensor_split has {len(ts)} entries for {len(device_order)} resolved devices")
        cmd += ["--tensor-split", ",".join(str(x) for x in ts)]
    if profile.get("threads"):
        cmd += ["--threads", str(profile["threads"])]
    if profile.get("threads_batch"):
        cmd += ["--threads-batch", str(profile["threads_batch"])]
    for x in profile.get("extra_args", []):
        cmd.append(str(x))

    if not port_is_free(args.port):
        return Result(cand["name"], cand["map"], cand["layer_counts"], cand["transitions"],
                      0, 0, 0, 0, 0, False, f"port {args.port} is already in use")
    # Do not leave server output on PIPE without a reader: verbose GPU/model loading
    # can fill the pipe and deadlock the child before /health ever becomes ready.
    log_file = tempfile.TemporaryFile(mode="w+t", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT, text=True)
    pp_samples: list[float] = []
    tg_samples: list[float] = []
    req_samples: list[float] = []
    wall0 = time.monotonic()
    try:
        if not wait_health(args.port, args.start_timeout, proc):
            log_file.flush(); log_file.seek(0)
            out = log_file.read()
            log_file.close()
            return Result(cand["name"], cand["map"], cand["layer_counts"], cand["transitions"], 0, 0, 0, 0, 0, False, "startup failed: " + out[-4000:])
        completion(args.port, f"warmup-{cand['name']}-{time.time_ns()}", min(8, args.n_predict))
        for rep in range(args.measure_reps):
            # Change the first tokens to defeat cross-request prefix-cache reuse.
            measured_prompt = f"dense-affinity-calibration-{cand['name']}-{rep}-{time.time_ns()}\n{prompt}"
            elapsed, ntok, api_pp, api_tg = completion(args.port, measured_prompt, args.n_predict)
            if api_pp > 0: pp_samples.append(api_pp)
            if api_tg > 0: tg_samples.append(api_tg)
            if elapsed > 0 and ntok > 0: req_samples.append(ntok / elapsed)
    except Exception as e:
        log_file.close()
        return Result(cand["name"], cand["map"], cand["layer_counts"], cand["transitions"], 0, 0, 0, 0, 0, False, str(e))
    finally:
        proc.terminate()
        try: proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait()
    wall = time.monotonic() - wall0
    log_file.flush(); log_file.seek(0)
    log = log_file.read()
    log_file.close()
    log_pp, log_tg = parse_perf(log)
    pp = statistics.median(pp_samples) if pp_samples else log_pp
    req_tg = statistics.median(req_samples) if req_samples else 0.0
    effective_tg = statistics.median(tg_samples) if tg_samples else (log_tg or req_tg)

    # Weighted geometric mean: an arithmetic PP/TG sum is dimensionally biased
    # because PP is often an order of magnitude larger and can dominate even with
    # a small nominal weight.
    wt = min(1.0, max(0.0, float(profile.get("score_tg_weight", 0.75))))
    wp = 1.0 - wt
    score = (effective_tg ** wt) * (pp ** wp) if effective_tg > 0 and pp > 0 else effective_tg
    return Result(cand["name"], cand["map"], cand["layer_counts"], cand["transitions"], pp, effective_tg, req_tg, wall, score, effective_tg > 0)

def infer_layers_from_gguf(model: Path) -> int:
    # Prefer the repo-local gguf-py reader; this reads metadata, not tensor payloads.
    sys.path.insert(0, str(ROOT / "gguf-py"))
    try:
        from gguf import GGUFReader  # type: ignore
        r = GGUFReader(str(model), mode="r")
        for key, field in r.fields.items():
            if key.endswith(".block_count") or key.endswith(".block_count_per_chunk"):
                vals = getattr(field, "parts", None)
                if vals:
                    try:
                        return int(vals[-1])
                    except Exception:
                        pass
                data = getattr(field, "data", None)
                if data:
                    try:
                        return int(data[-1])
                    except Exception:
                        pass
    except Exception:
        return 0
    return 0


def profile_tensor_split(profile: dict[str, Any], n_dev: int) -> list[float]:
    for key in ("tensor_split", "tensor_split_units"):
        if profile.get(key):
            return [float(x) for x in profile[key]]
    runtime = profile.get("runtime") or {}
    if runtime.get("tensor_split_units"):
        return [float(x) for x in runtime["tensor_split_units"]]
    start = runtime.get("starting_placement")
    if isinstance(start, str) and re.fullmatch(r"[\d.]+(?::[\d.]+)+", start):
        return [float(x) for x in start.split(":")]
    return [1.0] * n_dev


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--llama", required=True, help="llama-server binary")
    ap.add_argument("--profile", required=True)
    ap.add_argument("--host-profile")
    ap.add_argument("--layers", type=int, help="dense transformer layer count; defaults to profile.layers")
    ap.add_argument("--prompt", default="Explain how a lock-free queue works and discuss memory ordering tradeoffs.")
    ap.add_argument("--prompt-file")
    ap.add_argument("--n-predict", type=int, default=128)
    ap.add_argument("--measure-reps", type=int, default=3, help="measured requests per candidate; median is used")
    ap.add_argument("--port", type=int, default=18181)
    ap.add_argument("--start-timeout", type=float, default=180.0)
    ap.add_argument("--results-root", default=str(ROOT / "config/performance"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    profile = load_json(args.profile)
    model = Path(args.model).resolve()
    if not model.exists():
        raise SystemExit(f"model not found: {model}")
    n_layers = args.layers or int(profile.get("layers", 0)) or infer_layers_from_gguf(model)
    if n_layers <= 0:
        raise SystemExit("could not infer dense layer count; pass --layers or set profile.layers")

    tmp_host = Path(args.host_profile) if args.host_profile else Path("/tmp/llama-mixed-host-profile.json")
    host = load_json(tmp_host) if args.host_profile else probe_host(tmp_host)
    hsig = host_signature(host)
    msig = model_signature(model)
    model_key = re.sub(r"[^a-zA-Z0-9_.-]+", "-", profile.get("model_key", model.stem))[:96]
    devices = backend_devices(host, profile)
    device_order = resolve_device_order(args.llama, devices)
    # Cache only measurements made with the same binary and complete tuning
    # policy. A backend rebuild, scoring-weight change, candidate-set change, or
    # benchmark prompt change must invalidate the previous winner.
    tuning_blob = json.dumps({
        "profile": profile,
        "resolved_device_order": device_order,
        "llama_signature": file_signature(Path(args.llama).resolve()),
        "layers": n_layers,
        "n_predict": args.n_predict,
        "measure_reps": args.measure_reps,
        "prompt": args.prompt if not args.prompt_file else None,
        "prompt_file_signature": file_signature(Path(args.prompt_file).resolve()) if args.prompt_file else None,
    }, sort_keys=True, separators=(",", ":")).encode()
    placement_sig = hashlib.sha256(tuning_blob).hexdigest()[:12]
    out_dir = Path(args.results_root) / hsig
    out_dir.mkdir(parents=True, exist_ok=True)
    winner_path = out_dir / f"{model_key}-{placement_sig}-{msig}.json"

    if winner_path.exists() and not args.force:
        print(f"KNOWN {hsig}: {winner_path}")
        print(json.dumps(load_json(winner_path), indent=2))
        return 0

    candidates = generate_candidates(n_layers, devices, profile)
    layer_bytes = infer_layer_bytes_from_gguf(model, n_layers)
    candidates = apply_layer_memory_guard(candidates, layer_bytes, len(devices), profile)
    if args.quick:
        candidates = candidates[:min(5, len(candidates))]
    print(f"host_signature={hsig} model_signature={msig} devices={len(devices)} candidates={len(candidates)}")
    print(f"resolved_device_order={','.join(device_order)}")
    for c in candidates:
        mem = c.get("layer_bytes_vs_baseline_pct")
        mem_txt = "" if mem is None else " layer-bytes-vs-base=" + ",".join(f"{x:+.1f}%" for x in mem)
        print(f"  {c['name']}: counts={c['layer_counts']} transitions={c['transitions']}{mem_txt}")
    if args.dry_run:
        return 0

    prompt = Path(args.prompt_file).read_text() if args.prompt_file else args.prompt
    results: list[Result] = []
    raw_dir = out_dir / f"{model_key}-{placement_sig}-{msig}-runs"
    raw_dir.mkdir(exist_ok=True)
    for i, cand in enumerate(candidates, 1):
        print(f"[{i}/{len(candidates)}] {cand['name']}", flush=True)
        r = benchmark(args, profile, cand, prompt, device_order)
        results.append(r)
        (raw_dir / f"{i:03d}-{cand['name']}.json").write_text(json.dumps(asdict(r), indent=2))
        print(f"  valid={r.valid} PP={r.pp_tok_s:.2f} TG={r.tg_tok_s:.2f} score={r.score:.2f}")

    valid = [r for r in results if r.valid]
    if not valid:
        raise SystemExit("no valid dense-affinity benchmark results")
    baseline = next((r for r in valid if r.candidate == "baseline-contiguous"), None)
    eligible = valid
    if baseline:
        min_pp_ratio = float(profile.get("min_pp_ratio_vs_baseline", 0.80))
        min_tg_ratio = float(profile.get("min_tg_ratio_vs_baseline", 0.98))
        guarded = [r for r in valid if
                   (not baseline.pp_tok_s or r.pp_tok_s >= baseline.pp_tok_s * min_pp_ratio) and
                   (not baseline.tg_tok_s or r.tg_tok_s >= baseline.tg_tok_s * min_tg_ratio)]
        if guarded:
            eligible = guarded
    eligible.sort(key=lambda r: (r.score, r.tg_tok_s, r.pp_tok_s), reverse=True)
    winner = eligible[0]
    artifact = {
        "schema_version": 1,
        "kind": "dense_device_affinity",
        "measured": True,
        "host_signature": hsig,
        "placement_signature": placement_sig,
        "host": canonical_host(host),
        "model_signature": msig,
        "model_key": model_key,
        "model_path": str(model),
        "layers": n_layers,
        "devices_backend_order": devices,
        "resolved_device_order": device_order,
        "winner": asdict(winner),
        "baseline": asdict(baseline) if baseline else None,
        "selection_guardrails": {
            "min_pp_ratio_vs_baseline": float(profile.get("min_pp_ratio_vs_baseline", 0.80)),
            "min_tg_ratio_vs_baseline": float(profile.get("min_tg_ratio_vs_baseline", 0.98)),
        },
        "improvement": {
            "tg_pct": ((winner.tg_tok_s / baseline.tg_tok_s - 1) * 100) if baseline and baseline.tg_tok_s else None,
            "pp_pct": ((winner.pp_tok_s / baseline.pp_tok_s - 1) * 100) if baseline and baseline.pp_tok_s else None,
        },
        "runtime": {
            "env": {"LLAMA_DENSE_LAYER_MAP": ",".join(map(str, winner.layer_map))},
            "split_mode": "layer",
            "n_gpu_layers": profile.get("n_gpu_layers", "all"),
            "device": device_order,
        },
        "all_results": [asdict(r) for r in results],
    }
    winner_path.write_text(json.dumps(artifact, indent=2))
    print(f"WINNER {winner.candidate}: PP={winner.pp_tok_s:.2f} TG={winner.tg_tok_s:.2f} -> {winner_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
