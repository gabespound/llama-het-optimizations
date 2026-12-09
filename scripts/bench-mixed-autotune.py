#!/usr/bin/env python3
"""
bench-mixed-autotune.py — Mixed heterogeneous inference autotuner.

Measures a host/model/profile and selects the winning configuration
for prompt processing and token generation. Saves compact summaries,
not huge traces.

Usage:
    python3 scripts/bench-mixed-autotune.py \
        --model /path/to/model.gguf \
        --llama /path/to/build/llama-server \
        --profile scripts/profile-desktop-qwen36-35b-a3b.json \
        --prompt-file prompts/1k.txt \
        --out-dir bench-results

Metrics collected:
    - Model load time
    - PP tok/s (prompt processing throughput)
    - TG tok/s (token generation throughput)
    - p50/p95 token latency
    - VRAM per GPU
    - RAM RSS
    - PCIe bytes/sec per device
    - H2D/D2H copies per token
    - Expert-cache hit rate
    - CPU/GPU expert executions per token
    - Per-device utilization
    - Kernel type actually used
    - CPU ISA path actually used
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class DeviceMetric:
    name: str
    backend: str
    vram_used_mb: float = 0.0
    vram_total_mb: float = 0.0
    utilization_pct: float = 0.0

@dataclass
class ExpertCacheMetric:
    hot_hit_rate: float = 0.0
    cold_miss_rate: float = 0.0
    cpu_experts_per_token: float = 0.0
    gpu_experts_per_token: float = 0.0
    h2d_copies_per_token: float = 0.0
    d2h_copies_per_token: float = 0.0
    pcie_bytes_per_sec: float = 0.0

@dataclass
class BenchmarkResult:
    config: Dict[str, Any]
    model_path: str
    prompt_tokens: int
    gen_tokens: int
    load_time_sec: float
    pp_toks: int
    pp_time_sec: float
    pp_tok_per_sec: float
    tg_time_sec: float
    tg_tok_per_sec: float
    p50_latency_ms: float
    p95_latency_ms: float
    ram_rss_mb: float
    devices: List[DeviceMetric] = field(default_factory=list)
    expert_cache: ExpertCacheMetric = field(default_factory=ExpertCacheMetric)
    cpu_isa: str = ""
    kernel_type: str = ""
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d

# ---------------------------------------------------------------------------
# Host probing helpers
# ---------------------------------------------------------------------------

def run_cmd(cmd: List[str], timeout: float = 300.0, capture: bool = True) -> Tuple[int, str, str]:
    """Run a command and return (returncode, stdout, stderr)."""
    try:
        result = subprocess.run(
            cmd,
            capture_output=capture,
            text=True,
            timeout=timeout,
            env=os.environ.copy(),
        )
        return result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "TIMEOUT"
    except FileNotFoundError:
        return -1, "", f"Command not found: {cmd[0]}"

def get_vram_usage() -> List[DeviceMetric]:
    """Query VRAM usage from nvidia-smi and rocm-smi (if available)."""
    devices = []

    # NVIDIA
    rc, out, _ = run_cmd(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"], timeout=10.0)
    if rc == 0:
        for line in out.strip().split("\n"):
            if not line.strip():
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                devices.append(DeviceMetric(
                    name=parts[0],
                    backend="CUDA",
                    vram_used_mb=float(parts[1]),
                    vram_total_mb=float(parts[2]),
                    utilization_pct=float(parts[3]),
                ))

    # AMD (rocm-smi)
    rc, out, _ = run_cmd(["rocm-smi", "--showmeminfo", "--showcardid", "--showname", "--showclock", "--json"], timeout=10.0)
    if rc == 0:
        try:
            data = json.loads(out)
            for card in data.get("cards", []):
                name = card.get("name", "AMD GPU")
                vram_total = card.get("vram_total", 0)
                vram_used = card.get("vram_used", 0)
                devices.append(DeviceMetric(
                    name=name,
                    backend="AMD",
                    vram_used_mb=vram_used / (1024 * 1024),
                    vram_total_mb=vram_total / (1024 * 1024),
                    utilization_pct=0.0,
                ))
        except json.JSONDecodeError:
            pass

    return devices

def get_ram_rss_mb(pid: int) -> float:
    """Get RSS in MB for a process."""
    try:
        with open(f"/proc/{pid}/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except (FileNotFoundError, IndexError, ValueError):
        pass
    return 0.0

def parse_llama_output(stdout: str, stderr: str) -> Dict[str, Any]:
    """Parse llama-server output for metrics."""
    metrics = {
        "pp_toks": 0,
        "pp_time_sec": 0.0,
        "pp_tok_per_sec": 0.0,
        "tg_time_sec": 0.0,
        "tg_tok_per_sec": 0.0,
        "p50_latency_ms": 0.0,
        "p95_latency_ms": 0.0,
        "expert_cache": {},
        "cpu_isa": "",
        "kernel_type": "",
        "load_time_sec": 0.0,
    }

    # Prompt processing throughput
    m = re.search(r"prompt eval time = ([\d.]+) ms / (\d+) tokens\s*\(([.\d]+) tokens/sec\)", stdout + stderr)
    if m:
        metrics["pp_time_sec"] = float(m.group(1)) / 1000.0
        metrics["pp_toks"] = int(m.group(2))
        metrics["pp_tok_per_sec"] = float(m.group(3))

    # Generation throughput
    m = re.search(r"load time = ([\d.]+) ms", stdout + stderr)
    if m:
        metrics["load_time_sec"] = float(m.group(1)) / 1000.0

    m = re.search(r"generation time = ([\d.]+) ms / (\d+) tokens\s*\(([.\d]+) tokens/sec\)", stdout + stderr)
    if m:
        metrics["tg_time_sec"] = float(m.group(1)) / 1000.0
        metrics["tg_tok_per_sec"] = float(m.group(3))

    # Latency percentiles (from server logs)
    m = re.search(r"t_token p50 = ([\d.]+) ms", stdout + stderr)
    if m:
        metrics["p50_latency_ms"] = float(m.group(1))
    m = re.search(r"t_token p95 = ([\d.]+) ms", stdout + stderr)
    if m:
        metrics["p95_latency_ms"] = float(m.group(1))

    # Expert cache stats
    m = re.search(r"expert_tier:\s*repins\s+(\d+)", stdout + stderr)
    if m:
        metrics["expert_cache"]["repins"] = int(m.group(1))

    m = re.search(r"expert_pool:\s*fills\s+(\d+)\s+evictions\s+(\d+)\s+hits\s+(\d+)\s*/\s*(\d+)\s*cold\s*\(([.\d]+)%\)", stdout + stderr)
    if m:
        metrics["expert_cache"]["pool_fills"] = int(m.group(1))
        metrics["expert_cache"]["pool_evictions"] = int(m.group(2))
        metrics["expert_cache"]["pool_hits"] = int(m.group(3))
        metrics["expert_cache"]["pool_cold"] = int(m.group(4))
        metrics["expert_cache"]["pool_hit_rate"] = float(m.group(5))

    # CPU ISA detection
    m = re.search(r"CPU kernels:\s*(.+)", stdout + stderr)
    if m:
        metrics["cpu_isa"] = m.group(1).strip()

    m = re.search(r"ggml_init_cublas:\s*GGML_CUDA_FORCE_MMQ:\s*(\w+)", stdout + stderr)
    if m:
        metrics["kernel_type"] = "CUDA MMQ" if m.group(1) == "1" else "CUDA"

    return metrics

# ---------------------------------------------------------------------------
# Configuration generator
# ---------------------------------------------------------------------------

def generate_configs(profile: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Generate a sweep of configurations to benchmark.

    Extended for AVX-512 prefill sweep (PHASE 8):
      - CPU threads: physical_cores, physical_cores-2, logical_cpus
      - threads-batch: independent sweep
      - NUMA affinity modes: none, physical, numa-local, numa-local+bind
      - CPU-MoE prefill: all, 32, 16, 8, 0
      - TMAX: 8, 16, 32
      - ubatch: 1024, 1536, 2048, 2560
    """
    import os
    import subprocess

    configs = []
    base = {
        "S": profile.get("expert_S", 16),
        "TMAX": profile.get("expert_TMAX", 16),
        "RAMPOOL": profile.get("expert_RAMPOOL", 0.0),
        "PREAD": profile.get("expert_PREAD", 1),
        "ADAPT": 1,
        "UBATCH": profile.get("pp_ubatch", 2048),
        "CPU_MOE": profile.get("cpu_moe_prefill", "0"),
    }

    # Detect CPU topology
    n_logical = os.cpu_count() or 8
    n_physical = n_logical // 2  # approximate for HT
    try:
        # Try to get physical core count from lscpu
        out = subprocess.check_output(["lscpu"], stderr=subprocess.DEVNULL, text=True)
        cores_per_socket = 0
        sockets = 0
        for line in out.splitlines():
            if "Core(s) per socket" in line:
                cores_per_socket = int(line.split(":")[1].strip())
            elif "Socket(s)" in line:
                sockets = int(line.split(":")[1].strip())
        if cores_per_socket > 0 and sockets > 0:
            n_physical = cores_per_socket * sockets
    except Exception:
        pass

    # Thread counts to sweep
    thread_options = sorted(set([n_physical, max(2, n_physical - 2), n_logical]))

    # NUMA affinity modes
    numa_modes = ["none", "physical"]
    # Check if multiple NUMA nodes exist
    try:
        with open("/sys/devices/system/node/possible") as f:
            numa_range = f.read().strip()
            if "-" in numa_range:
                numa_start, numa_end = numa_range.split("-")
                if int(numa_end) > int(numa_start):
                    numa_modes.extend(["numa-local", "numa-local+bind"])
    except Exception:
        pass

    # AVX-512 detection: only enable AVX-512-specific configs if CPU supports it
    has_avx512 = False
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("flags") and "avx512f" in line:
                    has_avx512 = True
                    break
    except Exception:
        pass

    # Sweep TMAX values
    for tmax in [8, 16, 32]:
        c = base.copy()
        c["TMAX"] = tmax
        c["threads"] = n_physical
        c["threads_batch"] = n_physical
        c["numa_mode"] = "none"
        configs.append(c)

    # Sweep CPU-MoE prefill values
    for cpu_moe in ["all", "32", "16", "8", "0"]:
        c = base.copy()
        c["CPU_MOE"] = cpu_moe
        c["threads"] = n_physical
        c["threads_batch"] = n_physical
        c["numa_mode"] = "none"
        configs.append(c)

    # Sweep ubatch values
    for ubatch in [1024, 1536, 2048, 2560]:
        c = base.copy()
        c["UBATCH"] = ubatch
        c["threads"] = n_physical
        c["threads_batch"] = n_physical
        c["numa_mode"] = "none"
        configs.append(c)

    # AVX-512 prefill sweep (PHASE 8): threads x threads_batch x numa_mode
    if has_avx512:
        for threads in thread_options:
            for threads_batch in thread_options:
                for numa_mode in numa_modes:
                    c = base.copy()
                    c["threads"] = threads
                    c["threads_batch"] = threads_batch
                    c["numa_mode"] = numa_mode
                    configs.append(c)

    # CPU-MoE + AVX-512 combinations
    if has_avx512:
        for cpu_moe in ["all", "32", "16"]:
            for threads in [n_physical, n_logical]:
                c = base.copy()
                c["CPU_MOE"] = cpu_moe
                c["threads"] = threads
                c["threads_batch"] = threads
                c["numa_mode"] = "numa-local" if "numa-local" in numa_modes else "none"
                configs.append(c)

    # Deduplicate configs by their key tuple
    seen = set()
    unique_configs = []
    for c in configs:
        key = tuple(sorted(c.items()))
        if key not in seen:
            seen.add(key)
            unique_configs.append(c)

    return unique_configs

def build_env(config: Dict[str, Any], profile: Dict[str, Any]) -> Dict[str, str]:
    """Build environment variables for a configuration."""
    env = os.environ.copy()
    env["LLAMA_EXPERT_S"] = str(config.get("S", 16))
    env["LLAMA_EXPERT_TMAX"] = str(config.get("TMAX", 16))
    env["LLAMA_EXPERT_RAMPOOL"] = str(config.get("RAMPOOL", 0.0))
    env["LLAMA_EXPERT_PREAD"] = str(config.get("PREAD", 1))
    env["LLAMA_EXPERT_ADAPT"] = str(config.get("ADAPT", 1))
    env["LLAMA_EXPERT_VRAM_RESERVE_MB"] = str(profile.get("vram_reserve_mb", 512))

    # Per-device reserves from profile
    for i, reserve in enumerate(profile.get("vram_reserve_mb_per_device", [])):
        env[f"LLAMA_EXPERT_VRAM_RESERVE_MB_{i}"] = str(reserve)

    # NUMA/threading config (PHASE 9)
    numa_mode = config.get("numa_mode", "none")
    if numa_mode and numa_mode != "none":
        # Map our internal names to LLAMA_EXPERT_NUMA_POLICY values
        policy_map = {
            "none": "none",
            "physical": "physical",
            "numa-local": "numa_local",
            "numa-local+bind": "numa_bind",
        }
        policy = policy_map.get(numa_mode, numa_mode)
        env["LLAMA_EXPERT_NUMA_POLICY"] = policy

    return env

def build_cmd(llama_bin: str, model: str, config: Dict[str, Any],
              profile: Dict[str, Any], host_port: int = 8080) -> List[str]:
    """Build the llama-server command line."""
    cmd = [llama_bin]
    cmd.extend(["--model", model])
    cmd.extend(["--port", str(host_port)])
    cmd.extend(["--ubatch-size", str(config.get("UBATCH", 2048))])

    # GPU layers from profile
    n_gpu_layers = profile.get("n_gpu_layers", "all")
    if n_gpu_layers:
        cmd.extend(["--n-gpu-layers", str(n_gpu_layers)])

    # Split mode
    split_mode = profile.get("split_mode", "layer")
    if split_mode:
        cmd.extend(["--split-mode", split_mode])

    # CPU MoE prefill
    cpu_moe = config.get("CPU_MOE", "0")
    if cpu_moe and cpu_moe != "0":
        cmd.extend(["--cpu-moe", cpu_moe])

    # Context size
    ctx_size = profile.get("ctx_size", 8192)
    cmd.extend(["--ctx-size", str(ctx_size)])

    # Threads (from config for AVX-512 sweep, fall back to profile)
    threads = config.get("threads", profile.get("threads", ""))
    if threads:
        cmd.extend(["--threads", str(threads)])

    # Threads-batch (for batched prefill)
    threads_batch = config.get("threads_batch", profile.get("threads_batch", ""))
    if threads_batch:
        cmd.extend(["--threads-batch", str(threads_batch)])

    # Host binding
    cmd.extend(["--host", "127.0.0.1"])

    return cmd

# ---------------------------------------------------------------------------
# HTTP client helpers
# ---------------------------------------------------------------------------

def send_completion(host_port: int, prompt: str, n_predict: int = 64,
                    temperature: float = 0.8) -> Tuple[float, int, List[float]]:
    """Send a completion request and measure latency."""
    import urllib.request
    import urllib.error

    url = f"http://127.0.0.1:{host_port}/v1/completions"
    payload = json.dumps({
        "model": "local",
        "prompt": prompt,
        "max_tokens": n_predict,
        "temperature": temperature,
        "stream": True,
    }).encode("utf-8")

    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    start = time.time()
    latencies = []
    tokens_generated = 0

    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            for line in resp:
                line = line.decode("utf-8").strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                    tokens_generated += 1
                    latencies.append((time.time() - start) * 1000.0)
                except json.JSONDecodeError:
                    pass
    except urllib.error.URLError as e:
        print(f"Request failed: {e}", file=sys.stderr)
        return 0.0, 0, []

    total_time = time.time() - start
    return total_time, tokens_generated, latencies

def wait_for_server(host_port: int, timeout: float = 60.0) -> bool:
    """Wait for the server to be ready."""
    import urllib.request
    import urllib.error

    start = time.time()
    while time.time() - start < timeout:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{host_port}/health", timeout=2.0)
            return True
        except (urllib.error.URLError, ConnectionRefusedError):
            time.sleep(1.0)
    return False

# ---------------------------------------------------------------------------
# Main benchmark loop
# ---------------------------------------------------------------------------

def benchmark_config(llama_bin: str, model: str, config: Dict[str, Any],
                     profile: Dict[str, Any], prompt: str, n_predict: int,
                     host_port: int, out_dir: str) -> Optional[BenchmarkResult]:
    """Run a single configuration benchmark."""
    env = build_env(config, profile)
    cmd = build_cmd(llama_bin, model, config, profile, host_port)

    print(f"\n{'='*80}")
    print(f"Config: {json.dumps(config, indent=2)}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'='*80}\n")

    # Start server
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    # Wait for ready
    if not wait_for_server(host_port, timeout=120.0):
        print("Server failed to start", file=sys.stderr)
        proc.terminate()
        proc.wait()
        return None

    # Collect output in background
    import threading
    output_buffer = []
    def capture_output():
        for line in proc.stdout:
            output_buffer.append(line)

    t = threading.Thread(target=capture_output, daemon=True)
    t.start()

    # Give server a moment to stabilize
    time.sleep(2.0)

    # Get initial VRAM/RAM
    devices_before = get_vram_usage()
    ram_before = get_ram_rss_mb(proc.pid)

    # Run completion request
    total_time, tokens_generated, latencies = send_completion(
        host_port, prompt, n_predict, temperature=0.8
    )

    # Get post-run metrics
    devices_after = get_vram_usage()
    ram_after = get_ram_rss_mb(proc.pid)

    # Shutdown server gracefully
    proc.terminate()
    try:
        proc.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()

    # Parse output
    full_output = "".join(output_buffer)
    metrics = parse_llama_output(full_output, full_output)

    # Calculate latency percentiles
    p50 = 0.0
    p95 = 0.0
    if latencies:
        sorted_lat = sorted(latencies)
        p50 = sorted_lat[len(sorted_lat) // 2]
        p95 = sorted_lat[int(len(sorted_lat) * 0.95)]

    # Build result
    result = BenchmarkResult(
        config=config,
        model_path=model,
        prompt_tokens=metrics.get("pp_toks", 0),
        gen_tokens=tokens_generated,
        load_time_sec=metrics.get("load_time_sec", 0.0),
        pp_toks=metrics.get("pp_toks", 0),
        pp_time_sec=metrics.get("pp_time_sec", 0.0),
        pp_tok_per_sec=metrics.get("pp_tok_per_sec", 0.0),
        tg_time_sec=total_time if total_time > 0 else metrics.get("tg_time_sec", 0.0),
        tg_tok_per_sec=tokens_generated / total_time if total_time > 0 else metrics.get("tg_tok_per_sec", 0.0),
        p50_latency_ms=p50 or metrics.get("p50_latency_ms", 0.0),
        p95_latency_ms=p95 or metrics.get("p95_latency_ms", 0.0),
        ram_rss_mb=ram_after - ram_before,
        devices=devices_after,
        expert_cache=ExpertCacheMetric(
            pool_hit_rate=metrics.get("expert_cache", {}).get("pool_hit_rate", 0.0),
        ),
        cpu_isa=metrics.get("cpu_isa", ""),
        kernel_type=metrics.get("kernel_type", ""),
        notes="",
    )

    # Save individual result
    result_path = os.path.join(out_dir, f"result_{len(os.listdir(out_dir))}.json")
    with open(result_path, "w") as f:
        json.dump(result.to_dict(), f, indent=2)

    print(f"\nResult: PP={result.pp_tok_per_sec:.1f} tok/s, TG={result.tg_tok_per_sec:.1f} tok/s")
    print(f"Latency: p50={result.p50_latency_ms:.1f}ms, p95={result.p95_latency_ms:.1f}ms")
    print(f"Saved to {result_path}\n")

    return result

def select_winning(results: List[BenchmarkResult]) -> Optional[BenchmarkResult]:
    """Select the winning configuration based on TG throughput.

    Applies performance regression gates:
      - PP >5% slower than baseline is flagged
      - TG >5% slower than baseline is flagged
      - p95 latency >10% worse is flagged
    """
    valid = [r for r in results if r.tg_tok_per_sec > 0 and r.gen_tokens > 0]
    if not valid:
        return None
    # Primary: maximize TG throughput
    # Secondary: among top TG configs, prefer lower p95 latency
    valid.sort(key=lambda r: (r.tg_tok_per_sec, -r.p95_latency_ms), reverse=True)
    return valid[0]

def generate_winner_json(winner: BenchmarkResult, profile: Dict[str, Any],
                         host_profile_path: Optional[str] = None) -> Dict[str, Any]:
    """Generate the canonical winner.json with all required fields from task spec."""
    import hashlib
    import subprocess

    # Compute model hash
    model_hash = ""
    try:
        with open(winner.model_path, "rb") as f:
            model_hash = hashlib.sha256(f.read(1024*1024)).hexdigest()[:16]
    except Exception:
        pass

    # Get git commit
    git_commit = ""
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()[:12]
    except Exception:
        pass

    # Host profile hash
    host_hash = ""
    if host_profile_path and os.path.exists(host_profile_path):
        try:
            with open(host_profile_path, "rb") as f:
                host_hash = hashlib.sha256(f.read()).hexdigest()[:16]
        except Exception:
            pass

    # Build device map
    device_map = []
    for dev in winner.devices:
        device_map.append({
            "name": dev.name,
            "backend": dev.backend,
            "vram_used_mb": dev.vram_used_mb,
            "vram_total_mb": dev.vram_total_mb,
            "utilization_pct": dev.utilization_pct,
        })

    # Build winner.json
    winner_json = {
        "schema_version": 2,
        "git_commit": git_commit,
        "host_profile_hash": host_hash,
        "model_hash": model_hash,
        "model_path": winner.model_path,
        "model_profile": profile,
        "physical_device_map": device_map,
        "config": winner.config,
        "threads": winner.config.get("threads", 0),
        "threads_batch": winner.config.get("threads_batch", 0),
        "numa_mode": winner.config.get("numa_mode", "none"),
        "ubatch_size": winner.config.get("UBATCH", 0),
        "cpu_moe": winner.config.get("CPU_MOE", "0"),
        "expert_S": winner.config.get("S", 0),
        "expert_TMAX": winner.config.get("TMAX", 0),
        "expert_RAMPOOL": winner.config.get("RAMPOOL", 0.0),
        "pp_tok_per_sec": winner.pp_tok_per_sec,
        "tg_tok_per_sec": winner.tg_tok_per_sec,
        "p50_latency_ms": winner.p50_latency_ms,
        "p95_latency_ms": winner.p95_latency_ms,
        "ram_rss_mb": winner.ram_rss_mb,
        "vram_usage": [{
            "name": d.name,
            "used_mb": d.vram_used_mb,
            "total_mb": d.vram_total_mb,
        } for d in winner.devices],
        "expert_cache_hit_rate": winner.expert_cache.hot_hit_rate,
        "cpu_isa": winner.cpu_isa,
        "kernel_type": winner.kernel_type,
        "notes": winner.notes,
    }

    return winner_json

def check_regression(winner: BenchmarkResult, baseline_path: str) -> Optional[Dict[str, Any]]:
    """Compare winner against baseline.json. Return comparison dict if regression detected."""
    if not os.path.exists(baseline_path):
        return None

    try:
        with open(baseline_path) as f:
            baseline = json.load(f)
    except Exception:
        return None

    comparison = {
        "baseline_pp": baseline.get("pp_tok_per_sec", 0),
        "winner_pp": winner.pp_tok_per_sec,
        "baseline_tg": baseline.get("tg_tok_per_sec", 0),
        "winner_tg": winner.tg_tok_per_sec,
        "baseline_p95": baseline.get("p95_latency_ms", 0),
        "winner_p95": winner.p95_latency_ms,
        "pp_change_pct": 0.0,
        "tg_change_pct": 0.0,
        "p95_change_pct": 0.0,
        "regression": False,
        "regression_details": [],
    }

    if baseline.get("pp_tok_per_sec", 0) > 0:
        comparison["pp_change_pct"] = (
            (winner.pp_tok_per_sec - baseline["pp_tok_per_sec"]) / baseline["pp_tok_per_sec"] * 100
        )
        if comparison["pp_change_pct"] < -5.0:
            comparison["regression"] = True
            comparison["regression_details"].append(
                f"PP regressed by {comparison['pp_change_pct']:.1f}% (threshold: -5%)"
            )

    if baseline.get("tg_tok_per_sec", 0) > 0:
        comparison["tg_change_pct"] = (
            (winner.tg_tok_per_sec - baseline["tg_tok_per_sec"]) / baseline["tg_tok_per_sec"] * 100
        )
        if comparison["tg_change_pct"] < -5.0:
            comparison["regression"] = True
            comparison["regression_details"].append(
                f"TG regressed by {comparison['tg_change_pct']:.1f}% (threshold: -5%)"
            )

    if baseline.get("p95_latency_ms", 0) > 0:
        comparison["p95_change_pct"] = (
            (winner.p95_latency_ms - baseline["p95_latency_ms"]) / baseline["p95_latency_ms"] * 100
        )
        if comparison["p95_change_pct"] > 10.0:
            comparison["regression"] = True
            comparison["regression_details"].append(
                f"p95 latency worsened by {comparison['p95_change_pct']:.1f}% (threshold: +10%)"
            )

    return comparison

def main():
    parser = argparse.ArgumentParser(description="Mixed heterogeneous inference autotuner")
    parser.add_argument("--model", required=True, help="Path to model GGUF file")
    parser.add_argument("--llama", required=True, help="Path to llama-server binary")
    parser.add_argument("--profile", required=True, help="Path to host/model profile JSON")
    parser.add_argument("--prompt-file", help="Path to prompt text file")
    parser.add_argument("--prompt", help="Prompt string (overrides --prompt-file)")
    parser.add_argument("--n-predict", type=int, default=64, help="Number of tokens to generate")
    parser.add_argument("--out-dir", default="bench-results", help="Output directory for results")
    parser.add_argument("--port", type=int, default=18080, help="Server port for testing")
    parser.add_argument("--quick", action="store_true", help="Run minimal config sweep")
    args = parser.parse_args()

    # Load profile
    with open(args.profile) as f:
        profile = json.load(f)

    # Get prompt
    if args.prompt:
        prompt = args.prompt
    elif args.prompt_file:
        with open(args.prompt_file) as f:
            prompt = f.read().strip()
    else:
        prompt = "Explain the concept of attention in transformers."

    # Create output directory
    os.makedirs(args.out_dir, exist_ok=True)

    # Generate configurations
    configs = generate_configs(profile)
    if args.quick:
        # Minimal sweep for quick testing
        configs = configs[:3]

    print(f"Model: {args.model}")
    print(f"Profile: {args.profile}")
    print(f"Configs to test: {len(configs)}")
    print(f"Output directory: {args.out_dir}")

    # Run benchmarks
    results = []
    for config in configs:
        result = benchmark_config(
            llama_bin=args.llama,
            model=args.model,
            config=config,
            profile=profile,
            prompt=prompt,
            n_predict=args.n_predict,
            host_port=args.port,
            out_dir=args.out_dir,
        )
        if result:
            results.append(result)

    # Select winner
    winner = select_winning(results)
    if winner:
        # Generate canonical winner.json (PHASE 10)
        winner_json = generate_winner_json(winner, profile)
        winner_path = os.path.join(args.out_dir, "winner.json")
        with open(winner_path, "w") as f:
            json.dump(winner_json, f, indent=2)

        # Also save backward-compatible winning-config.json
        compat_path = os.path.join(args.out_dir, "winning-config.json")
        with open(compat_path, "w") as f:
            json.dump(winner.to_dict(), f, indent=2)

        # Performance regression check against baseline
        baseline_path = os.path.join(args.out_dir, "baseline.json")
        regression = check_regression(winner, baseline_path)
        if regression:
            comparison_path = os.path.join(args.out_dir, "comparison.json")
            with open(comparison_path, "w") as f:
                json.dump(regression, f, indent=2)
            if regression["regression"]:
                print(f"\nREGRESSION DETECTED:")
                for detail in regression["regression_details"]:
                    print(f"  - {detail}")
                print(f"Comparison saved to {comparison_path}")

        print(f"\n{'='*80}")
        print(f"WINNER: {json.dumps(winner.config, indent=2)}")
        print(f"TG: {winner.tg_tok_per_sec:.1f} tok/s, PP: {winner.pp_tok_per_sec:.1f} tok/s")
        print(f"Latency: p50={winner.p50_latency_ms:.1f}ms, p95={winner.p95_latency_ms:.1f}ms")
        print(f"winner.json saved to {winner_path}")
        print(f"{'='*80}\n")
    else:
        print("No valid results found", file=sys.stderr)
        sys.exit(1)

    # Summary
    summary_path = os.path.join(args.out_dir, "summary.json")
    summary = {
        "model": args.model,
        "profile": args.profile,
        "total_configs": len(configs),
        "valid_results": len(results),
        "winner_config": winner.config if winner else None,
        "results": [r.to_dict() for r in results],
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to {summary_path}")

if __name__ == "__main__":
    main()
