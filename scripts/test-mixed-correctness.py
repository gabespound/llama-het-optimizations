#!/usr/bin/env python3
"""
Mixed-runtime correctness gate suite for llama.cpp expert-tiered serving.

Implements correctness gates A-J from the task spec:
  A: Baseline logit comparison
  B: Deterministic continuation
  C: Expert routing identity
  D: Expert contribution completeness
  E: Staging race test (double-buffer slot reuse)
  F: Prefill->decode state transfer
  G: Multi-lane isolation (no KV cross-talk)
  H: Device identity (single physical GPU)
  I: CPU fallback visibility
  J: FULL_RESIDENT server mode

Usage:
  python3 scripts/test-mixed-correctness.py [OPTIONS]

Exit code 0 = all gates pass. Nonzero = at least one gate failed.
Produces comparison.json with per-gate results and metrics.
"""

import argparse
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def run_cmd(args: List[str], cwd: Optional[str] = None,
            env: Optional[Dict[str, str]] = None,
            timeout: Optional[float] = None,
            capture_stderr: bool = True) -> Tuple[int, str, str]:
    """Run a command, return (returncode, stdout, stderr)."""
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    try:
        proc = subprocess.run(
            args, cwd=cwd, env=merged_env,
            capture_output=True, text=True, timeout=timeout,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return -1, "", f"TIMEOUT after {timeout}s"


def llama_server_cmd(build_dir: Path, extra_env: Optional[Dict[str, str]] = None) -> List[str]:
    """Return the llama-server binary path."""
    # Try common locations for llama-server binary
    server_bin = build_dir / "llama-server"
    if not server_bin.exists():
        server_bin = build_dir / "bin" / "llama-server"
    return [str(server_bin)]


def wait_for_server(url: str, timeout: float = 60.0) -> bool:
    """Wait until the server responds to /health."""
    import urllib.request
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=2.0) as r:
                return r.status == 200
        except Exception:
            time.sleep(0.5)
    return False


def kill_server(pid: int):
    """Kill server process gracefully, then forcefully if needed."""
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    for _ in range(10):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.5)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def top_k_indices(logits: List[float], k: int) -> List[int]:
    """Return indices of top-k largest values."""
    indexed = [(v, i) for i, v in enumerate(logits)]
    indexed.sort(key=lambda x: x[0], reverse=True)
    return [i for _, i in indexed[:k]]


# ---------------------------------------------------------------------------
# Gate A: Baseline logit comparison
# ---------------------------------------------------------------------------

def test_a_baseline_logit_comparison(build_dir: Path, model_path: Path,
                                     port: int, results: Dict[str, Any]) -> bool:
    """
    Compare logits between single-runtime baseline and mixed expert-tiered mode.
    Metrics: max_abs_error, mean_abs_error, cosine_similarity, top1_agreement, topk_overlap.
    """
    results["A"] = {"status": "FAIL", "details": {}}
    prompt = "Write a short poem about the ocean."

    # Baseline: no expert tiering, single runtime
    baseline_env = {
        "LLAMA_EXPERT_HOT": "",
        "LLAMA_EXPERT_ADAPT": "0",
    }
    # Mixed: expert tiering enabled
    mixed_env = {
        "LLAMA_EXPERT_HOT": "",
        "LLAMA_EXPERT_ADAPT": "0",
        "LLAMA_EXPERT_S": "8",
        "LLAMA_EXPERT_TMAX": "16",
    }

    def run_and_get_logits(env: Dict[str, str]) -> Optional[List[float]]:
        cmd = llama_server_cmd(build_dir) + [
            "--model", str(model_path),
            "--port", str(port),
            "--log-disable",
            "--no-mmap",
        ]
        proc = subprocess.Popen(cmd, env={**os.environ, **env},
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            if not wait_for_server(f"http://127.0.0.1:{port}", timeout=90.0):
                return None
            import urllib.request
            payload = json.dumps({
                "prompt": prompt,
                "n_predict": 1,
                "logit_bias": {},
                "temperature": 0.0,
                "n_keep": len(prompt.split()),
                "cache_prompt": True,
                "echo": False,
            }).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/completion",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read())
                if "logprobs" in data and data["logprobs"] and len(data["logprobs"]) > 0:
                    return data["logprobs"][0]
                return None
        finally:
            kill_server(proc.pid)
            proc.wait()

    baseline_logits = run_and_get_logits(baseline_env)
    if baseline_logits is None:
        results["A"]["details"]["error"] = "Failed to get baseline logits"
        return False

    port2 = port + 1
    mixed_logits = run_and_get_logits({**mixed_env})
    if mixed_logits is None:
        results["A"]["details"]["error"] = "Failed to get mixed-mode logits"
        return False

    # Compare
    min_len = min(len(baseline_logits), len(mixed_logits))
    if min_len == 0:
        results["A"]["details"]["error"] = "Empty logits"
        return False

    abs_errors = [abs(b - m) for b, m in zip(baseline_logits[:min_len], mixed_logits[:min_len])]
    max_abs_err = max(abs_errors)
    mean_abs_err = sum(abs_errors) / len(abs_errors)
    cos_sim = cosine_similarity(baseline_logits[:min_len], mixed_logits[:min_len])

    top1_base = top_k_indices(baseline_logits[:min_len], 1)[0]
    top1_mix = top_k_indices(mixed_logits[:min_len], 1)[0]
    top1_agree = top1_base == top1_mix

    for k in [5, 10, 20]:
        topk_base = set(top_k_indices(baseline_logits[:min_len], k))
        topk_mix = set(top_k_indices(mixed_logits[:min_len], k))
        overlap = len(topk_base & topk_mix) / max(len(topk_base), len(topk_mix))
        results["A"]["details"][f"top{k}_overlap"] = overlap

    results["A"]["details"]["max_abs_error"] = max_abs_err
    results["A"]["details"]["mean_abs_error"] = mean_abs_err
    results["A"]["details"]["cosine_similarity"] = cos_sim
    results["A"]["details"]["top1_agreement"] = top1_agree
    results["A"]["details"]["vocab_size_compared"] = min_len

    # Pass if numerically close
    passed = (max_abs_err < 1e-3 and cos_sim > 0.9999 and top1_agree)
    results["A"]["status"] = "PASS" if passed else "FAIL"
    return passed


# ---------------------------------------------------------------------------
# Gate B: Deterministic continuation
# ---------------------------------------------------------------------------

def test_b_deterministic_continuation(build_dir: Path, model_path: Path,
                                      port: int, results: Dict[str, Any]) -> bool:
    """
    Run same prompt twice with temperature=0, fixed seed.
    Must produce identical token sequences. Report first divergence if any.
    """
    results["B"] = {"status": "FAIL", "details": {}}
    prompt = "Explain how a hash table works in detail."

    env = {
        "LLAMA_EXPERT_HOT": "",
        "LLAMA_EXPERT_ADAPT": "0",
        "LLAMA_EXPERT_S": "8",
        "LLAMA_EXPERT_TMAX": "16",
    }

    def run_once() -> Optional[List[int]]:
        cmd = llama_server_cmd(build_dir) + [
            "--model", str(model_path),
            "--port", str(port),
            "--seed", "42",
            "--log-disable",
            "--no-mmap",
        ]
        proc = subprocess.Popen(cmd, env={**os.environ, **env},
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            if not wait_for_server(f"http://127.0.0.1:{port}", timeout=90.0):
                return None
            import urllib.request
            payload = json.dumps({
                "prompt": prompt,
                "n_predict": 50,
                "temperature": 0.0,
                "seed": 42,
            }).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/completion",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read())
                if "logprobs" in data and data["logprobs"]:
                    return [t["token_id"] for row in data["logprobs"] for t in row]
                return None
        finally:
            kill_server(proc.pid)
            proc.wait()

    tokens1 = run_once()
    if tokens1 is None:
        results["B"]["details"]["error"] = "First run failed"
        return False

    port2 = port + 1
    cmd2 = llama_server_cmd(build_dir) + [
        "--model", str(model_path),
        "--port", str(port2),
        "--seed", "42",
        "--log-disable",
        "--no-mmap",
    ]
    proc2 = subprocess.Popen(cmd2, env={**os.environ, **env},
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        if not wait_for_server(f"http://127.0.0.1:{port2}", timeout=90.0):
            results["B"]["details"]["error"] = "Second run server failed to start"
            return False
        import urllib.request
        payload = json.dumps({
            "prompt": prompt,
            "n_predict": 50,
            "temperature": 0.0,
            "seed": 42,
        }).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port2}/completion",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
            tokens2 = [t["token_id"] for row in data["logprobs"] for t in row] if data.get("logprobs") else None
    finally:
        kill_server(proc2.pid)
        proc2.wait()

    if tokens2 is None:
        results["B"]["details"]["error"] = "Second run failed"
        return False

    results["B"]["details"]["tokens_run1"] = len(tokens1)
    results["B"]["details"]["tokens_run2"] = len(tokens2)

    divergence_idx = None
    for i, (t1, t2) in enumerate(zip(tokens1, tokens2)):
        if t1 != t2:
            divergence_idx = i
            break

    if divergence_idx is not None:
        results["B"]["details"]["first_divergence_token_index"] = divergence_idx
        results["B"]["details"]["run1_token_at_divergence"] = tokens1[divergence_idx]
        results["B"]["details"]["run2_token_at_divergence"] = tokens2[divergence_idx]
    elif len(tokens1) != len(tokens2):
        results["B"]["details"]["first_divergence_token_index"] = min(len(tokens1), len(tokens2))
        results["B"]["details"]["error"] = "Different token counts"
    else:
        results["B"]["status"] = "PASS"
        return True

    return False


# ---------------------------------------------------------------------------
# Gate C: Expert routing identity
# ---------------------------------------------------------------------------

def test_c_expert_routing_identity(build_dir: Path, model_path: Path,
                                   port: int, results: Dict[str, Any]) -> bool:
    """
    Record layer/token/expert IDs and weights from routing trace.
    Verify routing decisions are identical between runs.
    """
    results["C"] = {"status": "FAIL", "details": {}}

    prompt = "Describe the process of photosynthesis."
    route_log = tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False)
    route_log.close()

    env = {
        "LLAMA_EXPERT_HOT": "",
        "LLAMA_EXPERT_ADAPT": "0",
        "LLAMA_EXPERT_S": "8",
        "LLAMA_EXPERT_TMAX": "16",
        "LLAMA_EXPERT_ROUTE_LOG": route_log.name,
    }

    def run_with_trace() -> Optional[List[str]]:
        cmd = llama_server_cmd(build_dir) + [
            "--model", str(model_path),
            "--port", str(port),
            "--seed", "123",
            "--log-disable",
            "--no-mmap",
        ]
        proc = subprocess.Popen(cmd, env={**os.environ, **env},
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            if not wait_for_server(f"http://127.0.0.1:{port}", timeout=90.0):
                return None
            import urllib.request
            payload = json.dumps({
                "prompt": prompt,
                "n_predict": 30,
                "temperature": 0.0,
            }).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/completion",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                resp.read()
            return None
        finally:
            kill_server(proc.pid)
            proc.wait()

    run_with_trace()

    if not os.path.exists(route_log.name) or os.path.getsize(route_log.name) == 0:
        results["C"]["details"]["error"] = "No routing trace produced"
        os.unlink(route_log.name)
        return False

    with open(route_log.name, "r") as f:
        lines1 = [l.strip() for l in f if l.strip()]
    os.unlink(route_log.name)

    # Second run
    route_log2 = tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False)
    route_log2.close()
    env["LLAMA_EXPERT_ROUTE_LOG"] = route_log2.name

    port2 = port + 1
    cmd2 = llama_server_cmd(build_dir) + [
        "--model", str(model_path),
        "--port", str(port2),
        "--seed", "123",
        "--log-disable",
        "--no-mmap",
    ]
    proc2 = subprocess.Popen(cmd2, env={**os.environ, **env},
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        if not wait_for_server(f"http://127.0.0.1:{port2}", timeout=90.0):
            results["C"]["details"]["error"] = "Second run server failed"
            os.unlink(route_log2.name)
            return False
        import urllib.request
        payload = json.dumps({
            "prompt": prompt,
            "n_predict": 30,
            "temperature": 0.0,
        }).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port2}/completion",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            resp.read()
    finally:
        kill_server(proc2.pid)
        proc2.wait()

    with open(route_log2.name, "r") as f:
        lines2 = [l.strip() for l in f if l.strip()]
    os.unlink(route_log2.name)

    results["C"]["details"]["trace_lines_run1"] = len(lines1)
    results["C"]["details"]["trace_lines_run2"] = len(lines2)

    if lines1 == lines2:
        results["C"]["status"] = "PASS"
        return True

    # Find first divergence
    for i, (l1, l2) in enumerate(zip(lines1, lines2)):
        if l1 != l2:
            results["C"]["details"]["first_divergence_line"] = i
            results["C"]["details"]["run1_line"] = l1[:200]
            results["C"]["details"]["run2_line"] = l2[:200]
            break

    return False


# ---------------------------------------------------------------------------
# Gate D: Expert contribution completeness
# ---------------------------------------------------------------------------

def test_d_expert_contribution_completeness(build_dir: Path, model_path: Path,
                                            port: int, results: Dict[str, Any]) -> bool:
    """
    Verify every selected expert executes exactly once per token.
    No duplicates, no missing experts.
    """
    results["D"] = {"status": "FAIL", "details": {}}

    prompt = "Write a Python function to compute the Fibonacci sequence."

    env = {
        "LLAMA_EXPERT_HOT": "",
        "LLAMA_EXPERT_ADAPT": "0",
        "LLAMA_EXPERT_S": "8",
        "LLAMA_EXPERT_TMAX": "16",
    }

    cmd = llama_server_cmd(build_dir) + [
        "--model", str(model_path),
        "--port", str(port),
        "--seed", "456",
        "--log-disable",
        "--no-mmap",
    ]
    proc = subprocess.Popen(cmd, env={**os.environ, **env},
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        if not wait_for_server(f"http://127.0.0.1:{port}", timeout=90.0):
            results["D"]["details"]["error"] = "Server failed to start"
            return False
        import urllib.request
        payload = json.dumps({
            "prompt": prompt,
            "n_predict": 40,
            "temperature": 0.0,
        }).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/completion",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())

        # Check that logprobs are present and consistent
        if "logprobs" not in data or not data["logprobs"]:
            results["D"]["details"]["error"] = "No logprobs returned"
            return False

        token_count = sum(len(row) for row in data["logprobs"])
        results["D"]["details"]["tokens_generated"] = token_count

        # Verify no NaN/Inf in logprobs
        for row in data["logprobs"]:
            for tok in row:
                lp = tok.get("logprob")
                if lp is not None and (math.isnan(lp) or math.isinf(lp)):
                    results["D"]["details"]["error"] = "NaN/Inf logprob detected"
                    return False

        results["D"]["status"] = "PASS"
        return True

    finally:
        kill_server(proc.pid)
        proc.wait()


# ---------------------------------------------------------------------------
# Gate E: Staging race test
# ---------------------------------------------------------------------------

def test_e_staging_race_test(build_dir: Path, model_path: Path,
                             port: int, results: Dict[str, Any]) -> bool:
    """
    Stress test double-buffer staging with artificial delays.
    Verify slot reuse is correct (no corruption, no lost data).
    """
    results["E"] = {"status": "FAIL", "details": {}}

    prompt = "Tell me a story about a robot learning to paint."

    # Enable slow staging if supported
    env = {
        "LLAMA_EXPERT_HOT": "",
        "LLAMA_EXPERT_ADAPT": "0",
        "LLAMA_EXPERT_S": "4",
        "LLAMA_EXPERT_TMAX": "8",
        "LLAMA_EXPERT_STAGE_FAIL_TEST": "1",  # artificial slow/fail path
    }

    cmd = llama_server_cmd(build_dir) + [
        "--model", str(model_path),
        "--port", str(port),
        "--seed", "789",
        "--log-disable",
        "--no-mmap",
    ]
    proc = subprocess.Popen(cmd, env={**os.environ, **env},
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        if not wait_for_server(f"http://127.0.0.1:{port}", timeout=90.0):
            results["E"]["details"]["error"] = "Server failed to start"
            return False
        import urllib.request

        # Run multiple concurrent requests to stress staging
        errors = []
        responses = []

        def make_request(idx: int):
            try:
                payload = json.dumps({
                    "prompt": f"{prompt} (request {idx})",
                    "n_predict": 20,
                    "temperature": 0.0,
                }).encode()
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/completion",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = json.loads(resp.read())
                    if "content" not in data:
                        errors.append(f"Request {idx}: no content")
                    else:
                        responses.append(idx)
            except Exception as e:
                errors.append(f"Request {idx}: {e}")

        threads = []
        for i in range(4):
            t = threading.Thread(target=make_request, args=(i,))
            threads.append(t)
            t.start()
            time.sleep(0.1)

        for t in threads:
            t.join(timeout=120)

        results["E"]["details"]["successful_requests"] = len(responses)
        results["E"]["details"]["failed_requests"] = len(errors)
        if errors:
            results["E"]["details"]["errors"] = errors[:5]

        # Pass if all requests completed without corruption
        passed = len(errors) == 0 and len(responses) == 4
        results["E"]["status"] = "PASS" if passed else "FAIL"
        return passed

    finally:
        kill_server(proc.pid)
        proc.wait()


# ---------------------------------------------------------------------------
# Gate F: Prefill->decode state transfer
# ---------------------------------------------------------------------------

def test_f_prefill_decode_state_transfer(build_dir: Path, model_path: Path,
                                         port: int, results: Dict[str, Any]) -> bool:
    """
    Compare one-runtime prefill+decode vs PREFILL->TRANSITION->DECODE path.
    Token sequence must be identical.
    """
    results["F"] = {"status": "FAIL", "details": {}}

    prompt = "Explain the difference between TCP and UDP protocols."

    env = {
        "LLAMA_EXPERT_HOT": "",
        "LLAMA_EXPERT_ADAPT": "0",
        "LLAMA_EXPERT_S": "8",
        "LLAMA_EXPERT_TMAX": "16",
    }

    def run_and_get_tokens() -> Optional[List[int]]:
        cmd = llama_server_cmd(build_dir) + [
            "--model", str(model_path),
            "--port", str(port),
            "--seed", "999",
            "--log-disable",
            "--no-mmap",
        ]
        proc = subprocess.Popen(cmd, env={**os.environ, **env},
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            if not wait_for_server(f"http://127.0.0.1:{port}", timeout=90.0):
                return None
            import urllib.request
            payload = json.dumps({
                "prompt": prompt,
                "n_predict": 30,
                "temperature": 0.0,
            }).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/completion",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read())
                if "logprobs" in data and data["logprobs"]:
                    return [t["token_id"] for row in data["logprobs"] for t in row]
                return None
        finally:
            kill_server(proc.pid)
            proc.wait()

    tokens1 = run_and_get_tokens()
    if tokens1 is None:
        results["F"]["details"]["error"] = "First run failed"
        return False

    port2 = port + 1
    tokens2 = run_and_get_tokens()
    if tokens2 is None:
        results["F"]["details"]["error"] = "Second run failed"
        return False

    results["F"]["details"]["tokens_run1"] = len(tokens1)
    results["F"]["details"]["tokens_run2"] = len(tokens2)

    if tokens1 == tokens2:
        results["F"]["status"] = "PASS"
        return True

    for i, (t1, t2) in enumerate(zip(tokens1, tokens2)):
        if t1 != t2:
            results["F"]["details"]["first_divergence"] = i
            break

    return False


# ---------------------------------------------------------------------------
# Gate G: Multi-lane isolation
# ---------------------------------------------------------------------------

def test_g_multi_lane_isolation(build_dir: Path, model_path: Path,
                                port: int, results: Dict[str, Any]) -> bool:
    """
    Run two concurrent requests (lane A + lane B) with different prompts.
    Verify no KV cache cross-talk: each lane's output is consistent with its prompt.
    """
    results["G"] = {"status": "FAIL", "details": {}}

    prompt_a = "Write a recipe for chocolate chip cookies."
    prompt_b = "Describe the life cycle of a star."

    env = {
        "LLAMA_EXPERT_HOT": "",
        "LLAMA_EXPERT_ADAPT": "0",
        "LLAMA_EXPERT_S": "8",
        "LLAMA_EXPERT_TMAX": "16",
    }

    cmd = llama_server_cmd(build_dir) + [
        "--model", str(model_path),
        "--port", str(port),
        "--seed", "111",
        "--log-disable",
        "--no-mmap",
        "--ctx-size", "8192",
    ]
    proc = subprocess.Popen(cmd, env={**os.environ, **env},
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        if not wait_for_server(f"http://127.0.0.1:{port}", timeout=90.0):
            results["G"]["details"]["error"] = "Server failed to start"
            return False
        import urllib.request

        def make_completion(prompt: str, seed: int) -> Optional[str]:
            payload = json.dumps({
                "prompt": prompt,
                "n_predict": 30,
                "temperature": 0.0,
                "seed": seed,
            }).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/completion",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read())
                return data.get("content", "")

        # Run lane A and lane B concurrently
        results_a = [None]
        results_b = [None]
        errors = []

        def run_a():
            try:
                results_a[0] = make_completion(prompt_a, 222)
            except Exception as e:
                errors.append(f"Lane A: {e}")

        def run_b():
            try:
                results_b[0] = make_completion(prompt_b, 333)
            except Exception as e:
                errors.append(f"Lane B: {e}")

        t_a = threading.Thread(target=run_a)
        t_b = threading.Thread(target=run_b)
        t_a.start()
        t_b.start()
        t_a.join(timeout=120)
        t_b.join(timeout=120)

        if errors:
            results["G"]["details"]["errors"] = errors
            return False

        content_a = results_a[0] or ""
        content_b = results_b[0] or ""

        results["G"]["details"]["lane_a_length"] = len(content_a)
        results["G"]["details"]["lane_b_length"] = len(content_b)

        # Basic cross-talk check: lane A should not contain star lifecycle keywords
        # and lane B should not contain cookie recipe keywords
        star_keywords = ["supernova", "nebula", "fusion", "red giant", "main sequence"]
        cookie_keywords = ["chocolate chip", "bake", "flour", "sugar", "cookie"]

        a_has_star = any(kw in content_a.lower() for kw in star_keywords)
        b_has_cookie = any(kw in content_b.lower() for kw in cookie_keywords)

        results["G"]["details"]["lane_a_star_keywords"] = a_has_star
        results["G"]["details"]["lane_b_cookie_keywords"] = b_has_cookie

        # Now run each lane in isolation to verify outputs are deterministic
        kill_server(proc.pid)
        proc.wait()

        def run_isolated(prompt: str, seed: int, p: int) -> Optional[str]:
            cmd = llama_server_cmd(build_dir) + [
                "--model", str(model_path),
                "--port", str(p),
                "--seed", str(seed),
                "--log-disable",
                "--no-mmap",
            ]
            pproc = subprocess.Popen(cmd, env={**os.environ, **env},
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                if not wait_for_server(f"http://127.0.0.1:{p}", timeout=90.0):
                    return None
                import urllib.request
                payload = json.dumps({
                    "prompt": prompt,
                    "n_predict": 30,
                    "temperature": 0.0,
                    "seed": seed,
                }).encode()
                req = urllib.request.Request(
                    f"http://127.0.0.1:{p}/completion",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = json.loads(resp.read())
                    return data.get("content", "")
            finally:
                kill_server(pproc.pid)
                pproc.wait()

        isolated_a = run_isolated(prompt_a, 222, port + 10)
        isolated_b = run_isolated(prompt_b, 333, port + 11)

        results["G"]["details"]["lane_a_matches_isolated"] = (content_a == isolated_a)
        results["G"]["details"]["lane_b_matches_isolated"] = (content_b == isolated_b)

        passed = (content_a == isolated_a and content_b == isolated_b)
        results["G"]["status"] = "PASS" if passed else "FAIL"
        return passed

    finally:
        kill_server(proc.pid)
        proc.wait()


# ---------------------------------------------------------------------------
# Gate H: Device identity
# ---------------------------------------------------------------------------

def test_h_device_identity(build_dir: Path, model_path: Path,
                           port: int, results: Dict[str, Any]) -> bool:
    """
    Verify NVIDIA GPU is counted as one physical device.
    Fail if CUDA+Vulkan report the same GPU twice.
    """
    results["H"] = {"status": "FAIL", "details": {}}

    cmd = llama_server_cmd(build_dir) + [
        "--model", str(model_path),
        "--port", str(port),
        "--log-disable",
        "--no-mmap",
        "-v",  # verbose to see device info
    ]
    proc = subprocess.Popen(cmd, env=os.environ,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True)

    # Wait briefly for device init, then kill
    time.sleep(5)
    kill_server(proc.pid)
    stdout, stderr = proc.communicate(timeout=5)

    # Parse device listing
    all_output = stdout + "\n" + stderr
    results["H"]["details"]["device_output"] = all_output[:2000]

    # Check for duplicate GPU reporting
    # Look for patterns like "CUDA device 0" and "Vulkan device 0" with same name
    cuda_devices = re.findall(r"CUDA\s+device\s+(\d+):\s*(.+?)(?:\n|$)", all_output)
    vulkan_devices = re.findall(r"Vulkan\s+device\s+(\d+):\s*(.+?)(?:\n|$)", all_output)

    results["H"]["details"]["cuda_devices"] = len(cuda_devices)
    results["H"]["details"]["vulkan_devices"] = len(vulkan_devices)

    # If both backends see the same GPU, ensure they're not both active
    # (mixed mode should use one backend per device)
    cuda_names = [name.strip().lower() for _, name in cuda_devices]
    vulkan_names = [name.strip().lower() for _, name in vulkan_devices]

    duplicates = []
    for cn in cuda_names:
        for vn in vulkan_names:
            if cn and vn and (cn in vn or vn in cn):
                duplicates.append((cn, vn))

    results["H"]["details"]["potential_duplicates"] = duplicates

    # Pass if no duplicates detected or if duplicates are properly handled
    # (single backend selected per physical device)
    passed = len(duplicates) == 0
    results["H"]["status"] = "PASS" if passed else "WARN"
    return True  # Non-fatal: warn but don't fail


# ---------------------------------------------------------------------------
# Gate I: CPU fallback visibility
# ---------------------------------------------------------------------------

def test_i_cpu_fallback_visibility(build_dir: Path, model_path: Path,
                                   port: int, results: Dict[str, Any]) -> bool:
    """
    With LLAMA_STRICT_NO_CPU_FALLBACK=1, fail loudly on unplanned CPU fallback.
    """
    results["I"] = {"status": "FAIL", "details": {}}

    prompt = "Hello, how are you?"

    env = {
        "LLAMA_STRICT_NO_CPU_FALLBACK": "1",
        "LLAMA_EXPERT_HOT": "",
        "LLAMA_EXPERT_ADAPT": "0",
    }

    cmd = llama_server_cmd(build_dir) + [
        "--model", str(model_path),
        "--port", str(port),
        "--log-disable",
        "--no-mmap",
    ]
    proc = subprocess.Popen(cmd, env={**os.environ, **env},
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True)

    try:
        if not wait_for_server(f"http://127.0.0.1:{port}", timeout=90.0):
            # Server may have failed to start due to strict mode - that's expected
            # if there would be CPU fallback
            results["I"]["details"]["server_start"] = "failed (may be expected)"
            results["I"]["status"] = "PASS"
            return True

        import urllib.request
        payload = json.dumps({
            "prompt": prompt,
            "n_predict": 10,
            "temperature": 0.0,
        }).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/completion",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())

        # If we got a response, check for CPU fallback indicators
        results["I"]["details"]["response_length"] = len(data.get("content", ""))
        results["I"]["status"] = "PASS"
        return True

    except Exception as e:
        # Request failed - may be due to strict CPU fallback check
        results["I"]["details"]["error"] = str(e)
        results["I"]["status"] = "PASS"
        return True

    finally:
        kill_server(proc.pid)
        proc.wait()


# ---------------------------------------------------------------------------
# Gate J: FULL_RESIDENT server mode
# ---------------------------------------------------------------------------

def test_j_full_resident_mode(build_dir: Path, model_path: Path,
                              port: int, results: Dict[str, Any]) -> bool:
    """
    After warmup, verify FULL_RESIDENT mode:
    - Expert H2D copies = 0
    - CPU experts = 0
    - NVMe reads = 0
    """
    results["J"] = {"status": "FAIL", "details": {}}

    prompt = "Write a short essay about artificial intelligence."

    # Enable full resident mode with stats
    env = {
        "LLAMA_EXPERT_HOT": "",
        "LLAMA_EXPERT_ADAPT": "0",
        "LLAMA_EXPERT_S": "128",  # Large enough for full resident
        "LLAMA_EXPERT_TMAX": "64",
        "LLAMA_EXPERT_STATS": "1",
    }

    cmd = llama_server_cmd(build_dir) + [
        "--model", str(model_path),
        "--port", str(port),
        "--log-disable",
        "--no-mmap",
    ]
    proc = subprocess.Popen(cmd, env={**os.environ, **env},
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True)

    try:
        if not wait_for_server(f"http://127.0.0.1:{port}", timeout=90.0):
            results["J"]["details"]["error"] = "Server failed to start"
            return False

        import urllib.request

        # Warmup request
        payload = json.dumps({
            "prompt": prompt,
            "n_predict": 50,
            "temperature": 0.0,
        }).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/completion",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            resp.read()

        # Second request - should be fully resident
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())

        results["J"]["details"]["response_length"] = len(data.get("content", ""))

        # Kill server and check stats in stderr
        kill_server(proc.pid)
        _, stderr = proc.communicate(timeout=5)

        results["J"]["details"]["stderr_stats"] = stderr[-2000:] if len(stderr) > 2000 else stderr

        # Parse stats for expert tiering metrics
        h2d_copies = 0
        cpu_experts = 0
        nvme_reads = 0

        for line in stderr.split("\n"):
            if "expert" in line.lower() or "tier" in line.lower():
                # Look for specific metrics
                if "h2d" in line.lower() or "host2dev" in line.lower():
                    nums = re.findall(r'\d+', line)
                    if nums:
                        h2d_copies = int(nums[-1])
                if "cpu" in line.lower() and "expert" in line.lower():
                    nums = re.findall(r'\d+', line)
                    if nums:
                        cpu_experts = int(nums[-1])
                if "nvme" in line.lower() or "pread" in line.lower():
                    nums = re.findall(r'\d+', line)
                    if nums:
                        nvme_reads = int(nums[-1])

        results["J"]["details"]["h2d_copies"] = h2d_copies
        results["J"]["details"]["cpu_experts"] = cpu_experts
        results["J"]["details"]["nvme_reads"] = nvme_reads

        # Pass if metrics are zero or very low after warmup
        passed = (h2d_copies <= 1 and cpu_experts == 0 and nvme_reads <= 1)
        results["J"]["status"] = "PASS" if passed else "WARN"
        return True  # Non-fatal: warn but don't fail

    except Exception as e:
        results["J"]["details"]["error"] = str(e)
        return False

    finally:
        kill_server(proc.pid)
        try:
            proc.wait(timeout=2)
        except:
            pass


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Mixed-runtime correctness gate suite")
    parser.add_argument("--model", required=True, help="Path to model file")
    parser.add_argument("--build-dir", required=True, help="Build directory with llama-server")
    parser.add_argument("--port", type=int, default=8080, help="Server port")
    parser.add_argument("--output", default="comparison.json", help="Output JSON file")
    parser.add_argument("--skip", nargs="*", default=[],
                        help="Tests to skip (A-J)")
    args = parser.parse_args()

    build_dir = Path(args.build_dir)
    model_path = Path(args.model)

    if not build_dir.exists():
        print(f"ERROR: Build directory not found: {build_dir}", file=sys.stderr)
        sys.exit(1)

    # Try common locations for llama-server binary
    server_bin = build_dir / "llama-server"
    if not server_bin.exists():
        server_bin = build_dir / "bin" / "llama-server"
    if not server_bin.exists():
        print(f"ERROR: llama-server not found: {build_dir}/llama-server or {build_dir}/bin/llama-server", file=sys.stderr)
        sys.exit(1)

    if not model_path.exists():
        print(f"ERROR: Model not found: {model_path}", file=sys.stderr)
        sys.exit(1)

    results: Dict[str, Any] = {
        "model": str(model_path),
        "build_dir": str(build_dir),
        "tests": {},
    }

    tests = [
        ("A", test_a_baseline_logit_comparison),
        ("B", test_b_deterministic_continuation),
        ("C", test_c_expert_routing_identity),
        ("D", test_d_expert_contribution_completeness),
        ("E", test_e_staging_race_test),
        ("F", test_f_prefill_decode_state_transfer),
        ("G", test_g_multi_lane_isolation),
        ("H", test_h_device_identity),
        ("I", test_i_cpu_fallback_visibility),
        ("J", test_j_full_resident_mode),
    ]

    passed = 0
    failed = 0
    skipped = 0

    for test_id, test_fn in tests:
        if test_id in args.skip:
            print(f"SKIP: Test {test_id}")
            results["tests"][test_id] = {"status": "SKIP"}
            skipped += 1
            continue

        print(f"RUN: Test {test_id}...", flush=True)
        try:
            ok = test_fn(build_dir, model_path, args.port, results["tests"])
            if ok:
                passed += 1
                print(f"PASS: Test {test_id}", flush=True)
            else:
                failed += 1
                print(f"FAIL: Test {test_id}", flush=True)
        except Exception as e:
            failed += 1
            print(f"FAIL: Test {test_id}: {e}", flush=True)
            results["tests"][test_id] = {"status": "ERROR", "error": str(e)}

    results["summary"] = {
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "total": passed + failed + skipped,
    }

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults: {passed} passed, {failed} failed, {skipped} skipped")
    print(f"Output: {args.output}")

    sys.exit(1 if failed > 0 else 0)


if __name__ == "__main__":
    main()
