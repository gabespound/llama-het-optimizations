#!/usr/bin/env python3
"""Benchmark conventional AVX2 vs Zen3-WIDE and persist only measured wins.

Runs on the target host and verifies the requested dynamically-loaded CPU variant
actually appeared in the loader log. Results are keyed by CPU topology/microcode,
model identity, build identity, and thread count so stale tuning data is not reused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import time
from pathlib import Path
from typing import Any


def file_fingerprint(path: Path, edge_bytes: int = 1024 * 1024) -> str:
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


def cpu_info() -> dict[str, Any]:
    text = Path("/proc/cpuinfo").read_text(errors="ignore") if Path("/proc/cpuinfo").exists() else ""
    first: dict[str, str] = {}
    for line in text.split("\n\n", 1)[0].splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            first[k.strip()] = v.strip()
    numa = ""
    p = Path("/sys/devices/system/node/online")
    if p.exists():
        numa = p.read_text().strip()
    return {
        "vendor": first.get("vendor_id", ""),
        "model_name": first.get("model name", platform.processor()),
        "family": first.get("cpu family", ""),
        "model": first.get("model", ""),
        "stepping": first.get("stepping", ""),
        "microcode": first.get("microcode", ""),
        "physical_cores_per_socket": first.get("cpu cores", ""),
        "siblings_per_socket": first.get("siblings", ""),
        "logical_cpus": os.cpu_count() or 0,
        "numa_nodes_online": numa,
    }


def cpu_sig(info: dict[str, Any]) -> str:
    blob = json.dumps(info, sort_keys=True, separators=(",", ":")).encode()
    label = re.sub(r"[^A-Za-z0-9._-]+", "_", str(info.get("model_name", "cpu"))).strip("_")[:48]
    return f"{label}-{hashlib.sha256(blob).hexdigest()[:12]}"


def build_fingerprint(bench: Path) -> str:
    h = hashlib.sha256()
    targets = [bench]
    bdir = bench.resolve().parent
    for pat in ("*ggml-cpu-haswell*", "*ggml-cpu-zen3wide*", "*ggml-base*", "*llama*"):
        targets.extend(sorted(x for x in bdir.glob(pat) if x.is_file()))
    seen: set[Path] = set()
    for p in targets:
        rp = p.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        st = rp.stat()
        h.update(str(rp).encode())
        h.update(f"{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:16]


def run_one(cmd: list[str], env: dict[str, str], expected_backend: str) -> tuple[dict[str, float], str]:
    # JSON keeps multi-workload sweeps unambiguous. Keep stderr separate so loader
    # diagnostics cannot corrupt the machine-readable benchmark stream.
    p = subprocess.run(cmd + ["-o", "json"], env=env, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    combined_log = p.stdout + "\n" + p.stderr
    backend_seen = re.search(rf"ggml-cpu[-_]{re.escape(expected_backend)}", combined_log, re.I) is not None
    vals: dict[str, float] = {}
    parse_error = ""
    try:
        rows = json.loads(p.stdout)
        if not isinstance(rows, list):
            raise ValueError("llama-bench JSON output is not a list")
        occurrences: dict[str, int] = {}
        for row in rows:
            np = int(row.get("n_prompt", 0))
            ng = int(row.get("n_gen", 0))
            if np > 0 and ng == 0:
                kind = f"pp{np}"
            elif ng > 0 and np == 0:
                kind = f"tg{ng}"
            else:
                # Combined pg rows are useful data but are not comparable to pure
                # PP/TG in the selection metric; keep them out of that score.
                continue
            base = "|".join([
                kind, f"d{int(row.get('n_depth', 0))}", f"b{int(row.get('n_batch', 0))}",
                f"ub{int(row.get('n_ubatch', 0))}", f"ngl{int(row.get('n_gpu_layers', 0))}",
                f"fa{row.get('flash_attn', '')}", f"k{row.get('type_k', '')}", f"v{row.get('type_v', '')}",
            ])
            occ = occurrences.get(base, 0)
            occurrences[base] = occ + 1
            vals[f"{base}|#{occ}"] = float(row["avg_ts"])
    except Exception as exc:
        parse_error = str(exc)
    if p.returncode or not vals or not backend_seen:
        if not backend_seen:
            why = "requested backend not observed in loader log"
        elif parse_error:
            why = f"benchmark JSON parse failed: {parse_error}"
        else:
            why = "benchmark failed"
        raise RuntimeError(f"{why} ({p.returncode}) for {expected_backend}\n{combined_log[-6000:]}")
    return vals, combined_log


def _gmean(values: list[float]) -> float:
    vals = [x for x in values if x > 0]
    if not vals:
        return 0.0
    return math.exp(sum(math.log(x) for x in vals) / len(vals))


def score(v: dict[str, float]) -> dict[str, float]:
    # Extra llama-bench arguments can create multiple PP/TG rows. Taking max() can
    # combine unrelated workloads and select a backend that only wins one easy case.
    # Geometric means keep every requested workload represented without letting a
    # numerically much larger PP rate dominate TG.
    pp = _gmean([x for k, x in v.items() if k.startswith("pp")])
    tg = _gmean([x for k, x in v.items() if k.startswith("tg")])
    return {"pp": pp, "tg": tg, "geomean": math.sqrt(pp * tg) if pp and tg else max(pp, tg)}


def parse_threads(value: str | None, default: int) -> list[int]:
    if not value:
        return [default]
    out = []
    for x in value.split(","):
        n = int(x.strip())
        if n <= 0:
            raise ValueError("thread counts must be positive")
        if n not in out:
            out.append(n)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="./build/bin/llama-bench")
    ap.add_argument("--model", required=True)
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--threads-list", help="optional comma-separated thread sweep, e.g. 12,16,20,24,32,48")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--min-win-pct", type=float, default=1.0)
    ap.add_argument("--max-metric-regress-pct", type=float, default=5.0,
                    help="reject zen3wide if PP or TG regresses by more than this vs AVX2 at the same thread count")
    ap.add_argument("--out-dir", default="config/performance/cpu")
    ap.add_argument("extra", nargs="*")
    a = ap.parse_args()

    bench = Path(a.bench).resolve()
    model = Path(a.model).resolve()
    if not bench.exists():
        raise SystemExit(f"bench not found: {bench}")
    if not model.exists():
        raise SystemExit(f"model not found: {model}")

    info = cpu_info()
    flags = set((Path("/proc/cpuinfo").read_text(errors="ignore").split("\n\n", 1)[0].split("flags", 1)[-1] if Path("/proc/cpuinfo").exists() else "").split())
    if info.get("vendor") != "AuthenticAMD" or str(info.get("family")) != "25" or "avx2" not in flags:
        raise SystemExit(f"Zen3-WIDE tuning requires AMD family 19h/decimal 25 with AVX2; got {info}")
    if "avx_vnni" in flags or any(f.startswith("avx512") for f in flags):
        raise SystemExit("Zen3-WIDE is not appropriate when AVX-VNNI/AVX-512 is exposed; use the native newer-ISA backend")

    threads_list = parse_threads(a.threads_list, a.threads)
    variants = {"avx2": "haswell", "zen3wide": "zen3wide"}
    all_results: dict[str, Any] = {}
    accepted: list[tuple[float, int, str]] = []

    for threads in threads_list:
        base_cmd = [str(bench), "-m", str(model), "-t", str(threads), "-r", str(a.reps)] + a.extra
        results: dict[str, Any] = {}
        for name, backend in variants.items():
            env = os.environ.copy()
            env["GGML_BACKEND_DIR"] = str(bench.parent)
            env["GGML_CPU_BACKEND"] = backend
            vals, _raw = run_one(base_cmd, env, backend)
            results[name] = {"rates": vals, "score": score(vals)}

        if set(results["avx2"]["rates"]) != set(results["zen3wide"]["rates"]):
            raise RuntimeError(f"backend benchmark rows differ at {threads} threads: "
                               f"avx2={sorted(results['avx2']['rates'])}, "
                               f"zen3wide={sorted(results['zen3wide']['rates'])}")
        b = results["avx2"]["score"]
        z = results["zen3wide"]["score"]
        win = (z["geomean"] / b["geomean"] - 1) * 100 if b["geomean"] else -100.0
        pp_delta = (z["pp"] / b["pp"] - 1) * 100 if b["pp"] else -100.0
        tg_delta = (z["tg"] / b["tg"] - 1) * 100 if b["tg"] else -100.0
        safe = min(pp_delta, tg_delta) >= -a.max_metric_regress_pct
        enabled = win >= a.min_win_pct and safe
        selected = "zen3wide" if enabled else "avx2"
        selected_score = results[selected]["score"]["geomean"]
        accepted.append((selected_score, threads, selected))
        all_results[str(threads)] = {
            "results": results,
            "zen3wide_win_pct_geomean": win,
            "zen3wide_pp_delta_pct": pp_delta,
            "zen3wide_tg_delta_pct": tg_delta,
            "zen3wide_safe": safe,
            "selected": selected,
        }

    selected_score, selected_threads, selected_backend = max(accepted)
    info_sig = cpu_sig(info)
    model_sig = file_fingerprint(model)
    build_sig = build_fingerprint(bench)
    out = {
        "schema": 2,
        "cpu_signature": info_sig,
        "cpu": info,
        "model": str(model),
        "model_signature": model_sig,
        "bench": str(bench),
        "build_signature": build_sig,
        "threads_tested": threads_list,
        "reps": a.reps,
        "baseline": "avx2/haswell",
        "candidate": "zen3wide",
        "min_win_pct": a.min_win_pct,
        "max_metric_regress_pct": a.max_metric_regress_pct,
        "results_by_threads": all_results,
        "selected": selected_backend,
        "selected_threads": selected_threads,
        "selected_score_geomean": selected_score,
        "env": {"GGML_CPU_BACKEND": "zen3wide" if selected_backend == "zen3wide" else "haswell"},
        "runtime": {"threads": selected_threads},
        "measured_unix": int(time.time()),
    }
    d = Path(a.out_dir) / info_sig
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{model.stem}.{model_sig}.{build_sig}.zen3wide.json"
    f.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    print(f"\nWROTE {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
