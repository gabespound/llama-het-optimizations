#!/usr/bin/env python3
"""
probe-mixed-host.py

Collect full host capability information for mixed heterogeneous inference.

Outputs a canonical JSON profile suitable for:
- selecting native build flags (AVX-512 variants, CUDA arch, Vulkan/HIP)
- generating model placement profiles
- validating runtime device identity mapping

Stable physical device identity is preferred over backend-local ordinal.
The NVIDIA GPU may also appear as a Vulkan device; this script de-duplicates.

Usage:
    python3 scripts/probe-mixed-host.py [--output host-profile.json]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def run_cmd(cmd: list[str], timeout: int = 15) -> str | None:
    try:
        out = subprocess.check_output(
            cmd, stderr=subprocess.STDOUT, text=True, timeout=timeout
        )
        return out.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired, subprocess.CalledProcessError):
        return None


def probe_cpuinfo() -> dict[str, Any]:
    """Parse /proc/cpuinfo on Linux, preserving physical/core topology."""
    info: dict[str, Any] = {}
    if not os.path.exists("/proc/cpuinfo"):
        return info

    raw = Path("/proc/cpuinfo").read_text()
    blocks = [b for b in raw.split("\n\n") if b.strip()]
    flags_set: set[str] = set()
    model_name = "unknown"
    logical_threads = 0
    cpu_family: int | None = None
    cpu_model_id: int | None = None
    vendor_id = "unknown"
    core_keys: set[tuple[str, str]] = set()

    for block in blocks:
        fields: dict[str, str] = {}
        for line in block.splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            fields[k.strip()] = v.strip()
        if "processor" in fields:
            logical_threads += 1
        if model_name == "unknown" and fields.get("model name"):
            model_name = fields["model name"]
        if vendor_id == "unknown" and fields.get("vendor_id"):
            vendor_id = fields["vendor_id"]
        if cpu_family is None and fields.get("cpu family", "").isdigit():
            cpu_family = int(fields["cpu family"])
        if cpu_model_id is None and fields.get("model", "").isdigit():
            cpu_model_id = int(fields["model"])
        if fields.get("flags"):
            flags_set.update(fields["flags"].split())
        # Core identity is (socket, core id). Falling back to processor keeps
        # topology sane on kernels/architectures that omit either field.
        socket = fields.get("physical id", "0")
        core = fields.get("core id", fields.get("processor", str(logical_threads - 1)))
        core_keys.add((socket, core))

    # lscpu is the source of truth for NUMA node count/list.
    numa_nodes: list[int] = []
    lscpu = run_cmd(["lscpu", "-p=NODE"])
    if lscpu:
        for line in lscpu.splitlines():
            if line.startswith("#"):
                continue
            node = line.strip().split(",", 1)[0]
            if node.isdigit():
                n = int(node)
                if n not in numa_nodes:
                    numa_nodes.append(n)

    def has(*names: str) -> bool:
        return any(name in flags_set for name in names)

    avx_flags = {
        "avx": has("avx"),
        "avx2": has("avx2"),
        "avx_vnni": has("avx_vnni"),
        "avx512f": has("avx512f"),
        "avx512cd": has("avx512cd"),
        "avx512bw": has("avx512bw"),
        "avx512dq": has("avx512dq"),
        "avx512vl": has("avx512vl"),
        "avx512ifma": has("avx512ifma"),
        "avx512vbmi": has("avx512vbmi"),
        "avx512vbmi2": has("avx512_vbmi2", "avx512vbmi2"),
        "avx512vnni": has("avx512_vnni", "avx512vnni"),
        "avx512bf16": has("avx512_bf16", "avx512bf16"),
        "avx512fp16": has("avx512_fp16", "avx512fp16"),
        "avx512bitalg": has("avx512_bitalg", "avx512bitalg"),
        "avx512vpopcntdq": has("avx512_vpopcntdq", "avx512vpopcntdq"),
        "avx512vp2intersect": has("avx512_vp2intersect", "avx512vp2intersect"),
        "fma": has("fma"),
        "f16c": has("f16c"),
        "bmi2": has("bmi2"),
    }

    info["model"] = model_name
    info["vendor_id"] = vendor_id
    info["cpu_family"] = cpu_family
    info["cpu_model_id"] = cpu_model_id
    info["physical_cores"] = len(core_keys)
    info["logical_threads"] = logical_threads
    info["threads_per_core"] = round(logical_threads / max(1, len(core_keys)), 2)
    info["numa_nodes"] = sorted(numa_nodes)
    info["avx"] = avx_flags
    info["raw_flags"] = sorted(flags_set)
    return info

def probe_memory() -> dict[str, Any]:
    """Probe system memory from /proc/meminfo."""
    info: dict[str, Any] = {}
    if not os.path.exists("/proc/meminfo"):
        return info

    with open("/proc/meminfo", "r") as f:
        lines = f.readlines()

    meminfo: dict[str, int] = {}
    for line in lines:
        parts = line.split(":")
        if len(parts) == 2:
            key = parts[0].strip()
            val = parts[1].strip().replace(" kB", "")
            if val.isdigit():
                meminfo[key] = int(val)

    info["mem_total_kb"] = meminfo.get("MemTotal", 0)
    info["mem_total_gib"] = round(info["mem_total_kb"] / (1024 * 1024), 2)
    info["swap_total_kb"] = meminfo.get("SwapTotal", 0)
    info["swap_total_gib"] = round(info["swap_total_kb"] / (1024 * 1024), 2)

    return info


def probe_nvme() -> list[dict[str, Any]]:
    """Probe NVMe devices for capacity tier."""
    devices: list[dict[str, Any]] = []
    raw = run_cmd(["lsblk", "-dno", "NAME,SIZE,TYPE,MODEL", "-b"])
    if not raw:
        return devices

    for line in raw.splitlines():
        parts = line.split()
        if len(parts) >= 4 and "nvme" in parts[0]:
            size_bytes = int(parts[1]) if parts[1].isdigit() else 0
            devices.append({
                "name": parts[0],
                "size_bytes": size_bytes,
                "size_gib": round(size_bytes / (1024**3), 1),
                "model": " ".join(parts[3:]),
            })
    return devices


def probe_nvidia() -> list[dict[str, Any]]:
    """Probe NVIDIA GPUs via nvidia-smi."""
    devices: list[dict[str, Any]] = []
    raw = run_cmd([
        "nvidia-smi",
        "--query-gpu=index,name,uuid,pci.bus_id,memory.total,memory.free,compute_cap",
        "--format=csv,noheader,nounits",
    ])
    if not raw:
        return devices

    for line in raw.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 7:
            devices.append({
                "backend": "cuda",
                "device_index": int(parts[0]),
                "name": parts[1],
                "uuid": parts[2],
                "pci_bdf": parts[3],
                "vram_mib": int(parts[4]),
                "vram_free_mib": int(parts[5]),
                "compute_capability": parts[6],
            })
    return devices


def probe_amd_pci() -> list[dict[str, Any]]:
    """Probe AMD display GPUs from the full PCI inventory."""
    devices: list[dict[str, Any]] = []
    raw = run_cmd(["lspci", "-Dnn"])
    if not raw:
        return devices

    # Known IDs needed by our two hosts. Keep this table deliberately small;
    # unknown devices remain usable and get architecture from HIP/Vulkan later.
    arch_by_id = {
        "744c": "gfx1100",  # Navi31 / RX 7900 XTX
        "66af": "gfx906",   # Vega20 / Radeon VII / MI50 family
        "7550": "gfx1201",  # Navi48 / RX 9070 XT family
    }

    for line in raw.splitlines():
        if "[1002:" not in line.lower():
            continue
        if not re.search(r"(VGA compatible controller|3D controller|Display controller)", line, re.IGNORECASE):
            continue
        bdf_m = re.match(r"^([0-9a-fA-F:.]+)\s+", line)
        id_m = re.search(r"\[1002:([0-9a-fA-F]{4})\]", line, re.IGNORECASE)
        if not bdf_m or not id_m:
            continue
        dev_id = id_m.group(1).lower()
        devices.append({
            "pci_bdf": bdf_m.group(1).lower(),
            "description": line.strip(),
            "device_id": dev_id,
            "arch_guess": arch_by_id.get(dev_id, "unknown"),
            "backend": "unknown",
        })
    return devices

def probe_vulkan() -> list[dict[str, Any]]:
    """Probe Vulkan devices via vulkaninfo or vkEnumerateDeviceLayers."""
    devices: list[dict[str, Any]] = []

    # vulkaninfo --summary is the most portable machine-readable-ish
    # invocation across current vulkan-tools releases.  Do not use --stdout
    # or --brief: those options are not consistently supported.
    raw = run_cmd(["vulkaninfo", "--summary"], timeout=30)
    if not raw:
        raw = run_cmd(["vulkaninfo"], timeout=30)

    if not raw:
        return devices

    # Parse vulkaninfo summary
    current_device: dict[str, Any] | None = None
    for line in raw.splitlines():
        line = line.strip()

        # Current vulkaninfo normally emits:
        #   GPU0:
        #   deviceName = AMD Radeon ...
        # Older versions may use GPU 0: and/or colon-separated fields.
        # Normalize both forms.
        if "=" in line:
            line = re.sub(r"\s*=\s*", ": ", line, count=1)

        # Accept GPU0:, GPU 0:, GPU   0:, etc.
        m = re.match(r"GPU\s*(\d+):", line, re.IGNORECASE)
        if m:
            if current_device:
                devices.append(current_device)
            current_device = {
                "backend": "vulkan",
                "vulkan_device_index": int(m.group(1)),
            }
            continue

        if current_device is None:
            continue

        if line.startswith("Device Name:") or line.startswith("deviceName:"):
            current_device["name"] = line.split(":", 1)[1].strip()
        elif line.startswith("Driver:") or line.startswith("driverName:"):
            current_device["driver"] = line.split(":", 1)[1].strip()
        elif line.startswith("API version:") or line.startswith("apiVersion:"):
            current_device["api_version"] = line.split(":", 1)[1].strip()
        elif "heapSize" in line.lower() or "total available device memory" in line.lower():
            # Memory info line
            m2 = re.search(r"(\d+)\s*(KB|MB|GB|GiB)?", line, re.IGNORECASE)
            if m2:
                val = int(m2.group(1))
                unit = (m2.group(2) or "MB").upper()
                if unit in ("GB", "GIB"):
                    val *= 1024
                elif unit == "KB":
                    val //= 1024
                current_device["vram_mib"] = val

    if current_device:
        devices.append(current_device)

    return devices


def probe_hip() -> list[dict[str, Any]]:
    """Probe HIP devices if ROCm/HIP is available."""
    devices: list[dict[str, Any]] = []

    # Try rocm-smi first
    raw = run_cmd(["rocm-smi", "--showproductname", "--showmemused", "--showpci", "-json"])
    if raw:
        try:
            data = json.loads(raw)
            if "rocm_smi" in data and "cards" in data["rocm_smi"]:
                for card in data["rocm_smi"]["cards"]:
                    devices.append({
                        "backend": "hip",
                        "hip_device_index": card.get("index", -1),
                        "name": card.get("product_name", "unknown"),
                        "vram_total_mib": card.get("vram_total", 0),
                        "vram_used_mib": card.get("vram_used", 0),
                        "pci_bdf": card.get("pci_bus_id", ""),
                    })
            return devices
        except json.JSONDecodeError:
            pass

    # Fallback: hipDeviceQuery-like output via rocminfo
    raw = run_cmd(["rocminfo"], timeout=30)
    if not raw:
        return devices

    current_device: dict[str, Any] | None = None
    for line in raw.splitlines():
        line = line.strip()

        if line.startswith("Name:") or line.startswith("Device Name:"):
            if current_device:
                devices.append(current_device)
            current_device = {
                "backend": "hip",
                "name": line.split(":", 1)[1].strip(),
            }
        elif line.startswith("Vendor:") and current_device:
            current_device["vendor"] = line.split(":", 1)[1].strip()
        elif "GPU Overview" in line or "gfx" in line.lower():
            m = re.search(r"(gfx\d+)", line)
            if m and current_device:
                current_device["arch"] = m.group(1)
        elif "PCI Device" in line or "BDF" in line:
            m = re.search(r"([0-9a-fA-F:]{12,})", line)
            if m and current_device:
                current_device["pci_bdf"] = m.group(1)
        elif "Configured Memory" in line or "Total Memory" in line:
            m = re.search(r"(\d+)\s*(MB|GB)", line, re.IGNORECASE)
            if m and current_device:
                val = int(m.group(1))
                unit = m.group(2).upper()
                if unit == "GB":
                    val *= 1024
                current_device["vram_mib"] = val

    if current_device:
        devices.append(current_device)

    return devices


def map_physical_devices(
    nvidia: list[dict],
    amd_pci: list[dict],
    vulkan: list[dict],
    hip: list[dict],
) -> list[dict[str, Any]]:
    """
    Map stable physical GPU identity -> one or more backend representations.

    Uses PCI BDF as the primary stable identifier.
    De-duplicates NVIDIA GPUs that may appear in both CUDA and Vulkan.
    """
    physical_devices: list[dict[str, Any]] = []
    seen_pci: set[str] = set()

    def normalize_pci(pci: str) -> str:
        # Canonicalize both lspci's 0000:01:00.0 and nvidia-smi's
        # 00000000:01:00.0 to the same BDF.  Keeping the domain numeric avoids
        # treating one physical NVIDIA card as two devices when it also appears
        # through Vulkan.
        text = (pci or "").strip().lower()
        m = re.search(r"(?:(?P<domain>[0-9a-f]{4,8}):)?(?P<bus>[0-9a-f]{2}):(?P<slot>[0-9a-f]{2})\.(?P<fn>[0-7])$", text)
        if not m:
            return text
        domain = int(m.group("domain") or "0", 16)
        return f"{domain:04x}:{m.group('bus')}:{m.group('slot')}.{m.group('fn')}"

    # Collect all backend views by PCI BDF
    pci_views: dict[str, dict[str, Any]] = {}

    for dev in nvidia:
        pci = normalize_pci(dev.get("pci_bdf", ""))
        if pci:
            if pci not in pci_views:
                pci_views[pci] = {"pci_bdf": dev["pci_bdf"], "backends": {}}
            pci_views[pci]["backends"]["cuda"] = dev

    # Seed AMD physical identities before Vulkan matching so a Vulkan-only AMD
    # card can still inherit a stable PCI BDF instead of becoming vulkan_N.
    for dev in amd_pci:
        pci = normalize_pci(dev.get("pci_bdf", ""))
        if pci and pci not in pci_views:
            pci_views[pci] = {
                "pci_bdf": dev["pci_bdf"],
                "backends": {},
                "arch_guess": dev.get("arch_guess", "unknown"),
                "amd_pci": dev,
            }

    for dev in hip:
        pci = normalize_pci(dev.get("pci_bdf", ""))
        if pci:
            if pci not in pci_views:
                pci_views[pci] = {"pci_bdf": dev.get("pci_bdf", ""), "backends": {}}
            pci_views[pci]["backends"]["hip"] = dev

    for dev in vulkan:
        # Vulkan devices don't always expose PCI BDF in vulkaninfo summary
        # We'll try to match by name and index
        name = dev.get("name", "").lower()
        matched = False

        # Try to match with existing PCI-based device by name
        for pci, view in pci_views.items():
            for backend, bdev in view["backends"].items():
                bname = bdev.get("name", "").lower()
                if bname and name and (bname in name or name in bname):
                    view["backends"]["vulkan"] = dev
                    matched = True
                    break
            if matched:
                break

        if not matched and ("radeon" in name or "amd" in name):
            # vulkaninfo --summary often omits PCI BDF. Match an unmatched AMD
            # PCI identity by architecture/name class and stable PCI order.
            candidates = [
                (pci, view) for pci, view in sorted(pci_views.items())
                if view.get("amd_pci") and "vulkan" not in view["backends"]
            ]
            if candidates:
                pci, view = candidates[0]
                view["backends"]["vulkan"] = dev
                matched = True

        if not matched:
            idx = dev.get("vulkan_device_index", len(pci_views))
            key = f"vulkan_{idx}"
            pci_views[key] = {
                "pci_bdf": "",
                "vulkan_index": idx,
                "backends": {"vulkan": dev},
            }

    # Build final physical device list
    for key, view in pci_views.items():
        # Keep PCI-discovered AMD GPUs in the physical inventory even if a
        # runtime backend probe failed.  This lets the report distinguish
        # "GPU missing" from "GPU present but Vulkan/HIP unavailable".
        if not view["backends"] and not view.get("amd_pci"):
            continue

        pd: dict[str, Any] = {
            "stable_id": key,
            "pci_bdf": view.get("pci_bdf", ""),
            "backends": {},
        }

        # Determine primary identity from backends
        names: list[str] = []
        vram_mib: int = 0
        arch: str | None = None

        for backend_name, bdev in view["backends"].items():
            pd["backends"][backend_name] = {k: v for k, v in bdev.items() if k != "backend"}
            if bdev.get("name"):
                names.append(bdev["name"])
            if bdev.get("vram_mib") and bdev["vram_mib"] > vram_mib:
                vram_mib = bdev["vram_mib"]
            if bdev.get("arch") or bdev.get("arch_guess"):
                arch = bdev.get("arch") or bdev.get("arch_guess")

        # Preserve identity for a PCI-visible AMD device even if Vulkan/HIP
        # enumeration failed. Normally Vulkan below supplies the friendly name.
        amd_info = view.get("amd_pci")
        if amd_info:
            if not names:
                did = str(amd_info.get("device_id", "")).lower()
                amd_names = {
                    "7550": "AMD Radeon RX 9070 XT",
                    "744c": "AMD Radeon RX 7900 XTX",
                    "66af": "AMD Radeon VII / Vega 20",
                }
                names.append(amd_names.get(did, "AMD GPU"))
            if not arch:
                arch = amd_info.get("arch_guess")

        # Also check for compute_capability -> arch mapping for NVIDIA
        cuda_info = view["backends"].get("cuda")
        if cuda_info:
            cc = cuda_info.get("compute_capability", "")
            if cc:
                major, minor = cc.split(".")
                cc_map = {
                    ("8", "6"): "sm_86",   # RTX 3080
                    ("8", "9"): "sm_89",   # RTX 4090
                    ("9", "0"): "sm_90",   # Hopper H100/H200
                    ("12", "0"): "sm_120", # Blackwell GeForce RTX 50-series
                }
                arch = cc_map.get((major, minor), f"sm_{cc}")

        if view.get("arch_guess") and not arch:
            arch = view["arch_guess"]

        pd["name"] = names[0] if names else "unknown"
        pd["vram_mib"] = vram_mib
        pd["vram_gib"] = round(vram_mib / 1024, 1) if vram_mib else 0
        pd["arch"] = arch or "unknown"

        # Classify GPU type
        name_lower = pd["name"].lower()
        if "nvidia" in name_lower or "cuda" in str(view["backends"]):
            pd["type"] = "nvidia"
        elif "amd" in name_lower or "radeon" in name_lower or "gfx" in str(arch or ""):
            pd["type"] = "amd"
        else:
            pd["type"] = "unknown"

        physical_devices.append(pd)

    return physical_devices


def probe_build_recommendations(cpu_info: dict, gpus: list[dict]) -> dict[str, Any]:
    """Generate recommended CMake flags based on detected capabilities."""
    rec: dict[str, Any] = {}

    avx = cpu_info.get("avx", {})

    # CPU flags
    cpu_flags: list[str] = []
    if avx.get("avx512f"):
        cpu_flags.append("AVX512F")
        if avx.get("avx512bw"):
            cpu_flags.append("AVX512BW")
        if avx.get("avx512dq"):
            cpu_flags.append("AVX512DQ")
        if avx.get("avx512vl"):
            cpu_flags.append("AVX512VL")
        if avx.get("avx512vnni"):
            cpu_flags.append("AVX512_VNNI")
        if avx.get("avx512vbmi"):
            cpu_flags.append("AVX512_VBMI")
        if avx.get("avx512bf16"):
            cpu_flags.append("AVX512_BF16")
    elif avx.get("avx2"):
        cpu_flags.append("AVX2")
        if avx.get("avx_vnni"):
            cpu_flags.append("AVX_VNNI")

    if avx.get("fma"):
        cpu_flags.append("FMA")
    if avx.get("f16c"):
        cpu_flags.append("F16C")
    if avx.get("bmi2"):
        cpu_flags.append("BMI2")

    zen3wide_eligible = (
        cpu_info.get("vendor_id") == "AuthenticAMD"
        and cpu_info.get("cpu_family") == 0x19
        and avx.get("avx2", False)
        and avx.get("fma", False)
        and not avx.get("avx_vnni", False)
        and not avx.get("avx512f", False)
    )
    if zen3wide_eligible:
        cpu_flags.append("ZEN3_WIDE_CANDIDATE")
    rec["cpu_kernel_tier"] = " + ".join(cpu_flags) if cpu_flags else "unknown"
    rec["zen3wide_eligible"] = zen3wide_eligible
    rec["zen3wide_policy"] = "measurement_gated_vs_haswell" if zen3wide_eligible else "not_applicable"
    rec["avx512_vnni"] = avx.get("avx512vnni", False)
    rec["avx512_bf16"] = avx.get("avx512bf16", False)
    rec["avx512_fp16"] = avx.get("avx512fp16", False)
    rec["native_compile_expect"] = [
        macro for ok, macro in [
            (avx.get("avx512f", False), "__AVX512F__"),
            (avx.get("avx512vnni", False), "__AVX512VNNI__"),
            (avx.get("avx512bf16", False), "__AVX512BF16__"),
            (avx.get("avx512fp16", False), "__AVX512FP16__"),
            (avx.get("avx_vnni", False), "__AVXVNNI__"),
        ] if ok
    ]

    # GPU build flags
    cuda_archs: list[str] = []
    has_vulkan = False
    has_hip = False
    hip_archs: list[str] = []

    for gpu in gpus:
        for backend_name, bdev in gpu.get("backends", {}).items():
            if backend_name == "cuda":
                cc = bdev.get("compute_capability", "")
                if cc:
                    arch = cc.replace(".", "")
                    if arch not in cuda_archs:
                        cuda_archs.append(arch)
            elif backend_name == "vulkan":
                has_vulkan = True
            elif backend_name == "hip":
                has_hip = True
                arch = bdev.get("arch", "") or gpu.get("arch", "")
                if arch and arch not in hip_archs:
                    hip_archs.append(arch)

    rec["cuda_architectures"] = cuda_archs
    rec["has_vulkan"] = has_vulkan
    rec["has_hip"] = has_hip
    rec["hip_architectures"] = hip_archs

    # CMake command template
    cmake_flags = [
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_NATIVE=ON",
        "-DGGML_CPU_REPACK=ON",
        "-DGGML_BACKEND_DL=OFF",
    ]
    if cuda_archs:
        cmake_flags.append(f"-DCMAKE_CUDA_ARCHITECTURES={';'.join(cuda_archs)}")
    if has_vulkan:
        cmake_flags.append("-DGGML_VULKAN=ON")
    if cuda_archs:
        cmake_flags.append("-DGGML_CUDA=ON")
        cmake_flags.append("-DGGML_CUDA_GRAPHS=ON")
    if has_hip:
        cmake_flags.append("-DGGML_HIP=ON")
    cmake_flags.append("-DLLAMA_CURL=ON")

    rec["cmake_command_template"] = "cmake -S . -B build-NATIVE -G Ninja " + " ".join(cmake_flags)

    return rec


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe host for mixed heterogeneous inference capabilities")
    parser.add_argument("--output", "-o", type=str, help="Output JSON file path")
    parser.add_argument("--brief", action="store_true", help="Print summary to stdout")
    args = parser.parse_args()

    profile: dict[str, Any] = {
        "schema_version": 1,
        "probe_timestamp": None,
        "host": {
            "os": platform.system(),
            "os_release": platform.release(),
            "machine": platform.machine(),
        },
        "cpu": {},
        "memory": {},
        "nvme": [],
        "gpus": {
            "raw": {
                "nvidia": [],
                "amd_pci": [],
                "vulkan": [],
                "hip": [],
            },
            "physical_devices": [],
        },
        "build_recommendations": {},
    }

    # Probe timestamp
    profile["probe_timestamp"] = subprocess.check_output(
        ["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"], text=True
    ).strip()

    # CPU
    profile["cpu"] = probe_cpuinfo()

    # Memory
    profile["memory"] = probe_memory()

    # NVMe
    profile["nvme"] = probe_nvme()

    # GPU probes
    nvidia = probe_nvidia()
    amd_pci = probe_amd_pci()
    vulkan = probe_vulkan()
    hip = probe_hip()

    profile["gpus"]["raw"]["nvidia"] = nvidia
    profile["gpus"]["raw"]["amd_pci"] = amd_pci
    profile["gpus"]["raw"]["vulkan"] = vulkan
    profile["gpus"]["raw"]["hip"] = hip

    # Map physical devices
    profile["gpus"]["physical_devices"] = map_physical_devices(nvidia, amd_pci, vulkan, hip)

    # Build recommendations
    profile["build_recommendations"] = probe_build_recommendations(
        profile["cpu"], profile["gpus"]["physical_devices"]
    )

    # Output
    json_str = json.dumps(profile, indent=2)

    if args.output:
        with open(args.output, "w") as f:
            f.write(json_str)
            f.write("\n")
        print(f"Wrote host profile to {args.output}")
    else:
        print(json_str)

    if args.brief:
        print("\n=== HOST PROFILE SUMMARY ===")
        cpu = profile["cpu"]
        mem = profile["memory"]
        gpus = profile["gpus"]["physical_devices"]
        build = profile["build_recommendations"]

        print(f"CPU: {cpu.get('model', 'unknown')} ({cpu.get('physical_cores', '?')}C / {cpu.get('logical_threads', '?')}T)")
        print(f"Memory: {mem.get('mem_total_gib', '?')} GiB")
        print(f"CPU kernels: {build.get('cpu_kernel_tier', 'unknown')}")
        print(f"AVX-512 VNNI: {build.get('avx512_vnni', False)}")
        print(f"AVX-512 BF16: {build.get('avx512_bf16', False)}")
        print(f"GPUs detected: {len(gpus)}")
        for gpu in gpus:
            backends = ", ".join(gpu["backends"].keys())
            print(f"  - {gpu['name']} ({gpu['vram_gib']} GiB, {gpu['arch']}, type={gpu['type']}, backends={backends})")
        cuda_archs = build.get("cuda_architectures", [])
        if cuda_archs:
            print(f"CUDA architectures: {', '.join(cuda_archs)}")
        print(f"CMake template: {build.get('cmake_command_template', 'N/A')}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
