#!/usr/bin/env python3
"""Capture the *measured* node-local topology used by the placement simulator.

The output deliberately distinguishes physical devices, execution backends and
links.  It never invents links to hardware on another node.  If nvcc/hipcc is
available, a tiny pinned-memory benchmark measures H2D/D2H latency/bandwidth for
each visible GPU.  Static sysfs/PCIe data is retained even when runtime probing
is unavailable.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

SCHEMA = 1
DEFAULT_SIZES = [4096, 65536, 1048576, 16777216, 67108864]


def run(cmd: list[str], timeout: float = 10.0) -> tuple[int, str, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return p.returncode, p.stdout, p.stderr
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, "", str(exc)


def read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def sysfs_pcie(bdf: str) -> dict[str, Any]:
    bdf = bdf.lower()
    if bdf.count(":") == 1:
        bdf = "0000:" + bdf
    root = Path("/sys/bus/pci/devices") / bdf
    out: dict[str, Any] = {"bdf": bdf}
    for key, fn in {
        "current_link_speed": "current_link_speed",
        "current_link_width": "current_link_width",
        "max_link_speed": "max_link_speed",
        "max_link_width": "max_link_width",
        "numa_node": "numa_node",
        "vendor_id": "vendor",
        "device_id": "device",
    }.items():
        v = read(root / fn)
        if v is not None:
            try:
                out[key] = int(v) if key in {"current_link_width", "max_link_width", "numa_node"} else v
            except ValueError:
                out[key] = v
    return out


def nvidia_devices() -> list[dict[str, Any]]:
    rc, out, _ = run([
        "nvidia-smi",
        "--query-gpu=index,uuid,pci.bus_id,name,memory.total,driver_version,compute_cap",
        "--format=csv,noheader,nounits",
    ])
    if rc:
        return []
    devices = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 7:
            continue
        idx, uuid, bdf, name, mem_mb, driver, cc = parts[:7]
        devices.append({
            "id": f"nvidia:{idx}", "vendor": "nvidia", "index": int(idx), "uuid": uuid,
            "name": name, "memory_bytes": int(float(mem_mb) * 1024 * 1024),
            "driver": driver, "compute_capability": cc, "pci": sysfs_pcie(bdf),
        })
    return devices


def amd_devices() -> list[dict[str, Any]]:
    # DRM/sysfs is more stable than parsing rocminfo and also works for Vulkan-only nodes.
    devices = []
    for card in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
        dev = card / "device"
        vendor = read(dev / "vendor")
        if vendor != "0x1002":
            continue
        try:
            bdf = dev.resolve().name
        except OSError:
            bdf = ""
        name = read(dev / "product_name") or read(dev / "uevent") or card.name
        mem = read(dev / "mem_info_vram_total")
        devices.append({
            "id": f"amd:{card.name[4:]}", "vendor": "amd", "index": int(card.name[4:]),
            "name": str(name).splitlines()[0],
            "memory_bytes": int(mem) if mem and mem.isdigit() else None,
            "pci": sysfs_pcie(bdf) if bdf else {},
        })
    return devices


BENCH_SRC = r'''
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#ifdef USE_HIP
#include <hip/hip_runtime.h>
#define RT(x) do { auto e=(x); if(e!=hipSuccess){fprintf(stderr,"hip error %s\n",hipGetErrorString(e)); return 2;} } while(0)
#define DeviceCount hipGetDeviceCount
#define SetDevice hipSetDevice
#define HostAlloc(p,n) hipHostMalloc((p),(n))
#define HostFree hipHostFree
#define DevAlloc(p,n) hipMalloc((p),(n))
#define DevFree hipFree
#define MemcpyAsync hipMemcpyAsync
#define H2D hipMemcpyHostToDevice
#define D2H hipMemcpyDeviceToHost
#define Event hipEvent_t
#define EventCreate hipEventCreate
#define EventRecord hipEventRecord
#define EventSync hipEventSynchronize
#define EventElapsed hipEventElapsedTime
#define EventDestroy hipEventDestroy
#define Stream hipStream_t
#define StreamCreate hipStreamCreate
#define StreamDestroy hipStreamDestroy
#else
#include <cuda_runtime.h>
#define RT(x) do { auto e=(x); if(e!=cudaSuccess){fprintf(stderr,"cuda error %s\n",cudaGetErrorString(e)); return 2;} } while(0)
#define DeviceCount cudaGetDeviceCount
#define SetDevice cudaSetDevice
#define HostAlloc(p,n) cudaHostAlloc((p),(n),cudaHostAllocDefault)
#define HostFree cudaFreeHost
#define DevAlloc(p,n) cudaMalloc((p),(n))
#define DevFree cudaFree
#define MemcpyAsync cudaMemcpyAsync
#define H2D cudaMemcpyHostToDevice
#define D2H cudaMemcpyDeviceToHost
#define Event cudaEvent_t
#define EventCreate cudaEventCreate
#define EventRecord cudaEventRecord
#define EventSync cudaEventSynchronize
#define EventElapsed cudaEventElapsedTime
#define EventDestroy cudaEventDestroy
#define Stream cudaStream_t
#define StreamCreate cudaStreamCreate
#define StreamDestroy cudaStreamDestroy
#endif
static double one(int dev, size_t n, bool h2d, int iters) {
    RT(SetDevice(dev)); char *h=nullptr,*d=nullptr; RT(HostAlloc((void**)&h,n)); RT(DevAlloc((void**)&d,n));
    Stream s; RT(StreamCreate(&s)); Event a,b; RT(EventCreate(&a)); RT(EventCreate(&b));
    RT(MemcpyAsync(d,h,n,H2D,s)); RT(EventRecord(b,s)); RT(EventSync(b));
    RT(EventRecord(a,s));
    for(int i=0;i<iters;i++) RT(MemcpyAsync(h2d?d:h,h2d?h:d,n,h2d?H2D:D2H,s));
    RT(EventRecord(b,s)); RT(EventSync(b)); float ms=0; RT(EventElapsed(&ms,a,b));
    EventDestroy(a); EventDestroy(b); StreamDestroy(s); DevFree(d); HostFree(h); return (double)ms*1000.0/iters;
}
int main(int argc,char**argv){ int ndev=0; RT(DeviceCount(&ndev)); std::vector<size_t> sizes; for(int i=1;i<argc;i++) sizes.push_back(strtoull(argv[i],nullptr,10));
  printf("{\"devices\":["); for(int d=0;d<ndev;d++){ if(d)printf(","); printf("{\"index\":%d,\"links\":[",d);
    for(size_t j=0;j<sizes.size();j++){ if(j)printf(","); size_t n=sizes[j]; int it=n<1048576?200:20; double a=one(d,n,true,it),b=one(d,n,false,it);
      printf("{\"bytes\":%zu,\"h2d_us\":%.6f,\"d2h_us\":%.6f,\"h2d_GBps\":%.6f,\"d2h_GBps\":%.6f}",n,a,b,(double)n/a/1000.0,(double)n/b/1000.0); }
    printf("]}"); } printf("]}\n"); return 0; }
'''


def measured_links(sizes: list[int]) -> tuple[str | None, dict[str, Any] | None, str | None]:
    compiler = shutil.which("nvcc")
    kind = "cuda"
    flags: list[str] = []
    if not compiler:
        compiler = shutil.which("hipcc")
        kind = "hip"
        flags = ["-DUSE_HIP"]
    if not compiler:
        return None, None, "nvcc/hipcc unavailable"
    with tempfile.TemporaryDirectory(prefix="llama-topology-") as td:
        src = Path(td) / "links.cu"
        exe = Path(td) / "links"
        src.write_text(BENCH_SRC)
        rc, _, err = run([compiler, "-O3", *flags, str(src), "-o", str(exe)], timeout=60)
        if rc:
            return kind, None, f"compile failed: {err[-2000:]}"
        rc, out, err = run([str(exe), *map(str, sizes)], timeout=120)
        if rc:
            return kind, None, f"benchmark failed: {err[-2000:]}"
        try:
            return kind, json.loads(out), None
        except json.JSONDecodeError as exc:
            return kind, None, f"invalid benchmark JSON: {exc}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--sizes", default=",".join(map(str, DEFAULT_SIZES)), help="copy sizes in bytes")
    ap.add_argument("--no-transfer-bench", action="store_true")
    ns = ap.parse_args()
    sizes = sorted({int(x) for x in ns.sizes.split(",") if int(x) > 0})
    rc, lscpu_out, _ = run(["lscpu", "-J"])
    lscpu = None
    if rc == 0:
        try: lscpu = json.loads(lscpu_out)
        except json.JSONDecodeError: pass
    devices = nvidia_devices() + amd_devices()
    runtime, links, error = (None, None, None)
    if not ns.no_transfer_bench:
        runtime, links, error = measured_links(sizes)
    payload = {
        "schema_version": SCHEMA,
        "captured_at_unix": time.time(),
        "hostname": socket.gethostname(),
        "kernel": platform.release(),
        "machine": platform.machine(),
        "cpu": {"lscpu": lscpu, "count": os.cpu_count()},
        "devices": devices,
        "transfer_runtime": runtime,
        "measured_host_links": links,
        "measurement_error": error,
        "notes": [
            "All devices and links are node-local.",
            "Measured link values use pinned host memory and include fixed DMA latency.",
            "Placement replay should interpolate measured copy times, not use theoretical PCIe bandwidth.",
        ],
    }
    path = Path(ns.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(path)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
