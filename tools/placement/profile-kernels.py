#!/usr/bin/env python3
"""Run repeatable llama-bench profiles and preserve exact build/backend evidence.

This is intentionally deployment-level rather than a synthetic FLOP table: the
placement simulator needs the performance of the *actual custom binary, model,
quant, backend and environment*.  Deep captures can optionally be wrapped in
nsys/ncu externally; this tool records raw stdout/stderr so kernel-path reject
messages remain auditable.
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, shutil, socket, subprocess, time
from pathlib import Path
from typing import Any

SCHEMA=1

def sha256(path: Path) -> str | None:
    try:
        h=hashlib.sha256()
        with path.open('rb') as f:
            for b in iter(lambda:f.read(1<<20),b''): h.update(b)
        return h.hexdigest()
    except OSError: return None

def run(cmd:list[str], env:dict[str,str], timeout:int)->dict[str,Any]:
    t0=time.perf_counter()
    try:
        p=subprocess.run(cmd,capture_output=True,text=True,env=env,timeout=timeout,check=False)
        return {"returncode":p.returncode,"elapsed_s":time.perf_counter()-t0,"stdout":p.stdout,"stderr":p.stderr}
    except subprocess.TimeoutExpired as e:
        return {"returncode":124,"elapsed_s":time.perf_counter()-t0,"stdout":e.stdout or "","stderr":e.stderr or "","timeout":True}

def parse_json(text:str)->Any:
    try:return json.loads(text)
    except Exception:return None

def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument('--bench',required=True,help='authoritative custom llama-bench')
    ap.add_argument('--model',required=True)
    ap.add_argument('-o','--output',required=True)
    ap.add_argument('--ngl',default='all')
    ap.add_argument('--prompt',default='0,128,512,2048,8192')
    ap.add_argument('--generation',default='1,16,128')
    ap.add_argument('--repetitions',type=int,default=5)
    ap.add_argument('--timeout',type=int,default=1800)
    ap.add_argument('--env',action='append',default=[],metavar='KEY=VALUE')
    ap.add_argument('--label',default='native')
    ns=ap.parse_args()
    bench=Path(ns.bench).resolve(); model=Path(ns.model).resolve()
    if not (bench.is_file() and os.access(bench,os.X_OK)): raise SystemExit(f'bench not executable: {bench}')
    if not model.is_file(): raise SystemExit(f'model missing: {model}')
    env=os.environ.copy(); env_over={}
    for item in ns.env:
        if '=' not in item: raise SystemExit(f'bad --env {item!r}')
        k,v=item.split('=',1); env[k]=v; env_over[k]=v
    # One prompt-only and one generation-only matrix avoids ambiguous mixed timings.
    tests=[]
    for phase, pvals, nvals in [('prefill',ns.prompt,'0'),('decode','0',ns.generation)]:
        cmd=[str(bench),'-m',str(model),'-ngl',ns.ngl,'-p',pvals,'-n',nvals,'-r',str(ns.repetitions),'-o','json']
        result=run(cmd,env,ns.timeout)
        parsed=parse_json(result.get('stdout',''))
        tests.append({"phase":phase,"command":cmd,"result":{**result,"parsed":parsed}})
    version=run([str(bench),'--version'],env,30)
    payload={
      "schema_version":SCHEMA,"captured_at_unix":time.time(),"hostname":socket.gethostname(),
      "label":ns.label,"binary":{"path":str(bench),"sha256":sha256(bench),"version":version},
      "model":{"path":str(model),"sha256":sha256(model),"bytes":model.stat().st_size},
      "environment_overrides":env_over,"platform":{"kernel":platform.release(),"machine":platform.machine()},
      "tests":tests,
      "interpretation":{
        "decode":"Use generation rows for end-to-end decode cost; do not infer tiny grouped-MoE kernel latency from prefill rows.",
        "prefill":"Use prompt rows for grouped/contiguous expert execution and DMA amortization.",
        "deepgemm":"Current contiguous grouped DeepGEMM path is a prefill candidate. Tiny decode remains gated until masked-grouped ABI is implemented.",
      }
    }
    out=Path(ns.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n'); print(out)
    return 0 if all(t['result']['returncode']==0 for t in tests) else 1
if __name__=='__main__': raise SystemExit(main())
