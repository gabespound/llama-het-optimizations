#!/usr/bin/env python3
"""Replay request-correlated MoE traces against static expert residency plans.

Phase-3 rule: this simulator does not modify inference.  It scores proposed
placements using the exact selected-expert sets observed in production plus a
measured node-local H2D topology profile.  For the H200 policy, a cold expert is
modeled as HOST BACKING -> GPU STAGE -> CUDA COMPUTE; CPU expert GEMM is never
considered a production execution option.
"""
from __future__ import annotations

import argparse, gzip, json, math, statistics, sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

SCHEMA=1

@dataclass(frozen=True)
class Event:
    source: str
    step: int
    phase: str
    layer: int
    experts: tuple[int,...]   # unique experts needed in this layer/step
    route_count: int          # selected expert slots including repeats
    tokens: int
    step_latency_us: float | None


def iter_files(inputs:list[str])->Iterable[Path]:
    seen=set()
    for raw in inputs:
        p=Path(raw)
        candidates=[]
        if p.is_dir():
            candidates=list(p.rglob('batch-*.jsonl.gz')) + list(p.rglob('*.jsonl'))
        elif p.is_file(): candidates=[p]
        for f in candidates:
            k=str(f.resolve())
            if k not in seen: seen.add(k); yield f


def read_lines(path:Path)->Iterable[dict[str,Any]]:
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8') as h:
        for line in h:
            line=line.strip()
            if line:
                try:
                    v=json.loads(line)
                    if isinstance(v,dict): yield v
                except json.JSONDecodeError: continue


def load_events(inputs:list[str])->list[Event]:
    out=[]
    for f in iter_files(inputs):
        for step in read_lines(f):
            phase=str(step.get('phase') or 'unknown')
            sid=int(step.get('step') or 0)
            lat=step.get('step_latency_us'); lat=float(lat) if isinstance(lat,(int,float)) else None
            for op in step.get('operators') or []:
                if not isinstance(op,dict) or op.get('semantic_type')!='moe_router': continue
                try: layer=int(op.get('layer'))
                except Exception: continue
                routes=((op.get('moe') or {}).get('routes') or [])
                selected=[]; toks=0
                for r in routes:
                    if not isinstance(r,dict): continue
                    xs=[int(e) for e in (r.get('selected_experts') or []) if isinstance(e,int) and e>=0]
                    selected.extend(xs); toks += 1
                if selected:
                    out.append(Event(str(f),sid,phase,layer,tuple(sorted(set(selected))),len(selected),toks,lat))
    return out


def percentile(xs:list[float],p:float)->float:
    if not xs:return 0.0
    ys=sorted(xs); i=(len(ys)-1)*p; lo=int(math.floor(i)); hi=int(math.ceil(i))
    return ys[lo] if lo==hi else ys[lo]*(hi-i)+ys[hi]*(i-lo)

class CopyModel:
    def __init__(self, topology:dict[str,Any], gpu_index:int=0):
        self.points=[]
        measured=topology.get('measured_host_links') or {}
        for d in measured.get('devices') or []:
            if int(d.get('index',-1))==gpu_index:
                for x in d.get('links') or []:
                    if x.get('bytes') and x.get('h2d_us'):
                        self.points.append((int(x['bytes']),float(x['h2d_us'])))
        self.points.sort()
    def h2d_us(self,n:int)->float:
        if n<=0:return 0.0
        if not self.points:
            raise RuntimeError('topology profile has no measured H2D points; do not score with theoretical PCIe bandwidth')
        pts=self.points
        if n<=pts[0][0]:
            # Small copies are latency dominated; don't extrapolate below measured latency.
            return pts[0][1]
        for (a,ta),(b,tb) in zip(pts,pts[1:]):
            if a<=n<=b:
                x=(n-a)/(b-a); return ta+x*(tb-ta)
        a,ta=pts[-1]
        return ta*(n/a)


def load_json(path:str|None)->dict[str,Any]:
    if not path:return {}
    v=json.loads(Path(path).read_text())
    if not isinstance(v,dict): raise ValueError(f'{path} must contain an object')
    return v


def expert_bytes_for(layer:int, cfg:dict[str,Any], default:int)->int:
    layers=cfg.get('layer_expert_bytes') or {}
    v=layers.get(str(layer),layers.get(layer,default)) if isinstance(layers,dict) else default
    return int(v or default)


def resident_map(plan:dict[str,Any])->dict[int,set[int]]:
    out={}
    layers=plan.get('layers') or plan.get('placements') or {}
    if not isinstance(layers,dict):return out
    for lk,row in layers.items():
        try:l=int(lk)
        except Exception:continue
        if isinstance(row,dict): vals=row.get('resident',row.get('gpu_resident',[]))
        else: vals=row
        if isinstance(vals,list):out[l]={int(x) for x in vals if isinstance(x,int) or str(x).isdigit()}
    return out


def late_penalty(layer:int,min_layer:int,max_layer:int,weight:float)->float:
    if max_layer<=min_layer:return 1.0
    frac=(layer-min_layer)/(max_layer-min_layer)
    return 1.0 + max(0.0,weight)*max(0.0,min(1.0,frac))


def score(events:list[Event], plan:dict[str,Any], copy:CopyModel, sizes:dict[str,Any], default_bytes:int,
          overlap_prefill:float, overlap_decode:float, late_weight:float, cpu_cold_us:float|None)->dict[str,Any]:
    resident=resident_map(plan); layers=[e.layer for e in events]; lmin=min(layers); lmax=max(layers)
    penalties=[]; baseline_cpu=[]; miss_events=0; cold_unique=0; route_total=0; token_total=0; bytes_total=0
    by_phase=defaultdict(lambda:{'events':0,'miss_events':0,'cold_experts':0,'h2d_bytes':0,'penalty_us':0.0})
    by_layer=defaultdict(lambda:{'events':0,'miss_events':0,'cold_experts':0,'h2d_bytes':0,'penalty_us':0.0})
    observed=[]
    for e in events:
        eb=expert_bytes_for(e.layer,sizes,default_bytes)
        cold=[x for x in e.experts if x not in resident.get(e.layer,set())]
        transfer=sum(copy.h2d_us(eb) for _ in cold)
        overlap=overlap_prefill if e.phase=='prefill' else overlap_decode
        critical=max(0.0,transfer*(1.0-max(0.0,min(1.0,overlap))))*late_penalty(e.layer,lmin,lmax,late_weight)
        penalties.append(critical); route_total+=e.route_count; token_total+=e.tokens
        if e.step_latency_us is not None:observed.append(e.step_latency_us)
        if cold: miss_events+=1
        cold_unique+=len(cold); b=len(cold)*eb; bytes_total+=b
        if cpu_cold_us is not None:baseline_cpu.append(len(cold)*cpu_cold_us*late_penalty(e.layer,lmin,lmax,late_weight))
        for agg in (by_phase[e.phase],by_layer[e.layer]):
            agg['events']+=1; agg['miss_events']+=int(bool(cold)); agg['cold_experts']+=len(cold); agg['h2d_bytes']+=b; agg['penalty_us']+=critical
    def finalize(d):
        for v in d.values():v['miss_event_rate']=v['miss_events']/v['events'] if v['events'] else 0.0
    finalize(by_phase);finalize(by_layer)
    result={
      'schema_version':SCHEMA,'events':len(events),'route_slots':route_total,'route_tokens':token_total,
      'cold_unique_expert_events':cold_unique,'miss_events':miss_events,'miss_event_rate':miss_events/len(events),
      'h2d_bytes_total':bytes_total,'h2d_bytes_per_event':bytes_total/len(events),
      'staging_penalty_us':{'mean':statistics.fmean(penalties),'p50':percentile(penalties,.5),'p95':percentile(penalties,.95),'p99':percentile(penalties,.99),'max':max(penalties)},
      'observed_step_latency_us':({'mean':statistics.fmean(observed),'p50':percentile(observed,.5),'p95':percentile(observed,.95),'p99':percentile(observed,.99)} if observed else None),
      'by_phase':dict(by_phase),'by_layer':{str(k):v for k,v in sorted(by_layer.items())},
      'model_semantics':{'cold_miss_execution':'host backing -> measured H2D stage -> GPU CUDA compute','cpu_expert_gemm':False,
                         'prefill_transfer_dedup':'one transfer per unique cold expert per traced layer-step'},
    }
    if baseline_cpu:
        result['counterfactual_cpu_cold_penalty_us']={'mean':statistics.fmean(baseline_cpu),'p95':percentile(baseline_cpu,.95)}
        result['estimated_penalty_reduction_vs_cpu_us_mean']=statistics.fmean(baseline_cpu)-statistics.fmean(penalties)
    return result


def optimize(events:list[Event], copy:CopyModel, sizes:dict[str,Any], default_bytes:int, budget:int, reserved:int, late_weight:float)->dict[str,Any]:
    """Greedy seed using exact trace occurrence value, then emits a replayable plan.

    A resident expert saves the measured H2D miss cost each layer-step in which it
    appears.  Co-activation remains represented because frequency is counted by
    unique layer-step occurrence, not raw router slots.  The generated plan must
    still be passed through `score`; it is a seed, not a claim of global optimality.
    """
    layers=[e.layer for e in events]; lmin=min(layers); lmax=max(layers)
    occ=Counter()
    for e in events:
        for expert in e.experts:occ[(e.layer,expert)]+=1
    candidates=[]
    for (layer,expert),n in occ.items():
        b=expert_bytes_for(layer,sizes,default_bytes)
        saved=n*copy.h2d_us(b)*late_penalty(layer,lmin,lmax,late_weight)
        candidates.append((saved/max(1,b),saved,b,layer,expert,n))
    candidates.sort(reverse=True)
    available=max(0,budget-reserved); used=0; per=defaultdict(list); picked=[]
    for density,saved,b,layer,expert,n in candidates:
        if used+b>available:continue
        used+=b; per[layer].append(expert); picked.append({'layer':layer,'expert':expert,'bytes':b,'trace_occurrences':n,'estimated_saved_h2d_us':saved,'value_per_byte':density})
    return {'schema_version':SCHEMA,'policy':'joint-static-h200-gpu-resident','hbm_budget_bytes':budget,'reserved_nonexpert_bytes':reserved,'expert_resident_bytes':used,
            'layers':{str(l):{'resident':sorted(xs)} for l,xs in sorted(per.items())},
            'optimizer':{'method':'trace-occurrence measured-H2D greedy seed','late_layer_weight':late_weight,'candidate_count':len(candidates),'picked_count':len(picked)},
            'picked':picked}


def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument('traces',nargs='+',help='perf sample/root directories or semantic jsonl(.gz) files')
    ap.add_argument('--topology',required=True)
    ap.add_argument('--gpu-index',type=int,default=0)
    ap.add_argument('--sizes',help='JSON with default_expert_bytes/layer_expert_bytes')
    ap.add_argument('--expert-bytes',type=int,default=0,help='default bytes for one complete expert (gate+up+down)')
    ap.add_argument('--plan')
    ap.add_argument('--output',required=True)
    ap.add_argument('--prefill-dma-overlap',type=float,default=0.0)
    ap.add_argument('--decode-dma-overlap',type=float,default=0.0)
    ap.add_argument('--late-layer-weight',type=float,default=0.5)
    ap.add_argument('--cpu-cold-us-per-expert',type=float,help='optional measured current CPU-cold cost for counterfactual comparison')
    ap.add_argument('--optimize-hbm-bytes',type=int,help='emit a greedy resident seed under this total HBM budget')
    ap.add_argument('--reserved-hbm-bytes',type=int,default=0,help='attention/KV/shared/dense/workspace reservation')
    ns=ap.parse_args()
    events=load_events(ns.traces)
    if not events:raise SystemExit('no MoE route events found; ensure perf category "moe" and request-correlated llama tracing are enabled')
    topology=load_json(ns.topology); copy=CopyModel(topology,ns.gpu_index); sizes=load_json(ns.sizes)
    default=ns.expert_bytes or int(sizes.get('default_expert_bytes') or 0)
    if default<=0:raise SystemExit('expert size required via --expert-bytes or sizes JSON default_expert_bytes')
    if ns.optimize_hbm_bytes:
        plan=optimize(events,copy,sizes,default,ns.optimize_hbm_bytes,ns.reserved_hbm_bytes,ns.late_layer_weight)
        scored=score(events,plan,copy,sizes,default,ns.prefill_dma_overlap,ns.decode_dma_overlap,ns.late_layer_weight,ns.cpu_cold_us_per_expert)
        payload={'mode':'optimize','plan':plan,'score':scored}
    else:
        plan=load_json(ns.plan)
        payload={'mode':'score','plan':plan,'score':score(events,plan,copy,sizes,default,ns.prefill_dma_overlap,ns.decode_dma_overlap,ns.late_layer_weight,ns.cpu_cold_us_per_expert)}
    out=Path(ns.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n');print(out)
    return 0
if __name__=='__main__':raise SystemExit(main())
