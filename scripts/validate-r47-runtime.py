#!/usr/bin/env python3
"""Validate R4.7 scheduler topology from GGML_HET_SCHED_CSV.

This validates scheduling structure, not numerical equivalence. Run normal
profiling with GGML_HET_PROFILE_SYNC=0. Use --require-remote after enabling a
non-zero remote reserve and generating the compact Qwen atlas.
"""
import argparse, csv, sys
from collections import defaultdict

ap=argparse.ArgumentParser()
ap.add_argument('csv')
ap.add_argument('--require-remote', action='store_true')
ap.add_argument('--min-good-graphs', type=int, default=8)
a=ap.parse_args()

with open(a.csv, newline='') as f:
    rows=list(csv.DictReader(f))
need={'graph','split','backend','first_op','last_op','async_producer','async_wait_mask','backend_id'}
missing=need-set(rows[0] if rows else [])
if missing:
    raise SystemExit('FAIL missing R4.7 profiler columns: '+','.join(sorted(missing)))

def iv(x):
    return int(x,0) if x else 0

graphs=defaultdict(list)
for r in rows:
    try:
        r['_split']=int(r['split']); r['_bid']=int(r['backend_id'])
        r['_prod']=int(r['async_producer']) != 0; r['_wait']=iv(r['async_wait_mask'])
    except Exception as e:
        raise SystemExit(f'FAIL malformed profiler row: {e}: {r}')
    graphs[int(r['graph'])].append(r)

valid=[]; remote_valid=[]; errors=[]
for gid,rs in sorted(graphs.items()):
    rs.sort(key=lambda r:r['_split'])
    producers=[(i,r) for i,r in enumerate(rs) if r['_prod']]
    if not producers: continue
    unresolved=[]
    for i,p in producers:
        bit=1 << p['_bid']
        joins=[(j,r) for j,r in enumerate(rs[i+1:],i+1) if r['_wait'] & bit]
        if not joins: unresolved.append(p['backend'])
    if unresolved:
        errors.append(f'graph {gid}: async producer(s) never joined: {unresolved}')
        continue
    cpu=[(i,r) for i,r in producers if 'CPU' in r['backend'].upper()]
    gpu=[(i,r) for i,r in producers if 'CPU' not in r['backend'].upper()]
    if cpu:
        valid.append(gid)
    if cpu and gpu:
        ci,cp=cpu[0]
        gi,gp=gpu[0]
        if not ci < gi:
            errors.append(f'graph {gid}: CPU producer does not precede remote accelerator producer')
            continue
        gbit=1 << gp['_bid']; cbit=1 << cp['_bid']
        gjoins=[j for j,r in enumerate(rs) if j>gi and r['_wait'] & gbit]
        cjoins=[j for j,r in enumerate(rs) if j>ci and r['_wait'] & cbit]
        if not gjoins or not cjoins:
            errors.append(f'graph {gid}: missing remote/final join')
            continue
        gj=min(gjoins); cj=min(cjoins)
        # Owner work must have a submitted split between remote submission and
        # the first remote join; otherwise remote was serialized before owner.
        if gj <= gi+1:
            errors.append(f'graph {gid}: remote producer is joined before any independent owner split')
            continue
        if cj < gj:
            errors.append(f'graph {gid}: CPU branch joined before remote/owner combine')
            continue
        remote_valid.append(gid)

if errors:
    print('FAIL topology errors:')
    for e in errors[:20]: print('  '+e)
    sys.exit(2)
if len(valid) < a.min_good_graphs:
    raise SystemExit(f'FAIL only {len(valid)} graphs contain a joined async CPU producer; need {a.min_good_graphs}')
if a.require_remote and len(remote_valid) < a.min_good_graphs:
    raise SystemExit(f'FAIL only {len(remote_valid)} graphs contain validated CPU+remote+owner fanout; need {a.min_good_graphs}')
print(f'PASS R4.7 scheduler topology: joined_cpu_graphs={len(valid)} validated_remote_fanout_graphs={len(remote_valid)} total_graphs={len(graphs)}')
