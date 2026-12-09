#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
BUILD=${BUILD:-$ROOT/build-desktop-3080-9070xt-dl}
BIN=${BIN:-$BUILD/bin/test-backend-ops}
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=${OUT:-$HOME/q38-debug/q38-kernel-atlas-$STAMP}
INCLUDE_CPU=${Q38_INCLUDE_CPU:-1}
mkdir -p "$OUT"

test -x "$BIN" || { echo "ERROR: $BIN not executable; run scripts/build-desktop-3080-9070xt-dl.sh first" >&2; exit 1; }

run_perf() {
    local name=$1; shift
    echo "===== PERF $name =====" >&2
    GGML_TEST_Q38_EXPERT_CALIB_ONLY=1 \
        "$BIN" perf -o MUL_MAT_ID --output csv "$@" \
        >"$OUT/$name.csv" 2>"$OUT/$name.stderr"
}

# Without -b, test-backend-ops intentionally skips CPU and benchmarks every
# loaded accelerator sequentially. This is safe even though ROCm0 and Vulkan0
# expose the same physical 9070 XT because their backend objects are destroyed
# between runs and no model weights are shared between them.
run_perf accelerators

# R4.7 remote banks are compact, so measure m=1 separately across the exact
# physical matrix-count buckets used by the remote planner. Accelerators only:
# CPU-fast uses the canonical 512-expert calibration above.
echo "===== PERF r47-remote-accelerators =====" >&2
GGML_TEST_Q38_R47_REMOTE_CALIB_ONLY=1 \
    "$BIN" perf -o MUL_MAT_ID --output csv \
    >"$OUT/r47-remote-accelerators.csv" 2>"$OUT/r47-remote-accelerators.stderr"

if [[ "$INCLUDE_CPU" != 0 ]]; then
    # Upstream device name is CPU. If a downstream build names it differently,
    # keep accelerator data usable and report the CPU probe failure separately.
    if ! run_perf cpu -b CPU; then
        echo "WARNING: CPU benchmark filter 'CPU' did not match; accelerator atlas is still valid." >&2
        : >"$OUT/cpu.csv"
    fi
fi

python3 - "$OUT" <<'PY'
import csv, pathlib, re, sys
out = pathlib.Path(sys.argv[1])
raws = [out/'accelerators.csv', out/'cpu.csv', out/'r47-remote-accelerators.csv']
rows=[]

def parse_params(s):
    d={}
    for part in s.split(','):
        if '=' in part:
            k,v=part.split('=',1)
            d[k.strip()]=v.strip()
    return d

for path in raws:
    if not path.exists() or path.stat().st_size == 0:
        continue
    with path.open(newline='', errors='replace') as f:
        for r in csv.DictReader(f):
            if r.get('op_name') != 'MUL_MAT_ID' or r.get('test_mode') != 'perf':
                continue
            if r.get('supported') not in ('1','true','True'):
                continue
            try: us=float(r['time_us'])
            except Exception: continue
            if not (us > 0): continue
            p=parse_params(r.get('op_params',''))
            try:
                typ=p['type_a'].lower()
                out_width=int(p['m'])
                tokens=int(p['n'])
                inner=int(p['k'])
            except Exception:
                continue
            phase='decode' if tokens <= 4 else 'prefill'
            try: n_mats=int(p.get('n_mats','0'))
            except Exception: n_mats=0
            op = f'moe_expert_g{n_mats}' if path.name.startswith('r47-remote-') and n_mats > 0 else 'moe_expert'
            reg=(r.get('backend_reg_name') or '').strip()
            backend=(r.get('backend_name') or '').strip()
            desc=(r.get('device_description') or '').strip()
            device=':'.join(x for x in (reg,backend,desc) if x).replace(',',';')
            kernel=(reg or backend or 'backend').replace(',',';') + '-mul_mat_id'
            rows.append([device,phase,op,typ,tokens,out_width,inner,f'{us:.6f}','0',kernel])

atlas=out/'q38-kernel-atlas.csv'
with atlas.open('w', newline='') as f:
    w=csv.writer(f, lineterminator='\n')
    w.writerow(['device','phase','op','type','m','n','k','kernel_us','transfer_us','kernel'])
    w.writerows(rows)

# Compact human-readable winner table. Keep down and gate/up shapes distinct.
from collections import defaultdict
best=defaultdict(lambda: None)
for row in rows:
    device,phase,op,typ,m,n,k,us,*_=row
    key=(device,phase,int(m),int(n),int(k))
    val=(float(us),typ)
    if best[key] is None or val[0] < best[key][0]: best[key]=val
summary=out/'winners.txt'
with summary.open('w') as f:
    for key,val in sorted(best.items(), key=lambda x:(x[0][0],x[0][1],x[0][4],x[0][3],x[0][2])):
        device,phase,m,n,k=key
        f.write(f'{device}\t{phase}\ttokens={m}\tout={n}\tin={k}\tbest={val[1]}\t{val[0]:.3f} us\n')
# Decode-m=1 table used by the R4.7 execution-representation and remote
# planners. Keep every measured candidate, not just the winner, because the
# runtime trades latency against bytes and exact-zero/quality compatibility.
decode = out/'decode-m1.tsv'
with decode.open('w') as f:
    f.write('device\tshape\ttype\tus\n')
    for row in sorted(rows, key=lambda r:(r[0], int(r[4]), int(r[5]), int(r[6]), float(r[7]))):
        device,phase,op,typ,m,n,k,us,*_=row
        if phase != 'decode' or int(m) != 1:
            continue
        shape = 'gate_up' if (int(n), int(k)) == (640,2560) else ('down' if (int(n),int(k)) == (2560,640) else 'other')
        f.write(f'{device}\t{shape}\t{typ}\t{float(us):.6f}\n')

# Fail-closed readiness summary: R4.7 remote auto-placement requires an m=1
# measurement for all three projections on the candidate accelerator. Gate and
# up share geometry, so gate_up + down are sufficient.
ready = out/'r47-readiness.txt'
bydev=defaultdict(set)
for row in rows:
    device,phase,op,typ,m,n,k,us,*_=row
    if phase != 'decode' or int(m) != 1:
        continue
    nk=(int(n),int(k))
    if op.startswith('moe_expert_g'):
        if nk == (640,2560): bydev[device].add('compact_gate_up')
        if nk == (2560,640): bydev[device].add('compact_down')
    else:
        if nk == (640,2560): bydev[device].add('gate_up')
        if nk == (2560,640): bydev[device].add('down')
with ready.open('w') as f:
    for device in sorted(bydev):
        have=bydev[device]
        ok={'compact_gate_up','compact_down'} <= have
        f.write(f'{device}\tremote_auto={"READY" if ok else "NOT_READY"}\tshapes={",".join(sorted(have))}\n')

print(atlas)
print(summary)
print(decode)
print(ready)
print(f'rows={len(rows)}')
PY

echo
echo "===== repeat/sentinel correctness ====="
# Run only the exact compact Qwen3.8 shapes. Accelerators first; CPU separately.
GGML_TEST_Q38_REPEAT_ONLY=1 "$BIN" test -o MUL_MAT_ID --output console \
    2>&1 | tee "$OUT/repeat-accelerators.log"
if [[ "$INCLUDE_CPU" != 0 ]]; then
    GGML_TEST_Q38_REPEAT_ONLY=1 "$BIN" test -o MUL_MAT_ID -b CPU --output console \
        2>&1 | tee "$OUT/repeat-cpu.log" || true
fi

echo
echo "Atlas: $OUT/q38-kernel-atlas.csv"
echo "Winners: $OUT/winners.txt"
echo "Decode m=1: $OUT/decode-m1.tsv"
echo "R4.7 readiness: $OUT/r47-readiness.txt"
echo "Use: export LLAMA_GEN1_KERNEL_ATLAS=$OUT/q38-kernel-atlas.csv"
