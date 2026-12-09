#!/usr/bin/env bash
set -euo pipefail
PID="${1:-$(pgrep -n llama-server)}"
[[ -n "$PID" ]] || { echo "no llama-server PID" >&2; exit 2; }

echo "PID=$PID"
echo "=== status ==="
grep -E 'VmRSS|VmHWM|VmSwap' "/proc/$PID/status"
echo "=== io ==="
grep -E '^read_bytes:|^rchar:' "/proc/$PID/io"
echo "=== faults ==="
awk '{print "minflt=" $10, "majflt=" $12}' "/proc/$PID/stat"
echo "=== GGUF RSS ==="
awk '
/^[0-9a-f]+-[0-9a-f]+ / { hit = ($0 ~ /\.gguf/) }
hit && $1=="Rss:" {rss+=$2}
hit && $1=="Referenced:" {ref+=$2}
hit && $1=="Swap:" {sw+=$2}
END {
 printf "GGUF RSS: %.2f GiB\nGGUF referenced: %.2f GiB\nGGUF swap: %.2f GiB\n",
        rss/1048576,ref/1048576,sw/1048576
}' "/proc/$PID/smaps"
