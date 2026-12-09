#!/usr/bin/env python3
"""Run only dense-affinity calibration jobs that do not have measured winners yet.

Matrix format is documented in config/dense-affinity-matrix.example.json. Jobs may
represent different GPU subsets on the same physical machine by supplying a
profile whose extra_args contains --device <backend device names> in desired order.
"""
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--matrix', required=True)
    ap.add_argument('--llama', required=True)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    matrix_path = Path(args.matrix).resolve()
    matrix = json.load(open(matrix_path))
    failures = []
    for job in matrix.get('jobs', []):
        if not job.get('enabled', True):
            continue
        model = Path(job['model']).expanduser()
        profile = Path(job['profile']).expanduser()
        if not model.is_absolute():
            model = (matrix_path.parent / model).resolve()
        if not profile.is_absolute():
            # Repo-relative paths are the common matrix form; fall back to matrix-relative.
            repo_rel = (ROOT / profile).resolve()
            profile = repo_rel if repo_rel.exists() else (matrix_path.parent / profile).resolve()
        if not model.exists():
            print(f"SKIP {job.get('name', model.name)}: model missing: {model}")
            continue
        if not profile.exists():
            print(f"SKIP {job.get('name', model.name)}: profile missing: {profile}")
            continue
        cmd = [sys.executable, str(ROOT/'scripts/bench-dense-affinity.py'),
               '--model', str(model), '--llama', args.llama, '--profile', str(profile)]
        if job.get('layers'): cmd += ['--layers', str(job['layers'])]
        if job.get('prompt_file'):
            prompt_file = Path(job['prompt_file']).expanduser()
            if not prompt_file.is_absolute():
                repo_rel = (ROOT / prompt_file).resolve()
                prompt_file = repo_rel if repo_rel.exists() else (matrix_path.parent / prompt_file).resolve()
            cmd += ['--prompt-file', str(prompt_file)]
        if job.get('n_predict'): cmd += ['--n-predict', str(job['n_predict'])]
        if job.get('measure_reps'): cmd += ['--measure-reps', str(job['measure_reps'])]
        if args.quick: cmd += ['--quick']
        if args.force: cmd += ['--force']
        if args.dry_run: cmd += ['--dry-run']
        print(f"\n=== {job.get('name', model.name)} ===")
        print(' '.join(cmd))
        rc = subprocess.call(cmd)
        if rc:
            failures.append((job.get('name', model.name), rc))
    if failures:
        print('\nFailures:', file=sys.stderr)
        for name, rc in failures: print(f'  {name}: exit {rc}', file=sys.stderr)
        return 1
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
