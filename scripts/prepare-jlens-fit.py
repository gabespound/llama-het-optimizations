#!/usr/bin/env python3
"""Resolve exact JLens fit jobs without pretending llama.cpp itself fits the lens."""
from __future__ import annotations
import argparse, json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--model-root', type=Path, default=Path('/home/gabe/models'))
    ap.add_argument('--out-job', type=Path)
    args=ap.parse_args()
    cfg=json.loads((ROOT/'config/jlens-fit-jobs.json').read_text())
    job=cfg['jobs'].get(args.model)
    if not job:
        raise SystemExit(f"unknown model {args.model}; choose from {', '.join(cfg['jobs'])}")
    source=args.model_root/job['source']
    lens=args.model_root/job['lens']
    out={
      'model':args.model,
      'status':job['status'],
      'source':str(source),
      'source_exists':source.is_dir(),
      'lens':str(lens),
      'lens_exists':lens.is_file(),
      'reference_checkpoint_rule':cfg['fitting_policy']['reference_checkpoint'],
      'calibration_sequences':cfg['fitting_policy']['calibration_sequences'],
      'calibration_tokens':cfg['fitting_policy']['calibration_tokens'],
      'fit_host_preference':cfg['fitting_policy']['fit_host_preference'],
      'fit_artifact_portable':bool(cfg['fitting_policy'].get('fit_artifact_portable', True)),
      'quant_use':cfg['fitting_policy']['quant_use'],
    }
    if job.get('output_scores'):
        out['output_scores']=str(args.model_root/job['output_scores'])
    if args.out_job:
        args.out_job.parent.mkdir(parents=True, exist_ok=True)
        args.out_job.write_text(json.dumps(out,indent=2)+'\n')
        print(args.out_job)
    else:
        print(json.dumps(out,indent=2))
    if not source.is_dir():
        return 2
    if job['status']=='public_exact' and not lens.is_file():
        return 3
    return 0

if __name__=='__main__':
    raise SystemExit(main())
