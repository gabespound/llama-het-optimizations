#!/usr/bin/env python3
"""Fail-explicit readiness audit for the chosen llama-mixall model/platform matrix."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_ROOT = Path('/home/gabe/models')


def run(*cmd: str) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
        return p.returncode, p.stdout
    except Exception as e:
        return 127, str(e)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--platform', choices=['desktop','cluster'], required=True)
    ap.add_argument('--model-root', type=Path, default=DEFAULT_MODEL_ROOT)
    ap.add_argument('--llama-server', type=Path)
    ap.add_argument('--json', action='store_true')
    args = ap.parse_args()

    manifest = json.loads((ROOT/'config/mixall-model-artifacts.json').read_text())
    platforms = json.loads((ROOT/'config/mixall-platforms.json').read_text())
    supported = platforms[args.platform]['supported_models']
    rows = []
    errors = []
    warnings = []

    # Artifact availability.
    for key in supported:
        cfg = manifest['models'][key]
        src = args.model_root / cfg['source_dir']
        lens = args.model_root / cfg['jlens']['file']
        src_ok = src.is_dir() and any(src.iterdir())
        lens_ok = lens.is_file()
        lens_status = cfg['jlens']['status']
        if not src_ok:
            errors.append(f'{key}: missing source directory {src}')
        if lens_status == 'public_exact' and not lens_ok:
            errors.append(f'{key}: expected public exact JLens missing: {lens}')
        elif lens_status in {'fit_required','external_exact_or_refit'} and not lens_ok:
            warnings.append(f'{key}: JLens fit still required -> {lens}')
        rows.append({'model': key, 'source': str(src), 'source_ok': src_ok,
                     'jlens': str(lens), 'jlens_status': lens_status, 'jlens_present': lens_ok})

    # Converter/quantizer plumbing. The review bundle may omit conversion/, but the live
    # checkout must contain it before calling the artifact pipeline complete.
    converter = ROOT/'convert_hf_to_gguf.py'
    if not converter.is_file():
        warnings.append('convert_hf_to_gguf.py is not present in this review bundle; HF->GGUF conversion support is NOT certified by this audit')
    quant_planner = ROOT/'scripts/generate-mixall-quant-plan.py'
    if not quant_planner.is_file():
        errors.append('missing scripts/generate-mixall-quant-plan.py')

    # Runtime backend identity gate.
    device_output = None
    if args.llama_server:
        rc, out = run(str(args.llama_server), '--list-devices')
        device_output = out
        if rc != 0:
            errors.append(f'--list-devices failed rc={rc}')
        if args.platform == 'desktop':
            import re
            if not re.search(r'CUDA\d+:.*(?:RTX 3080|GeForce RTX 3080)', out, re.I):
                errors.append('desktop runtime missing RTX 3080 CUDA device')
            if not re.search(r'Vulkan\d+:.*(?:RX 9070 XT|Radeon RX 9070 XT)', out, re.I):
                errors.append('desktop runtime missing RX 9070 XT Vulkan device')
        else:
            if '5070 Ti' not in out or 'CUDA' not in out:
                errors.append('cluster runtime missing RTX 5070 Ti CUDA representation')

    result = {'platform': args.platform, 'models': rows, 'warnings': warnings,
              'errors': errors, 'device_output': device_output,
              'ready': not errors}
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for r in rows:
            print(f"{r['model']}: source={'OK' if r['source_ok'] else 'MISSING'} lens={'OK' if r['jlens_present'] else r['jlens_status'].upper()}")
        for w in warnings: print('WARN:', w)
        for e in errors: print('ERROR:', e)
        print('READY' if not errors else 'NOT READY')
    return 0 if not errors else 2

if __name__ == '__main__':
    raise SystemExit(main())
