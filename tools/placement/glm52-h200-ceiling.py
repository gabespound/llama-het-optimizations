#!/usr/bin/env python3
"""Transparent GLM-5.2 routed-expert bandwidth ceiling calculator."""
import argparse,json

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--layers',type=int,default=75);ap.add_argument('--top-k',type=int,default=8)
    ap.add_argument('--hidden',type=int,default=6144);ap.add_argument('--expert-intermediate',type=int,default=2048)
    ap.add_argument('--bits',type=float,default=8.0,help='effective weight bits for routed expert matrices')
    ap.add_argument('--hbm-gbps',type=float,default=4800.0);ap.add_argument('--utilization',type=float,default=1.0)
    ns=ap.parse_args(); params_per_expert=3*ns.hidden*ns.expert_intermediate
    bytes_expert=params_per_expert*ns.bits/8; active=bytes_expert*ns.top_k*ns.layers
    ceiling=ns.hbm_gbps*1e9*ns.utilization/active
    print(json.dumps({'params_per_expert':params_per_expert,'bytes_per_expert':bytes_expert,'active_routed_expert_bytes_per_token':active,
                      'hbm_bytes_per_second':ns.hbm_gbps*1e9,'assumed_hbm_utilization':ns.utilization,'routed_expert_only_ceiling_tok_s':ceiling,
                      'warning':'This is only the routed-expert weight-read ceiling; attention, shared experts, router, activations, KV, launch/sync and quant/dequant overhead lower end-to-end speed.'},indent=2))
if __name__=='__main__':main()
