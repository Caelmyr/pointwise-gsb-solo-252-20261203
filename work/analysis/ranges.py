import sys, json
sys.path.insert(0, '/opt/pointwise-env/site-packages')
sys.path.insert(0, '/workspace')
import numpy as np
from rangephase.native import parse_capture
from rangephase.detector import calibrate
from rangephase.ranging import extract
from rangephase.instrument import ray_components

INPUT='/workspace/data/shutter-transit-inputs'
WINDOWS={'ap1':[22,27,31,36],'ap2':[46,27,55,36],'near':[22,8,31,17],'far':[46,8,55,17]}
GUIDE={'fixed_stop':[15,18,29,30],'moving_face':[46,18,60,30]}

def load(name):
    with open(f'{INPUT}/{name}.zip','rb') as fh:
        return parse_capture(fh.read())

def region(cap,res,box):
    sl=slice(box[1],box[3]),slice(box[0],box[2])
    d=res.distance[sl]; f=res.flags[sl]; sd=res.sd[sl]; resd=res.residual[sl]
    ok=f==0
    return d[ok],sd[ok],resd[ok],int(ok.size),int(ok.sum())

opts={'phase_correction':'off','near_m':0.5,'far_m':10.0,'minimum_frequencies':2}
for name in ('pulse-21','pulse-61'):
    cap=load(name); det=calibrate(cap,opts)
    res=extract(cap,det,opts)
    print('====',name)
    for wn,box in WINDOWS.items():
        d,sd,r,n,ok=region(cap,res,box)
        if ok:
            print(f" {wn:14s} n={ok}/{n} range med={np.median(d):.4f} mean={d.mean():.4f} min={d.min():.4f} max={d.max():.4f} sdmed={np.median(sd):.5f} resmed={np.median(r):.3f}")
        else:
            print(f" {wn:14s} n=0/{n} NO VALID PIXELS flags={np.unique(res.flags[slice(box[1],box[3]),slice(box[0],box[2])])}")
