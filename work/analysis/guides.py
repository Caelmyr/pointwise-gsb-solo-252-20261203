import sys, json
sys.path.insert(0, '/opt/pointwise-env/site-packages')
sys.path.insert(0, '/workspace')
import numpy as np
from rangephase.native import parse_capture
from rangephase.detector import calibrate
from rangephase.ranging import extract
from rangephase.instrument import ray_components

INPUT='/workspace/data/shutter-transit-inputs'
GUIDE={'fixed_stop':[15,18,29,30],'moving_face':[46,18,60,30]}

def load(name):
    with open(f'{INPUT}/{name}.zip','rb') as fh:
        return parse_capture(fh.read())

opts={'phase_correction':'off','near_m':0.2,'far_m':10.0,'minimum_frequencies':2}
for name in ('guide-21','guide-22','guide-23','guide-61','guide-62','guide-63'):
    cap=load(name); det=calibrate(cap,opts)
    res=extract(cap,det,opts)
    x,y,factor=ray_components(cap)
    print('====',name)
    out={}
    for wn,box in GUIDE.items():
        sl=slice(box[1],box[3]),slice(box[0],box[2])
        d=res.distance[sl]; f=res.flags[sl]; sd=res.sd[sl]; rr=res.residual[sl]
        z=(d/factor[sl])  # axial along top camera axis
        ok=f==0
        if ok.sum()==0:
            print(f" {wn:11s}: NO VALID PIXELS (0/{ok.size}); flags seen={np.unique(f).tolist()}")
            out[wn]=None
        else:
            print(f" {wn:11s}: n={ok.sum()}/{ok.size} slant med={np.median(d[ok]):.4f} axial(z) med={np.median(z[ok]):.4f} "
                  f"z range=[{z[ok].min():.4f},{z[ok].max():.4f}] sdmed={np.median(sd[ok]):.5f} resmed={np.median(rr[ok]):.3f}")
            out[wn]=(z,d,sd,ok,sl)
    if out['fixed_stop'] is not None and out['moving_face'] is not None:
        zs=out['fixed_stop'][0]; zm=out['moving_face'][0]
        # signed axial separation: moving guide face minus fixed stop
        # window-level robust medians, plus paired pixel differences on common rows
        clearance=float(np.median(zm)-np.median(zs))
        zsl=out['fixed_stop'][4]; msl=out['moving_face'][4]
        zfull=res.distance/factor
        pair=zfull[msl]-zfull[zsl]  # same rows, col windows differ; compare per-row medians
        rows_m=np.median(zfull[msl],axis=1); rows_s=np.median(zfull[zsl],axis=1)
        rowdiff=rows_m-rows_s
        print(f"  -> clearance moving-fixed: median-diff={clearance:.4f} m  per-row-diff median={np.median(rowdiff):.4f} "
              f"spread={rowdiff.std(ddof=1):.4f} admissible=[0.07,0.15] {'WITHIN' if 0.07<=np.median(rowdiff)<=0.15 else 'OUT'}")
