import sys, json
sys.path.insert(0, '/opt/pointwise-env/site-packages')
sys.path.insert(0, '/workspace')
import numpy as np
from rangephase.native import parse_capture
from rangephase.detector import calibrate, observe

INPUT='/workspace/data/shutter-transit-inputs'
WINDOWS={'ap1':[22,27,31,36],'ap2':[46,27,55,36],
         'near':[22,8,31,17],'far':[46,8,55,17]}

def load(name):
    with open(f'{INPUT}/{name}.zip','rb') as fh:
        return parse_capture(fh.read())

def vals(cap, det, idx, box):
    sig = observe(cap, det, idx)
    sl = slice(box[1],box[3]), slice(box[0],box[2])
    v = sig.value[sl]; m = sig.valid[sl]
    return v[m], sig.variance[sl][m]

def agg(x):
    # pixel-mean level; SE over pixels
    return float(x.mean()), float(x.std(ddof=1)/np.sqrt(len(x)))

for name in ('scene-11','scene-12'):
    cap=load(name); det=calibrate(cap,{})
    print('====',name)
    long_idx = [i for i,g in enumerate(cap.gates['camera']) if g.duration_s>0.002]
    for i in long_idx:
        g=cap.gates['camera'][i]
        near_m,near_se=agg(vals(cap,det,i,WINDOWS['near'])[0])
        far_m,far_se=agg(vals(cap,det,i,WINDOWS['far'])[0])
        contrast=abs(near_m-far_m)
        print(f" gate ctr={g.counter} f={g.frequency_hz//1000}k ph={g.phase_degrees:.3f} "
              f"[{g.start_s*1000:.2f},{g.stop_s*1000:.2f}]ms near={near_m:.2f} far={far_m:.2f} contrast={contrast:.1f} ADU")
        for ap in ('ap1','ap2'):
            a,se=agg(vals(cap,det,i,WINDOWS[ap])[0])
            f=(a-far_m)/(near_m-far_m)
            # propagate SE
            d=near_m-far_m
            sf=np.sqrt(se**2+ ((a-near_m)/d**2)**2*far_se**2 + ((far_m-a)/d**2)**2*near_se**2)
            print(f"   {ap}: A={a:8.2f}(se{se:.2f}) fraction={f:6.4f} se={sf:.4f} overlap={f*g.duration_s*1000:6.2f}ms")
