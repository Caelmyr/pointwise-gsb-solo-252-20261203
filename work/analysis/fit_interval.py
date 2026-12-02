import sys
sys.path.insert(0, '/opt/pointwise-env/site-packages'); sys.path.insert(0,'/workspace')
import numpy as np
from rangephase.native import parse_capture
from rangephase.detector import calibrate, observe
from scipy.optimize import least_squares

INPUT='/workspace/data/shutter-transit-inputs'
WINDOWS={'ap1':[22,27,31,36],'ap2':[46,27,55,36],'near':[22,8,31,17],'far':[46,8,55,17]}
def load(n): return parse_capture(open(f'{INPUT}/{n}.zip','rb').read())
def level(cap,det,idx,box):
    s=observe(cap,det,idx); sl=slice(box[1],box[3]),slice(box[0],box[2])
    v=s.value[sl][s.valid[sl]]; return float(v.mean())
def frac(cap,det,idx,ap):
    A=level(cap,det,idx,WINDOWS[ap]); N=level(cap,det,idx,WINDOWS['near']); F=level(cap,det,idx,WINDOWS['far'])
    return (A-F)/(N-F), N, F

def obs_list():
    data={}
    for scene in ('scene-11','scene-12'):
        cap=load(scene); det=calibrate(cap,{})
        for i,g in enumerate(cap.gates['camera']):
            if g.duration_s<=0.002: continue
            for ap in ('ap1','ap2'):
                f,N,F=frac(cap,det,i,ap)
                data.setdefault(ap,[]).append(dict(scene=scene,ctr=g.counter,f_hz=g.frequency_hz,
                    start=g.start_s*1000,stop=g.stop_s*1000,D=(g.stop_s-g.start_s)*1000,f=f,near=N,far=F))
    return data

def overlap(entry,exit_,s,e):
    return max(0.0,min(e,exit_)-max(s,entry))

data=obs_list()
for ap,rows in data.items():
    print('====',ap)
    for r in rows:
        print(f" {r['scene']} ctr={r['ctr']} [{r['start']:6.2f},{r['stop']:6.2f}] D={r['D']:5.2f} f={r['f']:.4f}")
    s=np.array([r['start'] for r in rows]); e=np.array([r['stop'] for r in rows]); D=e-s
    f=np.array([r['f'] for r in rows])
    def resid(p):
        en,ex=p
        return np.array([overlap(en,ex,s[i],e[i])/D[i]-f[i] for i in range(len(rows))])
    # grid search entry/exit
    best=None
    for en in np.arange(0,150,0.5):
        for ex in np.arange(en+1,160,0.5):
            r=resid((en,ex)); c=r@r
            if best is None or c<best[0]: best=(c,en,ex,r)
    c,en,ex,r0=best
    fit=least_squares(resid,[en,ex],bounds=([0,en+0.5],[150,170]))
    print(f" single-interval best fit: entry={fit.x[0]:.3f}ms exit={fit.x[1]:.3f}ms cost={2*fit.cost:.5f}")
    for r_,row in zip(fit.fun,rows):
        print(f"   residual frac={r_:+.4f}  ({'OK' if abs(r_)<=0.04 else 'EXCEEDS 0.04'}) {row['scene']} ctr={row['ctr']} [{row['start']},{row['stop']}]")
    # also fit scene-12 (short gates) alone
    m=np.array([r['scene']=='scene-12' for r in rows])
    def resid12(p):
        en,ex=p
        return np.array([overlap(en,ex,s[i],e[i])/D[i]-f[i] for i in range(len(rows)) if m[i]])
    best12=None
    for en in np.arange(0,150,0.5):
        for ex in np.arange(en+1,160,0.5):
            r=resid12((en,ex)); c=r@r
            if best12 is None or c<best12[0]: best12=(c,en,ex)
    fit12=least_squares(resid12,[best12[1],best12[2]],bounds=([0,best12[1]+0.5],[150,170]))
    print(f" scene-12 short gates alone: entry={fit12.x[0]:.3f}ms exit={fit12.x[1]:.3f}ms cost={2*fit12.cost:.5f} resid={np.round(fit12.fun,4)}")
