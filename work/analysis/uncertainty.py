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
    v=s.value[sl][s.valid[sl]]
    return float(v.mean()), float(v.var(ddof=1)/len(v))  # mean + SE of mean over pixels (conservative, spatial)
def frac(cap,det,idx,ap):
    A,sa=level(cap,det,idx,WINDOWS[ap]); N,sn=level(cap,det,idx,WINDOWS['near']); F,sf=level(cap,det,idx,WINDOWS['far'])
    f=(A-F)/(N-F)
    d=N-F
    sf_frac=np.sqrt(sa/d**2 + ((A-N)/d**2)**2*sf + ((F-A)/d**2)**2*sn)
    return f,sf_frac,N,F

def overlap(en,ex,s,e): return max(0.0,min(e,ex)-max(s,en))

for ap in ('ap1','ap2'):
    rows=[]
    for scene in ('scene-11','scene-12'):
        cap=load(scene); det=calibrate(cap,{})
        for i,g in enumerate(cap.gates['camera']):
            if g.duration_s<=0.002: continue
            f,sf,N,F=frac(cap,det,i,ap)
            rows.append((scene,g.counter,g.start_s*1000,g.stop_s*1000,(g.stop_s-g.start_s)*1000,f,sf))
    s=np.array([r[2] for r in rows]); e=np.array([r[3] for r in rows]); D=e-s; f=np.array([r[5] for r in rows])
    def resid(p):
        en,ex=p; return np.array([overlap(en,ex,s[i],e[i])/D[i]-f[i] for i in range(len(rows))])
    fit=least_squares(resid,[30,60] if ap=='ap1' else [100,130],bounds=([0,1],[150,170]))
    en,ex=fit.x
    # Jacobian of predicted fractions wrt (entry,exit): numerical
    h=1e-4
    J=np.zeros((len(rows),2))
    for k in range(2):
        dp=np.array([0.,0.]); dp[k]=h
        J[:,k]=(resid(fit.x+dp)-resid(fit.x-dp))/(2*h)
    # two uncertainty models: (a) empirical SE-of-mean per gate; (b) work-card 0.04 budget
    W1=np.diag(1/np.maximum(np.array([r[6] for r in rows]),1e-6)**2)
    cov1=np.linalg.inv(J.T@W1@J)
    W2=np.diag(np.ones(len(rows))/0.04**2)
    cov2=np.linalg.inv(J.T@W2@J)
    print(f'==== {ap}: entry={en:.3f}ms exit={ex:.3f}ms dwell={ex-en:.3f}ms')
    print('  timing sd (empirical spatial SE): entry=%.3fms exit=%.3fms'%(np.sqrt(cov1[0,0]),np.sqrt(cov1[1,1])))
    print('  timing sd (work-card 0.04 fraction budget): entry=%.3fms exit=%.3fms'%(np.sqrt(cov2[0,0]),np.sqrt(cov2[1,1])))
    # per-gate error contribution: short gates directly locate edges
    for r in rows:
        print(f"   {r[0]} ctr={r[1]} [{r[2]:6.2f},{r[3]:6.2f}] f={r[5]:.4f} se={r[6]:.4f}")
