import sys
sys.path.insert(0, '/opt/pointwise-env/site-packages'); sys.path.insert(0,'/workspace')
import numpy as np
from rangephase.native import parse_capture
from rangephase.detector import calibrate, observe
from rangephase.quadrature import fit_bank

INPUT='/workspace/data/shutter-transit-inputs'
WINDOWS={'ap1':[22,27,31,36],'ap2':[46,27,55,36]}
def load(n): return parse_capture(open(f'{INPUT}/{n}.zip','rb').read())

for name,adopt_ap,other_ap in (('pulse-21','ap1','ap2'),('pulse-61','ap2','ap1')):
    cap=load(name); det=calibrate(cap,{})
    print('====',name)
    for ap in ('ap1','ap2'):
        box=WINDOWS[ap]; sl=slice(box[1],box[3]),slice(box[0],box[2])
        counts=[]
        for i,g in enumerate(cap.gates['camera']):
            s=observe(cap,det,i); ok=int(s.valid[sl].sum()); tot=s.valid[sl].size
            counts.append((g.counter,g.frequency_hz,g.phase_degrees,ok,tot))
        print(f' {ap} per-gate supported pixels (all 12):', [c[3] for c in counts], 'total', counts[0][4])
    # band phase counts
    for f in sorted({g.frequency_hz for g in cap.gates['camera']}):
        bank=fit_bank(cap,det,'camera',f,'cycle-1',{'phase_correction':'off'})
        box=WINDOWS[adopt_ap]; sl=slice(box[1],box[3]),slice(box[0],box[2])
        print(f' adopted {adopt_ap} band {f//1000}kHz: phases={len(bank.gates)} valid px in window={int(bank.valid[sl].sum())}/{bank.valid[sl].size} amp med={np.median(bank.amplitude[sl][bank.valid[sl]]):.1f}')
