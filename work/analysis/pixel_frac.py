import sys
sys.path.insert(0, '/opt/pointwise-env/site-packages'); sys.path.insert(0,'/workspace')
import numpy as np
from rangephase.native import parse_capture
from rangephase.detector import calibrate, observe

INPUT='/workspace/data/shutter-transit-inputs'
WINDOWS={'ap1':[22,27,31,36],'ap2':[46,27,55,36],'near':[22,8,31,17],'far':[46,8,55,17]}
def load(n):
    return parse_capture(open(f'{INPUT}/{n}.zip','rb').read())
def frame(cap,det,idx,box):
    s=observe(cap,det,idx); sl=slice(box[1],box[3]),slice(box[0],box[2])
    return s.value[sl],s.valid[sl]

caps={n:load(n) for n in ('scene-11','scene-12')}
dets={n:calibrate(c,{}) for n,c in caps.items()}
# gate index map
for n,c in caps.items():
    print(n, {i:(g.counter,round(g.start_s*1000,2),round(g.stop_s*1000,2)) for i,g in enumerate(c.gates['camera']) if g.duration_s>0.002})

def frac_maps(scene, idx, ap):
    cap,det=caps[scene],dets[scene]
    A,va=frame(cap,det,idx,WINDOWS[ap]); N,vn=frame(cap,det,idx,WINDOWS['near']); F,vf=frame(cap,det,idx,WINDOWS['far'])
    f=(A-F)/(N-F)
    return f

print('\n--- scene-11 long gate 12 (L1 20kHz) ap1 pixel fractions: rows 27..35 x cols 22..30')
f=frac_maps('scene-11',12,'ap1'); print(np.round(f,3))
print('row means:',np.round(f.mean(axis=1),3),' col means:',np.round(f.mean(axis=0),3))
print('\n--- scene-11 long gate 13 (L2 43kHz) ap2:')
f=frac_maps('scene-11',13,'ap2'); print(np.round(f,3))
print('row means:',np.round(f.mean(axis=1),3),' col means:',np.round(f.mean(axis=0),3))
print('\n--- scene-12 gate12 ap1:'); f=frac_maps('scene-12',12,'ap1'); print('row means:',np.round(f.mean(axis=1),3),'col means:',np.round(f.mean(axis=0),3))
print('--- scene-12 gate13 ap1:'); f=frac_maps('scene-12',13,'ap1'); print('row means:',np.round(f.mean(axis=1),3),'col means:',np.round(f.mean(axis=0),3))
print('--- scene-12 gate14 ap2:'); f=frac_maps('scene-12',14,'ap2'); print('row means:',np.round(f.mean(axis=1),3),'col means:',np.round(f.mean(axis=0),3))
print('--- scene-12 gate15 ap2:'); f=frac_maps('scene-12',15,'ap2'); print('row means:',np.round(f.mean(axis=1),3),'col means:',np.round(f.mean(axis=0),3))
