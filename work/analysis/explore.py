import sys, json, zipfile
sys.path.insert(0, '/opt/pointwise-env/site-packages')
sys.path.insert(0, '/workspace')
import numpy as np
from rangephase.native import parse_capture
from rangephase.detector import calibrate, observe

INPUT='/workspace/data/shutter-transit-inputs'
WINDOWS={'first_aperture':[22,27,31,36],'second_aperture':[46,27,55,36],
         'pure_paddle':[22,8,31,17],'pure_background':[46,8,55,17]}
GUIDE={'fixed_stop':[15,18,29,30],'moving_face':[46,18,60,30]}

def load(name):
    with open(f'{INPUT}/{name}.zip','rb') as fh:
        return parse_capture(fh.read())

def window_stats(cap, det, idx, box):
    sig = observe(cap, det, idx)
    sl = slice(box[1],box[3]), slice(box[0],box[2])
    vals = sig.value[sl]; valid = sig.valid[sl]; raw=sig.raw[sl]
    v = vals[valid]
    return {'n':int(valid.size),'ok':int(valid.sum()),'mean':float(v.mean()) if v.size else None,
            'sd':float(v.std(ddof=1)) if v.size>1 else None,'raw_mean':float(raw[valid].mean()) if v.size else None}

for name in ('scene-11','scene-12','pulse-21','pulse-61','guide-21','guide-22','guide-23','guide-61','guide-62','guide-63'):
    cap = load(name)
    det = calibrate(cap, {})
    print('====', name, 'shape', cap.shape, 'dark_valid px', int(det.dark_valid.sum()), 'flat_valid px', int(det.flat_valid.sum()),
          'ref_s', det.reference_s)
    wins = GUIDE if name.startswith('guide') else WINDOWS
    for i,gate in enumerate(cap.gates['camera']):
        row = {wn: window_stats(cap,det,i,box) for wn,box in wins.items()}
        print(f" i={i:2d} ctr={gate.counter} f={gate.frequency_hz//1000}k ph={gate.phase_degrees:9.3f} "
              f"[{gate.start_s*1000:7.3f},{gate.stop_s*1000:7.3f}] " +
              " ".join(f"{wn}={r['mean'] if r['mean'] is not None else float('nan'):9.2f}(n{r['ok']}/{r['n']})" for wn,r in row.items()))
