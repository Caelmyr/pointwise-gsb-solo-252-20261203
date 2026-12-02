import sys, json
sys.path.insert(0,'/opt/pointwise-env/site-packages'); sys.path.insert(0,'/workspace')
from rangephase.native import parse_capture
from rangephase.detector import calibrate
from rangephase import shutter_transit as st
from rangephase.geometry import Box

card=json.load(open('data/shutter-transit-inputs/work-card.json'))
cap=parse_capture(open('data/shutter-transit-inputs/scene-11.zip','rb').read())
det=calibrate(cap,{'phase_correction':'off'})
shape=cap.shape
ap=Box.parse(card['camera_windows']['first_aperture'],shape)
near=Box.parse(card['camera_windows']['pure_paddle_reference'],shape)
far=Box.parse(card['camera_windows']['pure_background_reference'],shape)
# normal measured gate
row=st.gate_fill(cap,det,12,ap,near,far,card['model']['minimum_pure_reference_contrast_ADU'])
print('normal:',row.status,round(row.fraction,4))
# contrast below threshold -> unresolved
row2=st.gate_fill(cap,det,12,ap,near,far,100000)
print('low-contrast threshold:',row2.status,'|',row2.reason)
# no-support: use a box outside detector support? build unsupported by pointing all windows at a masked region is hard;
# instead monkeypatch observe via a fake detector whose valid is all False
class FakeDet:
    def apply(self, raw, support, duration):
        from rangephase.detector import Signal
        import numpy as np
        v=np.full(raw.shape,np.nan); va=np.zeros(raw.shape,bool)
        fl=np.zeros(raw.shape,dtype=np.uint16)
        return Signal(raw,support,v,v,va,fl.astype('uint16'))
row3=st.gate_fill(cap,FakeDet(),12,ap,near,far,90)
print('no support:',row3.status,'|',row3.reason,'supported=',row3.supported_pixels)
# solve_interval with too few measured rows -> InputError
from rangephase.native import InputError
try:
    st.solve_interval([row3,row3],0.04,0.6)
except InputError as e:
    print('solve guard:',e)
