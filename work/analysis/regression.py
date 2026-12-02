import sys, tempfile, os
sys.path.insert(0,'/opt/pointwise-env/site-packages'); sys.path.insert(0,'/workspace')
import json
from rangephase.native import parse_capture
from rangephase.operations import measure, OPERATIONS
from rangephase.storage import Library
from rangephase.reporting import replay_check
from rangephase_examples import teaching

# existing operations on synthetic teaching scene (unchanged behavior)
cap=parse_capture(teaching.capture_bytes('steps'))
for op in ('original','calibration','phasor','absolute','motion'):
    try:
        r=measure(op,cap,{'phase_correction':'off'},None)
        print(op,'ok layers=',len(r.layers))
    except Exception as exc:
        print(op,'NOTE:',type(exc).__name__,str(exc)[:80])

# Library round trip for the new operation
card=json.load(open('data/shutter-transit-inputs/work-card.json'))
with tempfile.TemporaryDirectory() as tmp:
    lib=Library(tmp)
    wide=open('data/shutter-transit-inputs/scene-11.zip','rb').read()
    short=open('data/shutter-transit-inputs/scene-12.zip','rb').read()
    m1=lib.add_capture(wide); m2=lib.add_capture(short)
    cw=parse_capture(wide); cs=parse_capture(short)
    opts={'workcard':card,'aperture':'second_aperture','phase_correction':'off'}
    result=measure('shutter-transit',cw,opts,cs)
    saved=lib.add_preview(result,(m1[0]['id'],m2[0]['id']))
    meta,prior,blob=lib.result(saved['id'])
    current=measure(prior.operation,lib.capture(meta['capture_id'])[1],prior.options,
                    lib.capture(meta['repeat_capture_id'])[1])
    check=replay_check(prior,current)
    print('library replay ok:',check['ok'],'id=',saved['id'])
    # save label path
    lib.save(saved['id'],'shutter transit aperture 2','reopenable workpack')
    print('saved stage:',lib.result(saved['id'])[0]['status'])
