import sys, json
sys.path.insert(0,'/opt/pointwise-env/site-packages'); sys.path.insert(0,'/workspace')
from rangephase.native import parse_capture
from rangephase.operations import measure
from rangephase.reporting import replay_check

card=json.load(open('data/shutter-transit-inputs/work-card.json'))
def load(n): return parse_capture(open(f'data/shutter-transit-inputs/{n}.zip','rb').read())
wide,short=load('scene-11'),load('scene-12')
opts={'workcard':card,'aperture':'first_aperture','phase_correction':'off'}
analysis=measure('shutter-transit',wide,opts,short)
print('layers:',[l.identity for l in analysis.layers][:4],'...total',len(analysis.layers))
print('summary keys:',list(analysis.summary.keys()))
print('transit:',json.dumps(analysis.summary['ordered_transit'],indent=1)[:400])
# pack/unpack round trip (library storage path)
blob=analysis.pack()
from rangephase.layers import unpack_analysis
restored=unpack_analysis(blob)
print('replay identical:',replay_check(restored,analysis)['ok'])
# guide operation
g=load('guide-21')
ga=measure('guide-clearance',g,{'workcard':card,'phase_correction':'off'},None)
print('guide layers:',[l.identity for l in ga.layers],'verdict=',ga.summary['verdict'],'clearance=',ga.summary['clearance_m'])
# pending-evidence guide
g3=load('guide-23')
ga3=measure('guide-clearance',g3,{'workcard':card,'phase_correction':'off'},None)
print('guide-23 verdict=',ga3.summary['verdict'])
# out-of-limit
g2=load('guide-22')
ga2=measure('guide-clearance',g2,{'workcard':card,'phase_correction':'off'},None)
print('guide-22 verdict=',ga2.summary['verdict'],'window=',ga2.summary['out_of_limit_window_ltrb'])
