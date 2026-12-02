"""Procedural teaching inputs for inert indoor amplitude-modulated range imaging."""

from dataclasses import dataclass
from functools import lru_cache
from math import pi

import numpy as np

from rangephase.native import SPEED_OF_LIGHT, InputError, build_capture


HEIGHT, WIDTH = 54, 78
Y, X = np.indices((HEIGHT, WIDTH), dtype=float)
SENSOR = {'ceiling_adu': 16383, 'read_noise_adu': 4.5, 'nominal_temperature_c': 22,
          'focal_x_px': 95, 'focal_y_px': 97, 'center_x_px': (WIDTH-1)/2, 'center_y_px': (HEIGHT-1)/2}
AXIS_FACTOR = np.sqrt(1+((X-SENSOR['center_x_px'])/SENSOR['focal_x_px'])**2
                      +((Y-SENSOR['center_y_px'])/SENSOR['focal_y_px'])**2)
STEP_ANGLES = (1.5, 143.9, 288.4, 70.7, 218.2, 324.6)
FREQUENCIES_HZ = (20_000_000, 31_000_000, 43_000_000, 58_000_000, 73_000_000)


@dataclass(frozen=True)
class Scene:
    key: str
    title: str
    field: str
    seed: int
    first_counter: int
    frequencies: tuple = FREQUENCIES_HZ[:3]
    temperature: float = 22.
    variant: str = 'steps'


SCENES = {item.key:item for item in (
    Scene('steps', 'Indoor step board · baseline', 'indoor-steps', 551, 41100),
    Scene('steps-return', 'Indoor step board · independent return', 'indoor-steps', 603, 42200, variant='return'),
    Scene('sparse', 'Indoor step board · missing frequency support', 'indoor-steps', 661, 43300, variant='sparse'),
    Scene('mixture', 'Glass edge · direct and secondary optical paths', 'glass-board', 721, 44400, FREQUENCIES_HZ, variant='mixed'),
    Scene('glass-blocked', 'Glass edge · secondary path blocked', 'glass-board', 787, 45500, FREQUENCIES_HZ, variant='blocked'),
    Scene('warm', 'Indoor step board · warmed receiver', 'indoor-steps', 851, 46600, temperature=34., variant='warm'),
    Scene('moving', 'Sliding panel · sequential gate exposures', 'sliding-board', 911, 47700, variant='moving'),
    Scene('motion-return', 'Sliding panel · independent fixed visit', 'sliding-board', 991, 48800, variant='motion-return'),
    Scene('tilted', 'Meter board · tilted pose', 'metric-board', 1051, 49900, variant='tilted'),
    Scene('tilted-return', 'Meter board · independently repositioned', 'metric-board', 1103, 51000, variant='tilted-return'),
)}


def public_scenes():
    return [{'id':s.key,'title':s.title,'kind':'Synthetic indoor teaching observation'} for s in SCENES.values()]


def _geometry(scene, frame, cycle):
    axial = np.where(X < 25, 1.65, np.where(X < 54, 4.75, 8.2))
    amplitude = 520.+125.*np.cos(X/10.)-70.*np.sin(Y/8.5)
    secondary = np.zeros_like(axial)
    extra = np.zeros_like(axial)
    if scene.variant=='return':
        axial = axial + .11*((X>31)&(X<47)&(Y>=18)&(Y<34))
    if scene.variant in ('mixed','blocked'):
        axial = np.where(X < 45, 3.10, 6.55)
        secondary = (in_band(25,58,6,47) * (295.+60.*np.cos(Y/9.))) if scene.variant=='mixed' else secondary
        extra = 2.30 + Y*.012
    if scene.variant in ('moving','motion-return'):
        boundary = 31 + (int(6*np.sin(frame*.3))+cycle*4 if scene.variant=='moving' else 3)
        axial = np.where((X>=boundary)&(X<boundary+17)&(Y>=9)&(Y<=44), 2.60,7.25)
    if scene.variant in ('tilted','tilted-return'):
        x_ray = (X-SENSOR['center_x_px'])/SENSOR['focal_x_px']
        y_ray = (Y-SENSOR['center_y_px'])/SENSOR['focal_y_px']
        normal_x,normal_y = (.19,-.12) if scene.variant=='tilted' else (-.16,.15)
        axial = 4.22/(1+normal_x*x_ray+normal_y*y_ray)
    return axial*AXIS_FACTOR, amplitude, secondary, extra


def in_band(left,right,top,bottom):
    return (X>=left)&(X<right)&(Y>=top)&(Y<bottom)


def _detector(rand):
    gain = .96+.06*np.cos(X/9)-.05*np.sin(Y/11)+rand.normal(0,.006,X.shape)
    offset = 168.+4*np.cos(X/17.)+9*np.sin(Y/18.)
    return gain,offset


def _read(rand, gain, offset, incoming):
    ideal = np.maximum(incoming*gain, 0)
    codes = offset+rand.poisson(ideal)+rand.normal(0,SENSOR['read_noise_adu'],X.shape)
    return np.uint16(np.rint(np.clip(codes,0,SENSOR['ceiling_adu'])))


def _gate(counter,frequency,phase,start,cycle,temperature,range_m=None):
    return {'counter':counter,'frequency_hz':frequency,'phase_degrees':phase,'start_s':float(start),
            'stop_s':float(start+.0025),'temperature_c':temperature,'cycle':cycle,'board_range_m':range_m}


def _offset_phase(frequency,temperature):
    q = frequency/43_000_000
    return .09*q + (.012+.002*q)*(temperature-22.)


def _bounds_mask(scene, family, index, frequency):
    out = np.ones((HEIGHT,WIDTH),dtype=np.uint8)
    out[4,3] = 0
    out[12,5] = 0
    out[21,70] = 0
    if family=='camera':
        if scene.variant=='return':
            out[in_band(56,67,7,16)] = 0
        if scene.variant=='sparse' and frequency!=scene.frequencies[0]:
            out[in_band(23,72,5,39)] = 0
        if scene.variant=='sparse' and index%6 in (1,3):
            out[in_band(10,18,13,43)] = 0
        if scene.variant=='moving' and index%6==4:
            out[in_band(50,55,13,41)] = 0
    if family=='calibration' and scene.variant=='warm' and index%6==2:
        out[in_band(4,11,8,39)] = 0
    return out


def _sample(scene, rand, gain, offset):
    rows, images, masks = [],[],[]
    for cycle in range(2 if scene.variant in ('moving','motion-return') else 1):
        for frequency in scene.frequencies:
            for i,angle in enumerate(STEP_ANGLES):
                index = len(rows)
                axial, amp, secondary, lag = _geometry(scene,index,cycle)
                phi = np.deg2rad(angle)
                phase = 4*pi*frequency*axial/SPEED_OF_LIGHT+_offset_phase(frequency,scene.temperature)
                extra_phase = 4*pi*frequency*lag/SPEED_OF_LIGHT
                flux = 1260.+170.*np.cos(Y/12.)+amp*np.cos(phase-phi)+secondary*np.cos(phase+extra_phase-phi)
                if scene.variant=='sparse' and i==2:
                    flux[in_band(2,10,38,52)] = 35_000
                images.append(_read(rand,gain,offset,flux))
                masks.append(_bounds_mask(scene,'camera',index,frequency))
                rows.append(_gate(scene.first_counter+index,frequency,angle,.08+.005*index,
                                  f'cycle-{cycle+1}',scene.temperature))
    return np.stack(images), np.stack(masks), rows


def _reference(scene, rand, gain, offset):
    rows,images,masks = [],[],[]
    levels = (17.,22.,28.,34.)
    board = 2.35
    for temp in levels:
        for frequency in scene.frequencies:
            for angle in STEP_ANGLES:
                index = len(rows)
                phase = 4*pi*frequency*board*AXIS_FACTOR/SPEED_OF_LIGHT+_offset_phase(frequency,temp)
                flux = 1240+680*np.cos(phase-np.deg2rad(angle))
                images.append(_read(rand,gain,offset,flux))
                masks.append(_bounds_mask(scene,'calibration',index,frequency))
                rows.append(_gate(scene.first_counter+500+index,frequency,angle,1.+.005*index,
                                  f'thermal-{int(temp)}',temp,board))
    return np.stack(images),np.stack(masks),rows


def _flat_dark(scene,rand,gain,offset, family):
    rows,images,masks = [],[],[]
    for i in range(6):
        incoming = np.zeros_like(X) if family=='dark' else np.full_like(X,780.+7*(i%2))
        images.append(_read(rand,gain,offset,incoming))
        masks.append(_bounds_mask(scene,family,i,scene.frequencies[0]))
        shift = 200 if family=='dark' else 300
        rows.append(_gate(scene.first_counter+shift+i,scene.frequencies[0],0.,.6+shift/500+.005*i,
                          f'{family}-originals',scene.temperature))
    return np.stack(images),np.stack(masks),rows


@lru_cache(maxsize=3)
def capture_bytes(name):
    scene = SCENES.get(name)
    if scene is None:
        raise InputError('Choose one of the labelled synthetic indoor visits.')
    rand = np.random.default_rng(scene.seed)
    gain,offset = _detector(rand)
    sources = {
        'camera':_sample(scene,rand,gain,offset),
        'dark':_flat_dark(scene,rand,gain,offset,'dark'),
        'flat':_flat_dark(scene,rand,gain,offset,'flat'),
        'calibration':_reference(scene,rand,gain,offset),
    }
    fields = {}
    for family,(raw,support,_) in sources.items():
        fields[family] = raw
        fields[family+'_support'] = support
    return build_capture({'title':scene.title,'visit':scene.key,'field_id':scene.field,
                          'kind':'Synthetic indoor teaching observation','sensor':SENSOR,
                          'origins':'Program-generated indoor optical surfaces, independent photon and read noise, gate masks, dark/flat frames and gauged receiver reference exposures.',
                          'gates':{name:group[2] for name,group in sources.items()}},fields)
