"""Original gate analysis, depth decisions and reproducible measurement dispatch."""

from dataclasses import dataclass
from math import pi
from types import MappingProxyType

import numpy as np

from . import detector, diagnostics, instrument, mixture, motion, quadrature, ranging, surface
from . import shutter_transit as shutter_transit_module
from .geometry import Box
from .layers import ENGINE, Analysis, Layer, Reason, mark
from .native import InputError, SPEED_OF_LIGHT, int_value, object_value, points


def raster(identity, title, unit, values, flags=None, palette='sequential', bounds=None):
    loaded = np.asarray(values, dtype=float)
    if flags is None:
        flags = np.zeros(loaded.shape, dtype=np.uint16)
    else:
        flags = np.array(flags, dtype=np.uint16,copy=True)
    mark(flags,~np.isfinite(loaded),Reason.CONTACT_UNWITNESSED)
    valid = loaded[flags==0]
    if bounds is None:
        bounds = tuple(float(value) for value in np.quantile(valid,[.015,.985])) if valid.size else (0.,1.)
        if bounds[1]-bounds[0]<1e-12:
            mid = bounds[0]
            bounds = (mid-.5,mid+.5)
    return Layer.build(identity,title,unit,palette,loaded,flags,bounds)


def bounds_flags(capture, settings):
    area = Box.parse(settings.get('roi'),capture.shape)
    flags = np.zeros(capture.shape,dtype=np.uint16)
    mark(flags,~area.mask(capture.shape),Reason.OUTSIDE_REGION)
    return area,flags


def brief(name, reading, unit):
    return {'label':name,'value':reading,'unit':unit}


def raw_gate(capture, options, other):
    family = options.get('family','camera')
    if family not in capture.gates:
        raise InputError('Choose an original recorder family acquired on this visit.')
    index = int_value(options.get('frame',0),'Original gate index',0,len(capture.gates[family])-1)
    frame, support = capture.frame(index,family)
    _, area_flags = bounds_flags(capture,options)
    raw_flags = area_flags.copy()
    mark(raw_flags,~support,Reason.MISSING_FRAME)
    saturated = support & (frame>=capture.sensor['ceiling_adu'])
    x,y = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    return (raster('raw','Original step-bucket codes','ADU',frame,raw_flags,'gray'),
            raster('original-mask','Independent original support','observed',support,area_flags,'zones',(0,1)),
            raster('ceiling','Original saturation','clipped',saturated,area_flags,'zones',(0,1))),{
        'primary_metric':brief('Supported detector pixels',int(np.count_nonzero(raw_flags==0)),'px'),
        'original_clock':capture.clock(family,index),'original_codes_past_ceiling':int(saturated.sum()),
        'selected_native_pixel':{'column':x,'row':y,'original_adu':int(frame[y,x]),'observed':bool(support[y,x])},
    }


def detector_reference(capture, options, other):
    calibrated = detector.calibrate(capture,options)
    _,flags = bounds_flags(capture,options)
    dark = flags.copy()
    flat = flags.copy()
    mark(dark,~calibrated.dark_valid,Reason.MISSING_DARK)
    mark(flat,~calibrated.flat_valid,Reason.MISSING_OPEN)
    views = (raster('covered','Covered dark baseline','ADU',calibrated.dark,dark,'sequential'),
             raster('relative-response','Measured relative flat gain','ratio',calibrated.flat,flat),
             raster('covered-noise','Covered read dispersion','ADU',calibrated.dark_noise,dark),
             raster('flat-count','Usable original flats','frames',calibrated.flat_count,flags,'magnitude'))
    return views,{'primary_metric':brief('Detector cells with measured gain',int(np.count_nonzero(flat==0)),'px'),
                  'original_reference_duration_s':calibrated.reference_s,
                  'covered_gate_counters':[gate.counter for gate in capture.gates['dark']],
                  'flat_gate_counters':[gate.counter for gate in capture.gates['flat']],
                  'dark_and_flat_valid_pixels':int(np.count_nonzero((flat|dark)==0))}


def selected_band(capture, options):
    detector_model = detector.calibrate(capture,options)
    cycle = quadrature.cycle_of(capture,options)
    frequency = quadrature.frequency_of(capture,options,cycle)
    return detector_model,quadrature.fit_bank(capture,detector_model,'camera',frequency,cycle,options)


def camera_phasor(capture, options, other):
    _, band = selected_band(capture,options)
    _,area = bounds_flags(capture,options)
    parameters = area.copy()
    mark(parameters,~band.fit_valid,Reason.UNRESOLVED_GEOMETRY)
    views = (raster('phase','Native modulation phase','rad',band.phase,band.flags|area,'phase',(-pi,pi)),
             raster('amplitude','Active optical amplitude','ADU',band.amplitude,parameters),
             raster('in-phase','In-phase component','ADU',band.in_phase,parameters,'diverging'),
             raster('quadrature','Quadrature component','ADU',band.quadrature,parameters,'diverging'),
             raster('background','Fitted common background','ADU',band.dc,parameters),
             raster('phase-uncertainty','Phase uncertainty','rad',band.phase_sd,band.flags|area),
             raster('gate-disagreement','Phase-gate residual','weighted rms',band.residual,parameters),
             raster('real-gate-count','Actually observed gates','gates',band.measured_count,area,'magnitude'))
    return views,{'primary_metric':brief('Pixels with qualified phase',int(np.count_nonzero((band.flags|area)==0)),'px'),
                  'measurement':band.provenance()}


def wrapped_range(capture, options, other):
    calibrated,band = selected_band(capture,options)
    _,phase,valid,model = instrument.calibrated_phases(capture,calibrated,(band,),options,other)[0]
    _, area = bounds_flags(capture,options)
    flags = area | band.flags
    mark(flags,~valid & (flags==0),Reason.CALIBRATION_LIMIT)
    cycle = ranging.period(band.frequency_hz)
    distance = ranging.principal_range(phase,band.frequency_hz)
    views = (raster('wrapped-range','One modulation cycle of range','m',distance,flags,'phase',(0,cycle)),
             raster('wrapped-uncertainty','Conditional range uncertainty','m',band.phase_sd/ranging.phase_gradient(band.frequency_hz),flags),
             raster('measured-amplitude','Active modulation amplitude','ADU',band.amplitude,flags))
    return views,{'primary_metric':brief('One unambiguous modulation period',float(cycle),'m'),
                  'optical_measurement_is_wrapped':True,'band':band.provenance(),
                  'temperature_reference':model.public() if model else None}


def absolute_maps(result, area):
    flags = result.flags|area
    broad = area.copy()
    mark(broad,result.count<result.settings.minimum_bands,Reason.PARTNER_MISSING)
    return (raster('absolute-range','Absolute line-of-sight distance','m',result.distance,flags,
                   bounds=(result.settings.near,result.settings.far)),
            raster('range-uncertainty','Conditional distance uncertainty','m',result.sd,flags),
            raster('frequency-count','Usable frequencies per pixel','bands',result.count,area,'magnitude'),
            raster('candidate-count','Range candidates inside residual limit','peaks',result.alternatives,area,'magnitude'),
            raster('range-residual','Joint phase residual','weighted rms',result.residual,broad),
            raster('candidate-margin','Separation from next range candidate','weighted square',result.margin,broad))


def absolute_range(capture, options, other):
    result = ranging.extract(capture,detector.calibrate(capture,options),options,other)
    _, area = bounds_flags(capture,options)
    x,y = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    return absolute_maps(result,area),result.provenance()|{
        'primary_metric':brief('Resolved native detector pixels',int(np.count_nonzero((result.flags|area)==0)),'px'),
        'native_point':{'column':x,'row':y,'absolute_range_m':float(result.distance[y,x]) if result.valid[y,x] else None,
                       'physical_range_candidates':result.at(x,y)},
    }


def temperature_reference(capture, options, other):
    chosen = other or capture
    corrected = detector.calibrate(chosen,options)
    cycle = quadrature.cycle_of(chosen,options)
    frequency = quadrature.frequency_of(chosen,options,cycle)
    if 'withhold_temperature_c' not in options:
        available = sorted({gate.temperature_c for gate in chosen.gates.get('calibration',())}
                           & {gate.temperature_c for gate in chosen.gates.get('calibration',()) if gate.frequency_hz==frequency})
        options = options|({'withhold_temperature_c':available[len(available)//2]} if len(available)>=3 else {})
    model = instrument.fit_thermal(chosen,corrected,frequency,options)
    band = quadrature.fit_bank(capture,detector.calibrate(capture,options),'camera',frequency,
                               quadrature.cycle_of(capture,options),options)
    if chosen.shape!=capture.shape or chosen.sensor!=capture.sensor:
        raise InputError('Phase-reference geometry differs from the camera receiver.')
    _,area = bounds_flags(capture,options)
    phase,within = model.predict(float(np.mean(band.temperatures)))
    direct = band.flags|area
    after = direct.copy()
    mark(after,np.full(capture.shape,not within),Reason.CALIBRATION_LIMIT)
    views = (raster('corrected-phase','Temperature-reference corrected phase','rad',quadrature.circular(band.phase-phase),after,'phase',(-pi,pi)),
             raster('native-phase','Phase before the reference correction','rad',band.phase,direct,'phase',(-pi,pi)),
             raster('phase-zero','Measured thermal phase zero','rad',np.full(capture.shape,phase),after,'diverging',(-pi,pi)))
    return views,model.public()|{'primary_metric':brief('Phase shift per degree',model.slope,'rad / °C'),
                                 'sample_temperature_in_reference_domain':within,'adopted_phase_zero_rad':phase}


def multiple_paths(capture, options, other):
    modeled = mixture.measure(capture,options,other)
    data = modeled.maps
    views = (raster('nearest-path','Nearest supported optical path','m',data['near'],modeled.flags),
             raster('long-path','Longer supported optical path','m',data['far'],modeled.flags),
             raster('single-path','One apparent optical range','m',data['closest_single'],modeled.fit_flags),
             raster('secondary-strength','Second path energy fraction','fraction',data['secondary_fraction'],modeled.flags,
                    'magnitude',(0,1)),
             raster('path-improvement','Complex gain of the two-path model','fraction',data['improvement'],modeled.fit_flags,
                    'diverging'),
             raster('mixture-residual','Qualified two-path complex error','fraction',data['relative_pair_error'],modeled.fit_flags),
             raster('eligible-bands','Actual complex bands in the fit','bands',data['band_count'],None,'magnitude'))
    return views,modeled.summary|{'primary_metric':brief('Pixels with a supported two-path result',
                                                       modeled.summary['resolved_two_path_pixels'],'px')}


def sequential_motion(capture, options, other):
    observed = motion.measure(capture,options)
    _,area = bounds_flags(capture,options)
    views = (raster('cycle-motion','Periodic range change between disjoint gates','m',observed.disjoint_distance_change,
                    observed.comparison_flags|area,'diverging'),
             raster('temporal-evidence','Independent gate-motion classes','class',observed.region_codes,area,'zones',(0,3)),
             raster('earlier-residual','Earlier fit normalized residual','rms',observed.early_residual,observed.early_flags|area),
             raster('later-residual','Later fit normalized residual','rms',observed.late_residual,observed.late_flags|area),
             raster('clock-trend','Calibrated response trend over the original clock','ADU/s',observed.drift_slope,
                    observed.slope_flags|area,'diverging'),
             raster('motion-fit-gain','Disagreement explained by the temporal component','weighted square',observed.slope_gain,
                    observed.slope_flags|area))
    result = int((observed.displacement_flag & (area==0)).sum())
    return views,observed.records|{'primary_metric':brief('Detector pixels with sequential disagreement',result,'px')}


def metric_board(capture, options, other):
    metric,board,residual,match,details = surface.board(capture,options,other)
    _,area = bounds_flags(capture,options)
    views = (raster('axial','Ray projection on camera axis','m',metric.z,metric.flags),
             raster('slant','Calibrated distance along each ray','m',metric.slant,metric.flags),
             raster('board-residual','Signed distance from gauged room-board plane','m',residual,metric.flags,'diverging'),
             raster('board-qualification','Physical measured plane membership','accepted',match,area,'zones',(0,1)),
             raster('cartesian-x','Camera horizontal position','m',metric.x,metric.flags,'diverging'),
             raster('cartesian-y','Camera vertical position','m',metric.y,metric.flags,'diverging'))
    return views,details|{'primary_metric':brief('Estimated room-board angle',details['board_fit']['angle_from_camera_axis_degrees'],'°')}


def independent_return(capture, options, other):
    a,b,change,codes,details = surface.compare_independent(capture,other,options)
    _,area = bounds_flags(capture,options)
    views = (raster('repeat-status','Independent original range evidence','class',codes,area,'zones',(0,4)),
             raster('repeat-difference','Measured return range difference','m',change,a.flags|b.flags,'diverging'),
             raster('first-range','First visit slant range','m',a.slant,a.flags),
             raster('repeat-range','Independent return slant range','m',b.slant,b.flags))
    return views,details|{'primary_metric':brief('Independently confirmed pixels',details['matching_measured_pixels'],'px')}


def between_cycles(capture, options, other):
    first,second,flags,delta,codes,details = motion.across_cycles(capture,options)
    _,area = bounds_flags(capture,options)
    views = (raster('signed-range-change','Distance difference between actual cycles','m',delta,flags|area,'diverging'),
             raster('cycle-change-state','Measured motion receipt','class',codes,area,'zones',(0,2)),
             raster('cycle-velocity','Per-ray rate between cycle midpoints','m/s',delta/details['original_cycle_midpoint_difference_s'],
                    flags|area,'diverging'),
             raster('first-range','First physical cycle range','m',first.distance,first.flags|area),
             raster('later-range','Second physical cycle range','m',second.distance,second.flags|area))
    return views,details|{'primary_metric':brief('Pixels changing between cycles',details['changed_pixel_count'],'px')}


def surface_normals(capture, options, other):
    result = ranging.extract(capture,detector.calibrate(capture,options),options,other)
    metric = surface.chart(capture,result,options)
    direction,angles,flags,details = surface.slope_maps(metric,options)
    views = (raster('normal-angle','Local surface tilt on calibrated rays','°',angles,flags),
             raster('normal-x','Local normal component x','unit',direction[...,0],flags,'diverging',(-1,1)),
             raster('normal-y','Local normal component y','unit',direction[...,1],flags,'diverging',(-1,1)),
             raster('normal-z','Local normal component z','unit',direction[...,2],flags,'diverging',(0,1)))
    return views,details|{'primary_metric':brief('Accepted normal pixels',details['qualified_local_normal_pixels'],'px')}


def range_layers(capture, options, other):
    absolute = ranging.extract(capture,detector.calibrate(capture,options),options,other)
    metric = surface.chart(capture,absolute,options)
    components,details = surface.connected_surface(metric,options)
    _,area = bounds_flags(capture,options)
    return (raster('physical-segments','Measured connected range layers','class',components,area,'zones'),
            raster('axial','Qualified axial distance','m',metric.z,metric.flags)),details|{
                'primary_metric':brief('Connected supported surfaces',details['components_meeting_minimum'],'zones')}


def line_measure(capture, options, other):
    absolute = ranging.extract(capture,detector.calibrate(capture,options),options,other)
    metric = surface.chart(capture,absolute,options)
    trace = surface.gauge_line(metric,options)
    return (raster('axial','Qualified native axial depth','m',metric.z,metric.flags),),trace|{
        'primary_metric':brief('Direct measured distance between end rays',trace['independent_end_chord_m'],'m')}


def _workcard(options):
    card = options.get('workcard')
    if not isinstance(card, dict) or 'camera_windows' not in card or 'model' not in card:
        raise InputError('A shutter transit work pack needs the original work card with camera windows and its gate model.')
    return card


def shutter_transit(capture, options, other):
    """Reconcile long and edge-short originals to one ordered foreground interval."""
    if other is None:
        raise InputError('Shutter transit needs the independent edge-short original as the second capture.')
    card = _workcard(options)
    aperture_key = options.get('aperture', 'first_aperture')
    if aperture_key not in ('first_aperture', 'second_aperture'):
        raise InputError('Choose first_aperture or second_aperture from the work card camera windows.')
    rows, solution = shutter_transit_module.aperture_transit(capture, other, card, aperture_key)
    maps = shutter_transit_module.foreground_maps(capture, other, card, aperture_key)
    _, area = bounds_flags(capture, options)
    layers = []
    for item in maps:
        flags = item['flags'] | area
        layers.append(raster(f"fill-{item['counter']}",
                             f"Measured gate fill fraction · gate {item['counter']} ({item['source']})",
                             'fraction', item['fraction'], flags, 'magnitude', (0, 1)))
    report = {
        'aperture': aperture_key,
        'work_card_windows_ltrb': card['camera_windows'],
        'phase_correction': 'off',
        'long_gate_original': capture.title, 'edge_short_gate_original': other.title,
        'ordered_transit': solution.public(),
        'per_gate_readings': [row.public() for row in rows],
        'primary_metric': brief('Reconstructed foreground dwell', solution.dwell_ms, 'ms'),
    }
    return tuple(layers), report


def guide_clearance(capture, options, other):
    """Signed axial separation of moving guide face and fixed stop on top rays."""
    card = _workcard(options)
    if 'independent_guide' not in card:
        raise InputError('The work card must declare the independent guide windows and clearance limits.')
    clearance = shutter_transit_module.guide_clearance(capture, card)
    detector_model = detector.calibrate(capture, options)
    absolute = ranging.extract(capture, detector_model,
                               {'phase_correction': 'off', 'minimum_frequencies': 2, 'near_m': 0.2, 'far_m': 12.0})
    metric = surface.chart(capture, absolute, options)
    _, area = bounds_flags(capture, options)
    views = (raster('guide-axial','Axial distance on the calibrated top axis','m',metric.z,metric.flags),
             raster('guide-slant','Slant range along each top-view ray','m',metric.slant,metric.flags))
    report = clearance | {
        'work_card_guide_windows_ltrb': {
            'fixed_stop_window': card['independent_guide']['fixed_stop_window'],
            'moving_face_window': card['independent_guide']['moving_face_window']},
        'phase_correction': 'off',
        'primary_metric': brief('Signed guide clearance (moving face minus fixed stop)',
                                clearance['clearance_m'], 'm'),
    }
    return views, report


@dataclass(frozen=True)
class Operation:
    title: str
    group: str
    description: str
    handler: object
    second: str = 'none'


OPERATIONS = MappingProxyType({
    'original':Operation('Original bucket and mask','Capture','Read actual bucket values, original phase clock and independent support.',raw_gate),
    'calibration':Operation('Dark and flat response','Capture','Measure separately captured covered and uniformly illuminated receiver response.',detector_reference),
    'phasor':Operation('Same-pixel phase and amplitude','Measurement','Fit actual phase angles using only observed original gates at each pixel.',camera_phasor),
    'wrapped':Operation('Single-frequency range','Measurement','Display one measured range cycle and its conditional uncertainty.',wrapped_range,'optional'),
    'absolute':Operation('Resolve absolute distance','Measurement','Keep only distances that have enough separately observed modulation frequencies.',absolute_range,'optional'),
    'thermal':Operation('Warm/cold phase reference','Calibration','Fit phase zero against independent board temperatures and return a withheld exposure.',temperature_reference,'optional'),
    'mixture':Operation('Compare optical path models','Measurement','Separate supported one- and two-path optical returns over their complex frequency response.',multiple_paths,'optional'),
    'motion':Operation('Compare separate gate cycles','Motion','Compare early and late disjoint gates before assigning a single stable range.',sequential_motion),
    'shutter-transit':Operation('Motion over original shutter windows','Motion','Reconcile wide and edge-short originals to one ordered paddle entry/exit interval and gate fill fractions.',shutter_transit,'required'),
    'guide-clearance':Operation('Top-axis guide clearance','Motion','Project fixed stop and moving guide face onto the top camera axis for signed clearance.',guide_clearance,'none'),
    'geometry':Operation('Range and room-board geometry','Calibration','Project optical slant onto calibrated rays and fit a physically measured board.',metric_board,'optional'),
    'repeat':Operation('Independent range return','Review','Measure both optical visits independently before signing common native cells.',independent_return,'required'),
    'cycle-motion':Operation('Change across recorded cycles','Motion','Inspect resolved range changes on the real midpoint clock.',between_cycles),
    'surface-angle':Operation('Physical local surface direction','Review','Compute locally supported normals from calibrated range rays.',surface_normals,'optional'),
    'surface-layers':Operation('Observed range surfaces','Review','Link physically continuous original neighbors without spanning unsupported gaps.',range_layers,'optional'),
    'profile':Operation('Physical original-ray profile','Review','Measure a 3D chord and actual supported surface increments in a selected image line.',line_measure,'optional'),
    **{key:Operation(*value) for key,value in diagnostics.attach(raster,brief,bounds_flags).items()},
})


def public_operations():
    return [{'id':name,'name':tool.title,'category':tool.group,'description':tool.description,'second':tool.second}
            for name,tool in OPERATIONS.items()]


def measure(operation,capture,options,other=None):
    settings = object_value(options,'Measurement settings')
    chosen = OPERATIONS.get(operation)
    if chosen is None:
        raise InputError('Choose an available optical range measurement.')
    if (chosen.second=='none' and other is not None) or (chosen.second=='required' and other is None):
        raise InputError('The selected operation and independent source choice do not match.')
    if other is not None and capture.input_hash==other.input_hash:
        raise InputError('A second original needs a distinct recorded observation.')
    views,report = chosen.handler(capture,settings,other)
    selected = (capture,other) if other is not None else (capture,)
    return Analysis(operation,ENGINE,tuple(item.input_hash for item in selected),settings,
                    {'title':chosen.title,'optical_speed_m_s':SPEED_OF_LIGHT,'native_shape':list(capture.shape),
                     'original_visits':[{'name':one.title,'sha256':one.input_hash,'kind':one.info['kind']}
                                        for one in selected],
                     'acquisition_provenance':[one.public() for one in selected]}|report,tuple(views))
