"""Independent phase-gate validation and measured waveform shape diagnostics."""

from dataclasses import dataclass
from math import pi

import numpy as np
from scipy.ndimage import label

from .detector import calibrate, observe
from .geometry import Box
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points
from .quadrature import circular, cycle_of, fit_bank, frequency_of


@dataclass(frozen=True)
class Holdout:
    difference: np.ndarray
    predicted: np.ndarray
    normalized: np.ndarray
    flags: np.ndarray
    decisions: np.ndarray
    records: dict


def _gate_selection(capture,options):
    family = options.get('family','camera')
    if family not in ('camera','calibration'):
        raise InputError('Choose camera or independent calibration phase gates.')
    cycle = cycle_of(capture,options,family)
    frequency = frequency_of(capture,options,cycle,family)
    originals = capture.selected_gates(family,cycle=cycle,frequency=frequency)
    if len(originals)<4:
        raise InputError('This review needs at least one independent original beyond three fitting gates.')
    if len(originals)>30:
        raise InputError('This review can use up to thirty original gates per band and cycle.')
    return family,cycle,frequency,originals


def _select_holdout(originals, options):
    target = options.get('holdout_gate_counter',originals[-1][1].counter)
    value = int_value(target,'Original withheld counter',0,2**45)
    selected = next(((index,one) for index,one in originals if one.counter==value),None)
    if selected is None:
        raise InputError('The selected withheld original does not belong to this cycle and frequency.')
    return selected


def gate_holdout(capture,options):
    family,cycle,frequency,originals = _gate_selection(capture,options)
    held_index,held_gate = _select_holdout(originals,options)
    training = [index for index,_ in originals if index!=held_index]
    reference = calibrate(capture,options)
    profile = fit_bank(capture,reference,family,frequency,cycle,options,training)
    original = observe(capture,reference,held_index,family)
    phase = held_gate.phase_rad
    predicted = profile.dc+profile.in_phase*np.cos(phase)+profile.quadrature*np.sin(phase)
    difference = original.value-predicted
    normalized = difference / np.sqrt(original.variance*(1.+1./np.maximum(profile.measured_count,1)))
    flags = original.flags|profile.flags
    region = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    mark(flags,~region,Reason.OUTSIDE_REGION)
    residual_limit = float_value(options.get('holdout_maximum_deviation_sigma',3.),'Maximum independent gate error in sigma',.5,20.)
    note = np.zeros(capture.shape,dtype=np.uint8)
    note[(flags==0)&(np.abs(normalized)<=residual_limit)] = 1
    note[(flags==0)&(np.abs(normalized)>residual_limit)] = 2
    track = {'qualified_withheld_pixels':int(np.count_nonzero(flags==0)),
             'withheld_outside_error_limit':int(np.count_nonzero(note==2)),
             'independent_withheld_gate':held_gate.public(),'trained_original_gate_profile':profile.provenance(),
             'maximum_allowed_independent_error_sigma':residual_limit,
             'decision_codes':{'0':'Unknown','1':'Predicted independent gate','2':'Independent gate differs'}}
    x,y = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    track['station'] = {'native_column_row':[x,y],'observed_adu':int(original.raw[y,x]),
                         'independent_valid':bool(flags[y,x]==0),'prediction_adu':float(predicted[y,x]) if profile.valid[y,x] else None,
                         'withheld_normalized_residual':float(normalized[y,x]) if flags[y,x]==0 else None}
    return Holdout(difference,predicted,normalized,flags,note,track)


def _exclude_each(capture, detector, family, frequency, cycle, options, all_gates):
    outputs = []
    indices = tuple(index for index,_ in all_gates)
    for withheld,_ in all_gates:
        fitted = fit_bank(capture,detector,family,frequency,cycle,options,tuple(index for index in indices if index!=withheld))
        outputs.append(fitted)
    return tuple(outputs)


def gate_jackknife(capture,options):
    family,cycle,frequency,full = _gate_selection(capture,options)
    if len(full)>14:
        raise InputError('A complete gate-by-gate jackknife is limited to fourteen original gates.')
    base = calibrate(capture,options)
    baseline = fit_bank(capture,base,family,frequency,cycle,options)
    fitted = _exclude_each(capture,base,family,frequency,cycle,options,full)
    valid = np.stack([run.valid & baseline.valid for run in fitted])
    rank = valid.sum(axis=0)
    exclusion = np.stack([circular(run.phase-baseline.phase) for run in fitted])
    maximum_change = np.max(np.where(valid,np.abs(exclusion),-1.),axis=0)
    spread = np.sqrt(np.sum(np.where(valid,exclusion**2,0.),axis=0)/np.maximum(rank,1))
    weakest = np.argmax(np.where(valid,np.abs(exclusion),-1.),axis=0)
    numbers = np.array([gate.counter for _,gate in full],dtype=np.int64)[weakest]
    shift_limit = float_value(options.get('jackknife_phase_span_rad',.08),'Maximum individual gate influence',.005,2.)
    flags = baseline.flags.copy()
    mark(flags,rank<3,Reason.PARTNER_MISSING)
    mask = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    mark(flags,~mask,Reason.OUTSIDE_REGION)
    x,y = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    return maximum_change,spread,numbers,rank,flags,{
        'full_gate_response':baseline.provenance(),'maximum_withhold_shift_rad':shift_limit,
        'qualifying_pixels_under_gate_removal':int(np.count_nonzero((flags==0)&(maximum_change<=shift_limit))),
        'original_pixel':{'column':x,'row':y,'original_phase':float(baseline.phase[y,x]) if baseline.valid[y,x] else None,
                          'withhold_variants':[{'gate_removed':gate.counter,'appropriate_phase':float(each.phase[y,x])
                            if each.valid[y,x] else None, 'shift_rad':float(exclusion[i,y,x]) if valid[i,y,x] else None}
                           for i,((_,gate),each) in enumerate(zip(full,fitted))]},
    }


def _native_cube(capture,detector,family,gates):
    rows = [observe(capture,detector,i,family) for i,_ in gates]
    counts = np.stack([np.where(row.valid,row.value,0.) for row in rows])
    weights = np.stack([np.divide(1.,row.variance,out=np.zeros(capture.shape),where=row.valid) for row in rows])
    angles = np.array([gate.phase_rad for _,gate in gates])
    return counts,weights,angles


def _harmonic_model(data,weights,angles,order):
    columns = [np.ones(len(angles))]
    for scale in range(1,order+1):
        columns.extend((np.cos(scale*angles),np.sin(scale*angles)))
    matrix = np.column_stack(columns)
    output = np.einsum('nt,nhw,nu->hwtu',matrix,weights,matrix,optimize=True)
    rhs = np.einsum('nt,nhw->hwt',matrix,data*weights,optimize=True)
    info = np.linalg.eigvalsh(output)
    valid = (info[...,0]>1e-10)&(info[...,-1]<info[...,0]*300.)
    stable = np.where(valid[...,None,None],output,np.eye(len(columns)))
    model = np.linalg.solve(stable,rhs[...,None])[...,0]
    fit = np.einsum('nt,hwt->nhw',matrix,model,optimize=True)
    residual = np.sum(weights*(fit-data)**2,axis=0)
    return model,fit,residual,valid


@dataclass(frozen=True)
class Harmonic:
    phase: np.ndarray
    residual: np.ndarray
    secondary: np.ndarray
    model_gain: np.ndarray
    flags: np.ndarray
    records: dict


def harmonic_distortion(capture,options):
    family,cycle,frequency,sources = _gate_selection(capture,options)
    if len(sources)<6:
        raise InputError('Six or more separately observed phase gates are needed to compare first and second harmonics.')
    detector = calibrate(capture,options)
    counts,weights,angles = _native_cube(capture,detector,family,sources)
    first,calculated,old_error,old_support = _harmonic_model(counts,weights,angles,1)
    second,extended,error,measured = _harmonic_model(counts,weights,angles,2)
    primary = np.hypot(second[...,1],second[...,2])
    ratio = np.hypot(second[...,3],second[...,4])/np.maximum(primary,.1)
    minimum = float_value(options.get('minimum_amplitude',38.),'Minimum first-harmonic signal',0.,1e5)
    excess = float_value(options.get('maximum_secondary_fraction',.12),'Second-harmonic distortion warning',.005,5.)
    improved = np.maximum(old_error-error,0.)
    flags = np.zeros(capture.shape,dtype=np.uint16)
    mark(flags,~measured|~old_support,Reason.UNRESOLVED_GEOMETRY)
    mark(flags,primary<minimum,Reason.LOW_OPEN_SIGNAL)
    area = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    mark(flags,~area,Reason.OUTSIDE_REGION)
    expected = np.arctan2(first[...,2],first[...,1])
    phase = circular(np.arctan2(second[...,2],second[...,1])-expected)
    anomalous = (flags==0)&(ratio>excess)&(improved>8.)
    _, count = label(anomalous)
    x,y = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    measured_rows = []
    for i,(_,frame) in enumerate(sources):
        use = weights[i,y,x]>0
        measured_rows.append({'native_gate':frame.public(),'corrected_counts_adu':float(counts[i,y,x]) if use else None,
                              'single_harmonic_counts_adu':float(calculated[i,y,x]) if old_support[y,x] else None,
                              'two_harmonic_counts_adu':float(extended[i,y,x]) if measured[y,x] else None})
    return Harmonic(phase,error,ratio,improved,flags,{'native_cycle':cycle,'frequency_hz':frequency,'camera_family':family,
        'suspect_waveform_pixels':int(np.count_nonzero(anomalous)),'detected_distortion_components':int(count),
        'recorded_distortion_threshold':excess,'single_harmonic_replacement_is_not_adopted':True,
        'original_station':{'column':x,'row':y,'bucket_fit_comparison':measured_rows}})
