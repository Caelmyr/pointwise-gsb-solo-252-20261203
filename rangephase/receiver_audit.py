"""Audit detector and reference stability against genuinely withheld 16-bit frames."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter

from .detector import MAD_SCALE, calibrate, robust_median
from .geometry import Box
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points


@dataclass(frozen=True)
class HoldoutReference:
    raw: np.ndarray
    model: np.ndarray
    error: np.ndarray
    normalized_error: np.ndarray
    flags: np.ndarray
    status: np.ndarray
    report: dict


def _held_frame(capture,family,options):
    clocks = capture.gates.get(family,())
    if len(clocks)<4:
        raise InputError('A detector return needs at least three training images and one genuinely held original.')
    requested = int_value(options.get('independent_reference_counter',clocks[-1].counter),'Held original reference counter',0,2**45)
    indexes = [i for i,gate in enumerate(clocks) if gate.counter==requested]
    if len(indexes)!=1:
        raise InputError('The withheld reference gate is absent from this original family.')
    item = indexes[0]
    return item,clocks[item]


def _independent_coverage(capture,family,held):
    raw = capture.array(family)
    original = capture.support(family) & (raw<capture.sensor['ceiling_adu'])
    retained = np.arange(len(raw))!=held
    data = np.where(original[retained],raw[retained],np.nan)
    count = original[retained].sum(axis=0)
    return data,count,retained,original[held]


def _model_per_duration(data, intervals, duration, dark, board_family):
    if board_family=='dark':
        predicted = robust_median(data)
        indirect = MAD_SCALE*robust_median(np.abs(data-predicted))
        return predicted,indirect
    rate = (data-dark)/intervals[:,None,None]
    slope = robust_median(rate)
    noise = MAD_SCALE*robust_median(np.abs(rate-slope))
    return dark+slope*duration,noise*duration


def held_reference(capture,options):
    family = options.get('family','flat')
    if family not in ('dark','flat'):
        raise InputError('Choose an independently recorded dark or flat reference family.')
    held,gate = _held_frame(capture,family,options)
    data,n,training,mask = _independent_coverage(capture,family,held)
    actual,sup= capture.frame(held,family)
    durations = np.array([one.duration_s for one,use in zip(capture.gates[family],training) if use])
    detector = calibrate(capture,options) if family=='flat' else None
    dark = detector.dark if detector else 0.
    modeled,scatter = _model_per_duration(data,durations,gate.duration_s,dark,family)
    differ = actual-modeled
    additive_noise = np.sqrt(np.maximum(modeled-dark,0.)) if family=='flat' else np.zeros(capture.shape)
    sensor = capture.sensor['read_noise_adu']
    expected_std = np.sqrt(scatter**2+sensor**2+additive_noise**2)
    scaled = np.divide(differ,expected_std,out=np.zeros(capture.shape),where=np.isfinite(expected_std)&(expected_std>0))
    area = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    flags = np.zeros(capture.shape,dtype=np.uint16)
    mark(flags,~area,Reason.OUTSIDE_REGION)
    mark(flags,~sup,Reason.MISSING_FRAME)
    mark(flags,sup&~mask,Reason.CODE_AT_CEILING)
    mark(flags,n<3,Reason.PARTNER_MISSING)
    if detector:
        mark(flags,~detector.dark_valid,Reason.MISSING_DARK)
    stable = flags==0
    threshold = float_value(options.get('held_reference_limit_sigma',4.),'Independent detector reference agreement',.5,20.)
    decision = np.select((stable&(np.abs(scaled)<=threshold),stable&(np.abs(scaled)>threshold)),(1,2),default=0)
    x,y = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    support_count = int(stable.sum())
    report = {'original_reference_family':family,'excluded_original_counter':gate.counter,'original_reference':gate.public(),
              'training_source_gate_counters':[n.counter for n,b in zip(capture.gates[family],training) if b],
              'original_holdout_supported_pixels':support_count,'holdout_error_limit_sigma':threshold,
              'accepted_holdout_pixels':int(np.count_nonzero(decision==1)),
              'measured_detector_reference_bias_adu':float(np.median(differ[stable])) if support_count else None,
              'station':{'native_column_row':[x,y],'observed_original_code':int(actual[y,x]),'present':bool(mask[y,x]),
                         'calculated_reference_code':float(modeled[y,x]) if stable[y,x] else None,
                         'signed_independent_reference_error_sigma':float(scaled[y,x]) if stable[y,x] else None}}
    return HoldoutReference(actual,modeled,differ,scaled,flags,decision,report)


def _robust_outliers(center,difference,valid,limit):
    finite = difference[valid]
    if not len(finite):
        return np.zeros(center.shape,dtype=bool),None,None
    central = float(np.median(finite))
    scale = float(1.4826022185*np.median(np.abs(finite-central)))
    threshold = max(scale*limit,.008)
    return valid&(np.abs(difference-central)>threshold),central,threshold


def fixed_spatial_structure(capture,options):
    calibrated = calibrate(capture,options)
    size = int_value(options.get('reference_neighborhood',9),'Receiver neighborhood diameter',3,31)
    if size%2==0:
        raise InputError('Choose an odd pixel diameter for the centered receiver neighborhood.')
    area = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    direct = area&calibrated.flat_valid&calibrated.dark_valid
    sharp = median_filter(calibrated.flat,size=size,mode='nearest')
    stationary = median_filter(calibrated.dark,size=size,mode='nearest')
    ratios = (calibrated.flat-sharp)/np.maximum(sharp,1e-9)
    offsets = calibrated.dark-stationary
    std = float_value(options.get('receiver_outlier_multiplier',6.),'Allowed robust neighborhood scale',2.,15.)
    gain_mismatch,mean_gain,gain_threshold = _robust_outliers(calibrated.flat,ratios,direct,std)
    dark_mismatch,mean_dark,dark_threshold = _robust_outliers(calibrated.dark,offsets,direct,std)
    flags = np.zeros(capture.shape,dtype=np.uint16)
    mark(flags,~area,Reason.OUTSIDE_REGION)
    mark(flags,~calibrated.dark_valid,Reason.MISSING_DARK)
    mark(flags,~calibrated.flat_valid,Reason.MISSING_OPEN)
    code = np.uint8(gain_mismatch)+2*np.uint8(dark_mismatch)
    return ratios,offsets,code,flags,{'measured_receiver_neighborhood_px':size,
        'flat_response_residual_median':mean_gain,'dark_residual_median_adu':mean_dark,
        'effective_robust_gain_threshold':gain_threshold,'effective_robust_dark_threshold_adu':dark_threshold,
        'gain_outlier_pixels':int(gain_mismatch.sum()),'offset_outlier_pixels':int(dark_mismatch.sum()),
        'dark_and_gain_outliers':int(np.count_nonzero(code==3)),
        'distinct_original_counts':{'flat':len(capture.gates['flat']),'dark':len(capture.gates['dark'])},
        'original_gain_and_offset_remain_available':True}


def _shape_statistics(raw, valid, coordinate, ceiling):
    covered = int(valid.sum())
    clipped = valid&(raw>=ceiling)
    measurements = raw[valid&~clipped]
    return {'coordinate':coordinate,'number_of_measured_codes':covered,'number_of_clipped_codes':int(clipped.sum()),
            'minimum_adu':int(measurements.min()) if len(measurements) else None,
            'median_adu':float(np.median(measurements)) if len(measurements) else None,
            'maximum_adu':int(measurements.max()) if len(measurements) else None}


def saturation_inventory(capture,options):
    family = options.get('family','camera')
    if family not in capture.gates:
        raise InputError('Choose a recorder family with present native originals.')
    counts = capture.array(family)
    source_mask = capture.support(family)
    ceiling = capture.sensor['ceiling_adu']
    area = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    valid = source_mask&area
    total = valid.sum(axis=0)
    saturated = (valid&(counts>=ceiling)).sum(axis=0)
    floor = (valid&(counts==0)).sum(axis=0)
    censored = saturated+floor
    density = np.divide(censored,total,out=np.zeros(capture.shape),where=total>0)
    flags = np.zeros(capture.shape,dtype=np.uint16)
    mark(flags,~area,Reason.OUTSIDE_REGION)
    mark(flags,total==0,Reason.MISSING_FRAME)
    x,y = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    frames = [_shape_statistics(plane,use,gate.counter,ceiling)|{'original_gate':gate.public()}
              for plane,use,gate in zip(counts,valid,capture.gates[family])]
    return total,saturated,floor,density,flags,{'recorder_families_inspected':family,'declared_adc_ceiling_adu':ceiling,
             'original_exposed_codes':int(total.sum()),'saturated_original_codes':int(saturated.sum()),
             'underflow_codes':int(floor.sum()),'observed_adc_brackets_by_frame':frames,
             'original_station':{'coordinates':[x,y],'sampling_density':float(density[y,x]) if total[y,x]>0 else None,
                  'raw_clipped_counters':[gate.counter for gate,raw,use in zip(capture.gates[family],counts,valid)
                                          if bool(use[y,x]) and raw[y,x]>=ceiling]}}
