"""Propagate measured phase confidence into absolute range and optical decision limits."""

from dataclasses import dataclass
from math import pi

import numpy as np
from scipy.stats import chi2, norm

from .detector import calibrate
from .geometry import Box
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points
from .quadrature import circular
from .ranging import extract, phase_gradient


@dataclass(frozen=True)
class IntervalMap:
    estimate: object
    low: np.ndarray
    high: np.ndarray
    total_sd: np.ndarray
    thermal_sd: np.ndarray
    nonlocal_candidates: np.ndarray
    flags: np.ndarray
    summary: dict


def _variance_breakdown(range_result, floor):
    support_weight = []
    systematic_weight = []
    for band,phase,support,thermal in range_result.corrected:
        gradient = phase_gradient(band.frequency_hz)
        phase_variance = np.maximum(band.phase_sd**2,floor**2)
        native_weight = np.where(support,1/phase_variance,0.)
        residual_scale = thermal.rms if thermal is not None else 0.
        support_weight.append(native_weight*gradient**2)
        systematic_weight.append(native_weight*gradient*max(residual_scale,0.))
    native = np.sum(support_weight,axis=0)
    separate = np.sqrt(np.sum(np.square(systematic_weight),axis=0))
    thermal_sd = np.divide(separate,native,out=np.zeros(native.shape),where=native>0)
    phase_sd = np.sqrt(np.divide(1.,native,out=np.zeros(native.shape),where=native>0))
    return phase_sd,thermal_sd


def _covered_modes(result,confidence):
    delta = float(chi2.ppf(confidence,df=1))
    minimum = np.min(result.trial_cost,axis=0)
    alternative = result.trial_cost <= minimum[None]+delta
    alternative &= np.isfinite(result.trial_cost)
    distance = result.trial_distances
    low = np.min(np.where(alternative,distance,np.inf),axis=0)
    high = np.max(np.where(alternative,distance,-np.inf),axis=0)
    spread = np.zeros(low.shape)
    np.subtract(high,low,out=spread,where=alternative.any(axis=0))
    return spread,alternative,delta


def measure_interval(capture,options,reference=None):
    fitted = extract(capture,calibrate(capture,options),options,reference)
    shape = capture.shape
    confidence = float_value(options.get('range_confidence',.95),'Conditional fitted range confidence',.55,.9998)
    level = float_value(options.get('phase_noise_floor_rad',.023),'Minimum independent phase noise',.002,.2)
    native,systematic = _variance_breakdown(fitted,level)
    total = np.hypot(native,systematic)
    z = float(norm.ppf((1+confidence)/2))
    spread,alternative,delta = _covered_modes(fitted,confidence)
    low = np.maximum(fitted.settings.near,fitted.distance-z*total)
    high = np.minimum(fitted.settings.far,fitted.distance+z*total)
    mask = Box.parse(options.get('roi'),shape).mask(shape)
    alternative_bound = float_value(options.get('additional_branch_span_m',.07),'Maximum separation to a competing branch',.009,10.)
    flags = fitted.flags.copy()
    mark(flags,~mask,Reason.OUTSIDE_REGION)
    mark(flags,spread>alternative_bound,Reason.UNRESOLVED_GEOMETRY)
    station = points(options.get('point',[shape[1]//2,shape[0]//2]),shape)
    x,y = station
    report = {'confidence_level':confidence,'threshold_normal_quantile':z,'model_delta_chi_square':delta,
              'range_interval_is_conditional_on_static_single_path_model':True,'native_readout_phase_floor_rad':level,
              'minimum_separation_to_show_second_branch_m':alternative_bound,
              'station':{'native_column_row':[x,y],'interval_m':[float(low[y,x]),float(high[y,x])] if flags[y,x]==0 else None,
                         'calibrated_range_m':float(fitted.distance[y,x]) if fitted.valid[y,x] else None,
                         'estimated_standard_deviation_m':float(total[y,x]) if fitted.valid[y,x] else None,
                         'independent_read_noise_sd_m':float(native[y,x]) if fitted.valid[y,x] else None,
                         'thermal_reference_component_sd_m':float(systematic[y,x]) if fitted.valid[y,x] else None,
                         'likelihood_compatible_branch_count':int(alternative[:,y,x].sum()),'native_fit_candidates':fitted.at(x,y)},
              'interval_supported_pixels':int(np.count_nonzero(flags==0)),
              'independently_reportable_fit_pixels':int(np.count_nonzero(fitted.valid&mask)),
              'remaining_interpretation':fitted.provenance()}
    return IntervalMap(fitted,low,high,total,systematic,spread,flags,report)


def physical_limits(capture,options,reference=None):
    interval = measure_interval(capture,options,reference)
    floor = float_value(options.get('accepted_near_m',1.4),'Near board distance limit',0.,198.)
    ceiling = float_value(options.get('accepted_far_m',8.8),'Far board distance limit',floor+.01,200.)
    supported = interval.flags==0
    contained = (interval.low>=floor)&(interval.high<=ceiling)&supported
    outside = ((interval.high<floor)|(interval.low>ceiling))&supported
    straddled = supported&~contained&~outside
    discrimination = np.select((contained,outside,straddled),(1,2,3),default=0)
    return interval,discrimination,{
        'admissible_room_range_m':[floor,ceiling],'confidence_level':interval.summary['confidence_level'],
        'entire_interval_inside':int(contained.sum()),'entire_interval_outside':int(outside.sum()),
        'physical_edge_inside_interval':int(straddled.sum()),'unknown_interval':int((~supported).sum()),
        'result_codes':{'0':'Unavailable','1':'Supported interval inside','2':'Supported interval outside','3':'Interval covers a boundary'},
        'range_interval_record':interval.summary,
    }


def local_sensitivity(capture, options, reference=None):
    fitted = extract(capture,calibrate(capture,options),options,reference)
    limit = int_value(options.get('phase_step_trials',25),'Local perturbation samples',7,81)
    span = float_value(options.get('range_perturbation_m',.2),'Range deviation investigated around each estimate',.007,3.)
    threshold = float_value(options.get('sensitivity_fit_loss',2.),'Allowed increase in observed phase residual',.1,40.)
    offsets = np.linspace(-span,span,limit)
    low = np.full(capture.shape,np.inf)
    high = np.full(capture.shape,-np.inf)
    best = np.min(fitted.trial_cost,axis=0)
    for shift in offsets:
        room_range = fitted.distance+shift
        cost = np.zeros(capture.shape)
        for band,phase,valid,model in fitted.corrected:
            residual = circular(phase-room_range*phase_gradient(band.frequency_hz))
            weight = np.where(valid,1./np.maximum(band.phase_sd,.023)**2,0.)
            cost += weight*residual*residual
        nearby = fitted.valid&(cost<=best+threshold)
        np.minimum(low,shift,out=low,where=nearby)
        np.maximum(high,shift,out=high,where=nearby)
    flags = fitted.flags.copy()
    mark(flags,~np.isfinite(low),Reason.CALIBRATION_LIMIT)
    micro = np.zeros(capture.shape)
    np.subtract(high,low,out=micro,where=flags==0)
    return micro,flags,{'local_range_perturbation_m':span,'measured_deviations_tried':limit,
                       'admitted_loss_increase':threshold,'local_admissible_range_pixels':int(np.count_nonzero(flags==0))}
