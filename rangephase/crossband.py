"""Check distance branch predictions against independently observed modulation bands."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.ndimage import label

from .detector import calibrate
from .geometry import Box
from .instrument import calibrated_phases
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points
from .quadrature import camera_bands, circular, cycle_of
from .ranging import RangeSettings, alias_distance, calculate, phase_gradient, period


@dataclass(frozen=True)
class ValidatedBranch:
    fitted: object
    held_frequency: int
    measured_phase: np.ndarray
    expected_phase: np.ndarray
    residual: np.ndarray
    score: np.ndarray
    hold_flags: np.ndarray
    status: np.ndarray
    summary: dict


def solved_bands(capture, options, secondary=None):
    cycle = cycle_of(capture,options)
    detector = calibrate(capture,options)
    bands = camera_bands(capture,detector,cycle,options)
    return calibrated_phases(capture,detector,bands,options,secondary)


def _withheld_index(responses, options):
    known = [band.frequency_hz for band,_,_,_ in responses]
    index = int_value(options.get('held_frequency_hz',known[-1]),'Physically withheld frequency in hertz',100_000,600_000_000)
    if index not in known:
        raise InputError('The held original band is not part of the acquired frequency list.')
    return known.index(index)


def separate_band(capture,options,reference=None):
    source = solved_bands(capture,options,reference)
    if len(source)<3:
        raise InputError('An independent modulation wave check needs at least three different physically observed bands.')
    ix = _withheld_index(source,options)
    withheld,arrive,accepted,model = source[ix]
    training = tuple(data for i,data in enumerate(source) if i!=ix)
    requirements = RangeSettings.read(options)
    if requirements.minimum_bands>len(training):
        raise InputError('At least one actual band must be available after the fitting requirements are met.')
    fit = calculate(training,requirements)
    gradient = phase_gradient(withheld.frequency_hz)
    predict = circular(fit.distance * gradient)
    error = circular(arrive-predict)
    sigma = np.hypot(withheld.phase_sd,fit.sd*gradient)
    normalized = np.divide(error,sigma,out=np.zeros_like(error),where=np.isfinite(sigma)&(sigma>0))
    limit = float_value(options.get('held_band_limit_sigma',3.5),'Maximum independent band discrepancy in sigma',.6,20.)
    field = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    flags = fit.flags.copy()
    mark(flags,~accepted,Reason.PARTNER_MISSING)
    mark(flags,~field,Reason.OUTSIDE_REGION)
    status = np.select(((flags==0)&(np.abs(normalized)<=limit),(flags==0)&(np.abs(normalized)>limit),
                        fit.valid&~accepted&field,~fit.valid&accepted&field),(1,2,3,4),default=0)
    bands = fit.provenance()
    x,y = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    _,failed_groups = label(status==2)
    return ValidatedBranch(fit,withheld.frequency_hz,arrive,predict,error,normalized,flags,status,{
        'range_fit_excludes_withheld_band':True,'independent_original_band':withheld.provenance(),
        'independent_band_temperature_reference':model.public() if model else None,'fitting_range_provenance':bands,
        'maximum_independent_error_sigma':limit,'valid_original_band_return_pixels':int(np.count_nonzero(flags==0)),
        'independent_failures_as_measured':int(np.count_nonzero(status==2)),'failed_components':int(failed_groups),
        'return_classes':{'0':'No common evidence','1':'Physical branch confirmed','2':'Original response conflicts',
                          '3':'Only fitting range supplied','4':'Only return frequency supplied'},
        'independent_native_station':{'column':x,'row':y,'fitted_distance_m':float(fit.distance[y,x]) if fit.valid[y,x] else None,
            'second_stage_observed_phase_rad':float(arrive[y,x]) if accepted[y,x] else None,
            'expected_independent_phase_rad':float(predict[y,x]) if fit.valid[y,x] else None,
            'held_phase_residual_rad':float(error[y,x]) if flags[y,x]==0 else None,'conclusion':int(status[y,x]),
            'native_fit_candidates':fit.at(x,y)},
    })


def local_alias_catalog(capture, options, reference=None):
    pool = solved_bands(capture,options,reference)
    expected = RangeSettings.read(options)
    selected = Box.parse(options.get('roi'),capture.shape)
    if selected.pixel_count>20_000:
        raise InputError('Limit the simultaneous coverage comparison to at most 20,000 native detector sites.')
    x,y = points(options.get('point',[(selected.left+selected.right)//2,(selected.top+selected.bottom)//2]),capture.shape)
    sources = [item[0].frequency_hz for item in pool]
    if not 2<=len(pool)<=6:
        raise InputError('Pairwise alias inspection needs between two and six independently acquired bands.')
    admitted = np.stack([item[2] for item in pool])
    shape = capture.shape
    viable_groups = np.zeros(shape,dtype=np.int16)
    resolved_groups = np.zeros(shape,dtype=np.int16)
    known_low = np.full(shape,np.inf)
    known_high = np.full(shape,-np.inf)
    bound = np.array(selected.mask(shape),dtype=bool)
    raw_periods = np.stack([np.full(shape,period(item)) for item in sources])
    largest_period = np.max(np.where(admitted,raw_periods,0.),axis=0)
    receipts = []
    pair_config = RangeSettings(expected.near,expected.far,2,expected.maximum_residual,expected.minimum_margin,
                                expected.maximum_trials)
    for i,j in combinations(range(len(pool)),2):
        first,second = sources[i],sources[j]
        covers = admitted[i]&admitted[j]&bound
        candidates = calculate((pool[i],pool[j]),pair_config)
        resolved = covers&candidates.valid
        known_low = np.minimum(known_low,np.where(resolved,candidates.distance,np.inf))
        known_high = np.maximum(known_high,np.where(resolved,candidates.distance,-np.inf))
        viable_groups += covers
        resolved_groups += resolved
        receipts.append({'original_modulation_pair_hz':[first,second],
                         'physical_joint_unambiguous_period_m':alias_distance((first,second)),
                         'individually_supported_phasors':int(covers.sum()),'physical_pair_resolved_pixels':int(resolved.sum()),
                         'example_native_range_m':float(candidates.distance[y,x]) if resolved[y,x] else None,
                         'physical_pair_candidates_here':candidates.at(x,y,3)})
    disagreement = np.full(shape,np.nan)
    np.subtract(known_high,known_low,out=disagreement,where=resolved_groups>=2)
    limit = float_value(options.get('maximum_consistent_pair_spread_m',.15),'Maximum pair-only branch dispersion',.01,9.)
    uncertain = (resolved_groups>=2)&(disagreement>limit)
    flags = np.zeros(shape,dtype=np.uint16)
    mark(flags,~bound,Reason.OUTSIDE_REGION)
    mark(flags,resolved_groups<2,Reason.PARTNER_MISSING)
    return viable_groups,resolved_groups,disagreement,largest_period,flags,{
        'native_station':[x,y],'original_pairwise_fits':receipts,
        'maximum_pair_branch_disagreement_m':limit,'measured_disagreeing_pair_choices':int(uncertain.sum()),
        'native_region_ltrb':selected.as_list(),'pairs_require_shared_acquisition_grid':True,
        'retained_physical_frequency_rows':[item[0].provenance() for item in pool],
    }


def frequency_support_transfer(capture, returned, options):
    first = solved_bands(capture,options)
    next_opts = {a:b for a,b in options.items() if a not in ('cycle','frequencies_hz')}
    if 'repeat_cycle' in options:
        next_opts['cycle'] = options['repeat_cycle']
    follow = solved_bands(returned,next_opts)
    if capture.shape!=returned.shape or capture.sensor!=returned.sensor:
        raise InputError('Bands of separately captured sources do not share a native instrument grid.')
    a = {item[0].frequency_hz:item for item in first}
    b = {item[0].frequency_hz:item for item in follow}
    agreed = sorted(set(a)&set(b))
    if not agreed:
        raise InputError('These visits have no separately recorded frequency in common.')
    first_total = np.sum([item[2] for item in a.values()],axis=0)
    next_total = np.sum([item[2] for item in b.values()],axis=0)
    common = np.stack([a[f][2]&b[f][2] for f in agreed])
    measured = common.sum(axis=0)
    phase_pairs = np.stack([circular(b[f][1]-a[f][1]) for f in agreed])
    norm = np.sqrt(np.sum(np.where(common,phase_pairs**2,0.),axis=0)/np.maximum(measured,1))
    flags = np.zeros(capture.shape,dtype=np.uint16)
    mark(flags,measured==0,Reason.PARTNER_MISSING)
    return first_total,next_total,measured,norm,flags,{
        'independent_first_bands_hz':sorted(a),'independent_returned_bands_hz':sorted(b),'common_only_hz':agreed,
        'common_support_for_bands':[{'frequency_hz':f,'native_common_pixels':int(mask.sum())}
                                    for f,mask in zip(agreed,common)],
        'some_common_phasor_pixels':int(np.count_nonzero(measured)),
        'fitting_new_ranges':False,
    }
