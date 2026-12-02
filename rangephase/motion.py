"""Check whether sequential phase gates can describe one physical range at a pixel."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.ndimage import label

from .detector import calibrate, observe
from .layers import Reason, mark
from .native import InputError, float_value, int_value, key_value, points
from .quadrature import circular, cycle_of, fit_bank, frequency_of
from .ranging import extract, phase_gradient


@dataclass(frozen=True)
class GateGroups:
    early: tuple
    late: tuple
    first_start: float
    last_stop: float
    separation_s: float
    maximum_internal_gap_s: float

    def public(self):
        return {'early_originals':[n.public() for _,n in self.early],
                'late_originals':[n.public() for _,n in self.late],
                'first_exposure_start_s':self.first_start,'last_exposure_stop_s':self.last_stop,
                'mean_group_midpoint_delta_s':self.separation_s,
                'largest_internal_unobserved_gap_s':self.maximum_internal_gap_s}


def gate_groups(capture,frequency,cycle,options):
    originals = capture.selected_gates('camera',cycle=cycle,frequency=frequency)
    if len(originals)<6:
        raise InputError('Six or more recorded phase gates are required to examine early and late evidence separately.')
    split = int_value(options.get('split_after_gate',len(originals)//2),'Split after number of original gates',3,len(originals)-3)
    early = originals[:split]
    late = originals[split:]
    gap = max((max(0., b.start_s-a.stop_s) for (_,a),(_,b) in pairwise(originals)),default=0.)
    displacement = np.mean([g.mid_s for _,g in late])-np.mean([g.mid_s for _,g in early])
    if displacement<=0:
        raise InputError('The two selected original groups have no independent later observation time.')
    return GateGroups(early,late,early[0][1].start_s,max(gate.stop_s for _,gate in originals),float(displacement),float(gap))


def _structural_gate_information(capture,signal,originals):
    clock = np.array([gate.mid_s for _,gate in originals])
    angles = np.array([gate.phase_rad for _,gate in originals])
    span = clock.max()-clock.min()
    if span<=1e-8:
        raise InputError('Sequential-gate motion needs distinct recorded shutter windows.')
    times = (clock-np.mean(clock))/span
    designs = np.column_stack((np.ones(len(clock)),np.cos(angles),np.sin(angles),times))
    weights = []
    corrected = []
    for index,_ in originals:
        slot = observe(capture,signal,index)
        weights.append(np.divide(1.,slot.variance,out=np.zeros(capture.shape),where=slot.valid))
        corrected.append(np.where(slot.valid,slot.value,0.))
    return designs,np.stack(weights),np.stack(corrected),float(span)


def _weighted_model(designs,weights,corrected):
    plane = np.einsum('nk,nhw,nl->hwkl',designs,weights,designs,optimize=True)
    rhs = np.einsum('nk,nhw->hwk',designs,weights*corrected,optimize=True)
    stats = np.linalg.eigvalsh(plane)
    any_real = (stats[...,0]>1e-12) & (stats[...,-1]<stats[...,0]*1e5)
    dimension = designs.shape[1]
    bounded = np.where(any_real[...,None,None],plane,np.eye(dimension))
    model = np.linalg.solve(bounded,rhs[...,None])[...,0]
    prediction = np.einsum('nk,hwk->nhw',designs,model,optimize=True)
    error = np.sum(weights*(prediction-corrected)**2,axis=0)
    detector_sd = np.sqrt(np.maximum(np.linalg.inv(bounded)[...,-1,-1],0.))
    return model,error,any_real,detector_sd


def train_motion(capture,detector,frequency,cycle,options):
    actual = capture.selected_gates('camera',frequency=frequency,cycle=cycle)
    if len(actual)<5:
        raise InputError('At least five actual sequential gates are needed to test a competing time slope.')
    design,weights,values,width = _structural_gate_information(capture,detector,actual)
    ordinary,error0,valid0,_ = _weighted_model(design[:,:3],weights,values)
    trend,error1,valid1,trend_sd = _weighted_model(design,weights,values)
    support = (weights>0).sum(axis=0)
    slope = trend[...,3]/width
    increase = np.maximum(error0-error1,0.)
    time_evidence = valid0 & valid1 & (support>=5)
    return {'ordinary_model':ordinary,'trend_model':trend,'corrected_slope_per_s':slope,
            'slope_sd_per_s':trend_sd/width,'fit_gain_chi2':increase,'linear_trend_supported':time_evidence,
            'compared_gate_count':support, 'actual_span_s':width,'actual_gates':actual}


def _gate_table(capture,calibration,gates,x,y):
    readings = []
    for index,gate in gates:
        observed = observe(capture,calibration,index)
        supported = bool(observed.valid[y,x])
        readings.append(gate.public()|{'detector_column':x,'detector_row':y,'raw_adu':int(observed.raw[y,x]),
                           'calibrated_adu':float(observed.value[y,x]) if supported else None,'used':supported})
    return readings


@dataclass(frozen=True)
class MotionResult:
    disjoint_distance_change: np.ndarray
    comparison_flags: np.ndarray
    early_residual: np.ndarray
    late_residual: np.ndarray
    early_flags: np.ndarray
    late_flags: np.ndarray
    drift_slope: np.ndarray
    slope_gain: np.ndarray
    slope_flags: np.ndarray
    region_codes: np.ndarray
    displacement_flag: np.ndarray
    records: dict


def measure(capture,options):
    camera_cycle = cycle_of(capture,options)
    frequency = frequency_of(capture,options,camera_cycle)
    physical = gate_groups(capture,frequency,camera_cycle,options)
    calibration = calibrate(capture,options)
    early = fit_bank(capture,calibration,'camera',frequency,camera_cycle,options,[i for i,_ in physical.early])
    late = fit_bank(capture,calibration,'camera',frequency,camera_cycle,options,[i for i,_ in physical.late])
    difference = circular(late.phase-early.phase)/phase_gradient(frequency)
    flags = early.flags|late.flags
    spread = np.hypot(early.phase_sd,late.phase_sd)/phase_gradient(frequency)
    threshold = float_value(options.get('motion_threshold_m',.125),'Physical disagreement in metres',.004,3.)
    sigma_scale = float_value(options.get('motion_uncertainty_factor',3.5),'Required independent uncertainty multiples',.5,8.)
    probable = (flags==0) & (np.abs(difference)>np.maximum(threshold,sigma_scale*spread))
    trend = train_motion(capture,calibration,frequency,camera_cycle,options)
    slope_flags = np.zeros(capture.shape,dtype=np.uint16)
    mark(slope_flags,~trend['linear_trend_supported'],Reason.UNRESOLVED_GEOMETRY)
    slopes = trend['corrected_slope_per_s']
    gain = trend['fit_gain_chi2']
    marker = gain>float_value(options.get('minimum_motion_fit_gain',9.),'Minimum time-model fit improvement',1.,200.)
    evidence = ((probable&marker), (probable&~marker), (~probable&marker)&(slope_flags==0))
    codes = np.select(evidence,(3,2,1),default=0)
    x,y = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    _,n_components = label(probable)
    records = physical.public() | {'frequency_hz':frequency,'cycle':camera_cycle,'sequential_group_difference_limit_m':threshold,
              'phase_comparison_is_periodic':True, 'group_disagreement_pixels':int(probable.sum()),
              'group_disagreement_regions':int(n_components),'linearity_evidence_pixels':int((marker&(slope_flags==0)).sum()),
              'station':{'native_column_row':[x,y],'observed_gates':_gate_table(capture,calibration,physical.early+physical.late,x,y),
                         'early_fit_valid':bool(early.valid[y,x]),'late_fit_valid':bool(late.valid[y,x]),
                         'periodic_range_delta_m':float(difference[y,x]) if flags[y,x]==0 else None,
                         'time_model_gain':float(gain[y,x]) if slope_flags[y,x]==0 else None},
              'evidence_codes':{'0':'No threshold crossed','1':'Original trend model gains support',
                                '2':'Early and late gate fit diverge','3':'Independent gate fits and time trend both disagree'}}
    return MotionResult(difference,flags,early.residual,late.residual,early.flags,late.flags,slopes,gain,slope_flags,
                        codes,probable,records)


def across_cycles(capture,options):
    early = cycle_of(capture,options)
    cycles = capture.cycles()
    if len(cycles)<2:
        raise InputError('Compare two physically recorded complete cycles in this observation.')
    late = key_value(options.get('late_cycle',next(name for name in cycles if name!=early)),'Original comparison cycle')
    if late==early or late not in cycles:
        raise InputError('Choose another actual gate cycle.')
    calibration = calibrate(capture,options)
    first = extract(capture,calibration,options|{'cycle':early})
    second = extract(capture,calibration,options|{'cycle':late})
    flags = first.flags|second.flags
    limit = float_value(options.get('maximum_cycle_change_m',.12),'Maximum same-scene distance change',.01,100.)
    delta = second.distance-first.distance
    equivalent = (np.abs(delta)<=limit)&(flags==0)
    different = (~equivalent)&(flags==0)
    first_clock = [gate for gate in capture.gates['camera'] if gate.cycle==early]
    second_clock = [gate for gate in capture.gates['camera'] if gate.cycle==late]
    separation = float(np.mean([g.mid_s for g in second_clock])-np.mean([g.mid_s for g in first_clock]))
    if abs(separation)<1e-9:
        raise InputError('The original two cycles are not separated in measured time.')
    return first,second,flags,delta,np.where(flags==0,np.where(different,2,1),0),{
        'first_cycle':early,'second_cycle':late,'original_cycle_midpoint_difference_s':separation,
        'range_change_limit_m':limit,'consistent_pixel_count':int(equivalent.sum()),'changed_pixel_count':int(different.sum()),
        'range_change_sign':'second cycle minus first cycle','cross_cycle_speed_m_s_is_ray_rate':True}
