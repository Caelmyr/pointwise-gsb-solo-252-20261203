"""Measure gate chronology, phase diversity, and independently present detector time."""

from dataclasses import dataclass
from itertools import pairwise
from math import pi

import numpy as np

from .geometry import Box
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points
from .quadrature import cycle_of, frequency_of


@dataclass(frozen=True)
class Interval:
    start: float
    stop: float
    gates: tuple[int,...]

    @property
    def seconds(self):
        return self.stop-self.start

    def public(self):
        return {'start_s':self.start,'stop_s':self.stop,'duration_s':self.seconds,
                'overlapping_gate_counters':list(self.gates)}


def intervals(gates):
    boundaries = sorted({value for _,gate in gates for value in (gate.start_s,gate.stop_s)})
    result = []
    for left,right in pairwise(boundaries):
        members = tuple(gate.counter for _,gate in gates if gate.start_s<=left and gate.stop_s>=right)
        result.append(Interval(left,right,members))
    return tuple(result)


def _angular_gap(angles):
    window = np.sort(np.mod(angles,2*pi))
    edges = np.concatenate((window,(window[0]+2*pi,))) if len(window) else np.empty(0)
    return float(np.max(np.diff(edges))) if len(edges)>1 else 2*pi


def _condition(mask,orientation):
    named = np.column_stack((np.ones(len(orientation)),np.cos(orientation),np.sin(orientation)))
    normal = np.einsum('nhw,nk,nl->hwkl',mask,named,named,optimize=True)
    eigen = np.linalg.eigvalsh(normal)
    condition = np.divide(eigen[...,2],eigen[...,0],out=np.full(eigen.shape[:2],np.inf),where=eigen[...,0]>1e-10)
    rank = np.count_nonzero(eigen>np.maximum(eigen[...,2,None],1.)*1e-9,axis=-1)
    return condition,rank


def _interval_support(slots, table, crop):
    indices = {gate.counter:i for i,(_,gate) in enumerate(slots)}
    accrued = np.zeros(crop.shape[1:],dtype=float)
    simultaneous = np.zeros_like(accrued)
    current_gap = np.zeros_like(accrued)
    longest = np.zeros_like(accrued)
    count = np.zeros_like(accrued,dtype=np.uint16)
    for one in table:
        support = np.sum(crop[[indices[g] for g in one.gates]],axis=0) if one.gates else count*0
        active = support>0
        simultaneous += (support>1)*one.seconds
        accrued += active*one.seconds
        longest = np.maximum(longest,np.where(active,current_gap,current_gap+one.seconds))
        current_gap = np.where(active,0.,current_gap+one.seconds)
        count = np.maximum(count,support)
    return accrued,simultaneous,longest,count


@dataclass(frozen=True)
class Coverage:
    support: np.ndarray
    total_shutter: np.ndarray
    colliding_shutter: np.ndarray
    longest_gap: np.ndarray
    maximum_simultaneous_gates: np.ndarray
    condition: np.ndarray
    rank: np.ndarray
    maximum_angular_gap: np.ndarray
    flags: np.ndarray
    summary: dict


def measure(capture,options):
    family = options.get('family','camera')
    if family not in ('camera','calibration'):
        raise InputError('Select a physical optical gate family for the timing review.')
    cycle = cycle_of(capture,options,family)
    frequency = frequency_of(capture,options,cycle,family)
    slots = capture.selected_gates(family,cycle=cycle,frequency=frequency)
    if not 1<=len(slots)<=30:
        raise InputError('Choose a cycle containing one to thirty phase gates for this band.')
    selection = Box.parse(options.get('roi'),capture.shape)
    flags = np.zeros(capture.shape,dtype=np.uint16)
    mark(flags,~selection.mask(capture.shape),Reason.OUTSIDE_REGION)
    source = capture.support(family)[[ix for ix,_ in slots]]
    raw = capture.array(family)[[ix for ix,_ in slots]]
    ceiling = capture.sensor['ceiling_adu']
    retained = source & (raw<ceiling)
    orientation = np.array([row.phase_rad for _,row in slots])
    shutter = intervals(slots)
    chronology = shutter[-1].stop-shutter[0].start
    if chronology<=0:
        raise InputError('The measured gate timeline needs a positive duration.')
    period_supported,collisions,longest,simultaneity = _interval_support(slots,shutter,retained)
    condition,rank = _condition(retained,orientation)
    masks = np.einsum('n,nhw->hw',1<<np.arange(len(slots),dtype=np.int64),retained)
    angular = np.full(capture.shape,2*pi)
    distinct,counts = np.unique(masks,return_counts=True)
    if len(distinct)>2500:
        raise InputError('The detector region has more distinct native gate patterns than the timing review supports.')
    record = []
    review_gates = np.arange(len(slots),dtype=np.int64)
    for mask,count in zip(distinct,counts):
        selected = (mask&(1<<review_gates))!=0
        value = _angular_gap(orientation[selected])
        angular[masks==mask] = value
        record.append({'retained_gate_counters':[row.counter for flag,(_,row) in zip(selected,slots) if flag],
                       'native_pixels':int(count), 'largest_measured_phase_gap_deg':float(np.degrees(value))})
    coverage_min = float_value(options.get('minimum_exposed_fraction',.35),'Minimum physically exposed duty',0,1.)
    limit = float_value(options.get('maximum_clock_gap_s',.012),'Maximum unobserved interval in seconds',1e-7,100.)
    valid = (flags==0)&(period_supported>=coverage_min*chronology)&(longest<=limit)&(rank==3)
    x,y = points(options.get('point',[(selection.left+selection.right)//2,(selection.top+selection.bottom)//2]),capture.shape)
    station_gates = [gate.public()|{'has_pixel':bool(keep[y,x]),'code':int(raw[i,y,x])}
                     for i,(keep,(_,gate)) in enumerate(zip(retained,slots))]
    qualified = int(np.count_nonzero(valid))
    return Coverage(valid,period_supported,collisions,longest,simultaneity,condition,rank,np.degrees(angular),flags,{
        'gate_role':family, 'cycle':cycle,'frequency_hz':frequency,'recorded_elapsed_s':chronology,
        'physical_windows':[slot.public() for slot in shutter],
        'true_detector_gate_patterns':sorted(record,key=lambda row:-row['native_pixels']),
        'maximum_allowed_unobserved_gap_s':limit,'minimum_time_support_fraction':coverage_min,
        'qualified_detector_pixels':qualified,'manual_native_station':{'column':x,'row':y,
           'separately_observed_seconds':float(period_supported[y,x]),'native_longest_gap_s':float(longest[y,x]),
           'independent_rank':int(rank[y,x]),'largest_phase_gap_deg':float(np.degrees(angular[y,x])),
           'phase_design_condition':float(condition[y,x]) if np.isfinite(condition[y,x]) else None,
           'original_gates':station_gates,'qualification':bool(valid[y,x])},
    })


def compare_origins(first,second,options):
    if first.input_hash==second.input_hash:
        raise InputError('Select a separately acquired phase-gate schedule.')
    origin = measure(first,options)
    two = {k:v for k,v in options.items() if k not in ('cycle','frequency_hz','point','roi')}
    if 'repeat_cycle' in options:
        two['cycle'] = options['repeat_cycle']
    if 'repeat_frequency_hz' in options:
        two['frequency_hz'] = options['repeat_frequency_hz']
    repeat = measure(second,two)
    if first.shape!=second.shape:
        raise InputError('The two native gate receipts have a different detector extent.')
    a,b = origin.support,repeat.support
    return origin,repeat,np.select((a&b,a&~b,~a&b),(3,1,2),default=0),{
        'primary_timing':origin.summary, 'independent_timing':repeat.summary,
        'only_original_qualified_pixels':int(np.count_nonzero(a&~b)),
        'only_return_qualified_pixels':int(np.count_nonzero(~a&b)),
        'joint_timing_qualified_pixels':int(np.count_nonzero(a&b)),
        'shared_detector_grid_only':True,
    }


def _single_aperture(coverage, expected):
    measured = coverage.total_shutter
    ratio = np.divide(measured,expected,out=np.zeros(measured.shape),where=expected>0)
    return np.clip(ratio,0,1.)


def timing_efficiency(capture,options):
    result = measure(capture,options)
    slots = result.summary['physical_windows']
    total = sum(item['duration_s'] for item in slots if item['overlapping_gate_counters'])
    ratio = _single_aperture(result,total)
    working = ratio[result.flags==0]
    allowed = float_value(options.get('minimum_schedule_efficiency',.85),'Minimum original schedule efficiency',0.,1.)
    return result,ratio,{
        'nominal_distinct_exposure_s':total, 'physically_possible_schedule_efficiency':allowed,
        'actual_native_efficiency_p10':float(np.quantile(working,.1)) if len(working) else None,
        'efficiency_qualified_pixels':int(np.count_nonzero((ratio>=allowed)&(result.flags==0))),
        'timing_record':result.summary,
    }
