"""Per-pixel periodic range and ambiguity-qualified multifrequency distance."""

from dataclasses import dataclass
from functools import reduce
from math import gcd, pi

import numpy as np

from .instrument import calibrated_phases
from .layers import Reason, mark
from .native import SPEED_OF_LIGHT, InputError, float_value, int_value
from .quadrature import camera_bands, circular, cycle_of


def period(frequency_hz):
    return SPEED_OF_LIGHT/(2*frequency_hz)


def phase_gradient(frequency_hz):
    return 2*pi/period(frequency_hz)


def principal_range(phase, frequency):
    return (phase%(2*pi))/phase_gradient(frequency)


def alias_distance(frequencies):
    return period(reduce(gcd, (int(freq) for freq in frequencies)))


@dataclass(frozen=True)
class RangeSettings:
    near: float
    far: float
    minimum_bands: int
    maximum_residual: float
    minimum_margin: float
    maximum_trials: int

    @classmethod
    def read(cls, options):
        near = float_value(options.get('near_m', .10),'Minimum range in metres',0.,199.)
        far = float_value(options.get('far_m', 12.),'Maximum range in metres',near,200.)
        if far-near<.02:
            raise InputError('Choose a physical range wider than two centimetres.')
        return cls(near,far,
                   int_value(options.get('minimum_frequencies',2),'Minimum independent frequencies',2,10),
                   float_value(options.get('maximum_range_residual',3.2),'Maximum weighted phase residual',.25,20),
                   float_value(options.get('minimum_candidate_margin',9.),'Minimum squared-error separation',0.,1e4),
                   int_value(options.get('maximum_range_trials',96),'Maximum cycle trials',12,220))


@dataclass(frozen=True)
class RangeResult:
    distance: np.ndarray
    sd: np.ndarray
    residual: np.ndarray
    margin: np.ndarray
    count: np.ndarray
    alternatives: np.ndarray
    flags: np.ndarray
    trial_distances: np.ndarray
    trial_cost: np.ndarray
    settings: RangeSettings
    corrected: tuple

    @property
    def valid(self):
        return self.flags==0

    def at(self, column, row, limit=6):
        values = self.trial_distances[:,row,column]
        costs = self.trial_cost[:,row,column]
        order = np.argsort(costs,kind='stable')[:limit]
        return [{'distance_m':float(values[index]),'squared_normalized_phase_error':float(costs[index])}
                for index in order if np.isfinite(costs[index])]

    def provenance(self):
        return {
            'searched_range_m':[self.settings.near,self.settings.far],
            'physical_modulation_bands':[one[0].frequency_hz for one in self.corrected],
            'common_exact_alias_interval_m':alias_distance([one[0].frequency_hz for one in self.corrected]),
            'required_modulation_bands':self.settings.minimum_bands,
            'resolved_pixels':int(self.valid.sum()),
            'available_ambiguous_candidates':int(np.count_nonzero(self.alternatives>1)),
            'fit_acceptance_maximum_residual':self.settings.maximum_residual,
            'fit_acceptance_minimum_candidate_margin':self.settings.minimum_margin,
            'native_gate_support':[band.provenance() for band,_,_,_ in self.corrected],
            'thermal_phase_calibration':[model.public() for _,_,_,model in self.corrected if model],
        }


def _stack_phase(corrected):
    frequencies = np.array([row[0].frequency_hz for row in corrected],dtype=float)
    gradients = phase_gradient(frequencies)[:,None,None]
    phases = np.stack([row[1] for row in corrected])
    support = np.stack([row[2] for row in corrected])
    sigma = np.stack([row[0].phase_sd for row in corrected])
    weights = np.where(support,1/np.maximum(sigma,.023)**2,0.)
    return frequencies,gradients,phases,support,weights


def _choose_anchor(frequencies, phases, support):
    every_period = period(frequencies)[:,None,None]
    wrap = phases%(2*pi)*every_period/(2*pi)
    ranking = np.where(support,frequencies[:,None,None],-1.)
    highest = np.argmax(ranking,axis=0)[None,...]
    start = np.take_along_axis(wrap,highest,axis=0)[0]
    own_period = np.take_along_axis(np.broadcast_to(every_period,wrap.shape),highest,axis=0)[0]
    return start,own_period


def _cycles(origin, step, settings):
    allowed = int(np.ceil((settings.far-settings.near)/float(step.min())))+3
    if allowed > settings.maximum_trials:
        raise InputError('The physical range spans too many measured high-frequency cycles. Narrow the range or select fewer bands.')
    first = np.floor((settings.near-origin)/step).astype(int)
    order = first[None,:,:] + np.arange(allowed,dtype=float)[:,None,None]
    return origin + order*step


def _refine(distance, gradient, phases, weights):
    curvature = np.sum(weights*gradient**2,axis=0)
    correction = np.zeros_like(distance)
    contributions = len(gradient)
    for _ in range(2):
        correction.fill(0.)
        for index in range(contributions):
            correction += weights[index]*gradient[index]*circular(phases[index]-gradient[index]*distance)
        distance += np.divide(correction,curvature,out=np.zeros_like(distance),where=curvature>0)
    cost = np.zeros_like(distance)
    for index in range(contributions):
        delta = circular(phases[index]-gradient[index]*distance)
        cost += weights[index]*delta*delta
    return cost,curvature


def _candidate_summary(candidates, cost, count, required, settings):
    cost = np.where((candidates>=settings.near)&(candidates<=settings.far)&(count>=required),cost,np.inf)
    order = np.argmin(cost,axis=0)
    finite = np.isfinite(cost).any(axis=0)
    first = np.take_along_axis(cost,order[None,...],axis=0)[0]
    distance = np.take_along_axis(candidates,order[None,...],axis=0)[0]
    alternatives = cost.copy()
    alternatives[np.abs(candidates-distance)<.005]=np.inf
    another = alternatives.min(axis=0)
    margin = np.full(first.shape,np.inf)
    np.subtract(another,first,out=margin,where=np.isfinite(another)&finite)
    residual = np.sqrt(first/np.maximum(1,count-1))
    possible = cost <= (settings.maximum_residual**2)*np.maximum(1,count-1)
    number = np.sum(possible,axis=0)
    return distance,cost,residual,margin,number,finite


def calculate(corrected, settings):
    frequencies,gradient,phases,support,weights = _stack_phase(corrected)
    count = support.sum(axis=0)
    shape = count.shape
    origin,step = _choose_anchor(frequencies,phases,support)
    candidates = _cycles(origin,step,settings)
    if candidates.size > 12_000_000:
        raise InputError('The detector extent and distance span exceed the full-range trial budget.')
    errors,curvature = _refine(candidates,gradient,phases,weights)
    distance,errors,residual,margin,number,finite = _candidate_summary(candidates,errors,count,settings.minimum_bands,settings)
    sd = np.sqrt(np.divide(1.,curvature,out=np.full(shape,np.inf),where=curvature>0))
    flags = np.zeros(shape,dtype=np.uint16)
    mark(flags,count<settings.minimum_bands,Reason.PARTNER_MISSING)
    mark(flags,(count>=settings.minimum_bands)&~finite,Reason.PHYSICAL_RANGE)
    mark(flags,finite&(residual>settings.maximum_residual),Reason.INCONSISTENT_CONTACT)
    mark(flags,finite&(margin<settings.minimum_margin),Reason.UNRESOLVED_GEOMETRY)
    return RangeResult(distance,sd,residual,margin,count,number,flags,candidates,errors,settings,corrected)


def extract(capture, detector, options, reference=None):
    cycle = cycle_of(capture,options)
    bands = camera_bands(capture,detector,cycle,options)
    if len(bands)<2:
        raise InputError('At least two original modulation frequencies are needed for absolute distance.')
    return calculate(calibrated_phases(capture,detector,bands,options,reference),RangeSettings.read(options))
