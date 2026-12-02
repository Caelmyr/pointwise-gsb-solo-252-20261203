"""Weighted phase-step demodulation from independent original shutter gates."""

from dataclasses import dataclass
from math import pi

import numpy as np

from .detector import observe
from .layers import Reason, mark
from .native import InputError, float_value, int_value, key_value


TAU = 2*pi


def circular(values):
    return (values + pi) % TAU - pi


def cycle_of(capture, options, family='camera'):
    recorded = capture.cycles(family)
    if not recorded:
        raise InputError(f'No recorded cycles exist in {family}.')
    requested = key_value(options.get('cycle',recorded[0]),'Original gate cycle')
    if requested not in recorded:
        raise InputError('The requested gate cycle was not acquired.')
    return requested


def frequency_of(capture, options, cycle, family='camera'):
    available = capture.frequencies(family,cycle)
    if not available:
        raise InputError('There are no measured modulation frequencies in this cycle.')
    number = int_value(options.get('frequency_hz',available[0]),'Recorded frequency in hertz',100_000,600_000_000)
    if number not in available:
        raise InputError('The selected modulation frequency was not acquired in this cycle.')
    return number


@dataclass(frozen=True)
class Quadrature:
    frequency_hz: int
    cycle: str
    gates: tuple
    phase: np.ndarray
    in_phase: np.ndarray
    quadrature: np.ndarray
    dc: np.ndarray
    amplitude: np.ndarray
    phase_sd: np.ndarray
    residual: np.ndarray
    condition: np.ndarray
    measured_count: np.ndarray
    fit_valid: np.ndarray
    valid: np.ndarray
    flags: np.ndarray
    temperatures: tuple

    @property
    def phasor(self):
        return self.in_phase+1j*self.quadrature

    def provenance(self):
        actual_angles = np.degrees([one.phase_rad for _,one in self.gates]).tolist()
        return {'cycle':self.cycle, 'frequency_hz':self.frequency_hz,
                'original_gates':[gate.public()|{'index':index} for index,gate in self.gates],
                'actual_angles_deg':actual_angles,'receiver_temperatures_c':list(self.temperatures),
                'fitted_pixels':int(self.fit_valid.sum()),'qualified_phase_pixels':int(self.valid.sum())}


def settings_of(options):
    return {
        'minimum_gates':int_value(options.get('minimum_gates',3),'Minimum genuine gates',3,12),
        'maximum_condition':float_value(options.get('maximum_condition',80.),'Maximum phase design condition',3.,1e6),
        'minimum_amplitude':float_value(options.get('minimum_amplitude',38.),'Minimum fitted modulation amplitude',0.,1e5),
        'maximum_phase_sd':float_value(options.get('maximum_phase_sd',.22),'Maximum phase uncertainty in rad',.005,2.5),
        'maximum_fit_residual':float_value(options.get('maximum_fit_residual',3.15),'Maximum normalized gate residual',.5,50),
    }


def _ordered_measurements(capture, detector, family, gates):
    sample = [observe(capture,detector,index,family) for index,_ in gates]
    values = np.stack([slot.value for slot in sample])
    keep = np.stack([slot.valid for slot in sample])
    weights = np.stack([np.divide(1.,slot.variance,out=np.zeros(capture.shape),where=slot.valid) for slot in sample])
    reason = np.bitwise_or.reduce(np.stack([slot.flags for slot in sample]),axis=0)
    return np.where(keep,values,0.),keep,weights,reason


def fit_bank(capture, detector, family, frequency, cycle, options, indices=None):
    settings = settings_of(options)
    gates = capture.selected_gates(family,frequency=frequency,cycle=cycle)
    if indices is not None:
        allowed = set(indices)
        gates = tuple((ix,one) for ix,one in gates if ix in allowed)
    if len(gates)<3:
        raise InputError('Three linearly independent phase gates are required to recover a complex response.')
    if len(gates)>30:
        raise InputError('Select a physical cycle with at most thirty original gates per frequency.')
    raw,keep,weight,reasons = _ordered_measurements(capture,detector,family,gates)
    observed = keep.sum(axis=0)
    phases = np.array([gate.phase_rad for _,gate in gates])
    design = np.column_stack((np.ones(len(gates)),np.cos(phases),np.sin(phases)))
    normal = np.einsum('nk,nhw,nl->hwkl',design,weight,design,optimize=True)
    rhs = np.einsum('nk,nhw->hwk',design,weight*raw,optimize=True)
    eigen = np.linalg.eigvalsh(normal)
    condition = np.divide(eigen[...,2],eigen[...,0],out=np.full(capture.shape,np.inf),where=eigen[...,0]>1e-12)
    fitting = (observed>=settings['minimum_gates']) & (condition<=settings['maximum_condition'])
    sane = np.where(fitting[...,None,None],normal,np.eye(3))
    inverse = np.linalg.inv(sane)
    estimate = np.einsum('hwkl,hwl->hwk',inverse,rhs)
    dc,in_phase,quad = np.moveaxis(estimate,-1,0)
    amplitude = np.hypot(in_phase,quad)
    phase = np.arctan2(quad,in_phase)
    predicted = np.einsum('nk,hwk->nhw',design,estimate,optimize=True)
    deviation = np.sum(weight*(raw-predicted)**2,axis=0)/np.maximum(1,observed-3)
    scale = np.maximum(amplitude**2,1e-9)
    gradient = np.stack((np.zeros(capture.shape),-quad/scale,in_phase/scale),axis=-1)
    phase_scatter = np.einsum('hwk,hwkl,hwl->hw',gradient,inverse,gradient,optimize=True)
    phase_sd = np.sqrt(np.maximum(phase_scatter,0)*np.maximum(deviation,1.))
    flags = np.zeros(capture.shape,dtype=np.uint16)
    mark(flags,~fitting,Reason.UNRESOLVED_GEOMETRY)
    flags[~fitting] |= reasons[~fitting]
    mark(flags,fitting & (amplitude<settings['minimum_amplitude']),Reason.LOW_OPEN_SIGNAL)
    mark(flags,fitting & (phase_sd>settings['maximum_phase_sd']),Reason.CALIBRATION_LIMIT)
    mark(flags,fitting & (deviation>settings['maximum_fit_residual']**2),Reason.INCONSISTENT_CONTACT)
    return Quadrature(frequency,cycle,gates,phase,in_phase,quad,dc,amplitude,phase_sd,np.sqrt(deviation),condition,
                      observed,fitting,flags==0,flags,tuple(gate.temperature_c for _,gate in gates))


def camera_bands(capture, detector, cycle, options):
    available = capture.frequencies('camera',cycle)
    requested = options.get('frequencies_hz', list(available))
    if not isinstance(requested,list) or not 1<=len(requested)<=10:
        raise InputError('Choose one to ten physically recorded modulation frequencies.')
    frequencies = tuple(int_value(item,'Selected frequency in hertz',100_000,600_000_000) for item in requested)
    if len(set(frequencies)) != len(frequencies) or any(item not in available for item in frequencies):
        raise InputError('Each frequency must be a distinct recorded band in this cycle.')
    return tuple(fit_bank(capture,detector,'camera',frequency,cycle,options) for frequency in sorted(frequencies))
