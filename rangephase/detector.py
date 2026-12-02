"""Covered and uniformly illuminated reference correction in the native detector grid."""

from dataclasses import dataclass
import warnings

import numpy as np

from .layers import Reason, mark
from .native import InputError, int_value


MAD_SCALE = 1.482602218505602


def robust_median(data, axis=0):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore','All-NaN slice encountered')
        return np.nanmedian(data,axis=axis)


@dataclass(frozen=True)
class Signal:
    raw: np.ndarray
    support: np.ndarray
    value: np.ndarray
    variance: np.ndarray
    valid: np.ndarray
    flags: np.ndarray


@dataclass(frozen=True)
class Detector:
    dark: np.ndarray
    dark_noise: np.ndarray
    dark_count: np.ndarray
    dark_valid: np.ndarray
    flat: np.ndarray
    flat_count: np.ndarray
    flat_valid: np.ndarray
    reference_s: float
    ceiling: float
    read_noise: float

    def apply(self, raw, support, duration):
        flags = np.zeros(raw.shape,dtype=np.uint16)
        mark(flags,~support,Reason.MISSING_FRAME)
        mark(flags,support & ~self.dark_valid,Reason.MISSING_DARK)
        mark(flags,support & ~self.flat_valid,Reason.MISSING_OPEN)
        mark(flags,support & (raw>=self.ceiling),Reason.CODE_AT_CEILING)
        valid = flags==0
        exposure = duration/self.reference_s
        corrected = (raw.astype(float)-self.dark)/self.flat/exposure
        variance = (np.maximum(raw-self.dark,0)+self.dark_noise**2+self.read_noise**2)/np.square(self.flat*exposure)
        return Signal(raw,support,np.where(valid,corrected,np.nan),np.where(valid,variance,np.nan),valid,flags)


def _reference(capture,family,ceiling):
    data = capture.array(family)
    if data is None or len(data)<3:
        raise InputError(f'At least three independently recorded {family} frames are needed.')
    stored_support = capture.support(family)
    valid = stored_support & (data < ceiling)
    return data,valid


def calibrate(capture, settings=None):
    settings = settings or {}
    ceiling = capture.sensor['ceiling_adu']
    dark_raw, dark_mask = _reference(capture,'dark',ceiling)
    dark_series = np.where(dark_mask,dark_raw,np.nan)
    dark = robust_median(dark_series)
    noise = MAD_SCALE*robust_median(np.abs(dark_series-dark))
    dark_count = dark_mask.sum(axis=0)
    minimum = int_value(settings.get('minimum_reference_gates',3),'Reference originals required',3,18)
    dark_valid = dark_count>=minimum
    flat_raw, flat_mask = _reference(capture,'flat',ceiling)
    clocks = capture.gates['flat']
    durations = np.array([row.duration_s for row in clocks])
    reference_s = float(np.median(durations))
    transmittance = (flat_raw-dark)*reference_s/durations[:,None,None]
    flat_mask &= dark_valid & (transmittance>0)
    counts = flat_mask.sum(axis=0)
    corrected = robust_median(np.where(flat_mask,transmittance,np.nan))
    has = counts>=minimum
    if not has.any():
        raise InputError('The received flat originals do not anchor a detector calibration.')
    median = float(np.median(corrected[has]))
    gain = corrected/median
    valid = has & (gain>.25) & (gain<4)
    if not valid.any():
        raise InputError('Measured flat response does not admit any detector cells.')
    return Detector(np.where(dark_valid,dark,0.),np.where(dark_valid,noise,0.),dark_count,dark_valid,
                    np.where(valid,gain,1.),counts,valid,reference_s,ceiling,capture.sensor['read_noise_adu'])


def observe(capture, detector, index, family='camera'):
    plane,support = capture.frame(index,family)
    return detector.apply(plane,support,capture.gates[family][index].duration_s)


def temporal_pixel(capture,family,coordinates,detector):
    col,row = coordinates
    stack = capture.array(family)
    if stack is None:
        raise InputError('This original family is unavailable in this visit.')
    result = []
    for index in range(len(stack)):
        data = observe(capture,detector,index,family)
        supported = bool(data.valid[row,col])
        result.append(capture.clock(family,index) | {'raw_adu':int(data.raw[row,col]),
                      'independent_support':bool(data.support[row,col]),'usable':supported,
                      'value':float(data.value[row,col]) if supported else None,
                      'variance':float(data.variance[row,col]) if supported else None})
    return result
