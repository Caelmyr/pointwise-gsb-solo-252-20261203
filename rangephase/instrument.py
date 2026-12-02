"""Independent instrument phase correction tied to known physical board observations."""

from dataclasses import dataclass
from math import pi

import numpy as np

from .detector import calibrate as calibrate_detector
from .native import SPEED_OF_LIGHT, InputError, float_value
from .quadrature import circular, fit_bank


def ray_components(capture):
    sensor = capture.sensor
    row,col = np.indices(capture.shape,dtype=float)
    x = (col-sensor['center_x_px'])/sensor['focal_x_px']
    y = (row-sensor['center_y_px'])/sensor['focal_y_px']
    return x,y,np.sqrt(1+x*x+y*y)


def robust_phase(phase):
    if not len(phase):
        return None,None
    initial = np.angle(np.mean(np.exp(1j*phase)))
    residual = circular(phase-initial)
    center = np.median(residual)
    spread = 1.4826022185*np.median(np.abs(residual-center))
    return float(circular(initial+center)),float(spread)


@dataclass(frozen=True)
class Reference:
    band: int
    cycle: str
    temperature: float
    distance: float
    mean_phase: float
    spread: float
    observations: int
    provenance: dict

    def public(self):
        return {'frequency_hz':self.band,'cycle':self.cycle,'temperature_c':self.temperature,
                'gauged_axial_distance_m':self.distance,'phase_offset_rad':self.mean_phase,
                'phase_mad_rad':self.spread,'supported_detector_pixels':self.observations,
                'reference_gates':self.provenance['original_gates']}


@dataclass(frozen=True)
class ThermalModel:
    frequency_hz: int
    reference_c: float
    intercept: float
    slope: float
    floor_c: float
    ceiling_c: float
    rms: float
    returns: tuple
    trained: tuple

    def predict(self, temperature):
        inside = self.floor_c-1e-7 <= temperature <= self.ceiling_c+1e-7
        return (float(circular(self.intercept+self.slope*(temperature-self.reference_c))),inside)

    def public(self):
        return {'frequency_hz':self.frequency_hz,'reference_c':self.reference_c,
                'supported_temperature_bounds_c':[self.floor_c,self.ceiling_c], 'phase_zero_rad':self.intercept,
                'phase_per_degree_rad':self.slope,'calibration_residual_rad':self.rms,
                'training_references':[row.public() for row in self.trained],
                'independent_reference_returns':list(self.returns)}


def original_references(capture, detector, frequency, options):
    factor = ray_components(capture)[2]
    supported = []
    for cycle in capture.cycles('calibration'):
        rows = capture.selected_gates('calibration',cycle=cycle,frequency=frequency)
        if len(rows)<3:
            continue
        captured_temperatures = {gate.temperature_c for _,gate in rows}
        distance_refs = {gate.board_range_m for _,gate in rows}
        if len(captured_temperatures)!=1 or len(distance_refs)!=1:
            continue
        temperature = next(iter(captured_temperatures))
        distance = next(iter(distance_refs))
        measured = fit_bank(capture,detector,'calibration',frequency,cycle,options)
        phase = circular(measured.phase - (4*pi*frequency*distance/SPEED_OF_LIGHT)*factor)
        offsets = phase[measured.valid]
        if len(offsets)<12:
            continue
        result,spread = robust_phase(offsets)
        supported.append(Reference(frequency,cycle,temperature,distance,result,spread,len(offsets),measured.provenance()))
    return tuple(sorted(supported,key=lambda one:one.temperature))


def fit_thermal(capture, detector, frequency, options, held_temperature=None):
    rows = original_references(capture,detector,frequency,options)
    if held_temperature is None:
        held_temperature = options.get('withhold_temperature_c')
    if held_temperature is not None:
        held_temperature = float_value(held_temperature,'Independently withheld temperature',-90.,150.)
    hold = tuple(row for row in rows if row.temperature==held_temperature)
    if held_temperature is not None and not hold:
        raise InputError('The requested held temperature has no qualifying independent original.')
    training = tuple(row for row in rows if row not in hold)
    if len({row.temperature for row in training})<2:
        raise InputError('Two distinct received reference temperatures are needed to calibrate this band.')
    reference = capture.sensor['nominal_temperature_c']
    temperature = np.array([row.temperature for row in training])
    phase = np.unwrap([row.mean_phase for row in training])
    scatter = np.array([max(.015,row.spread) for row in training])
    design = np.column_stack((np.ones(len(training)),temperature-reference))
    intercept,slope = np.linalg.lstsq(design/scatter[:,None],phase/scatter,rcond=None)[0]
    residual = circular(phase - design @ np.array([intercept,slope]))
    returned = tuple(row.public() | {'residual_to_reference_rad':float(circular(row.mean_phase-intercept-slope*(row.temperature-reference)))}
                     for row in hold)
    return ThermalModel(frequency,reference,float(circular(intercept)),float(slope),float(temperature.min()),
                        float(temperature.max()),float(np.sqrt(np.mean(residual**2))),returned,training)


def calibrated_phases(capture, detector, bands, options, reference=None):
    correction = options.get('phase_correction','thermal')
    if correction not in ('thermal','off'):
        raise InputError('Choose thermal calibration or read the original uncorrected response.')
    if correction=='off':
        return tuple((band,band.phase,band.valid,None) for band in bands)
    selected = reference or capture
    if selected.shape!=capture.shape or selected.sensor!=capture.sensor:
        raise InputError('The independent phase reference uses different receiver geometry or ADC settings.')
    ref_detector = detector if selected is capture else calibrate_detector(selected,options)
    output = []
    for band in bands:
        if max(band.temperatures)-min(band.temperatures)>.15:
            output.append((band,band.phase,np.zeros(capture.shape,dtype=bool),None))
            continue
        model = fit_thermal(selected,ref_detector,band.frequency_hz,options)
        phase,within = model.predict(float(np.mean(band.temperatures)))
        output.append((band,circular(band.phase-phase),band.valid&within,model))
    return tuple(output)
