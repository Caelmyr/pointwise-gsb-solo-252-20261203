"""Compare static and linear-motion models over each recorded optical shutter."""

from dataclasses import dataclass
from math import pi

import numpy as np
from scipy.optimize import least_squares

from .detector import calibrate, observe
from .instrument import fit_thermal
from .native import InputError, float_value, int_value, points
from .quadrature import cycle_of
from .ranging import phase_gradient


@dataclass(frozen=True)
class Sample:
    index: int
    gate: object
    raw: int
    corrected: float
    variance: float
    offset: float

    def public(self):
        return self.gate.public()|{'index':self.index,'raw_adu':self.raw,'calibrated_adu':self.corrected,
                                   'camera_noise_variance':self.variance,'phase_reference_rad':self.offset}


def _temperature_table(capture, detector, originals, options):
    correction = options.get('phase_correction','thermal')
    if correction not in ('thermal','off'):
        raise InputError('Choose to use the measured temperature calibration or the raw instrument phase.')
    if correction=='off':
        return {gate.counter:0. for _,gate in originals}
    bands = sorted({gate.frequency_hz for _,gate in originals})
    models = {f:fit_thermal(capture,detector,f,options) for f in bands}
    corrections = {}
    for _,gate in originals:
        phase,valid = models[gate.frequency_hz].predict(gate.temperature_c)
        if valid:
            corrections[gate.counter] = phase
    return corrections


def actual_samples(capture, options, station):
    detector = calibrate(capture,options)
    cycle = cycle_of(capture,options)
    gates = capture.selected_gates('camera',cycle=cycle)
    use = options.get('frequencies_hz', sorted({gate.frequency_hz for _,gate in gates}))
    if not isinstance(use,list) or len(use)>6 or any(type(one) is not int for one in use):
        raise InputError('Choose up to six physical modulation frequencies as integer hertz values.')
    if set(use) - {gate.frequency_hz for _,gate in gates}:
        raise InputError('A selected frequency is not recorded in the chosen original cycle.')
    gates = tuple((index,gate) for index,gate in gates if gate.frequency_hz in use)
    if len(gates)>110:
        raise InputError('A finite-window point motion check uses at most 110 original gates.')
    offsets = _temperature_table(capture,detector,gates,options)
    seen = []
    missing = []
    x,y = station
    for index,gate in gates:
        signal = observe(capture,detector,index)
        if not signal.valid[y,x] or gate.counter not in offsets:
            reason = 'original detector support' if not signal.valid[y,x] else 'temperature calibration coverage'
            missing.append(gate.public()|{'reason':reason,'raw_adu':int(signal.raw[y,x])})
            continue
        seen.append(Sample(index,gate,int(signal.raw[y,x]),float(signal.value[y,x]),float(signal.variance[y,x]),offsets[gate.counter]))
    return tuple(seen),missing


def _windows(samples, temperature_correct=True):
    physical_bands = tuple(sorted({item.gate.frequency_hz for item in samples}))
    lookup = {key:pos for pos,key in enumerate(physical_bands)}
    band = np.array([lookup[item.gate.frequency_hz] for item in samples])
    gradient = phase_gradient(np.array([item.gate.frequency_hz for item in samples]))
    mid = np.array([item.gate.mid_s for item in samples])
    thickness = np.array([item.gate.duration_s for item in samples])
    gate_phase = np.array([item.gate.phase_rad-item.offset if temperature_correct else item.gate.phase_rad for item in samples])
    value = np.array([item.corrected for item in samples])
    sd = np.sqrt(np.array([item.variance for item in samples]))
    return physical_bands,band,gradient,mid,thickness,gate_phase,value,sd


@dataclass(frozen=True)
class Prediction:
    ranges: np.ndarray
    averaged_wave: np.ndarray
    baseline: np.ndarray
    amplitude: np.ndarray
    original_prediction: np.ndarray
    frequency_supported: np.ndarray


def _integrated_basis(range_at_mid,rate,gradient,thickness,gate_phase):
    # np.sinc(u) integrates the uniform rectangular shutter on its original time interval.
    averaging = np.sinc(gradient*rate*thickness/(2*pi))
    vector = np.cos(gradient*range_at_mid-gate_phase)*averaging
    return vector


def _gain_fit(band, response, error, signal, total_bands):
    mean_offsets = np.zeros(total_bands)
    amplitudes = np.zeros(total_bands)
    estimable = np.zeros(total_bands,dtype=bool)
    for i in range(total_bands):
        okay = band==i
        weights = 1/error[okay]**2
        x = response[okay]
        y = signal[okay]
        total = weights.sum()
        if total<=0 or len(x)<3:
            continue
        mean_x = float(np.average(x,weights=weights))
        mean_y = float(np.average(y,weights=weights))
        covariance = np.sum(weights*(x-mean_x)*(y-mean_y))
        curvature = np.sum(weights*(x-mean_x)**2)
        if curvature < 1e-9:
            continue
        scale = max(float(covariance/curvature),0.)
        intercept = mean_y-scale*mean_x
        mean_offsets[i] = intercept
        amplitudes[i] = scale
        estimable[i] = True
    return mean_offsets,amplitudes,estimable


def _predict(parameters, times, bands, gradient, width, angle, signal, noise, number):
    d0,v = parameters
    positions = d0+v*times
    real = _integrated_basis(positions,v,gradient,width,angle)
    zero,amplitudes,fit = _gain_fit(bands,real,noise,signal,number)
    return Prediction(positions,real,zero,amplitudes,zero[bands]+amplitudes[bands]*real,fit)


def _errors(parameters, times, bands, gradient, width, phase, signal, noise, count):
    prediction = _predict(parameters,times,bands,gradient,width,phase,signal,noise,count)
    return (prediction.original_prediction - signal)/noise


def _search_parameters(windows, reference_s, options, moving):
    physical,bands,gradient,time,width,phase,raw,noise = windows
    centred = time-reference_s
    lower = float_value(options.get('near_m',.1),'Physical lower range threshold',0.,190.)
    upper = float_value(options.get('far_m',12.),'Physical upper range threshold',lower+.15,200.)
    rate = float_value(options.get('maximum_radial_motion_m_s',8.),'Maximum investigated ray speed',.1,50.)
    scan_step = float_value(options.get('dynamic_range_search_step_m',.20),'Coarse range search pitch',.07,1.)
    candidate_number = int(np.ceil((upper-lower)/scan_step))+1
    if candidate_number>290:
        raise InputError('The proposed point model spans more than 290 distances. Narrow its physical bounds.')
    place = np.linspace(lower,upper,candidate_number)
    candidate_velocity = np.linspace(-rate,rate,9) if moving else np.array([0.])
    arguments = (centred,bands,gradient,width,phase,raw,noise,len(physical))
    scored = []
    for speed in candidate_velocity:
        for distance in place:
            err = _errors((distance,speed),*arguments)
            scored.append((float(err@err),float(distance),float(speed)))
    finalists = []
    for _,distance,speed in sorted(scored)[:14]:
        if moving:
            fit = least_squares(_errors,[distance,speed],args=arguments,bounds=([lower,-rate],[upper,rate]),max_nfev=40)
            guess = tuple(fit.x)
        else:
            def static_error(parameters, *data):
                return _errors((parameters[0],0.),*data)
            fit = least_squares(static_error,[distance],args=arguments,bounds=([lower],[upper]),max_nfev=28)
            guess = (float(fit.x[0]),0.)
        if not any(abs(other[1]-guess[0])<.018 and abs(other[2]-guess[1])<.12 for other in finalists):
            finalists.append((float(2*fit.cost),*guess))
    chosen = min(finalists)
    result = _predict(chosen[1:],*arguments)
    return chosen,result,tuple(sorted(finalists))


def _independent_predict(samples, model, training_frequency_hz, position, velocity, reference_s):
    conclusions = []
    ids = {f:i for i,f in enumerate(training_frequency_hz)}
    for sample in samples:
        if sample.gate.frequency_hz not in ids:
            continue
        i = ids[sample.gate.frequency_hz]
        center = sample.gate.mid_s
        point = position+velocity*(center-reference_s)
        integration = _integrated_basis(point,velocity,phase_gradient(sample.gate.frequency_hz),sample.gate.duration_s,
                                       sample.gate.phase_rad-sample.offset)
        predicted = float(model.baseline[i]+model.amplitude[i]*integration)
        conclusions.append(sample.public()|{'predicted_independently_adu':predicted,
            'residual_in_noise_units':float((sample.corrected-predicted)/np.sqrt(sample.variance))})
    return conclusions


def _public(capture_fit, window, model, choices, epoch, return_rows):
    pairs = [{'frequency_hz':f,'local_calibrated_background_adu':float(model.baseline[i]),
              'measured_amplitude_adu':float(model.amplitude[i]),'measured_coefficient_rank':bool(model.frequency_supported[i])}
             for i,f in enumerate(window[0])]
    return {'reference_time_s':epoch,'central_range_m':capture_fit[1],'radial_speed_m_s':capture_fit[2],
            'sum_normalized_squared_gate_error':capture_fit[0], 'band_models':pairs,
            'remaining_local_minima':[{'loss':cost,'position_m':distance,'radial_rate_m_s':rate}
                                       for cost,distance,rate in choices[:7]],
            'predictions_for_independent_original_gates':return_rows}


def compare_at_station(capture,options):
    chosen = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    observed,missing = actual_samples(capture,options,chosen)
    if len(observed)<10:
        raise InputError('The native station needs ten or more independently observed gate codes.')
    held_counter = options.get('held_station_gate_counter')
    if held_counter is None:
        held = observed[-1:]
    else:
        declared = int_value(held_counter,'Actual held native station gate counter',0,2**45)
        held = tuple(sample for sample in observed if sample.gate.counter==declared)
        if not held:
            raise InputError('The specified independent gate does not have original support at this station.')
    excluded = {row.gate.counter for row in held}
    original_fit = tuple(row for row in observed if row.gate.counter not in excluded)
    times = np.array([row.gate.mid_s for row in original_fit])
    epoch = float(np.mean(times))
    window = _windows(original_fit)
    if len(window[0])<2 or any(np.count_nonzero(window[1]==i)<3 for i in range(len(window[0]))):
        raise InputError('Each included physical frequency needs at least three fitting gates outside the held return.')
    static,constant,static_choices = _search_parameters(window,epoch,options,False)
    motion,dynamic,motion_choices = _search_parameters(window,epoch,options,True)
    still_return = _independent_predict(held,constant,window[0],static[1],static[2],epoch)
    moving_return = _independent_predict(held,dynamic,window[0],motion[1],motion[2],epoch)
    threshold = float_value(options.get('motion_independent_return_limit_sigma',4.),'Held prediction acceptance in sigma',.5,20.)
    mid_cover = float(times.max()-times.min())
    return {'native_station_column_row':list(chosen),'physical_fitting_subwindow_s':[float(times.min()),float(times.max())],
            'support_for_recorded_shutter_endpoints':True,'held_gate_excluded_from_both_fits':list(excluded),
            'time_available_for_motion_model_s':mid_cover,'accepted_original_sightings':[row.public() for row in original_fit],
            'excluded_original_sightings':missing,'static':_public(static,window,constant,static_choices,epoch,still_return),
            'linear_radial_motion':_public(motion,window,dynamic,motion_choices,epoch,moving_return),
            'temporal_error_improvement':float(static[0]-motion[0]),'maximum_original_return_deviation_sigma':threshold,
            'static_prediction_fits_held_gate':bool(still_return and all(abs(r['residual_in_noise_units'])<=threshold for r in still_return)),
            'moving_prediction_fits_held_gate':bool(moving_return and all(abs(r['residual_in_noise_units'])<=threshold for r in moving_return))}
