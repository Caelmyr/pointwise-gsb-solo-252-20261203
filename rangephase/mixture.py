"""Compare one and two optical path models using measured complex bands."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2

from . import detector
from .geometry import Box
from .instrument import calibrated_phases
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points
from .quadrature import camera_bands, cycle_of
from .ranging import phase_gradient


@dataclass(frozen=True)
class Settings:
    near: float
    far: float
    pitch: float
    separation: float
    min_fraction: float
    gain: float
    maximum_relative_error: float
    minimum_bands: int
    minimum_single_rejection_probability: float

    @classmethod
    def read(cls, options):
        near = float_value(options.get('near_m',.15),'Near path distance',0.,199.)
        far = float_value(options.get('far_m',11.),'Far path distance',near+.3,200.)
        pitch = float_value(options.get('mixture_grid_m',.12),'Path search pitch',.025,1.)
        if (far-near)/pitch > 235:
            raise InputError('The bounded path search has more than 235 distance trials.')
        return cls(near,far,pitch,float_value(options.get('minimum_path_separation_m',.22),'Minimum optical path separation',.02,8.),
                   float_value(options.get('minimum_secondary_fraction',.10),'Minimum physical fraction of a second path',.003,.49),
                   float_value(options.get('minimum_mixture_gain',.19),'Minimum relative fit improvement',.005,.98),
                   float_value(options.get('maximum_mixture_relative_error',.23),'Maximum relative complex fit error',.02,1.),
                   int_value(options.get('minimum_mixture_bands',4),'Minimum independent frequencies for two paths',4,10),
                   float_value(options.get('single_path_rejection_probability',.995),
                               'Confidence for excluding the one-path hypothesis',.90,.99999))


def _complex_training(capture, settings, reference):
    calibration = detector.calibrate(capture,settings)
    cycle = cycle_of(capture,settings)
    captures = camera_bands(capture,calibration,cycle,settings)
    bands = calibrated_phases(capture,calibration,captures,settings,reference)
    values = np.stack([band.amplitude*np.exp(1j*phase) for band,phase,_,_ in bands])
    valid = np.stack([observed for _,_,observed,_ in bands])
    sigma = np.stack([np.maximum(band.amplitude * band.phase_sd, 13.) for band,_,_,_ in bands])
    frequencies = np.array([band.frequency_hz for band,_,_,_ in bands])
    return bands,frequencies,np.where(valid,values,0.),valid,np.where(valid,1./sigma**2,0.)


@dataclass(frozen=True)
class WindowResult:
    maps: dict
    flags: np.ndarray
    fit_flags: np.ndarray
    summary: dict


def _take_rows(values,indices):
    return np.take_along_axis(values,indices[None,...],axis=0)[0]


def _positive_amplitudes(proj_a,proj_b,cross,norm):
    det = norm**2 - cross**2
    a = np.divide(norm*proj_a-cross*proj_b,det,out=np.zeros_like(proj_a),where=det>1e-12)
    b = np.divide(norm*proj_b-cross*proj_a,det,out=np.zeros_like(proj_b),where=det>1e-12)
    a = np.where((a>0)&(b<=0),np.maximum(proj_a/norm,0.),a)
    b = np.where((a<=0)&(b>0),np.maximum(proj_b/norm,0.),b)
    return np.maximum(a,0.),np.maximum(b,0.)


def _select_distance_candidates(score, distances, anchors, minimum_sep):
    alternate = score.copy()
    positions = []
    for _ in range(7):
        best_index = np.argmax(alternate,axis=0)
        positions.append(best_index)
        blocked = np.abs(distances[:,None]-distances[best_index])<minimum_sep
        alternate[blocked] = -np.inf
    positions.extend(anchors)
    return tuple(positions)


def _test_pairs(distances, basis, projection, support_weight, power, candidates, min_separation):
    norm = np.maximum(support_weight.sum(axis=0),1e-9)
    size = support_weight.shape[1]
    best = np.full(size,np.inf)
    near = np.full(size,np.nan)
    far = np.full(size,np.nan)
    near_amp = np.zeros(size)
    far_amp = np.zeros(size)
    pixels = np.arange(size)
    for first,second in combinations(candidates,2):
        a = distances[first]
        b = distances[second]
        admissible = np.abs(a-b)>=min_separation
        if not admissible.any():
            continue
        p = projection[first,pixels]
        q = projection[second,pixels]
        cross = np.sum(np.real(basis[first].T*np.conj(basis[second].T))*support_weight,axis=0)
        aa,bb = _positive_amplitudes(p,q,cross,norm)
        cost = power -2*(aa*p+bb*q) + norm*(aa**2+bb**2) + 2*cross*aa*bb
        replace = admissible & (aa>0) & (bb>0) & (cost<best)
        sorted_by_a = a<=b
        best = np.where(replace,np.maximum(cost,0.),best)
        near = np.where(replace,np.minimum(a,b),near)
        far = np.where(replace,np.maximum(a,b),far)
        near_amp = np.where(replace,np.where(sorted_by_a,aa,bb),near_amp)
        far_amp = np.where(replace,np.where(sorted_by_a,bb,aa),far_amp)
    return best,near,far,near_amp,far_amp


def _refine_single_path(initial,gradient,values,weights,power,config):
    distances = np.array(initial,copy=True)
    best = np.full(len(initial),np.inf)
    total = np.maximum(weights.sum(axis=0),1e-9)
    for step in np.linspace(-config.pitch,config.pitch,19):
        shifted = np.clip(initial+step,config.near,config.far)
        wave = np.exp(1j*gradient[:,None]*shifted)
        inner = np.maximum(np.sum(np.real(np.conj(wave)*values)*weights,axis=0),0.)
        error = np.maximum(power-inner**2/total,0.)
        improvement = error<best
        best = np.where(improvement,error,best)
        distances = np.where(improvement,shifted,distances)
    return distances,best


def _scan(values, weights, frequencies, config):
    stepcount = int(np.ceil((config.far-config.near)/config.pitch))+1
    distances = np.linspace(config.near,config.far,stepcount)
    gradient = phase_gradient(frequencies)
    basis = np.exp(1j*distances[:,None]*gradient)
    projection = np.real(np.conj(basis)@(weights*values))
    norm = np.maximum(weights.sum(axis=0),1e-9)
    power = np.sum(weights*np.abs(values)**2,axis=0)
    peak = np.argmax(projection,axis=0)
    strongest = np.maximum(_take_rows(projection,peak),0.)
    closest_single,best_single_power = _refine_single_path(distances[peak],gradient,values,weights,power,config)
    removed = values - (strongest/norm)*basis[peak].T
    projected_tail = np.real(np.conj(basis)@(weights*removed))
    tail = np.argmax(projected_tail,axis=0)
    candidates = _select_distance_candidates(projection,distances,(tail,peak),config.separation)
    pair_power,primary,secondary,primary_amp,secondary_amp = _test_pairs(
        distances,basis,projection,weights,power,candidates,config.separation)
    return {'closest_single':closest_single,'best_single_power':best_single_power,'pair_power':pair_power,
            'near':primary,'far':secondary,'near_amplitude':primary_amp,'far_amplitude':secondary_amp,
            'observed_power':power}


def _refine_models_at_station(y, weight, frequency, initial, settings):
    active = weight>0
    amplitudes = np.sqrt(weight[active])
    points = phase_gradient(frequency[active])
    observed = y[active]

    def residual(params, count):
        guess = np.exp(1j*points[:,None]*params[None,:count])@params[count:]
        error = amplitudes*(guess-observed)
        return np.concatenate((error.real,error.imag))

    x1 = [initial['closest_single'], max(float(np.mean(np.abs(observed))),.1)]
    s1 = least_squares(residual,x1,args=(1,),bounds=([settings.near,0],[settings.far,np.inf]),max_nfev=36)
    one = {'paths_m':[float(s1.x[0])],'amplitudes':[float(s1.x[1])], 'squared_weighted_error':float(2*s1.cost)}
    if not np.isfinite(initial['pair_power']):
        return one,None
    x2 = [initial['near'],initial['far'],initial['near_amplitude'],initial['far_amplitude']]
    s2 = least_squares(residual,x2,args=(2,),bounds=([settings.near,settings.near,0,0],
                        [settings.far,settings.far,np.inf,np.inf]),max_nfev=72)
    order = np.argsort(s2.x[:2])
    two = {'paths_m':s2.x[:2][order].tolist(),'amplitudes':s2.x[2:][order].tolist(), 'squared_weighted_error':float(2*s2.cost)}
    return one,two


def _validation_at_station(model, point, frequency, field, supported):
    if model is None or not supported:
        return None
    prediction = np.exp(1j*phase_gradient(frequency)*np.asarray(model['paths_m'])) @ np.asarray(model['amplitudes'])
    return {'predicted_i':float(prediction.real),'predicted_q':float(prediction.imag),'original_i':float(field.real),
            'original_q':float(field.imag),'complex_residual':float(abs(field-prediction)),
            'held_frequency_hz':int(frequency),'native_column_row':list(point)}


def measure(capture, options, reference=None):
    settings = Settings.read(options)
    area = Box.parse(options.get('roi'),capture.shape)
    if area.pixel_count>13200:
        raise InputError('Limit a path comparison to 13,200 native detector pixels.')
    bands,frequencies,values,observed,weights = _complex_training(capture,options,reference)
    withholding = options.get('held_frequency_hz')
    if withholding is not None:
        withholding = int_value(withholding,'Independently withheld modulation frequency',100000,600000000)
        if withholding not in frequencies:
            raise InputError('The withheld frequency was not recorded in this visit.')
    training = frequencies!=withholding if withholding is not None else np.ones(len(frequencies),dtype=bool)
    if int(training.sum())<settings.minimum_bands:
        raise InputError('This comparison requires enough distinct measured frequencies outside the reserved band.')
    cropped = area.slices()
    rows = {key:np.full(capture.shape,np.nan) for key in ('closest_single','best_single_power','pair_power','near','far',
                                                         'near_amplitude','far_amplitude','observed_power')}
    for top in range(area.top,area.bottom,8):
        stop = min(top+8,area.bottom)
        region = (slice(top,stop),slice(area.left,area.right))
        cols = area.right-area.left
        raw = values[training][:,region[0],region[1]].reshape((int(training.sum()),-1))
        w = weights[training][:,region[0],region[1]].reshape(raw.shape)
        result = _scan(raw,w,frequencies[training],settings)
        for key in rows:
            rows[key][region] = result[key].reshape((stop-top,cols))
    count = observed[training].sum(axis=0)
    masked = ~area.mask(capture.shape)
    outside = np.zeros(capture.shape,dtype=np.uint16)
    mark(outside,masked,Reason.OUTSIDE_REGION)
    fit_flags = outside.copy()
    mark(fit_flags,count<settings.minimum_bands,Reason.PARTNER_MISSING)
    error = np.sqrt(rows['pair_power']/np.maximum(rows['observed_power'],1.))
    denominator = rows['near_amplitude']+rows['far_amplitude']
    fraction = np.divide(rows['far_amplitude'],denominator,out=np.zeros_like(denominator),where=denominator>0)
    improvement = (rows['best_single_power']-rows['pair_power'])/np.maximum(rows['best_single_power'],1.)
    flags = fit_flags.copy()
    mark(flags,~np.isfinite(error)|(error>settings.maximum_relative_error),Reason.INCONSISTENT_CONTACT)
    mark(flags,(fraction<settings.min_fraction)|(fraction>1.-settings.min_fraction),Reason.LOW_OPEN_SIGNAL)
    mark(flags,improvement<settings.gain,Reason.UNRESOLVED_GEOMETRY)
    single_path_limit = chi2.ppf(settings.minimum_single_rejection_probability,np.maximum(2*count-2,1))
    mark(flags,rows['best_single_power']<=single_path_limit,Reason.UNRESOLVED_GEOMETRY)
    x,y = points(options.get('point',[(area.left+area.right)//2,(area.top+area.bottom)//2]),capture.shape)
    station = None
    if area.mask(capture.shape)[y,x] and count[y,x]>=settings.minimum_bands:
        initial = {key:float(values[y,x]) for key,values in rows.items()}
        one,two = _refine_models_at_station(values[training,y,x],weights[training,y,x],frequencies[training],initial,settings)
        station = {'original_column_row':[x,y],'one_path':one,'two_paths':two}
        if withholding is not None:
            index = int(np.flatnonzero(frequencies==withholding)[0])
            valid = bool(observed[index,y,x])
            station['unfitted_complex_return'] = {'one_path':_validation_at_station(one,(x,y),withholding,values[index,y,x],valid),
                                                 'two_paths':_validation_at_station(two,(x,y),withholding,values[index,y,x],valid),
                                                 'measured':valid}
    rows['secondary_fraction'] = fraction
    rows['improvement'] = improvement
    rows['relative_pair_error'] = error
    rows['band_count'] = count
    return WindowResult(rows,flags,fit_flags,{'training_frequencies_hz':frequencies[training].tolist(),
        'held_frequency_hz':withholding,'native_region_ltrb':area.as_list(),'measured_path_separation_floor_m':settings.separation,
        'one_path_and_two_path_station_models':station,'resolved_two_path_pixels':int(np.count_nonzero(flags==0)),
        'required_probability_to_exclude_the_single_path':settings.minimum_single_rejection_probability,
        'phase_band_origins':[band.provenance() for band,_,_,_ in bands],
        'note':'Image search compares bounded candidates. A two-path result requires positive significant amplitudes and physical separation at the recorded frequencies.'})
